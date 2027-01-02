package dev.aegon.chat.server

import android.util.Log
import dev.aegon.chat.chat.ChatTemplate
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.AegonNative
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ChatEngine
import dev.aegon.chat.engine.EngineMemoryGuard
import dev.aegon.chat.engine.EngineReloadSignal
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.GenerationEvent
import dev.aegon.chat.engine.LowMemoryLoadException
import dev.aegon.chat.engine.queryModelContextLimit
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.MiniJsonValue
import dev.aegon.chat.settings.AppSettings
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.security.SecureRandom
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

internal data class QueueLimits(
  val maxWaiting: Int = 4,
  val waitMs: Long = 60_000L,
)

internal sealed interface ServerActivity {
  val waiting: Int

  data class Idle(override val waiting: Int = 0) : ServerActivity

  data class Loading(
    val modelId: String,
    val modelName: String,
    val backend: String,
    override val waiting: Int = 0,
  ) : ServerActivity

  data class Generating(
    val modelId: String,
    val modelName: String,
    val backend: String,
    val tokens: Int = 0,
    override val waiting: Int = 0,
  ) : ServerActivity
}

internal class ServerSession(
  private val engine: ChatEngine,
  private val gate: EngineGate,
  private val templateFor: (ChatTemplateFamily) -> ToolTemplate,
  private val installedModels: suspend () -> List<InstalledModel>,
  private val activeModel: () -> InstalledModel?,
  private val settings: () -> AppSettings,
  private val limits: QueueLimits = QueueLimits(maxWaiting = 4, waitMs = 60_000L),
  private val callIdGenerator: () -> String = ::randomCallId,
  loadDispatcher: CoroutineDispatcher = Dispatchers.IO,
  private val reloadInstalledModels: (suspend () -> List<InstalledModel>)? = null,
  private val reloadSignal: EngineReloadSignal = EngineReloadSignal(),
  private val modelMaxContext: (Backend, String) -> Int = { backend, path ->
    queryModelContextLimit(path, backend).limit ?: 0
  },
  private val warnLog: (String) -> Unit = { msg -> runCatching { Log.w(TAG, msg) } },
) : ApiBackend {

  private sealed interface Phase {
    data object Idle : Phase
    data class Loading(val modelId: String, val modelName: String, val backend: String) : Phase
    data class Generating(
      val modelId: String,
      val modelName: String,
      val backend: String,
      val tokens: Int,
    ) : Phase
  }

  private val activityLock = Any()
  private var phase: Phase = Phase.Idle
  private var serverWaiting: Int = 0

  private val modelStateLock = Any()
  private var loadingModelId: String? = null
  private var activeLoadJob: Job? = null
  private var cancelledLoadModelId: String? = null
  private var cpuFallbackFor: KvLoadConfig? = null
  private val failedLoads = LinkedHashMap<String, String>()

  private val loadScope = CoroutineScope(SupervisorJob() + loadDispatcher)

  private val modelStatusFlow = MutableSharedFlow<ApiModelStatusEvent>(
    extraBufferCapacity = 64,
    onBufferOverflow = BufferOverflow.DROP_OLDEST,
  )

  private val _activity = MutableStateFlow<ServerActivity>(ServerActivity.Idle())
  val activity: StateFlow<ServerActivity> = _activity.asStateFlow()

  private val kvPrefix = KvPrefix()

  @Volatile
  var lastKvDecision: KvDecision? = null
    private set

  override fun health(): ApiHealth {
    val state = engine.state.value
    return ApiHealth(
      model = state.loadedModelPath?.let { File(it).name },
      backend = state.activeBackend?.name?.lowercase(Locale.US),
      generating = state.isGenerating,
    )
  }

  override suspend fun models(): List<ApiModel> = models(reload = false)

  override suspend fun models(reload: Boolean): List<ApiModel> {
    val list = if (reload && reloadInstalledModels != null) {
      reloadInstalledModels.invoke()
    } else {
      installedModels()
    }
    val engineState = engine.state.value
    val currentSettings = settings()
    val (curLoadingId, failedSnapshot) = synchronized(modelStateLock) {
      loadingModelId to HashMap(failedLoads)
    }
    return list.map { model ->
      val isLoaded = engineState.isLoaded && engineState.loadedModelPath == model.file.absolutePath
      val isLoading = curLoadingId == model.id
      val status = when {
        isLoading -> ApiModelLoadState.LOADING
        isLoaded -> ApiModelLoadState.LOADED
        else -> ApiModelLoadState.UNLOADED
      }
      val errorMsg = if (status == ApiModelLoadState.UNLOADED) failedSnapshot[model.id] else null
      ApiModel(
        id = model.id,
        createdSec = (model.file.lastModified() / 1000L).coerceAtLeast(0L),
        loaded = isLoaded && !isLoading,
        status = status,
        failed = errorMsg != null,
        error = errorMsg,
        contextLen = if (isLoaded) engineState.contextLen else unloadedContextLen(model, currentSettings),
        hasVision = if (isLoaded) (engineState.hasVision || model.hasVision) else model.hasVision,
        backend = if (isLoaded) engineState.activeBackend?.name?.lowercase(Locale.US) else null,
      )
    }
  }

  override suspend fun props(modelId: String?): ApiModelProps {
    val engineState = engine.state.value
    val currentSettings = settings()
    val installed = installedModels()

    if (modelId.isNullOrBlank()) {
      val loadedModel = engineState.loadedModelPath?.let { path ->
        installed.firstOrNull { it.file.absolutePath == path }
      }
      if (loadedModel != null) {
        val family = resolveTemplateFamily(loadedModel, currentSettings)
        val template = templateFor(family)
        return ApiModelProps(
          modelsAutoload = true,
          totalSlots = 1,
          modelAlias = loadedModel.id,
          chatTemplate = ToolTemplates.chatTemplateDescriptor(family, template.supportsThinking),
          hasVision = engineState.hasVision || loadedModel.hasVision,
          contextLen = engineState.contextLen,
        )
      }
      return ApiModelProps(
        modelsAutoload = true,
        totalSlots = 1,
        modelAlias = engineState.loadedModelPath?.let { File(it).name },
        chatTemplate = "",
        hasVision = engineState.hasVision,
        contextLen = if (engineState.isLoaded) {
          engineState.contextLen
        } else {
          activeModel()?.let { unloadedContextLen(it, currentSettings) }
            ?: if (currentSettings.contextSize == AppSettings.CONTEXT_MAX) {
              AegonEngine.FALLBACK_MAX_CONTEXT
            } else {
              currentSettings.contextSize
            }
        },
      )
    }

    val model = findInstalledModel(installed, modelId)
      ?: throw ApiException(
        status = 404,
        type = "invalid_request_error",
        message = "Model '$modelId' not found.",
        code = "model_not_found",
        param = "model",
      )
    val isLoaded = engineState.isLoaded && engineState.loadedModelPath == model.file.absolutePath
    val family = resolveTemplateFamily(model, currentSettings)
    val template = templateFor(family)
    return ApiModelProps(
      modelsAutoload = true,
      totalSlots = 1,
      modelAlias = model.id,
      chatTemplate = ToolTemplates.chatTemplateDescriptor(family, template.supportsThinking),
      hasVision = if (isLoaded) (engineState.hasVision || model.hasVision) else model.hasVision,
      contextLen = if (isLoaded) engineState.contextLen else unloadedContextLen(model, currentSettings),
    )
  }

  override suspend fun loadModel(modelId: String) {
    if (gate.owner.value == EngineOwner.BENCH) {
      throw benchmarkRunningException()
    }

    val installed = installedModels()
    val model = findInstalledModel(installed, modelId)
      ?: throw ApiException(
        status = 404,
        type = "invalid_request_error",
        message = "Model '$modelId' not found.",
        code = "model_not_found",
        param = "model",
      )

    val currentSettings = settings()
    val desiredLoad = buildLoadConfig(model, currentSettings)

    val alreadyLoadingSame = synchronized(modelStateLock) {
      loadingModelId == model.id && activeLoadJob?.isActive == true
    }
    if (alreadyLoadingSame) return

    val reloadPending = reloadSignal.isPendingFor(desiredLoad.modelPath)
    if (!reloadPending && gate.owner.value == null && isAlreadyLoaded(engine.state.value, currentSettings, desiredLoad)) {
      synchronized(modelStateLock) {
        failedLoads.remove(model.id)
      }
      emitModelStatus(model.id, ApiModelLoadState.LOADED, ApiModelLoadProgress("model", 1.0))
      return
    }

    val started = CompletableDeferred<ApiException?>()
    loadScope.launch {
      val acquireResult = gate.tryWithEngine(
        owner = EngineOwner.SERVER,
        maxWaiting = 0,
        timeoutMs = 0L,
        rejectIfOwner = EngineOwner.BENCH,
      ) {
        val currentJob = coroutineContext[Job]
        val forceReload = reloadSignal.consumeIfMatching(desiredLoad.modelPath)
        if (!forceReload && isAlreadyLoaded(engine.state.value, currentSettings, desiredLoad)) {
          synchronized(modelStateLock) {
            failedLoads.remove(model.id)
          }
          emitModelStatus(model.id, ApiModelLoadState.LOADED, ApiModelLoadProgress("model", 1.0))
          started.complete(null)
          return@tryWithEngine
        }

        val prevLoadedId = findLoadedModelId(installed)
        synchronized(modelStateLock) {
          loadingModelId = model.id
          activeLoadJob = currentJob
          cancelledLoadModelId = null
          failedLoads.remove(model.id)
        }
        emitModelStatus(model.id, ApiModelLoadState.LOADING, ApiModelLoadProgress("model", 0.0))
        started.complete(null)

        try {
          if (prevLoadedId != null && prevLoadedId != model.id) {
            kvPrefix.clear()
            synchronized(modelStateLock) { cpuFallbackFor = null }
            engine.release()
            emitModelStatus(prevLoadedId, ApiModelLoadState.UNLOADED)
          }
          loadModelIntoEngine(model, currentSettings, desiredLoad)
          val wasCancelled = synchronized(modelStateLock) { cancelledLoadModelId == model.id }
          if (wasCancelled) {
            withContext(NonCancellable) {
              kvPrefix.clear()
              synchronized(modelStateLock) { cpuFallbackFor = null }
              engine.release()
            }
            emitModelStatus(model.id, ApiModelLoadState.UNLOADED)
          } else {
            emitModelStatus(model.id, ApiModelLoadState.LOADED, ApiModelLoadProgress("model", 1.0))
          }
        } catch (ce: CancellationException) {
          withContext(NonCancellable) {
            if (engine.state.value.loadedModelPath == model.file.absolutePath) {
              kvPrefix.clear()
              synchronized(modelStateLock) { cpuFallbackFor = null }
              engine.release()
            }
          }
          emitModelStatus(model.id, ApiModelLoadState.UNLOADED)
          throw ce
        } catch (e: ApiException) {
          val wasCancelled = synchronized(modelStateLock) { cancelledLoadModelId == model.id }
          if (!wasCancelled) {
            synchronized(modelStateLock) {
              failedLoads[model.id] = e.message ?: "Failed to load model '${model.id}'."
            }
          }
          emitModelStatus(model.id, ApiModelLoadState.UNLOADED)
        } catch (t: Throwable) {
          val wasCancelled = synchronized(modelStateLock) { cancelledLoadModelId == model.id }
          if (!wasCancelled) {
            synchronized(modelStateLock) {
              failedLoads[model.id] = "Failed to load model '${model.id}': ${formatLoadErrorReason(t)}"
            }
          }
          emitModelStatus(model.id, ApiModelLoadState.UNLOADED)
        } finally {
          synchronized(modelStateLock) {
            if (loadingModelId == model.id) loadingModelId = null
            if (activeLoadJob === currentJob) activeLoadJob = null
            if (cancelledLoadModelId == model.id) cancelledLoadModelId = null
          }
          setPhase(Phase.Idle)
        }
      }

      when (acquireResult) {
        is EngineAcquireResult.Acquired -> Unit
        is EngineAcquireResult.BlockedBy -> started.complete(benchmarkRunningException())
        EngineAcquireResult.QueueFull, EngineAcquireResult.TimedOut -> started.complete(
          engineBusyException("Engine is currently busy. Try again when the active request finishes."),
        )
      }
    }

    val err = started.await()
    if (err != null) throw err
  }

  override suspend fun unloadModel(modelId: String) {
    val installed = installedModels()
    val matched = findInstalledModel(installed, modelId)
    val targetId = matched?.id ?: modelId.trim()

    val jobToCancel = synchronized(modelStateLock) {
      failedLoads.remove(targetId)
      if (loadingModelId != null && idsMatch(loadingModelId!!, targetId)) {
        cancelledLoadModelId = loadingModelId
        activeLoadJob
      } else {
        null
      }
    }
    if (jobToCancel != null) {
      jobToCancel.cancel(CancellationException("Model unload requested"))
      return
    }

    val loadedPath = engine.state.value.loadedModelPath ?: return
    val isLoadedTarget = (matched != null && matched.file.absolutePath == loadedPath) ||
      idsMatch(File(loadedPath).name, targetId)
    if (!isLoadedTarget) return

    val result = gate.tryWithEngine(
      owner = EngineOwner.SERVER,
      maxWaiting = 0,
      timeoutMs = 0L,
      rejectIfOwner = EngineOwner.BENCH,
    ) {
      val currentLoadedPath = engine.state.value.loadedModelPath
      val stillTarget = currentLoadedPath != null &&
        ((matched != null && matched.file.absolutePath == currentLoadedPath) ||
          idsMatch(File(currentLoadedPath).name, targetId))
      if (stillTarget) {
        kvPrefix.clear()
        synchronized(modelStateLock) {
          cpuFallbackFor = null
          failedLoads.remove(targetId)
        }
        engine.release()
        emitModelStatus(targetId, ApiModelLoadState.UNLOADED)
      }
    }

    when (result) {
      is EngineAcquireResult.Acquired -> Unit
      is EngineAcquireResult.BlockedBy -> throw benchmarkRunningException()
      EngineAcquireResult.QueueFull, EngineAcquireResult.TimedOut -> throw engineBusyException(
        "Engine is currently busy. Try again when the active request finishes.",
      )
    }
  }

  override fun modelEvents(): Flow<ApiModelStatusEvent> = modelStatusFlow.asSharedFlow()

  override fun chat(request: ApiChatRequest): Flow<ApiChatEvent> = flow {
    if (gate.owner.value == EngineOwner.BENCH) {
      throw benchmarkRunningException()
    }

    val model = resolveModel(request.model)

    val result = gate.tryWithEngine(
      owner = EngineOwner.SERVER,
      maxWaiting = limits.maxWaiting,
      timeoutMs = limits.waitMs,
      rejectIfOwner = EngineOwner.BENCH,
      onWaitStart = ::onWaiterAdded,
      onWaitEnd = ::onWaiterRemoved,
    ) {
      try {
        executeHeld(request, model) { event -> emit(event) }
      } finally {
        setPhase(Phase.Idle)
      }
    }

    when (result) {
      is EngineAcquireResult.Acquired -> Unit
      EngineAcquireResult.QueueFull -> throw serverBusyException("Server queue is full.")
      EngineAcquireResult.TimedOut -> throw serverBusyException("Timed out waiting for the model.")
      is EngineAcquireResult.BlockedBy -> throw benchmarkRunningException()
    }
  }

  private suspend fun executeHeld(
    request: ApiChatRequest,
    model: InstalledModel,
    emit: suspend (ApiChatEvent) -> Unit,
  ) {
    val currentGateUseCount = gate.useCount
    val currentSettings = settings()
    val desiredLoad = buildLoadConfig(model, currentSettings)
    val templateFamily = resolveTemplateFamily(model, currentSettings)
    val sanitizedMessages = request.messages.map(::sanitizeMessage)
    val sanitizedTools = request.tools.map(::sanitizeTool)
    val sanitizedChoice = sanitizeChoice(request.toolChoice)
    val temperature = request.temperature ?: currentSettings.temperature.toFloat()
    val topP = request.topP ?: AegonEngine.DEFAULT_TOP_P
    val topK = AegonEngine.DEFAULT_TOP_K
    val seed = request.seed ?: 0L
    val maxTokens = (request.maxTokens ?: currentSettings.maxOutputTokens).coerceAtLeast(1)

    val engineState = engine.state.value
    val forceReload = reloadSignal.consumeIfMatching(desiredLoad.modelPath)
    val alreadyLoaded = !forceReload && isAlreadyLoaded(engineState, currentSettings, desiredLoad)

    val decision = kvPrefix.decide(
      engineLoaded = engineState.isLoaded && !forceReload,
      gateUseCount = currentGateUseCount,
      loadConfig = desiredLoad,
      templateFamily = templateFamily,
      tools = sanitizedTools,
      toolChoice = sanitizedChoice,
      messages = sanitizedMessages,
    )
    lastKvDecision = decision

    val resolvedBackend = if (alreadyLoaded) {
      engineState.activeBackend!!
    } else {
      val prevLoadedId = findLoadedModelId(installedModels())
      synchronized(modelStateLock) {
        loadingModelId = model.id
        failedLoads.remove(model.id)
      }
      emitModelStatus(model.id, ApiModelLoadState.LOADING, ApiModelLoadProgress("model", 0.0))
      try {
        if (prevLoadedId != null && prevLoadedId != model.id) {
          emitModelStatus(prevLoadedId, ApiModelLoadState.UNLOADED)
        }
        val backend = loadModelIntoEngine(model, currentSettings, desiredLoad)
        emitModelStatus(model.id, ApiModelLoadState.LOADED, ApiModelLoadProgress("model", 1.0))
        backend
      } catch (ce: CancellationException) {
        emitModelStatus(model.id, ApiModelLoadState.UNLOADED)
        throw ce
      } catch (e: ApiException) {
        synchronized(modelStateLock) {
          failedLoads[model.id] = e.message ?: "Failed to load model '${model.id}'."
        }
        emitModelStatus(model.id, ApiModelLoadState.UNLOADED)
        throw e
      } finally {
        synchronized(modelStateLock) {
          if (loadingModelId == model.id) loadingModelId = null
        }
      }
    }

    val template = templateFor(templateFamily)
    val cachedTokens: Int
    val prompt: String
    when (decision) {
      is KvDecision.Reuse -> {
        cachedTokens = decision.cachedTokens
        prompt = template.continuation(
          answer = decision.answer,
          added = decision.added,
          tools = sanitizedTools,
          choice = sanitizedChoice,
          enableThinking = request.enableThinking,
        )
      }
      is KvDecision.Reset -> {
        cachedTokens = 0
        prompt = template.prompt(
          messages = sanitizedMessages,
          tools = sanitizedTools,
          choice = sanitizedChoice,
          enableThinking = request.enableThinking,
        )
      }
    }

    val effectiveContextLen = engine.state.value.contextLen
    val tokenizedNewPrompt = try {
      engine.tokenize(prompt, addBos = decision is KvDecision.Reset).size
    } catch (ce: CancellationException) {
      throw ce
    } catch (_: Throwable) {
      if (!engine.isLoaded) {
        kvPrefix.clear()
        throw interruptedException()
      }
      null
    }

    if (tokenizedNewPrompt != null && cachedTokens + tokenizedNewPrompt > effectiveContextLen) {
      if (alreadyLoaded) {
        kvPrefix.advanceGateUseCount(currentGateUseCount)
      }
      throw contextLengthExceededException(
        effectiveContextLen = effectiveContextLen,
        backend = resolvedBackend,
        promptTokens = cachedTokens + tokenizedNewPrompt,
      )
    }

    if (alreadyLoaded && decision is KvDecision.Reset) {
      kvPrefix.clear()
      engine.reset()
      if (!engine.isLoaded) {
        throw interruptedException()
      }
    }

    val parser = template.parser(sanitizedTools, sanitizedChoice, enableThinking = request.enableThinking)
    val stopMatcher = StopStrings(request.stop)
    var startedEmitted = false
    var engineTokens = 0
    var stoppedByStopString = false
    var completed = false
    var toolCallIndex = 0
    val sentContent = StringBuilder()
    val sentToolCalls = mutableListOf<ApiToolCall>()

    suspend fun ensureStarted() {
      if (!startedEmitted) {
        startedEmitted = true
        emit(ApiChatEvent.Started(model.id))
      }
    }

    suspend fun handleParts(parts: List<ParsedPart>) {
      for (part in parts) {
        if (stoppedByStopString) break
        when (part) {
          is ParsedPart.Content -> {
            val res = stopMatcher.feed(part.text)
            if (res.emit.isNotEmpty()) {
              sentContent.append(res.emit)
              emit(ApiChatEvent.Content(res.emit))
            }
            if (res.matched) {
              stoppedByStopString = true
              engine.cancel()
              break
            }
          }
          is ParsedPart.Reasoning -> {
            if (part.text.isNotEmpty()) {
              emit(ApiChatEvent.Reasoning(part.text))
            }
          }
          is ParsedPart.Call -> {
            val held = stopMatcher.flush()
            if (held.isNotEmpty()) {
              sentContent.append(held)
              emit(ApiChatEvent.Content(held))
            }
            val call = ApiToolCall(
              id = callIdGenerator(),
              name = part.name,
              arguments = part.arguments,
            )
            sentToolCalls += call
            emit(ApiChatEvent.ToolCall(index = toolCallIndex++, call = call))
          }
        }
      }
    }

    setPhase(Phase.Generating(model.id, model.displayName, resolvedBackend.badgeLabel, tokens = 0))

    val generationActive = AtomicBoolean(true)
    try {
      coroutineScope {
        val cancelWatcher = launch(Dispatchers.Unconfined, start = CoroutineStart.UNDISPATCHED) {
          try {
            awaitCancellation()
          } finally {
            if (generationActive.compareAndSet(true, false)) {
              engine.cancel()
            }
          }
        }

        try {
          engine.generate(
            prompt = prompt,
            maxTokens = maxTokens,
            temperature = temperature,
            topP = topP,
            topK = topK,
            seed = seed,
            loops = currentSettings.loops,
          ).collect { event ->
            when (event) {
              is GenerationEvent.Token -> {
                if (stoppedByStopString) return@collect
                engineTokens += 1
                ensureStarted()
                setPhase(
                  Phase.Generating(
                    modelId = model.id,
                    modelName = model.displayName,
                    backend = resolvedBackend.badgeLabel,
                    tokens = engineTokens,
                  ),
                )
                handleParts(parser.feed(event.text))
              }

              is GenerationEvent.Done -> {
                completed = true
                val externallyInterrupted = (event.stats.cancelled && !stoppedByStopString) || !engine.isLoaded
                if (externallyInterrupted) {
                  kvPrefix.clear()
                  throw interruptedException()
                }

                ensureStarted()
                if (!stoppedByStopString) {
                  handleParts(parser.finish())
                  if (!stoppedByStopString) {
                    val tail = stopMatcher.flush()
                    if (tail.isNotEmpty()) {
                      sentContent.append(tail)
                      emit(ApiChatEvent.Content(tail))
                    }
                  }
                }

                val hitTokenLimit = !stoppedByStopString && event.stats.outputTokens >= maxTokens
                val finishReason = when {
                  stoppedByStopString -> ApiFinishReason.STOP
                  hitTokenLimit -> ApiFinishReason.LENGTH
                  sentToolCalls.isNotEmpty() -> ApiFinishReason.TOOL_CALLS
                  else -> ApiFinishReason.STOP
                }

                val promptTokens = cachedTokens + event.stats.prefillTokens
                val completionTokens = event.stats.outputTokens
                val usage = ApiUsage(
                  promptTokens = promptTokens,
                  completionTokens = completionTokens,
                  cachedTokens = cachedTokens,
                )

                val endedNaturally = !stoppedByStopString && !event.stats.cancelled && !hitTokenLimit && engine.isLoaded
                if (endedNaturally) {
                  kvPrefix.record(
                    loadConfig = desiredLoad,
                    templateFamily = templateFamily,
                    tools = sanitizedTools,
                    toolChoiceNone = sanitizedChoice is ApiToolChoice.None,
                    messages = sanitizedMessages,
                    answer = ApiMessage(
                      role = ApiRole.ASSISTANT,
                      content = sentContent.toString(),
                      toolCalls = sentToolCalls.toList(),
                    ),
                    cachedTokens = promptTokens + completionTokens,
                    gateUseCount = currentGateUseCount,
                  )
                } else {
                  kvPrefix.clear()
                }

                emit(ApiChatEvent.Finished(finishReason, usage))
              }

              is GenerationEvent.Error -> {
                completed = true
                kvPrefix.clear()
                if (event.statusCode == AegonNative.STATUS_ERR_INPUT_TOO_LONG) {
                  if (!startedEmitted) {
                    throw contextLengthExceededException(
                      effectiveContextLen = effectiveContextLen,
                      backend = resolvedBackend,
                      promptTokens = null,
                    )
                  }
                  if (!stoppedByStopString) {
                    handleParts(parser.finish())
                    if (!stoppedByStopString) {
                      val tail = stopMatcher.flush()
                      if (tail.isNotEmpty()) {
                        sentContent.append(tail)
                        emit(ApiChatEvent.Content(tail))
                      }
                    }
                  }
                  val usage = ApiUsage(
                    promptTokens = cachedTokens + (tokenizedNewPrompt ?: 0),
                    completionTokens = engineTokens,
                    cachedTokens = cachedTokens,
                  )
                  emit(ApiChatEvent.Finished(ApiFinishReason.LENGTH, usage))
                } else if (!engine.isLoaded) {
                  throw interruptedException()
                } else {
                  throw ApiException(
                    status = 500,
                    type = "server_error",
                    message = event.message,
                    code = "generation_failed",
                  )
                }
              }
            }
          }
        } finally {
          generationActive.set(false)
          cancelWatcher.cancel()
        }
      }

      if (!completed) {
        kvPrefix.clear()
        if (!engine.isLoaded) {
          throw interruptedException()
        }
        throw ApiException(
          status = 500,
          type = "server_error",
          message = "Generation ended unexpectedly.",
          code = "generation_failed",
        )
      }
    } finally {
      if (!completed) {
        kvPrefix.clear()
      }
      withContext(NonCancellable) {
        if (engine.isGenerating) {
          if (generationActive.compareAndSet(true, false)) {
            engine.cancel()
          }
          engine.state.first { !it.isGenerating }
        }
      }
    }
  }

  private suspend fun loadModelIntoEngine(
    model: InstalledModel,
    currentSettings: AppSettings,
    desiredLoad: KvLoadConfig,
  ): Backend {
    kvPrefix.clear()
    synchronized(modelStateLock) { cpuFallbackFor = null }
    setPhase(Phase.Loading(model.id, model.displayName, desiredLoad.requestedBackend.badgeLabel))
    return try {
      engine.load(
        path = desiredLoad.modelPath,
        backend = desiredLoad.requestedBackend,
        contextLen = desiredLoad.contextLen,
        speculative = desiredLoad.speculative,
      )
    } catch (ce: CancellationException) {
      throw ce
    } catch (t: Throwable) {
      val cpuAlreadyTried = desiredLoad.requestedBackend == Backend.CPU ||
        (desiredLoad.requestedBackend == Backend.AUTO && t is LowMemoryLoadException)
      val allowCpuFallback = currentSettings.backend == Backend.AUTO &&
        !cpuAlreadyTried &&
        isPinnedMemoryGuardError(t)
      if (allowCpuFallback) {
        setPhase(Phase.Loading(model.id, model.displayName, Backend.CPU.badgeLabel))
        try {
          val cpuBackend = engine.load(
            path = desiredLoad.modelPath,
            backend = Backend.CPU,
            contextLen = desiredLoad.contextLen,
            speculative = desiredLoad.speculative,
          )
          synchronized(modelStateLock) { cpuFallbackFor = desiredLoad }
          cpuBackend
        } catch (ce: CancellationException) {
          throw ce
        } catch (cpuErr: Throwable) {
          throw loadFailureException(model, desiredLoad, cpuErr)
        }
      } else {
        throw loadFailureException(model, desiredLoad, t)
      }
    }
  }

  private fun loadFailureException(
    model: InstalledModel,
    desiredLoad: KvLoadConfig,
    err: Throwable,
  ): ApiException {
    if (err is LowMemoryLoadException || EngineMemoryGuard.isMemoryGuardError(err)) {
      val rawErr = (err as? LowMemoryLoadException)?.rawError
        ?: err.message?.takeIf { it.isNotBlank() }
        ?: err.javaClass.simpleName
      warnLog("Failed to load model '${model.id}' (low memory): $rawErr")
      val minCtx = (err as? LowMemoryLoadException)?.minimumContextLen
        ?: minOf(AegonEngine.MIN_STEP_DOWN_CONTEXT, desiredLoad.contextLen)
      return ApiException(
        status = 503,
        type = "server_error",
        message = "Not enough free memory to load '${model.id}', even with $minCtx tokens of context. Close other apps or use a smaller model.",
        code = "model_load_failed",
      )
    }
    return ApiException(
      status = 503,
      type = "server_error",
      message = "Failed to load model '${model.id}': ${formatLoadErrorReason(err)}",
      code = "model_load_failed",
    )
  }

  internal fun unloadedContextLen(model: InstalledModel, currentSettings: AppSettings): Int {
    val choice = currentSettings.contextChoice(model.id)
    val resolvedBackend = DeviceFit.resolveChatBackend(model.vulkanOnly, currentSettings.backend)
    val limit = modelMaxContext(resolvedBackend, model.file.absolutePath).takeIf { it > 0 }
    return if (choice == AppSettings.CONTEXT_MAX) {
      limit ?: AegonEngine.FALLBACK_MAX_CONTEXT
    } else {
      limit?.let { minOf(choice, it) } ?: choice
    }
  }

  private fun buildLoadConfig(model: InstalledModel, currentSettings: AppSettings): KvLoadConfig =
    KvLoadConfig(
      modelPath = model.file.absolutePath,
      requestedBackend = DeviceFit.resolveChatBackend(model.vulkanOnly, currentSettings.backend),
      contextLen = currentSettings.contextChoice(model.id),
      speculative = currentSettings.speculativeDecoding,
      loops = currentSettings.loops,
    )

  private fun isAlreadyLoaded(
    engineState: EngineState,
    currentSettings: AppSettings,
    desiredLoad: KvLoadConfig,
  ): Boolean {
    if (!engineState.isLoaded || engineState.activeBackend == null) return false
    if (engineState.loadedModelPath != desiredLoad.modelPath) return false
    if (engineState.requestedContextLen != desiredLoad.contextLen) return false
    if (engineState.speculative != desiredLoad.speculative) return false
    if (engineState.requestedBackend == desiredLoad.requestedBackend) return true
    val fallback = synchronized(modelStateLock) { cpuFallbackFor }
    return currentSettings.backend == Backend.AUTO &&
      fallback == desiredLoad &&
      engineState.requestedBackend == Backend.CPU &&
      engineState.activeBackend == Backend.CPU
  }

  private fun resolveTemplateFamily(model: InstalledModel, currentSettings: AppSettings): ChatTemplateFamily =
    if (currentSettings.chatTemplate == ChatTemplateFamily.AUTO) {
      ChatTemplate.detect(model.file)
    } else {
      currentSettings.chatTemplate
    }

  private fun findLoadedModelId(installed: List<InstalledModel>): String? {
    val loadedPath = engine.state.value.loadedModelPath ?: return null
    return installed.firstOrNull { it.file.absolutePath == loadedPath }?.id ?: File(loadedPath).name
  }

  private fun emitModelStatus(
    modelId: String,
    status: ApiModelLoadState,
    progress: ApiModelLoadProgress? = null,
  ) {
    modelStatusFlow.tryEmit(ApiModelStatusEvent(model = modelId, status = status, progress = progress))
  }

  private suspend fun resolveModel(requestedRaw: String?): InstalledModel {
    val installed = installedModels()
    if (installed.isEmpty()) {
      throw ApiException(
        status = 503,
        type = "server_error",
        message = "No model is installed on this device.",
        code = "no_model",
      )
    }

    val requested = requestedRaw?.trim()
    if (requested.isNullOrEmpty() || requested.equals("default", ignoreCase = true)) {
      val active = activeModel()
      if (active != null) {
        return installed.firstOrNull { it.id == active.id } ?: installed.first()
      }
      return installed.first()
    }

    val match = findInstalledModel(installed, requested)
    if (match != null) return match

    val available = installed.joinToString(", ") { it.id }
    throw ApiException(
      status = 404,
      type = "invalid_request_error",
      message = "Model '$requested' not found. Installed models: $available",
      code = "model_not_found",
      param = "model",
    )
  }

  private fun findInstalledModel(installed: List<InstalledModel>, requestedRaw: String): InstalledModel? {
    val requested = requestedRaw.trim()
    if (requested.isEmpty()) return null
    return installed.firstOrNull { it.id.equals(requested, ignoreCase = true) }
      ?: installed.firstOrNull { stripAegonExt(it.id).equals(requested, ignoreCase = true) }
  }

  private fun onWaiterAdded() {
    synchronized(activityLock) {
      serverWaiting += 1
      publishActivityLocked()
    }
  }

  private fun onWaiterRemoved() {
    synchronized(activityLock) {
      serverWaiting = (serverWaiting - 1).coerceAtLeast(0)
      publishActivityLocked()
    }
  }

  private fun setPhase(next: Phase) {
    synchronized(activityLock) {
      phase = next
      publishActivityLocked()
    }
  }

  private fun publishActivityLocked() {
    _activity.value = when (val p = phase) {
      Phase.Idle -> ServerActivity.Idle(waiting = serverWaiting)
      is Phase.Loading -> ServerActivity.Loading(
        modelId = p.modelId,
        modelName = p.modelName,
        backend = p.backend,
        waiting = serverWaiting,
      )
      is Phase.Generating -> ServerActivity.Generating(
        modelId = p.modelId,
        modelName = p.modelName,
        backend = p.backend,
        tokens = p.tokens,
        waiting = serverWaiting,
      )
    }
  }

  private fun serverBusyException(message: String): ApiException {
    val retryAfter = ((limits.waitMs + 999L) / 1000L).toInt().coerceIn(1, 10)
    return ApiException(
      status = 429,
      type = "rate_limit_error",
      message = message,
      code = "server_busy",
      retryAfterSec = retryAfter,
    )
  }

  private fun engineBusyException(message: String): ApiException = ApiException(
    status = 503,
    type = "server_error",
    message = message,
    code = "server_busy",
  )

  private fun benchmarkRunningException(): ApiException = ApiException(
    status = 503,
    type = "server_error",
    message = "A benchmark is running on the engine. Try again when it finishes.",
    code = "benchmark_running",
  )

  private fun interruptedException(): ApiException = ApiException(
    status = 503,
    type = "server_error",
    message = "Generation was interrupted.",
    code = "interrupted",
  )

  private fun contextLengthExceededException(
    effectiveContextLen: Int,
    backend: Backend,
    promptTokens: Int?,
  ): ApiException {
    val detail = if (promptTokens != null) {
      "Prompt is $promptTokens tokens, exceeding the context limit of $effectiveContextLen tokens on ${backend.badgeLabel}."
    } else {
      "Prompt exceeds the context limit of $effectiveContextLen tokens on ${backend.badgeLabel}."
    }
    return ApiException(
      status = 400,
      type = "invalid_request_error",
      message = detail,
      code = "context_length_exceeded",
    )
  }

  companion object {
    private const val TAG = "ServerSession"
    private const val CALL_ID_LENGTH = 24
    private const val CALL_ID_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    private val secureRandom = SecureRandom()
    private val CLI_BACKEND_HINT_REGEX = Regex(""";\s*try --backend\s+\S+.*$""", RegexOption.IGNORE_CASE)
    private const val APP_PINNED_MEM_HINT = "switch the backend to CPU or Auto in Aegon settings, or close other apps"

    internal fun isPinnedMemoryGuardError(t: Throwable): Boolean =
      EngineMemoryGuard.isMemoryGuardError(t)

    internal fun formatLoadErrorReason(t: Throwable): String {
      val raw = t.message?.takeIf { it.isNotBlank() } ?: t.javaClass.simpleName
      if (!isPinnedMemoryGuardError(t)) return raw
      val stripped = CLI_BACKEND_HINT_REGEX.replace(raw, "").trimEnd(';', ' ')
      return "$stripped; $APP_PINNED_MEM_HINT"
    }

    internal fun randomCallId(): String = buildString(5 + CALL_ID_LENGTH) {
      append("call_")
      repeat(CALL_ID_LENGTH) {
        append(CALL_ID_ALPHABET[secureRandom.nextInt(CALL_ID_ALPHABET.length)])
      }
    }

    private fun stripAegonExt(id: String): String =
      if (id.endsWith(".aegon", ignoreCase = true)) id.dropLast(6) else id

    private fun idsMatch(a: String, b: String): Boolean =
      a.equals(b, ignoreCase = true) || stripAegonExt(a).equals(stripAegonExt(b), ignoreCase = true)

    private fun sanitizeMessage(msg: ApiMessage): ApiMessage = ApiMessage(
      role = msg.role,
      content = ChatTemplate.stripImageMarkers(msg.content),
      toolCalls = msg.toolCalls.map { call ->
        ApiToolCall(
          id = ChatTemplate.stripImageMarkers(call.id),
          name = ChatTemplate.stripImageMarkers(call.name),
          arguments = sanitizeJsonObj(call.arguments),
        )
      },
      toolCallId = msg.toolCallId?.let(ChatTemplate::stripImageMarkers),
      name = msg.name?.let(ChatTemplate::stripImageMarkers),
    )

    private fun sanitizeTool(tool: ApiTool): ApiTool = ApiTool(
      name = ChatTemplate.stripImageMarkers(tool.name),
      description = tool.description?.let(ChatTemplate::stripImageMarkers),
      parameters = tool.parameters?.let(::sanitizeJsonObj),
      raw = sanitizeJsonObj(tool.raw),
    )

    private fun sanitizeChoice(choice: ApiToolChoice): ApiToolChoice = when (choice) {
      is ApiToolChoice.Named -> ApiToolChoice.Named(ChatTemplate.stripImageMarkers(choice.name))
      ApiToolChoice.Auto, ApiToolChoice.None, ApiToolChoice.Required -> choice
    }

    private fun sanitizeJsonObj(obj: MiniJsonValue.Obj): MiniJsonValue.Obj {
      val clean = LinkedHashMap<String, MiniJsonValue>(obj.entries.size)
      for ((k, v) in obj.entries) {
        clean[ChatTemplate.stripImageMarkers(k)] = sanitizeJson(v)
      }
      return MiniJsonValue.Obj(clean)
    }

    private fun sanitizeJson(value: MiniJsonValue): MiniJsonValue = when (value) {
      is MiniJsonValue.Obj -> sanitizeJsonObj(value)
      is MiniJsonValue.Arr -> MiniJsonValue.Arr(value.items.map(::sanitizeJson))
      is MiniJsonValue.Str -> MiniJsonValue.Str(ChatTemplate.stripImageMarkers(value.value))
      is MiniJsonValue.Num, is MiniJsonValue.Bool, MiniJsonValue.Null -> value
    }
  }
}
