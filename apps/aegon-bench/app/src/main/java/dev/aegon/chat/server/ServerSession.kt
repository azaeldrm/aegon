package dev.aegon.chat.server

import dev.aegon.chat.chat.ChatTemplate
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.AegonNative
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ChatEngine
import dev.aegon.chat.engine.GenerationEvent
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.MiniJsonValue
import dev.aegon.chat.settings.AppSettings
import java.io.File
import java.security.SecureRandom
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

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

/**
 * [ApiBackend] running OpenAI-compatible chat requests on the app's single [ChatEngine],
 * serialized through [EngineGate] with a bounded FIFO queue and incremental KV cache reuse.
 */
internal class ServerSession(
  private val engine: ChatEngine,
  private val gate: EngineGate,
  private val templateFor: (ChatTemplateFamily) -> ToolTemplate,
  private val installedModels: suspend () -> List<InstalledModel>,
  private val activeModel: () -> InstalledModel?,
  private val settings: () -> AppSettings,
  private val limits: QueueLimits = QueueLimits(maxWaiting = 4, waitMs = 60_000L),
  private val callIdGenerator: () -> String = ::randomCallId,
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

  override suspend fun models(): List<ApiModel> {
    val loadedPath = engine.state.value.loadedModelPath
    return installedModels().map { model ->
      ApiModel(
        id = model.id,
        createdSec = (model.file.lastModified() / 1000L).coerceAtLeast(0L),
        loaded = loadedPath != null && loadedPath == model.file.absolutePath,
      )
    }
  }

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

    val requestedBackend = DeviceFit.resolveChatBackend(model.vulkanOnly, currentSettings.backend)
    val desiredLoad = KvLoadConfig(
      modelPath = model.file.absolutePath,
      requestedBackend = requestedBackend,
      contextLen = currentSettings.contextSize,
      speculative = currentSettings.speculativeDecoding,
    )
    val templateFamily = if (currentSettings.chatTemplate == ChatTemplateFamily.AUTO) {
      ChatTemplate.detect(model.file.name)
    } else {
      currentSettings.chatTemplate
    }
    val sanitizedMessages = request.messages.map(::sanitizeMessage)
    val sanitizedTools = request.tools.map(::sanitizeTool)
    val sanitizedChoice = sanitizeChoice(request.toolChoice)
    val sampling = KvSampling(
      temperature = request.temperature ?: currentSettings.temperature.toFloat(),
      topP = request.topP ?: AegonEngine.DEFAULT_TOP_P,
      topK = AegonEngine.DEFAULT_TOP_K,
      seed = request.seed ?: 0L,
    )
    val maxTokens = (request.maxTokens ?: currentSettings.maxOutputTokens).coerceAtLeast(1)

    val engineState = engine.state.value
    val alreadyLoaded = engineState.isLoaded &&
      engineState.loadedModelPath == desiredLoad.modelPath &&
      engineState.requestedBackend == desiredLoad.requestedBackend &&
      engineState.contextLen == desiredLoad.contextLen &&
      engineState.speculative == desiredLoad.speculative &&
      engineState.activeBackend != null

    val decision = kvPrefix.decide(
      engineLoaded = engineState.isLoaded,
      gateUseCount = currentGateUseCount,
      loadConfig = desiredLoad,
      templateFamily = templateFamily,
      tools = sanitizedTools,
      toolChoice = sanitizedChoice,
      sampling = sampling,
      messages = sanitizedMessages,
    )
    lastKvDecision = decision

    val resolvedBackend = if (alreadyLoaded) {
      engineState.activeBackend!!
    } else {
      kvPrefix.clear()
      setPhase(Phase.Loading(model.id, model.displayName, requestedBackend.badgeLabel))
      try {
        engine.load(
          path = desiredLoad.modelPath,
          backend = desiredLoad.requestedBackend,
          contextLen = desiredLoad.contextLen,
          speculative = desiredLoad.speculative,
        )
      } catch (ce: CancellationException) {
        throw ce
      } catch (t: Throwable) {
        val reason = t.message?.takeIf { it.isNotBlank() } ?: t.javaClass.simpleName
        throw ApiException(
          status = 503,
          type = "server_error",
          message = "Failed to load model '${model.id}': $reason",
          code = "model_load_failed",
        )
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
        )
      }
      is KvDecision.Reset -> {
        cachedTokens = 0
        prompt = template.prompt(
          messages = sanitizedMessages,
          tools = sanitizedTools,
          choice = sanitizedChoice,
        )
      }
    }

    val effectiveContextLen = effectiveContextLimit(resolvedBackend, desiredLoad.contextLen)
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

    val parser = template.parser(sanitizedTools, sanitizedChoice)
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
        // Signals native cancel immediately on the cancelling thread so blocking generate() unwinds.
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
            temperature = sampling.temperature,
            topP = sampling.topP,
            topK = sampling.topK,
            seed = sampling.seed,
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
                    sampling = sampling,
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
                if (event.statusCode == AegonNative.STATUS_ERR_CONTEXT_FULL) {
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
      // Wait for the engine to truly stop before releasing the gate so the next turn never overlaps.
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

    val match = installed.firstOrNull { it.id.equals(requested, ignoreCase = true) }
      ?: installed.firstOrNull { stripAegonExt(it.id).equals(requested, ignoreCase = true) }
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
    val backendNote = if (backend == Backend.HEXAGON || backend == Backend.HYBRID) {
      "${backend.badgeLabel} supports at most $HEXAGON_MAX_CONTEXT_LEN tokens"
    } else {
      "context limit is $effectiveContextLen tokens"
    }
    val detail = if (promptTokens != null) {
      "Prompt is $promptTokens tokens, exceeding the limit of $effectiveContextLen tokens ($backendNote)."
    } else {
      "Prompt exceeds the context limit of $effectiveContextLen tokens ($backendNote)."
    }
    return ApiException(
      status = 400,
      type = "invalid_request_error",
      message = detail,
      code = "context_length_exceeded",
    )
  }

  companion object {
    internal const val HEXAGON_MAX_CONTEXT_LEN = 2048
    private const val CALL_ID_LENGTH = 24
    private const val CALL_ID_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    private val secureRandom = SecureRandom()

    internal fun effectiveContextLimit(backend: Backend, configuredContextLen: Int): Int =
      if (backend == Backend.HEXAGON || backend == Backend.HYBRID) {
        minOf(configuredContextLen, HEXAGON_MAX_CONTEXT_LEN)
      } else {
        configuredContextLen
      }

    internal fun randomCallId(): String = buildString(5 + CALL_ID_LENGTH) {
      append("call_")
      repeat(CALL_ID_LENGTH) {
        append(CALL_ID_ALPHABET[secureRandom.nextInt(CALL_ID_ALPHABET.length)])
      }
    }

    private fun stripAegonExt(id: String): String =
      if (id.endsWith(".aegon", ignoreCase = true)) id.dropLast(6) else id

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
