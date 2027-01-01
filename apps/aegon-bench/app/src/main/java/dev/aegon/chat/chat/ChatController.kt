package dev.aegon.chat.chat

import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ChatEngine
import dev.aegon.chat.engine.EngineMemoryGuard
import dev.aegon.chat.engine.EngineReloadSignal
import dev.aegon.chat.engine.EngineStats
import dev.aegon.chat.engine.GenerationEvent
import dev.aegon.chat.engine.LowMemoryLoadException
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.shortName
import dev.aegon.chat.server.EngineGate
import dev.aegon.chat.server.EngineOwner
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.SettingsMapper
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

sealed interface ChatEngineStatus {
  data object Idle : ChatEngineStatus

  data class Loading(
    val modelName: String,
    val backend: Backend,
  ) : ChatEngineStatus

  data class Ready(
    val modelName: String,
    val backend: Backend,
    val loadMs: Long? = null,
  ) : ChatEngineStatus

  data class Generating(
    val modelName: String,
    val backend: Backend,
    val outputTokens: Int = 0,
    val tokensPerSec: Double? = null,
  ) : ChatEngineStatus

  data class Error(
    val message: String,
  ) : ChatEngineStatus
}

class ChatController internal constructor(
  private val engine: ChatEngine,
  private val scope: CoroutineScope,
  private val clockMs: () -> Long = { System.currentTimeMillis() },
  private val imagePixelLoader: ImagePixelLoader = ImageDecoder.defaultPixelLoader(),
  private val onClearImages: (List<ChatImageAttachment>) -> Unit = { ImageDecoder.deleteAttachmentFiles(it) },
  private val gate: EngineGate = EngineGate(),
  private val reloadSignal: EngineReloadSignal = EngineReloadSignal(),
) {
  internal enum class CancelReason {
    USER_STOP,
    BACKGROUND_UNLOAD,
  }

  private data class LoadedConfig(
    val modelPath: String,
    val backend: Backend,
    val contextSize: Int,
    val speculative: Boolean,
  )

  private data class KvSnapshot(
    val modelPath: String,
    val templateFamily: ChatTemplateFamily,
    val systemPrompt: String,
    val temperature: Double,
    val loops: Int,
  )

  private val messageIdGen = AtomicLong(1L)

  private val _messages = MutableStateFlow<List<ChatUiMessage>>(emptyList())
  val messages: StateFlow<List<ChatUiMessage>> = _messages.asStateFlow()

  private val _engineStatus = MutableStateFlow<ChatEngineStatus>(ChatEngineStatus.Idle)
  val engineStatus: StateFlow<ChatEngineStatus> = _engineStatus.asStateFlow()

  private val _pendingAttachments = MutableStateFlow<List<ChatImageAttachment>>(emptyList())
  val pendingAttachments: StateFlow<List<ChatImageAttachment>> = _pendingAttachments.asStateFlow()

  private val _attachmentError = MutableStateFlow<String?>(null)
  val attachmentError: StateFlow<String?> = _attachmentError.asStateFlow()

  fun addAttachment(attachment: ChatImageAttachment): Boolean {
    if (_pendingAttachments.value.size >= MAX_ATTACHED_IMAGES) {
      _attachmentError.value = "You can attach up to $MAX_ATTACHED_IMAGES images."
      runCatching { onClearImages(listOf(attachment)) }
      return false
    }
    _pendingAttachments.update { it + attachment }
    _attachmentError.value = null
    return true
  }

  fun removeAttachment(id: String) {
    var removed: ChatImageAttachment? = null
    _pendingAttachments.update { list ->
      val idx = list.indexOfFirst { it.id == id }
      if (idx < 0) return@update list
      removed = list[idx]
      list.filterNot { it.id == id }
    }
    removed?.let { runCatching { onClearImages(listOf(it)) } }
    _attachmentError.value = null
  }

  fun clearPendingAttachments() {
    val removed = _pendingAttachments.value
    _pendingAttachments.value = emptyList()
    _attachmentError.value = null
    if (removed.isNotEmpty()) {
      runCatching { onClearImages(removed) }
    }
  }

  fun setAttachmentError(message: String?) {
    _attachmentError.value = message
  }

  private val gateStateLock = Any()
  private var holdsGate: Boolean = false
  private var waitingForGateJob: Job? = null
  private var lastChatGateUseCount: Long? = null

  private var generationJob: Job? = null

  @Volatile private var activeTurnCancelFlag: AtomicBoolean? = null

  @Volatile private var activeTurnCancelReason: AtomicReference<CancelReason?>? = null
  private var loadedConfig: LoadedConfig? = null
  private var cpuFallbackFor: LoadedConfig? = null
  private var lastLoadMs: Long? = null
  private var kvSynced: Boolean = false
  private var hasSessionContent: Boolean = false
  private var lastKvSnapshot: KvSnapshot? = null
  private var contextTokens: Int = 0
  private var contextEstimated: Boolean = false

  val isBusy: Boolean
    get() = generationJob?.isActive == true ||
      _engineStatus.value is ChatEngineStatus.Loading ||
      _engineStatus.value is ChatEngineStatus.Generating

  fun sendMessage(
    rawText: String,
    model: InstalledModel?,
    settings: AppSettings,
    images: List<ChatImageAttachment> = emptyList(),
  ): Job? {
    val trimmedInput = rawText.trim()
    if (trimmedInput.isEmpty() && images.isEmpty()) return null
    if (isBusy) return null
    if (model == null) {
      _engineStatus.value = ChatEngineStatus.Error("No model on this device yet. Get one in Models first.")
      return null
    }
    val userText = trimmedInput.ifEmpty { DEFAULT_IMAGE_PROMPT }

    if (images.isNotEmpty()) {
      val sentIds = images.mapTo(HashSet()) { it.id }
      _pendingAttachments.update { list -> list.filterNot { it.id in sentIds } }
      _attachmentError.value = null
    }

    val priorHistory = _messages.value
      .filter { !it.isStreaming && it.error == null && (it.content.isNotBlank() || it.images.isNotEmpty()) }
      .map { ChatMessage(it.role, it.content, it.images) }

    val userMsg = ChatUiMessage(
      id = messageIdGen.getAndIncrement(),
      role = ChatRole.USER,
      content = userText,
      images = images,
    )
    val assistantId = messageIdGen.getAndIncrement()
    val assistantPlaceholder = ChatUiMessage(
      id = assistantId,
      role = ChatRole.ASSISTANT,
      content = "",
      isStreaming = true,
    )
    _messages.update { it + userMsg + assistantPlaceholder }

    val turnCancelled = AtomicBoolean(false)
    val turnCancelReason = AtomicReference<CancelReason?>(null)
    activeTurnCancelFlag = turnCancelled
    activeTurnCancelReason = turnCancelReason
    val job = scope.launch(start = CoroutineStart.LAZY) {
      fun finishCancelledBeforeGenerate(resolvedBackend: Backend) {
        kvSynced = false
        lastKvSnapshot = null
        val reason = turnCancelReason.get() ?: CancelReason.USER_STOP
        updateAssistantMessage(assistantId) { msg ->
          msg.copy(
            isStreaming = false,
            error = cancelledNote(reason),
            errorKind = ChatErrorKind.CANCELLED,
          )
        }
        _engineStatus.value = if (engine.isLoaded) {
          ChatEngineStatus.Ready(
            modelName = model.displayName,
            backend = engine.activeBackend ?: resolvedBackend,
            loadMs = lastLoadMs,
          )
        } else {
          ChatEngineStatus.Idle
        }
      }

      try {
        val currentJob = coroutineContext[Job]
        val cancelledBeforeGate = synchronized(gateStateLock) {
          if (turnCancelled.get()) {
            true
          } else {
            waitingForGateJob = currentJob
            false
          }
        }
        if (cancelledBeforeGate) {
          finishCancelledBeforeGenerate(engine.activeBackend ?: settings.backend)
          return@launch
        }

        gate.withEngine(EngineOwner.CHAT) {
          synchronized(gateStateLock) {
            waitingForGateJob = null
            holdsGate = true
          }
          try {
            if (turnCancelled.get()) {
              finishCancelledBeforeGenerate(engine.activeBackend ?: settings.backend)
              return@withEngine
            }

            val currentUseCount = gate.useCount
            val foreignEngineUse = (lastChatGateUseCount == null && currentUseCount > 1L) ||
              (lastChatGateUseCount != null && currentUseCount != lastChatGateUseCount!! + 1L)
            if (foreignEngineUse) {
              kvSynced = false
              lastKvSnapshot = null
              if (engine.isLoaded) {
                hasSessionContent = true
              }
            }
            lastChatGateUseCount = currentUseCount

            val resolvedBackend = ensureLoaded(model, settings)
            if (turnCancelled.get()) {
              finishCancelledBeforeGenerate(resolvedBackend)
              return@withEngine
            }
            val modelCanSeeImages = engine.hasVision
            if (images.isNotEmpty() && !modelCanSeeImages) {
              throw IllegalStateException("${model.shortName} can't read images.")
            }

            val effectiveFamily = if (settings.chatTemplate == ChatTemplateFamily.AUTO) {
              ChatTemplate.detect(model.file)
            } else {
              settings.chatTemplate
            }
            val tokensPerImage = HistoryTrimmer.tokensPerImage(effectiveFamily)
            val maxImageTokens = HistoryTrimmer.maxImageTokensRequest(effectiveFamily)
            val historyForTrim = if (modelCanSeeImages) {
              priorHistory
            } else {
              priorHistory.map { if (it.images.isEmpty()) it else it.copy(images = emptyList()) }
            }

            val effectiveContextSize = engine.state.value.contextLen
            val trimmed = HistoryTrimmer.trimToBudget(
              systemPrompt = settings.systemPrompt,
              priorHistory = historyForTrim,
              nextUserMessage = userText,
              contextWindowTokens = effectiveContextSize,
              maxOutputTokens = settings.maxOutputTokens,
              nextUserImageCount = images.size,
              tokensPerImage = tokensPerImage,
            )

            val formatOptions = FormatChatOptions(
              template = settings.chatTemplate,
              modelPath = model.file.name,
              enableThinking = false,
            )
            val currentKvSnapshot = KvSnapshot(
              modelPath = model.file.absolutePath,
              templateFamily = effectiveFamily,
              systemPrompt = settings.systemPrompt.trim(),
              temperature = settings.temperature,
              loops = settings.loops,
            )

            val canAppendIncrementally = kvSynced &&
              trimmed.droppedMessages == 0 &&
              historyForTrim.isNotEmpty() &&
              lastKvSnapshot == currentKvSnapshot &&
              engine.isLoaded

            val prompt: String
            val attachmentsToSend: List<ChatImageAttachment>
            if (canAppendIncrementally) {
              prompt = ChatTemplate.formatIncrementalTurn(userText, formatOptions, imageCount = images.size)
              attachmentsToSend = images
            } else {
              if (hasSessionContent) {
                engine.reset()
                hasSessionContent = false
              }
              if (turnCancelled.get()) {
                finishCancelledBeforeGenerate(resolvedBackend)
                return@withEngine
              }
              val promptMessages = trimmed.toPromptMessages(
                systemPrompt = settings.systemPrompt,
                nextUserMessage = userText,
                nextUserImages = images,
              )
              prompt = ChatTemplate.format(promptMessages, formatOptions)
              attachmentsToSend = promptMessages
                .filter { it.role == ChatRole.USER }
                .flatMap { it.images }
            }

            val imagePixels = if (attachmentsToSend.isEmpty()) {
              emptyList()
            } else {
              attachmentsToSend.map { imagePixelLoader.load(it, maxImageTokens) }
            }

            if (turnCancelled.get()) {
              finishCancelledBeforeGenerate(resolvedBackend)
              return@withEngine
            }

            _engineStatus.value = ChatEngineStatus.Generating(
              modelName = model.displayName,
              backend = resolvedBackend,
            )

            if (!canAppendIncrementally) {
              contextTokens = 0
              contextEstimated = false
            }

            var accumulated = StringBuilder()
            var finished = false
            var streamedTokens = 0
            val turnStartMs = clockMs()
            var firstTokenMs: Long? = null

            engine.generate(
              prompt = prompt,
              maxTokens = settings.maxOutputTokens,
              temperature = settings.temperature.toFloat(),
              images = imagePixels,
              loops = settings.loops,
            ).collect { event ->
              when (event) {
                is GenerationEvent.Token -> {
                  val firstMs = firstTokenMs ?: clockMs().also { firstTokenMs = it }
                  accumulated.append(event.text)
                  val currentText = accumulated.toString()
                  updateAssistantMessage(assistantId) { msg ->
                    msg.copy(content = currentText)
                  }
                  streamedTokens += 1
                  _engineStatus.value = ChatEngineStatus.Generating(
                    modelName = model.displayName,
                    backend = resolvedBackend,
                    outputTokens = streamedTokens,
                    tokensPerSec = liveTokensPerSec(streamedTokens, clockMs() - firstMs),
                  )
                }

                is GenerationEvent.Done -> {
                  finished = true
                  hasSessionContent = true
                  val finalBackend = event.stats.activeBackend
                  val turnStats = mapTurnStats(
                    stats = event.stats,
                    fallbackPromptTokens = trimmed.estimatedPromptTokens,
                    turnStartMs = turnStartMs,
                    firstTokenMs = firstTokenMs,
                    endMs = clockMs(),
                  ).let { stats ->
                    contextTokens += (stats.promptTokens ?: 0) + (stats.outputTokens ?: 0)
                    contextEstimated = contextEstimated || stats.promptTokensEstimated
                    stats.copy(contextTokens = contextTokens, contextTokensEstimated = contextEstimated)
                  }
                  val reason = turnCancelReason.get()
                  val stoppedEmptyFromBackground = event.stats.cancelled &&
                    accumulated.isEmpty() &&
                    reason == CancelReason.BACKGROUND_UNLOAD
                  updateAssistantMessage(assistantId) { msg ->
                    msg.copy(
                      content = accumulated.toString(),
                      isStreaming = false,
                      stats = turnStats,
                      error = if (stoppedEmptyFromBackground) cancelledNote(CancelReason.BACKGROUND_UNLOAD) else null,
                      errorKind = if (stoppedEmptyFromBackground) ChatErrorKind.CANCELLED else null,
                    )
                  }
                  val hitTokenLimit = event.stats.outputTokens >= settings.maxOutputTokens
                  kvSynced = !event.stats.cancelled && !hitTokenLimit
                  lastKvSnapshot = if (kvSynced) currentKvSnapshot else null
                  _engineStatus.value = ChatEngineStatus.Ready(
                    modelName = model.displayName,
                    backend = finalBackend,
                    loadMs = lastLoadMs,
                  )
                }

                is GenerationEvent.Error -> {
                  finished = true
                  kvSynced = false
                  hasSessionContent = true
                  lastKvSnapshot = null
                  updateAssistantMessage(assistantId) { msg ->
                    msg.copy(
                      content = accumulated.toString(),
                      isStreaming = false,
                      error = event.message,
                    )
                  }
                  _engineStatus.value = ChatEngineStatus.Error(event.message)
                }
              }
            }

            if (!finished) {
              kvSynced = false
              lastKvSnapshot = null
              val reason = turnCancelReason.get() ?: CancelReason.USER_STOP
              updateAssistantMessage(assistantId) { msg ->
                if (msg.content.isEmpty()) {
                  msg.copy(
                    isStreaming = false,
                    error = cancelledNote(reason),
                    errorKind = ChatErrorKind.CANCELLED,
                  )
                } else {
                  msg.copy(isStreaming = false)
                }
              }
              _engineStatus.value = if (engine.isLoaded) {
                ChatEngineStatus.Ready(
                  modelName = model.displayName,
                  backend = engine.activeBackend ?: resolvedBackend,
                  loadMs = lastLoadMs,
                )
              } else {
                ChatEngineStatus.Idle
              }
            }
          } finally {
            synchronized(gateStateLock) {
              holdsGate = false
            }
          }
        }
      } catch (ce: CancellationException) {
        kvSynced = false
        lastKvSnapshot = null
        val reason = turnCancelReason.get() ?: CancelReason.USER_STOP
        updateAssistantMessage(assistantId) { msg ->
          if (msg.content.isEmpty()) {
            msg.copy(
              isStreaming = false,
              error = cancelledNote(reason),
              errorKind = ChatErrorKind.CANCELLED,
            )
          } else {
            msg.copy(isStreaming = false)
          }
        }
        throw ce
      } catch (t: Throwable) {
        kvSynced = false
        lastKvSnapshot = null
        val errMsg = t.message?.takeIf { it.isNotBlank() } ?: t.javaClass.simpleName
        val (kind, minCtx) = when {
          t is LowMemoryLoadException -> ChatErrorKind.LOW_MEMORY to t.minimumContextLen
          EngineMemoryGuard.isMemoryGuardError(t) ->
            ChatErrorKind.LOW_MEMORY to minOf(AegonEngine.MIN_STEP_DOWN_CONTEXT, settings.contextChoice(model.id))
          else -> null to null
        }
        updateAssistantMessage(assistantId) { msg ->
          msg.copy(
            isStreaming = false,
            error = errMsg,
            errorKind = kind,
            errorMinContextLen = minCtx,
          )
        }
        _engineStatus.value = ChatEngineStatus.Error(errMsg)
      } finally {
        synchronized(gateStateLock) {
          waitingForGateJob = null
          holdsGate = false
        }
        if (activeTurnCancelFlag === turnCancelled) {
          activeTurnCancelFlag = null
        }
        if (activeTurnCancelReason === turnCancelReason) {
          activeTurnCancelReason = null
        }
        if (generationJob === coroutineContext[Job]) {
          generationJob = null
        }
      }
    }
    generationJob = job
    job.start()
    return job
  }

  fun regenerateLast(model: InstalledModel?, settings: AppSettings): Job? {
    if (isBusy || model == null) return null
    val current = _messages.value
    val lastUser = current.indexOfLast { it.role == ChatRole.USER }
    if (lastUser < 0) return null
    val prompt = current[lastUser].content
    val images = current[lastUser].images
    _messages.value = current.take(lastUser)
    kvSynced = false
    lastKvSnapshot = null
    return sendMessage(prompt, model, settings, images = images)
  }

  fun stopGeneration() {
    activeTurnCancelReason?.compareAndSet(null, CancelReason.USER_STOP)
    activeTurnCancelFlag?.set(true)
    val shouldCancelEngine: Boolean
    val jobToCancel: Job?
    synchronized(gateStateLock) {
      shouldCancelEngine = holdsGate
      jobToCancel = if (holdsGate) null else waitingForGateJob
    }
    if (shouldCancelEngine) {
      engine.cancel()
    } else {
      jobToCancel?.cancel()
    }
  }

  fun newChat(): Job = scope.launch {
    stopGeneration()
    generationJob?.join()
    kvSynced = false
    hasSessionContent = false
    lastKvSnapshot = null
    val clearedImages = _messages.value.flatMap { it.images } + _pendingAttachments.value
    _messages.value = emptyList()
    _pendingAttachments.value = emptyList()
    _attachmentError.value = null
    if (clearedImages.isNotEmpty()) {
      runCatching { onClearImages(clearedImages) }
    }
    if (engine.isLoaded && gate.owner.value == null &&
      (gate.lastUser == null || gate.lastUser == EngineOwner.CHAT)
    ) {
      gate.tryWithEngine(
        owner = EngineOwner.CHAT,
        maxWaiting = 0,
        timeoutMs = 0L,
      ) {
        if (engine.isLoaded) {
          runCatching { engine.reset() }
        }
        lastChatGateUseCount = gate.useCount
      }
      val currentStatus = _engineStatus.value
      if (currentStatus is ChatEngineStatus.Error) {
        val loadedPath = engine.state.value.loadedModelPath ?: loadedConfig?.modelPath
        val activeBackend = engine.activeBackend
        _engineStatus.value = if (loadedPath != null && activeBackend != null) {
          ChatEngineStatus.Ready(
            modelName = java.io.File(loadedPath).name,
            backend = activeBackend,
            loadMs = lastLoadMs,
          )
        } else {
          ChatEngineStatus.Idle
        }
      }
    } else if (_engineStatus.value is ChatEngineStatus.Error) {
      _engineStatus.value = ChatEngineStatus.Idle
    }
  }

  fun onModelSwitched(newModel: InstalledModel?): Job = scope.launch {
    val newPath = newModel?.file?.absolutePath
    if (engine.state.value.loadedModelPath == newPath && newPath != null) {
      return@launch
    }
    releaseInternal()
  }

  fun onSettingsChanged(previous: AppSettings, updated: AppSettings): Job? {
    if (SettingsMapper.requiresEngineReload(previous, updated)) {
      if (loadedConfig != null || engine.isLoaded) {
        return scope.launch { releaseInternal() }
      }
      kvSynced = false
      lastKvSnapshot = null
      return null
    }
    if (SettingsMapper.requiresSessionReset(previous, updated)) {
      kvSynced = false
      lastKvSnapshot = null
    }
    return null
  }

  fun releaseEngine(fromBackground: Boolean = false): Job = scope.launch {
    releaseInternal(if (fromBackground) CancelReason.BACKGROUND_UNLOAD else CancelReason.USER_STOP)
  }

  private suspend fun releaseInternal(reason: CancelReason = CancelReason.USER_STOP) {
    activeTurnCancelReason?.compareAndSet(null, reason)
    activeTurnCancelFlag?.set(true)
    engine.cancel()
    generationJob?.cancel()
    generationJob?.join()
    generationJob = null
    activeTurnCancelFlag = null
    activeTurnCancelReason = null
    runCatching { engine.release() }
    loadedConfig = null
    cpuFallbackFor = null
    lastLoadMs = null
    kvSynced = false
    hasSessionContent = false
    lastKvSnapshot = null
    lastChatGateUseCount = null
    _engineStatus.value = ChatEngineStatus.Idle
  }

  private suspend fun ensureLoaded(model: InstalledModel, settings: AppSettings): Backend {
    val effectiveBackend = DeviceFit.resolveChatBackend(model.vulkanOnly, settings.backend)
    val desired = LoadedConfig(
      modelPath = model.file.absolutePath,
      backend = effectiveBackend,
      contextSize = settings.contextChoice(model.id),
      speculative = settings.speculativeDecoding,
    )
    val forceReload = reloadSignal.consumeIfMatching(desired.modelPath)
    val state = engine.state.value
    val existingBackend = state.activeBackend
    val matchesBackend = state.requestedBackend == desired.backend ||
      (
        model.vulkanOnly &&
          settings.backend == Backend.AUTO &&
          cpuFallbackFor == desired &&
          state.requestedBackend == Backend.CPU &&
          state.activeBackend == Backend.CPU
        )
    val alreadyLoaded = !forceReload &&
      state.isLoaded &&
      state.loadedModelPath == desired.modelPath &&
      matchesBackend &&
      state.requestedContextLen == desired.contextSize &&
      state.speculative == desired.speculative &&
      existingBackend != null
    if (alreadyLoaded) {
      loadedConfig = desired
      return existingBackend
    }

    _engineStatus.value = ChatEngineStatus.Loading(
      modelName = model.displayName,
      backend = effectiveBackend,
    )
    kvSynced = false
    hasSessionContent = false
    lastKvSnapshot = null
    cpuFallbackFor = null

    val startMs = clockMs()
    val resolved = try {
      engine.load(
        path = desired.modelPath,
        backend = desired.backend,
        contextLen = desired.contextSize,
        speculative = desired.speculative,
      )
    } catch (ce: CancellationException) {
      throw ce
    } catch (t: Throwable) {
      val allowCpuFallback = model.vulkanOnly &&
        settings.backend == Backend.AUTO &&
        desired.backend != Backend.CPU &&
        EngineMemoryGuard.isMemoryGuardError(t)
      if (!allowCpuFallback) throw t
      _engineStatus.value = ChatEngineStatus.Loading(
        modelName = model.displayName,
        backend = Backend.CPU,
      )
      val cpuResolved = engine.load(
        path = desired.modelPath,
        backend = Backend.CPU,
        contextLen = desired.contextSize,
        speculative = desired.speculative,
      )
      cpuFallbackFor = desired
      cpuResolved
    }
    val elapsedMs = (clockMs() - startMs).coerceAtLeast(0L)
    loadedConfig = desired
    lastLoadMs = elapsedMs
    _engineStatus.value = ChatEngineStatus.Ready(
      modelName = model.displayName,
      backend = resolved,
      loadMs = elapsedMs,
    )
    return resolved
  }

  private fun updateAssistantMessage(
    assistantId: Long,
    transform: (ChatUiMessage) -> ChatUiMessage,
  ) {
    _messages.update { list ->
      list.map { msg ->
        if (msg.id == assistantId) transform(msg) else msg
      }
    }
  }

  private fun liveTokensPerSec(tokens: Int, sinceFirstTokenMs: Long): Double? {
    if (sinceFirstTokenMs < MIN_RATE_WINDOW_MS) return null
    return TurnStatsFormatter.computeFallbackTokPerSec(tokens - 1, sinceFirstTokenMs / 1000.0)
  }

  private fun mapTurnStats(
    stats: EngineStats,
    fallbackPromptTokens: Int,
    turnStartMs: Long,
    firstTokenMs: Long?,
    endMs: Long,
  ): TurnStats {
    val promptTokens = if (stats.prefillTokens > 0) stats.prefillTokens else fallbackPromptTokens
    val promptEstimated = stats.prefillTokens <= 0
    val outputTokens = stats.outputTokens.takeIf { it > 0 } ?: stats.decodeTokens

    val ttftMs = stats.ttftMs.takeIf { it.isFinite() && it > 0.0 }
      ?: firstTokenMs?.let { (it - turnStartMs).coerceAtLeast(0L).toDouble() }
    val prefillTps = stats.prefillTokensPerSec.takeIf { it.isFinite() && it > 0.0 }
    val decodeTps = stats.decodeTokensPerSec.takeIf { it.isFinite() && it > 0.0 }
      ?: firstTokenMs?.let { first ->
        TurnStatsFormatter.computeFallbackTokPerSec(
          tokenCount = outputTokens,
          durationSec = ((endMs - first).coerceAtLeast(1L)) / 1000.0,
        )
      }

    return TurnStats(
      backendLabel = stats.backendBadge,
      ttftMs = ttftMs,
      prefillTokensPerSec = prefillTps,
      decodeTokensPerSec = decodeTps,
      promptTokens = promptTokens,
      outputTokens = outputTokens,
      promptTokensEstimated = promptEstimated,
      stopped = stats.cancelled,
    )
  }

  companion object {
    const val DEFAULT_IMAGE_PROMPT = "Describe this image."
    const val MAX_ATTACHED_IMAGES = 4

    private const val MIN_RATE_WINDOW_MS = 250L

    internal fun cancelledNote(reason: CancelReason): String = when (reason) {
      CancelReason.BACKGROUND_UNLOAD -> "Stopped when the app left the screen"
      CancelReason.USER_STOP -> "Stopped"
    }
  }
}
