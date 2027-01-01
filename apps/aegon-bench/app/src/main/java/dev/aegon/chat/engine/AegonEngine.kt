package dev.aegon.chat.engine

import android.content.Context
import android.util.Log
import dev.aegon.chat.AegonChatApp
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.models.ModelPreset
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.contextLabel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

enum class ContextLimit {
  NONE,
  MODEL,
  MEMORY,
}

internal fun defaultContextLimit(
  loadedModelPath: String?,
  contextLen: Int,
  requestedContextLen: Int,
  modelContextLimit: Int?,
): ContextLimit = when {
  loadedModelPath == null -> ContextLimit.NONE
  modelContextLimit != null && contextLen < minOf(requestedContextLen, modelContextLimit) -> ContextLimit.MEMORY
  requestedContextLen != AppSettings.CONTEXT_MAX && contextLen < requestedContextLen -> ContextLimit.MODEL
  else -> ContextLimit.NONE
}

data class EngineState(
  val loadedModelPath: String? = null,
  val requestedBackend: Backend? = null,
  val activeBackend: Backend? = null,
  val contextLen: Int = AegonEngine.DEFAULT_CONTEXT_LEN,
  val requestedContextLen: Int = contextLen,
  val contextLimit: ContextLimit = defaultContextLimit(loadedModelPath, contextLen, requestedContextLen, null),
  val modelContextLimit: Int? = null,
  val loadId: Long = 0L,
  val speculative: Boolean = true,
  val isGenerating: Boolean = false,
  val hasVision: Boolean = false,
  val loops: Int = 1,
  val maxLoops: Int = 1,
) {
  val isLoaded: Boolean
    get() = loadedModelPath != null

  val isContextReduced: Boolean
    get() = isLoaded && contextLimit != ContextLimit.NONE

  fun contextLimitNote(): String? {
    if (!isLoaded) return null
    return when (contextLimit) {
      ContextLimit.NONE -> null
      ContextLimit.MEMORY -> if (requestedContextLen == AppSettings.CONTEXT_MAX) {
        null
      } else {
        "Running at $contextLen instead of ${contextLabel(requestedContextLen)} to fit free memory."
      }
      ContextLimit.MODEL -> {
        val backendName = when (activeBackend ?: requestedBackend) {
          Backend.HEXAGON -> "Hexagon"
          Backend.VULKAN -> "Vulkan"
          Backend.CPU -> "CPU"
          Backend.AUTO, null -> return null
        }
        "This model reads at most $contextLen tokens on $backendName."
      }
    }
  }
}

internal interface AegonNativeBridge {
  fun getLastError(): String
  fun load(
    modelPath: String,
    route: Int,
    numThreads: Int,
    dspLibDir: String?,
    vkCachePath: String?,
    maxContextLen: Int,
    speculativeMode: Int,
  ): Long
  fun unload(enginePtr: Long)
  fun modelHasVision(enginePtr: Long): Boolean
  fun modelMaxContext(route: Int, modelPath: String): Int
  fun createSession(
    enginePtr: Long,
    maxContextLen: Int,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long,
    speculativeMode: Int,
  ): Long
  fun setSampling(
    sessionPtr: Long,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long,
  )
  fun setLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean)
  fun getLoops(sessionPtr: Long): IntArray
  fun setDraftModel(sessionPtr: Long, draftDir: String): Int
  fun resetSession(sessionPtr: Long)
  fun destroySession(sessionPtr: Long)
  fun sessionMaxContext(sessionPtr: Long): Int
  fun tokenize(enginePtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray
  fun generate(
    enginePtr: Long,
    sessionPtr: Long,
    promptUtf8: ByteArray,
    maxNewTokens: Int,
    callback: TokenCallback?,
  ): Boolean
  fun generateMultimodal(
    enginePtr: Long,
    sessionPtr: Long,
    promptUtf8: ByteArray,
    imagesRgb: Array<ByteArray>,
    widths: IntArray,
    heights: IntArray,
    maxTokensPerImage: IntArray,
    maxNewTokens: Int,
    callback: TokenCallback?,
  ): Boolean
  fun cancel(enginePtr: Long, job: Long)
  fun getStats(sessionPtr: Long): NativeStats
  fun getVisionStats(sessionPtr: Long): NativeVisionStats
}

private object DefaultAegonNativeBridge : AegonNativeBridge {
  override fun getLastError(): String = AegonNative.nativeGetLastError()
  override fun load(
    modelPath: String,
    route: Int,
    numThreads: Int,
    dspLibDir: String?,
    vkCachePath: String?,
    maxContextLen: Int,
    speculativeMode: Int,
  ): Long = AegonNative.nativeLoad(
    modelPath,
    route,
    numThreads,
    dspLibDir,
    vkCachePath,
    maxContextLen,
    speculativeMode,
  )
  override fun unload(enginePtr: Long) = AegonNative.nativeUnload(enginePtr)
  override fun modelHasVision(enginePtr: Long): Boolean = AegonNative.nativeModelHasVision(enginePtr)
  override fun modelMaxContext(route: Int, modelPath: String): Int =
    AegonNative.nativeModelMaxContext(route, modelPath)
  override fun createSession(
    enginePtr: Long,
    maxContextLen: Int,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long,
    speculativeMode: Int,
  ): Long = AegonNative.nativeCreateSession(
    enginePtr,
    maxContextLen,
    temperature,
    topP,
    topK,
    seed,
    speculativeMode,
  )
  override fun setSampling(
    sessionPtr: Long,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long,
  ) = AegonNative.nativeSetSampling(
    sessionPtr,
    temperature,
    topP,
    topK,
    seed,
  )
  override fun setLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean) =
    AegonNative.nativeSetLoops(sessionPtr, loops, shareAttentionCache)
  override fun getLoops(sessionPtr: Long): IntArray = AegonNative.nativeGetLoops(sessionPtr)
  override fun setDraftModel(sessionPtr: Long, draftDir: String): Int =
    AegonNative.nativeSetDraftModel(sessionPtr, draftDir)
  override fun resetSession(sessionPtr: Long) = AegonNative.nativeResetSession(sessionPtr)
  override fun destroySession(sessionPtr: Long) = AegonNative.nativeDestroySession(sessionPtr)
  override fun sessionMaxContext(sessionPtr: Long): Int = AegonNative.nativeSessionMaxContext(sessionPtr)
  override fun tokenize(enginePtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray =
    AegonNative.nativeTokenize(enginePtr, textUtf8, addBos)
  override fun generate(
    enginePtr: Long,
    sessionPtr: Long,
    promptUtf8: ByteArray,
    maxNewTokens: Int,
    callback: TokenCallback?,
  ): Boolean = AegonNative.nativeGenerate(enginePtr, sessionPtr, promptUtf8, maxNewTokens, callback)
  override fun generateMultimodal(
    enginePtr: Long,
    sessionPtr: Long,
    promptUtf8: ByteArray,
    imagesRgb: Array<ByteArray>,
    widths: IntArray,
    heights: IntArray,
    maxTokensPerImage: IntArray,
    maxNewTokens: Int,
    callback: TokenCallback?,
  ): Boolean = AegonNative.nativeGenerateMultimodal(
    enginePtr,
    sessionPtr,
    promptUtf8,
    imagesRgb,
    widths,
    heights,
    maxTokensPerImage,
    maxNewTokens,
    callback,
  )
  override fun cancel(enginePtr: Long, job: Long) = AegonNative.nativeCancel(enginePtr, job)
  override fun getStats(sessionPtr: Long): NativeStats = AegonNative.nativeGetStats(sessionPtr)
  override fun getVisionStats(sessionPtr: Long): NativeVisionStats =
    AegonNative.nativeGetVisionStats(sessionPtr)
}

class AegonEngine internal constructor(
  private val cacheDirProvider: () -> File,
  private val dspExtractor: (Backend) -> File?,
  private val native: AegonNativeBridge = DefaultAegonNativeBridge,
  private val warnLog: (String) -> Unit = { msg -> runCatching { Log.w(TAG, msg) } },
  private val catalogProvider: () -> List<ModelPreset> = { ModelCatalog.presets },
) : ChatEngine {

  constructor(context: Context) : this(
    cacheDirProvider = { (context.applicationContext ?: context).cacheDir },
    dspExtractor = { backend ->
      val appCtx = context.applicationContext ?: context
      if (DspAssets.isRequiredFor(backend)) DspAssets.extract(appCtx) else null
    },
    native = DefaultAegonNativeBridge,
    catalogProvider = {
      val app = (context.applicationContext ?: context) as? AegonChatApp
      app?.let { runCatching { it.catalogRepository.state.value.presets }.getOrNull() }
        ?: ModelCatalog.presets
    },
  )

  companion object {
    private const val TAG = "AegonEngine"
    const val DEFAULT_CONTEXT_LEN = 16384
    const val FALLBACK_MAX_CONTEXT = 32768
    const val MIN_STEP_DOWN_CONTEXT = 2048
    const val DEFAULT_MAX_TOKENS = 512
    const val DEFAULT_TEMPERATURE = 0.7f
    const val DEFAULT_TOP_P = 0.95f
    const val DEFAULT_TOP_K = 64
    private const val INFERENCE_STACK_SIZE_BYTES = 8L * 1024L * 1024L
    internal const val VK_CACHE_FILENAME = "aegon_vk_pipeline_cache.bin"
    private val STEP_DOWN_LADDER = listOf(65536, 49152, 32768, 24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048)

    internal fun buildStepDownCandidates(startCtx: Int, minCtx: Int): List<Int> {
      val floor = minCtx.coerceAtMost(startCtx)
      val out = ArrayList<Int>(STEP_DOWN_LADDER.size + 4)
      out.add(startCtx)
      var current = startCtx
      while (current > 65536 && current > floor) {
        val next = ((current / 2) / 1024) * 1024
        if (next <= 65536 || next <= floor || next >= current) break
        out.add(next)
        current = next
      }
      var lastAdded = out.last()
      for (step in STEP_DOWN_LADDER) {
        if (step < lastAdded && step >= floor) {
          out.add(step)
          lastAdded = step
        }
      }
      if (floor < lastAdded) {
        out.add(floor)
      }
      return out
    }

    private fun isFatalModelError(t: Throwable): Boolean =
      t is FileNotFoundException ||
        (t as? AegonNativeException)?.statusCode == AegonNative.STATUS_ERR_MODEL_INVALID

    internal fun vkCachePath(context: Context): String =
      File((context.applicationContext ?: context).cacheDir, VK_CACHE_FILENAME).absolutePath

    internal fun speculativeMode(speculative: Boolean): Int =
      if (speculative) AegonNative.SPECULATIVE_ON else AegonNative.SPECULATIVE_OFF
  }

  private data class SamplingConfig(
    val temperature: Float,
    val topP: Float,
    val topK: Int,
    val seed: Long,
  )

  private val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
    Thread(null, runnable, "aegon-engine", INFERENCE_STACK_SIZE_BYTES).apply {
      isDaemon = true
    }
  }
  private val dispatcher = executor.asCoroutineDispatcher()

  private val enginePtr = AtomicLong(0L)
  private val sessionPtr = AtomicLong(0L)
  private val loadIdGen = AtomicLong(0L)
  private var currentSampling: SamplingConfig? = null
  private var currentLoops: Int = 1
  private var maxLoops: Int = 1
  private var draftAttemptedForSession: Boolean = false

  private val currentCancelFlag = AtomicReference<AtomicBoolean?>(null)
  private val closed = AtomicBoolean(false)

  private val _state = MutableStateFlow(EngineState())
  override val state: StateFlow<EngineState> = _state.asStateFlow()

  private val _loadEvents = MutableSharedFlow<EngineState>(extraBufferCapacity = 16)
  val loadEvents: SharedFlow<EngineState> = _loadEvents.asSharedFlow()

  override val loadedModelPath: String?
    get() = _state.value.loadedModelPath

  override val activeBackend: Backend?
    get() = _state.value.activeBackend

  override val requestedBackend: Backend?
    get() = _state.value.requestedBackend

  override val isLoaded: Boolean
    get() = _state.value.isLoaded

  override val isGenerating: Boolean
    get() = _state.value.isGenerating

  override val hasVision: Boolean
    get() = _state.value.hasVision

  override suspend fun load(
    path: String,
    backend: Backend,
    contextLen: Int,
    speculative: Boolean,
    numThreads: Int,
  ): Backend {
    check(!closed.get()) { "AegonEngine has been closed" }
    val normalizedCtx = if (contextLen == AppSettings.CONTEXT_MAX) {
      AppSettings.CONTEXT_MAX
    } else {
      contextLen.coerceAtLeast(256)
    }
    cancel()

    return withContext(dispatcher) {
      check(!closed.get()) { "AegonEngine has been closed" }
      releaseNativeLocked()

      val modelFile = File(path)
      if (!modelFile.isFile) {
        throw FileNotFoundException("Model file not found: $path")
      }

      val vkCachePath = File(cacheDirProvider(), VK_CACHE_FILENAME).absolutePath
      val specMode = speculativeMode(speculative)
      val routes = if (backend == Backend.AUTO) {
        listOf(Backend.HEXAGON, Backend.VULKAN, Backend.CPU)
      } else {
        listOf(backend)
      }

      var lastError: Throwable? = null
      var lastMemoryError: Throwable? = null
      var lastMemoryMinCtx = MIN_STEP_DOWN_CONTEXT
      var lastRouteEndedWithMemory = false

      for (route in routes) {
        val dspDir = if (route.requiresDspSkeleton) dspExtractor(route) else null
        val queriedLimit = runCatching {
          native.modelMaxContext(route.nativeCode, modelFile.absolutePath)
        }.getOrDefault(0).takeIf { it > 0 }
        val upperBound = queriedLimit ?: FALLBACK_MAX_CONTEXT
        val startCtx = minOf(normalizedCtx, upperBound)
        val minCtx = minOf(MIN_STEP_DOWN_CONTEXT, startCtx)
        val candidates = buildStepDownCandidates(startCtx, minCtx)

        for ((index, candidateCtx) in candidates.withIndex()) {
          var newEngine = 0L
          var newSession = 0L
          try {
            newEngine = native.load(
              modelPath = modelFile.absolutePath,
              route = route.nativeCode,
              numThreads = numThreads,
              dspLibDir = dspDir?.absolutePath,
              vkCachePath = vkCachePath,
              maxContextLen = candidateCtx,
              speculativeMode = specMode,
            )

            val initialSampling = SamplingConfig(
              temperature = DEFAULT_TEMPERATURE,
              topP = DEFAULT_TOP_P,
              topK = DEFAULT_TOP_K,
              seed = 0L,
            )
            newSession = native.createSession(
              enginePtr = newEngine,
              maxContextLen = candidateCtx,
              temperature = initialSampling.temperature,
              topP = initialSampling.topP,
              topK = initialSampling.topK,
              seed = initialSampling.seed,
              speculativeMode = specMode,
            )

            val stats = native.getStats(newSession)
            val resolvedBackend = Backend.fromNativeCode(stats.activeBackend)
            val modelHasVision = native.modelHasVision(newEngine)
            val actualContextLen = native.sessionMaxContext(newSession)
              .takeIf { it > 0 }
              ?: candidateCtx
            val steppedDownForMemory = index > 0
            val effectiveModelLimit = queriedLimit ?: actualContextLen.takeIf { !steppedDownForMemory && it < startCtx }
            val contextLimit = when {
              steppedDownForMemory -> ContextLimit.MEMORY
              effectiveModelLimit != null && actualContextLen < minOf(normalizedCtx, effectiveModelLimit) ->
                ContextLimit.MEMORY
              normalizedCtx != AppSettings.CONTEXT_MAX && actualContextLen < normalizedCtx -> ContextLimit.MODEL
              else -> ContextLimit.NONE
            }
            val loopInfo = native.getLoops(newSession)
            val activeLoops = loopInfo.getOrElse(0) { 1 }.coerceAtLeast(1)
            val detectedMaxLoops = loopInfo.getOrElse(1) { 1 }.coerceAtLeast(1)

            enginePtr.set(newEngine)
            sessionPtr.set(newSession)
            currentSampling = initialSampling
            currentLoops = activeLoops
            maxLoops = detectedMaxLoops
            draftAttemptedForSession = false

            val loadedState = EngineState(
              loadedModelPath = modelFile.absolutePath,
              requestedBackend = backend,
              activeBackend = resolvedBackend,
              contextLen = actualContextLen,
              requestedContextLen = normalizedCtx,
              contextLimit = contextLimit,
              modelContextLimit = effectiveModelLimit,
              loadId = loadIdGen.incrementAndGet(),
              speculative = speculative,
              isGenerating = false,
              hasVision = modelHasVision,
              loops = activeLoops,
              maxLoops = detectedMaxLoops,
            )
            _state.value = loadedState
            _loadEvents.tryEmit(loadedState)
            return@withContext resolvedBackend
          } catch (t: Throwable) {
            if (newSession != 0L) runCatching { native.destroySession(newSession) }
            if (newEngine != 0L) runCatching { native.unload(newEngine) }
            if (t is CancellationException) {
              _state.value = EngineState()
              throw t
            }
            if (EngineMemoryGuard.isMemoryGuardError(t)) {
              lastMemoryError = t
              lastMemoryMinCtx = minCtx
              lastError = t
              lastRouteEndedWithMemory = true
            } else {
              lastError = t
              lastRouteEndedWithMemory = false
              if (routes.size == 1 || isFatalModelError(t)) {
                _state.value = EngineState()
                throw t
              }
              break
            }
          }
        }
      }

      _state.value = EngineState()
      if (lastMemoryError != null && lastRouteEndedWithMemory) {
        val raw = lastMemoryError.message?.takeIf { it.isNotBlank() }
          ?: runCatching { native.getLastError() }.getOrNull()?.takeIf { it.isNotBlank() }
          ?: lastMemoryError.javaClass.simpleName
        throw LowMemoryLoadException(
          minimumContextLen = lastMemoryMinCtx,
          rawError = raw,
          cause = lastMemoryError,
        )
      }
      throw lastError ?: IllegalStateException("Failed to load model")
    }
  }

  override fun generate(
    prompt: String,
    maxTokens: Int,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long,
    images: List<ImagePixels>,
    loops: Int?,
  ): Flow<GenerationEvent> = channelFlow {
    if (closed.get()) {
      trySend(GenerationEvent.Error("Engine has been closed"))
      return@channelFlow
    }

    val runCancel = AtomicBoolean(false)
    currentCancelFlag.getAndSet(runCancel)?.set(true)
    val existingEngine = enginePtr.get()
    if (existingEngine != 0L) {
      native.cancel(existingEngine, 0L)
    }

    val job = launch(dispatcher) {
      updateGenerating(true)
      try {
        if (closed.get()) {
          trySend(GenerationEvent.Error("Engine has been closed"))
          return@launch
        }
        if (runCancel.get() || !isActive) {
          if (runCancel.get()) {
            trySend(
              GenerationEvent.Done(
                EngineStats(
                  activeBackend = _state.value.activeBackend ?: Backend.AUTO,
                  prefillTokens = 0,
                  prefillMs = 0.0,
                  decodeTokens = 0,
                  decodeMs = 0.0,
                  cancelled = true,
                ),
              ),
            )
          }
          return@launch
        }

        val eng = enginePtr.get()
        val sess = ensureSessionForSamplingLocked(
          SamplingConfig(
            temperature = temperature,
            topP = topP,
            topK = topK,
            seed = seed,
          ),
          desiredLoops = loops,
        )
        if (eng == 0L || sess == 0L) {
          trySend(GenerationEvent.Error("No model loaded"))
          return@launch
        }

        val statsBefore = native.getStats(sess)
        val visionBefore = if (images.isNotEmpty()) {
          runCatching { native.getVisionStats(sess) }.getOrNull()
        } else {
          null
        }
        val startNs = System.nanoTime()
        var firstTokenNs = 0L
        var emittedTokens = 0

        val callback = TokenCallback { _, piece ->
          if (runCancel.get() || !isActive) {
            return@TokenCallback true
          }
          if (firstTokenNs == 0L) {
            firstTokenNs = System.nanoTime()
          }
          emittedTokens += 1
          if (piece.isNotEmpty()) {
            trySend(GenerationEvent.Token(piece))
          }
          runCancel.get() || !isActive
        }

        val promptBytes = prompt.toByteArray(Charsets.UTF_8)
        val maxNew = maxTokens.coerceAtLeast(1)
        val nativeCancelled = if (images.isEmpty()) {
          native.generate(
            enginePtr = eng,
            sessionPtr = sess,
            promptUtf8 = promptBytes,
            maxNewTokens = maxNew,
            callback = callback,
          )
        } else {
          native.generateMultimodal(
            enginePtr = eng,
            sessionPtr = sess,
            promptUtf8 = promptBytes,
            imagesRgb = Array(images.size) { images[it].rgb },
            widths = IntArray(images.size) { images[it].width },
            heights = IntArray(images.size) { images[it].height },
            maxTokensPerImage = IntArray(images.size) { images[it].maxTokens },
            maxNewTokens = maxNew,
            callback = callback,
          )
        }

        val statsAfter = native.getStats(sess)
        val visionAfter = if (images.isNotEmpty()) {
          runCatching { native.getVisionStats(sess) }.getOrNull()
        } else {
          null
        }
        val resolvedBackend = Backend.fromNativeCode(statsAfter.activeBackend)
        if (_state.value.activeBackend != resolvedBackend) {
          _state.value = _state.value.copy(activeBackend = resolvedBackend)
        }

        val deltaPrefillTokens = (statsAfter.prefillTokens - statsBefore.prefillTokens).coerceAtLeast(0)
        val deltaPrefillMs = (statsAfter.prefillMs - statsBefore.prefillMs).coerceAtLeast(0.0)
        val deltaDecodeTokens = (statsAfter.decodeTokens - statsBefore.decodeTokens).coerceAtLeast(0)
        val deltaDecodeMs = (statsAfter.decodeMs - statsBefore.decodeMs).coerceAtLeast(0.0)
        val deltaImageTokens = if (visionAfter != null && visionBefore != null) {
          (visionAfter.imageTokens - visionBefore.imageTokens).coerceAtLeast(0)
        } else {
          0
        }
        val deltaEncodeMs = if (visionAfter != null && visionBefore != null) {
          (visionAfter.encodeMs - visionBefore.encodeMs).coerceAtLeast(0.0)
        } else {
          0.0
        }
        val ttftMs = if (firstTokenNs > 0L) {
          (firstTokenNs - startNs) / 1_000_000.0
        } else {
          deltaPrefillMs
        }

        val turnStats = EngineStats(
          activeBackend = resolvedBackend,
          prefillTokens = deltaPrefillTokens,
          prefillMs = deltaPrefillMs,
          decodeTokens = deltaDecodeTokens,
          decodeMs = deltaDecodeMs,
          vtcmBytes = statsAfter.vtcmBytes,
          ttftMs = ttftMs,
          outputTokens = emittedTokens,
          cancelled = nativeCancelled || runCancel.get(),
          imageTokens = deltaImageTokens,
          imageEncodeMs = deltaEncodeMs,
        )
        trySend(GenerationEvent.Done(turnStats))
      } catch (t: Throwable) {
        if (t is CancellationException) throw t
        val msg = t.message?.takeIf { it.isNotBlank() }
          ?: runCatching { native.getLastError() }.getOrNull()?.takeIf { it.isNotBlank() }
          ?: t.javaClass.simpleName
        val statusCode = (t as? AegonNativeException)?.statusCode
        trySend(GenerationEvent.Error(msg, statusCode = statusCode))
      } finally {
        currentCancelFlag.compareAndSet(runCancel, null)
        updateGenerating(false)
      }
    }

    try {
      job.join()
    } finally {
      if (job.isActive) {
        runCancel.set(true)
        val e = enginePtr.get()
        if (e != 0L) {
          native.cancel(e, 0L)
        }
      }
    }
  }.buffer(Channel.UNLIMITED)

  override fun cancel() {
    currentCancelFlag.get()?.set(true)
    val e = enginePtr.get()
    if (e != 0L) {
      native.cancel(e, 0L)
    }
  }

  override suspend fun reset() {
    if (closed.get()) return
    cancel()
    withContext(dispatcher) {
      val s = sessionPtr.get()
      if (s != 0L) {
        native.resetSession(s)
      }
    }
  }

  override suspend fun tokenize(text: String, addBos: Boolean): IntArray {
    check(!closed.get()) { "AegonEngine has been closed" }
    return withContext(dispatcher) {
      val e = enginePtr.get()
      check(e != 0L) { "No model loaded" }
      native.tokenize(e, text.toByteArray(Charsets.UTF_8), addBos)
    }
  }

  override suspend fun release() {
    if (closed.get()) return
    cancel()
    withContext(dispatcher) {
      releaseNativeLocked()
    }
  }

  override fun close() {
    if (!closed.compareAndSet(false, true)) return
    cancel()
    runCatching {
      executor.execute {
        releaseNativeLocked()
      }
    }
    executor.shutdown()
  }

  private fun ensureSessionForSamplingLocked(
    desired: SamplingConfig,
    desiredLoops: Int? = null,
  ): Long {
    val e = enginePtr.get()
    if (e == 0L) return 0L

    val targetLoops = if (maxLoops > 1 && desiredLoops != null) {
      desiredLoops.coerceIn(1, maxLoops)
    } else {
      currentLoops
    }

    val existing = sessionPtr.get()
    if (existing != 0L && targetLoops == currentLoops) {
      if (currentSampling != desired) {
        native.setSampling(
          sessionPtr = existing,
          temperature = desired.temperature,
          topP = desired.topP,
          topK = desired.topK,
          seed = desired.seed,
        )
        currentSampling = desired
      }
      if (!draftAttemptedForSession) {
        attachDraftModelForSessionLocked(existing)
        draftAttemptedForSession = true
      }
      return existing
    }

    if (existing != 0L) {
      sessionPtr.set(0L)
      draftAttemptedForSession = false
      runCatching { native.destroySession(existing) }
    }

    val currentState = _state.value
    val created = native.createSession(
      enginePtr = e,
      maxContextLen = currentState.contextLen,
      temperature = desired.temperature,
      topP = desired.topP,
      topK = desired.topK,
      seed = desired.seed,
      speculativeMode = speculativeMode(currentState.speculative),
    )
    var activeLoops: Int
    var detectedMaxLoops: Int
    try {
      val loopInfo = native.getLoops(created)
      activeLoops = loopInfo.getOrElse(0) { 1 }.coerceAtLeast(1)
      detectedMaxLoops = loopInfo.getOrElse(1) { 1 }.coerceAtLeast(1)
      if (detectedMaxLoops > 1 && desiredLoops != null) {
        val clamped = desiredLoops.coerceIn(1, detectedMaxLoops)
        if (clamped != activeLoops) {
          native.setLoops(created, clamped, false)
          activeLoops = clamped
        }
      }
    } catch (t: Throwable) {
      runCatching { native.destroySession(created) }
      throw t
    }
    val actualContextLen = native.sessionMaxContext(created)
    val nextContextLen = if (actualContextLen > 0) actualContextLen else currentState.contextLen
    if (nextContextLen != currentState.contextLen ||
      activeLoops != currentState.loops ||
      detectedMaxLoops != currentState.maxLoops
    ) {
      _state.value = currentState.copy(
        contextLen = nextContextLen,
        loops = activeLoops,
        maxLoops = detectedMaxLoops,
      )
    }
    sessionPtr.set(created)
    currentSampling = desired
    currentLoops = activeLoops
    maxLoops = detectedMaxLoops
    draftAttemptedForSession = false
    attachDraftModelForSessionLocked(created)
    draftAttemptedForSession = true
    return created
  }

  private fun attachDraftModelForSessionLocked(session: Long) {
    val currentState = _state.value
    val modelFile = currentState.loadedModelPath?.let(::File)
    DraftModelAttachment.attachIfAvailable(
      sessionPtr = session,
      modelFile = modelFile,
      speculative = currentState.speculative,
      backend = currentState.activeBackend ?: currentState.requestedBackend,
      catalog = catalogProvider(),
      attacher = { ptr, dir -> native.setDraftModel(ptr, dir) },
      lastErrorProvider = { native.getLastError() },
      warnLog = warnLog,
    )
  }

  private fun releaseNativeLocked() {
    val s = sessionPtr.getAndSet(0L)
    draftAttemptedForSession = false
    if (s != 0L) {
      runCatching { native.destroySession(s) }
    }
    val e = enginePtr.getAndSet(0L)
    if (e != 0L) {
      runCatching { native.unload(e) }
    }
    currentSampling = null
    currentLoops = 1
    maxLoops = 1
    _state.value = EngineState()
  }

  private fun updateGenerating(generating: Boolean) {
    _state.value = _state.value.copy(isGenerating = generating)
  }
}
