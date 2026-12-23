package dev.aegon.chat.engine

import android.content.Context
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Snapshot of [AegonEngine]'s current lifecycle state.
 */
data class EngineState(
    val loadedModelPath: String? = null,
    val requestedBackend: Backend? = null,
    val activeBackend: Backend? = null,
    val contextLen: Int = AegonEngine.DEFAULT_CONTEXT_LEN,
    val requestedContextLen: Int = contextLen,
    val speculative: Boolean = true,
    val isGenerating: Boolean = false,
    val hasVision: Boolean = false,
) {
    val isLoaded: Boolean
        get() = loadedModelPath != null

    val isContextReduced: Boolean
        get() = isLoaded && contextLen < requestedContextLen

    fun contextLimitNote(): String? {
        if (!isContextReduced) return null
        val backendName = when (activeBackend ?: requestedBackend) {
            Backend.HEXAGON -> "Hexagon"
            Backend.HYBRID -> "Hybrid"
            Backend.VULKAN -> "Vulkan"
            Backend.CPU -> "CPU"
            Backend.AUTO, null -> return null
        }
        return "This model reads at most $contextLen tokens on $backendName."
    }
}

internal interface AegonNativeBridge {
    fun getLastError(): String
    fun createEngine(
        backend: Int,
        numThreads: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
    ): Long
    fun destroyEngine(enginePtr: Long)
    fun loadModel(enginePtr: Long, modelPath: String): Long
    fun freeModel(modelPtr: Long)
    fun modelHasVision(modelPtr: Long): Boolean
    fun modelMaxContext(enginePtr: Long, modelPath: String): Int
    fun createSession(
        modelPtr: Long,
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
    fun setDraftModel(sessionPtr: Long, draftDir: String): Int
    fun resetSession(sessionPtr: Long)
    fun destroySession(sessionPtr: Long)
    fun sessionMaxContext(sessionPtr: Long): Int
    fun tokenize(modelPtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray
    fun generate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        maxNewTokens: Int,
        callback: TokenCallback?,
    ): Boolean
    fun generateMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        maxTokensPerImage: IntArray,
        maxNewTokens: Int,
        callback: TokenCallback?,
    ): Boolean
    fun cancelGeneration(sessionPtr: Long)
    fun getStats(sessionPtr: Long): NativeStats
    fun getVisionStats(sessionPtr: Long): NativeVisionStats
}

private object DefaultAegonNativeBridge : AegonNativeBridge {
    override fun getLastError(): String = AegonNative.nativeGetLastError()
    override fun createEngine(
        backend: Int,
        numThreads: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
    ): Long = AegonNative.nativeCreateEngine(
        backend,
        numThreads,
        dspLibDir,
        vkCachePath,
        maxContextLen,
        speculativeMode,
    )
    override fun destroyEngine(enginePtr: Long) = AegonNative.nativeDestroyEngine(enginePtr)
    override fun loadModel(enginePtr: Long, modelPath: String): Long =
        AegonNative.nativeLoadModel(enginePtr, modelPath)
    override fun freeModel(modelPtr: Long) = AegonNative.nativeFreeModel(modelPtr)
    override fun modelHasVision(modelPtr: Long): Boolean = AegonNative.nativeModelHasVision(modelPtr)
    override fun modelMaxContext(enginePtr: Long, modelPath: String): Int =
        AegonNative.nativeModelMaxContext(enginePtr, modelPath)
    override fun createSession(
        modelPtr: Long,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
    ): Long = AegonNative.nativeCreateSession(
        modelPtr,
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
    override fun setDraftModel(sessionPtr: Long, draftDir: String): Int =
        AegonNative.nativeSetDraftModel(sessionPtr, draftDir)
    override fun resetSession(sessionPtr: Long) = AegonNative.nativeResetSession(sessionPtr)
    override fun destroySession(sessionPtr: Long) = AegonNative.nativeDestroySession(sessionPtr)
    override fun sessionMaxContext(sessionPtr: Long): Int = AegonNative.nativeSessionMaxContext(sessionPtr)
    override fun tokenize(modelPtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray =
        AegonNative.nativeTokenize(modelPtr, textUtf8, addBos)
    override fun generate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        maxNewTokens: Int,
        callback: TokenCallback?,
    ): Boolean = AegonNative.nativeGenerate(sessionPtr, promptUtf8, maxNewTokens, callback)
    override fun generateMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        maxTokensPerImage: IntArray,
        maxNewTokens: Int,
        callback: TokenCallback?,
    ): Boolean = AegonNative.nativeGenerateMultimodal(
        sessionPtr,
        promptUtf8,
        imagesRgb,
        widths,
        heights,
        maxTokensPerImage,
        maxNewTokens,
        callback,
    )
    override fun cancelGeneration(sessionPtr: Long) = AegonNative.nativeCancelGeneration(sessionPtr)
    override fun getStats(sessionPtr: Long): NativeStats = AegonNative.nativeGetStats(sessionPtr)
    override fun getVisionStats(sessionPtr: Long): NativeVisionStats =
        AegonNative.nativeGetVisionStats(sessionPtr)
}

/**
 * Thread-safe Kotlin wrapper around `libaegon.so` + `libaegon_jni.so`.
 *
 * All native handle lifecycle and inference calls are serialized onto one dedicated single-thread
 * dispatcher with an 8 MiB stack. Cooperative cancellation (`cancel()`) is non-blocking and signals
 * both a Kotlin [AtomicBoolean] and the native `std::atomic<bool>` checked inside the token callback.
 */
class AegonEngine internal constructor(
    private val cacheDirProvider: () -> File,
    private val dspExtractor: (Backend) -> File?,
    private val native: AegonNativeBridge = DefaultAegonNativeBridge,
    private val warnLog: (String) -> Unit = { msg -> runCatching { Log.w(TAG, msg) } },
) : ChatEngine {

    constructor(context: Context) : this(
        cacheDirProvider = { (context.applicationContext ?: context).cacheDir },
        dspExtractor = { backend ->
            val appCtx = context.applicationContext ?: context
            if (DspAssets.isRequiredFor(backend)) DspAssets.extract(appCtx) else null
        },
        native = DefaultAegonNativeBridge,
    )

    companion object {
        private const val TAG = "AegonEngine"
        const val DEFAULT_CONTEXT_LEN = 4096
        const val DEFAULT_MAX_TOKENS = 512
        const val DEFAULT_TEMPERATURE = 0.7f
        const val DEFAULT_TOP_P = 0.95f
        const val DEFAULT_TOP_K = 64
        private const val INFERENCE_STACK_SIZE_BYTES = 8L * 1024L * 1024L
        internal const val VK_CACHE_FILENAME = "aegon_vk_pipeline_cache.bin"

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

    // Native handles — mutated exclusively on `dispatcher`; `sessionPtr` is AtomicLong so
    // `cancel()` can safely signal native cancellation from any thread.
    private var enginePtr: Long = 0L
    private var modelPtr: Long = 0L
    private val sessionPtr = AtomicLong(0L)
    private var currentSampling: SamplingConfig? = null
    // Tracks whether draft attachment has already been attempted for the current session so the
    // ~150 MB drafter is attached once before first prefill and stays attached across sampling updates.
    private var draftAttemptedForSession: Boolean = false

    private val currentCancelFlag = AtomicReference<AtomicBoolean?>(null)
    private val closed = AtomicBoolean(false)

    private val _state = MutableStateFlow(EngineState())
    override val state: StateFlow<EngineState> = _state.asStateFlow()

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

    /**
     * Loads an `.aegon` model onto the requested backend, replacing any previously loaded
     * model cleanly. Returns the resolved active [Backend] (for example, `AUTO` resolves to
     * `HEXAGON`, `VULKAN`, or `CPU`; `HYBRID` runs Vulkan GPU prefill + Hexagon NPU decode and
     * requires the extracted DSP skeleton).
     */
    override suspend fun load(
        path: String,
        backend: Backend,
        contextLen: Int,
        speculative: Boolean,
        numThreads: Int,
    ): Backend {
        check(!closed.get()) { "AegonEngine has been closed" }
        val normalizedCtx = contextLen.coerceAtLeast(256)
        cancel()

        return withContext(dispatcher) {
            check(!closed.get()) { "AegonEngine has been closed" }
            releaseNativeLocked()

            val modelFile = File(path)
            if (!modelFile.isFile) {
                throw FileNotFoundException("Model file not found: $path")
            }

            val dspDir = dspExtractor(backend)
            val vkCachePath = File(cacheDirProvider(), VK_CACHE_FILENAME).absolutePath
            val specMode = speculativeMode(speculative)

            var newEngine = 0L
            var newModel = 0L
            var newSession = 0L
            try {
                var effectiveCtx = normalizedCtx
                newEngine = native.createEngine(
                    backend = backend.nativeCode,
                    numThreads = numThreads,
                    dspLibDir = dspDir?.absolutePath,
                    vkCachePath = vkCachePath,
                    maxContextLen = effectiveCtx,
                    speculativeMode = specMode,
                )
                if (backend == Backend.HEXAGON || backend == Backend.HYBRID) {
                    val modelLimit = native.modelMaxContext(newEngine, modelFile.absolutePath)
                    if (modelLimit > 0 && modelLimit < effectiveCtx) {
                        effectiveCtx = modelLimit
                        val oldEngine = newEngine
                        newEngine = 0L
                        native.destroyEngine(oldEngine)
                        newEngine = native.createEngine(
                            backend = backend.nativeCode,
                            numThreads = numThreads,
                            dspLibDir = dspDir?.absolutePath,
                            vkCachePath = vkCachePath,
                            maxContextLen = effectiveCtx,
                            speculativeMode = specMode,
                        )
                    }
                }
                newModel = native.loadModel(newEngine, modelFile.absolutePath)

                val initialSampling = SamplingConfig(
                    temperature = DEFAULT_TEMPERATURE,
                    topP = DEFAULT_TOP_P,
                    topK = DEFAULT_TOP_K,
                    seed = 0L,
                )
                newSession = native.createSession(
                    modelPtr = newModel,
                    maxContextLen = effectiveCtx,
                    temperature = initialSampling.temperature,
                    topP = initialSampling.topP,
                    topK = initialSampling.topK,
                    seed = initialSampling.seed,
                    speculativeMode = specMode,
                )

                val stats = native.getStats(newSession)
                val resolvedBackend = Backend.fromNativeCode(stats.activeBackend)
                val modelHasVision = native.modelHasVision(newModel)
                val actualContextLen = native.sessionMaxContext(newSession)
                    .takeIf { it > 0 }
                    ?: effectiveCtx

                enginePtr = newEngine
                modelPtr = newModel
                sessionPtr.set(newSession)
                currentSampling = initialSampling
                draftAttemptedForSession = false

                _state.value = EngineState(
                    loadedModelPath = modelFile.absolutePath,
                    requestedBackend = backend,
                    activeBackend = resolvedBackend,
                    contextLen = actualContextLen,
                    requestedContextLen = normalizedCtx,
                    speculative = speculative,
                    isGenerating = false,
                    hasVision = modelHasVision,
                )
                resolvedBackend
            } catch (t: Throwable) {
                if (newSession != 0L) runCatching { native.destroySession(newSession) }
                if (newModel != 0L) runCatching { native.freeModel(newModel) }
                if (newEngine != 0L) runCatching { native.destroyEngine(newEngine) }
                _state.value = EngineState()
                throw t
            }
        }
    }

    /**
     * Streams generated tokens for [prompt] as a cold [Flow] of [GenerationEvent].
     *
     * Calling [cancel] or cancelling the collecting coroutine cooperatively stops native decoding
     * on the next token boundary.
     */
    override fun generate(
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        images: List<ImagePixels>,
    ): Flow<GenerationEvent> = channelFlow {
        if (closed.get()) {
            trySend(GenerationEvent.Error("Engine has been closed"))
            return@channelFlow
        }

        val runCancel = AtomicBoolean(false)
        // Stop any in-flight generation before queueing this turn on the inference thread.
        currentCancelFlag.getAndSet(runCancel)?.set(true)
        val existingSession = sessionPtr.get()
        if (existingSession != 0L) {
            native.cancelGeneration(existingSession)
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
                                )
                            )
                        )
                    }
                    return@launch
                }

                val sess = ensureSessionForSamplingLocked(
                    SamplingConfig(
                        temperature = temperature,
                        topP = topP,
                        topK = topK,
                        seed = seed,
                    )
                )
                if (sess == 0L) {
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
                        sessionPtr = sess,
                        promptUtf8 = promptBytes,
                        maxNewTokens = maxNew,
                        callback = callback,
                    )
                } else {
                    native.generateMultimodal(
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
                val s = sessionPtr.get()
                if (s != 0L) {
                    native.cancelGeneration(s)
                }
            }
        }
    }.buffer(Channel.UNLIMITED)

    /**
     * Requests cooperative cancellation of any active generation immediately from any thread.
     */
    override fun cancel() {
        currentCancelFlag.get()?.set(true)
        val s = sessionPtr.get()
        if (s != 0L) {
            native.cancelGeneration(s)
        }
    }

    /**
     * Resets the active KV cache and session state (e.g., when starting a new chat).
     */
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

    /**
     * Tokenizes [text] using the currently loaded model's tokenizer.
     */
    override suspend fun tokenize(text: String, addBos: Boolean): IntArray {
        check(!closed.get()) { "AegonEngine has been closed" }
        return withContext(dispatcher) {
            val m = modelPtr
            check(m != 0L) { "No model loaded" }
            native.tokenize(m, text.toByteArray(Charsets.UTF_8), addBos)
        }
    }

    /**
     * Frees the active session, model, and engine native handles while keeping this [AegonEngine]
     * instance usable for subsequent [load] calls (e.g., on model switch or backgrounding).
     */
    override suspend fun release() {
        if (closed.get()) return
        cancel()
        withContext(dispatcher) {
            releaseNativeLocked()
        }
    }

    /**
     * Permanently releases all native resources and shuts down the dedicated inference thread.
     */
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

    private fun ensureSessionForSamplingLocked(desired: SamplingConfig): Long {
        val m = modelPtr
        if (m == 0L) return 0L

        val existing = sessionPtr.get()
        if (existing != 0L) {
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

        val currentState = _state.value
        val created = native.createSession(
            modelPtr = m,
            maxContextLen = currentState.contextLen,
            temperature = desired.temperature,
            topP = desired.topP,
            topK = desired.topK,
            seed = desired.seed,
            speculativeMode = speculativeMode(currentState.speculative),
        )
        val actualContextLen = native.sessionMaxContext(created)
        if (actualContextLen > 0 && actualContextLen != currentState.contextLen) {
            _state.value = currentState.copy(contextLen = actualContextLen)
        }
        sessionPtr.set(created)
        currentSampling = desired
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
        if (modelPtr != 0L) {
            val m = modelPtr
            modelPtr = 0L
            runCatching { native.freeModel(m) }
        }
        if (enginePtr != 0L) {
            val e = enginePtr
            enginePtr = 0L
            runCatching { native.destroyEngine(e) }
        }
        currentSampling = null
        _state.value = EngineState()
    }

    private fun updateGenerating(generating: Boolean) {
        _state.value = _state.value.copy(isGenerating = generating)
    }
}
