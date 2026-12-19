package dev.aegon.chat.engine

import android.content.Context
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
    val speculative: Boolean = true,
    val isGenerating: Boolean = false,
    val hasVision: Boolean = false,
) {
    val isLoaded: Boolean
        get() = loadedModelPath != null
}

/**
 * Thread-safe Kotlin wrapper around `libaegon.so` + `libaegon_jni.so`.
 *
 * All native handle lifecycle and inference calls are serialized onto one dedicated single-thread
 * dispatcher with an 8 MiB stack. Cooperative cancellation (`cancel()`) is non-blocking and signals
 * both a Kotlin [AtomicBoolean] and the native `std::atomic<bool>` checked inside the token callback.
 */
class AegonEngine(context: Context) : ChatEngine {

    companion object {
        const val DEFAULT_CONTEXT_LEN = 4096
        const val DEFAULT_MAX_TOKENS = 512
        const val DEFAULT_TEMPERATURE = 0.7f
        const val DEFAULT_TOP_P = 0.95f
        const val DEFAULT_TOP_K = 64
        private const val INFERENCE_STACK_SIZE_BYTES = 8L * 1024L * 1024L
        private const val DSP_SEARCH_SUFFIX = ";/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        private const val VK_CACHE_FILENAME = "aegon_vk_pipeline_cache.bin"

        /** Settings the native library reads when a model is loaded. Bench uses the same ones as Chat. */
        internal fun configureNativeEnv(
            context: Context,
            dspDir: File?,
            contextLen: Int,
            speculative: Boolean,
        ) {
            if (dspDir != null) {
                val dspSearchPath = "${dspDir.absolutePath}$DSP_SEARCH_SUFFIX"
                AegonNative.nativeSetEnv("ADSP_LIBRARY_PATH", dspSearchPath, true)
                AegonNative.nativeSetEnv("DSP_LIBRARY_PATH", dspSearchPath, true)
            }
            AegonNative.nativeSetEnv("AEGON_MAX_CTX", contextLen.toString(), true)
            AegonNative.nativeSetEnv("AEGON_SPECULATIVE", if (speculative) "1" else "0", true)

            val vkCacheFile = File(context.cacheDir, VK_CACHE_FILENAME)
            AegonNative.nativeSetEnv("AEGON_VK_CACHE_PATH", vkCacheFile.absolutePath, true)
        }
    }

    private data class SamplingConfig(
        val temperature: Float,
        val topP: Float,
        val topK: Int,
        val seed: Long,
    )

    private val appContext: Context = context.applicationContext ?: context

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
     * Loads a `.gguf` or `.aegon` model onto the requested backend, replacing any previously loaded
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

            val dspDir = if (DspAssets.isRequiredFor(backend)) {
                DspAssets.extract(appContext)
            } else {
                null
            }
            configureNativeEnv(
                context = appContext,
                dspDir = dspDir,
                contextLen = normalizedCtx,
                speculative = speculative,
            )

            var newEngine = 0L
            var newModel = 0L
            var newSession = 0L
            try {
                newEngine = AegonNative.nativeCreateEngine(
                    backend = backend.nativeCode,
                    numThreads = numThreads,
                    dspLibDir = dspDir?.absolutePath,
                )
                newModel = AegonNative.nativeLoadModel(newEngine, modelFile.absolutePath)

                val initialSampling = SamplingConfig(
                    temperature = DEFAULT_TEMPERATURE,
                    topP = DEFAULT_TOP_P,
                    topK = DEFAULT_TOP_K,
                    seed = 0L,
                )
                newSession = AegonNative.nativeCreateSession(
                    modelPtr = newModel,
                    maxContextLen = normalizedCtx,
                    temperature = initialSampling.temperature,
                    topP = initialSampling.topP,
                    topK = initialSampling.topK,
                    seed = initialSampling.seed,
                )

                val stats = AegonNative.nativeGetStats(newSession)
                val resolvedBackend = Backend.fromNativeCode(stats.activeBackend)
                val modelHasVision = AegonNative.nativeModelHasVision(newModel)

                enginePtr = newEngine
                modelPtr = newModel
                sessionPtr.set(newSession)
                currentSampling = initialSampling

                _state.value = EngineState(
                    loadedModelPath = modelFile.absolutePath,
                    requestedBackend = backend,
                    activeBackend = resolvedBackend,
                    contextLen = normalizedCtx,
                    speculative = speculative,
                    isGenerating = false,
                    hasVision = modelHasVision,
                )
                resolvedBackend
            } catch (t: Throwable) {
                if (newSession != 0L) runCatching { AegonNative.nativeDestroySession(newSession) }
                if (newModel != 0L) runCatching { AegonNative.nativeFreeModel(newModel) }
                if (newEngine != 0L) runCatching { AegonNative.nativeDestroyEngine(newEngine) }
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
            AegonNative.nativeCancelGeneration(existingSession)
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

                val statsBefore = AegonNative.nativeGetStats(sess)
                val visionBefore = if (images.isNotEmpty()) {
                    runCatching { AegonNative.nativeGetVisionStats(sess) }.getOrNull()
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
                    AegonNative.nativeGenerate(
                        sessionPtr = sess,
                        promptUtf8 = promptBytes,
                        maxNewTokens = maxNew,
                        callback = callback,
                    )
                } else {
                    AegonNative.nativeGenerateMultimodal(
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

                val statsAfter = AegonNative.nativeGetStats(sess)
                val visionAfter = if (images.isNotEmpty()) {
                    runCatching { AegonNative.nativeGetVisionStats(sess) }.getOrNull()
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
                    ?: runCatching { AegonNative.nativeGetLastError() }.getOrNull()?.takeIf { it.isNotBlank() }
                    ?: t.javaClass.simpleName
                trySend(GenerationEvent.Error(msg))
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
                    AegonNative.nativeCancelGeneration(s)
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
            AegonNative.nativeCancelGeneration(s)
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
                AegonNative.nativeResetSession(s)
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
            AegonNative.nativeTokenize(m, text.toByteArray(Charsets.UTF_8), addBos)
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
        if (existing != 0L && currentSampling == desired) {
            return existing
        }

        if (existing != 0L) {
            sessionPtr.set(0L)
            AegonNative.nativeDestroySession(existing)
        }

        val currentState = _state.value
        AegonNative.nativeSetEnv("AEGON_SPECULATIVE", if (currentState.speculative) "1" else "0", true)
        val created = AegonNative.nativeCreateSession(
            modelPtr = m,
            maxContextLen = currentState.contextLen,
            temperature = desired.temperature,
            topP = desired.topP,
            topK = desired.topK,
            seed = desired.seed,
        )
        sessionPtr.set(created)
        currentSampling = desired
        return created
    }

    private fun releaseNativeLocked() {
        val s = sessionPtr.getAndSet(0L)
        if (s != 0L) {
            runCatching { AegonNative.nativeDestroySession(s) }
        }
        if (modelPtr != 0L) {
            val m = modelPtr
            modelPtr = 0L
            runCatching { AegonNative.nativeFreeModel(m) }
        }
        if (enginePtr != 0L) {
            val e = enginePtr
            enginePtr = 0L
            runCatching { AegonNative.nativeDestroyEngine(e) }
        }
        currentSampling = null
        _state.value = EngineState()
    }

    private fun updateGenerating(generating: Boolean) {
        _state.value = _state.value.copy(isGenerating = generating)
    }
}
