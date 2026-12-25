package dev.aegoninfer.aegon

import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Stateful inference session holding a KV cache, sampler, and optional speculative drafter.
 * Call inference methods sequentially off the main thread; [cancel] and [close] are thread-safe.
 */
public class AegonSession internal constructor(
    sessionPtr: Long,
    /** Immutable options used to create this session. */
    public val options: AegonSessionOptions,
    internal val native: AegonNativeBridge,
) : Closeable {
    private val stateLock = Any()
    private var nativeHandle: Long = sessionPtr

    @Volatile
    private var closed: Boolean = (sessionPtr == 0L)
    private var inFlight: Int = 0
    private val activeCancelFlag = AtomicReference<AtomicBoolean?>(null)

    /** Returns `true` after [close] has been called. */
    public val isClosed: Boolean
        get() = closed

    internal fun requireHandle(): Long = synchronized(stateLock) {
        check(!closed && nativeHandle != 0L) { "AegonSession is closed" }
        nativeHandle
    }

    private inline fun <T> withSessionHandle(block: (Long) -> T): T {
        val ptr = synchronized(stateLock) {
            check(!closed && nativeHandle != 0L) { "AegonSession is closed" }
            inFlight += 1
            nativeHandle
        }
        return try {
            block(ptr)
        } finally {
            releaseInFlight()
        }
    }

    private fun releaseInFlight() {
        val ptrToDestroy = synchronized(stateLock) {
            inFlight -= 1
            if (closed && inFlight == 0 && nativeHandle != 0L) {
                val ptr = nativeHandle
                nativeHandle = 0L
                ptr
            } else {
                0L
            }
        }
        if (ptrToDestroy != 0L) {
            native.destroySession(ptrToDestroy)
        }
    }

    /** Clears the KV cache and resets session counters; throws [IllegalStateException] if closed. */
    public fun reset() {
        withSessionHandle { ptr ->
            native.resetSession(ptr)
        }
    }

    /** Returns the session's effective context length in tokens; throws [IllegalStateException] if closed. */
    public fun maxContext(): Int = withSessionHandle { ptr -> native.sessionMaxContext(ptr) }

    /**
     * Replaces the session sampler without resetting the KV cache or speculative state.
     * @throws IllegalArgumentException on invalid parameters, [AegonException] on error, or [IllegalStateException] if closed.
     */
    @JvmOverloads
    public fun setSampling(
        temperature: Float,
        topP: Float = 0.95f,
        topK: Int = 40,
        seed: Long = 0L,
    ) {
        require(temperature.isFinite() && temperature >= 0.0f) {
            "temperature must be finite and >= 0.0f, got $temperature"
        }
        require(topP.isFinite() && topP >= 0.0f && topP <= 1.0f) {
            "topP must be finite and in [0.0f, 1.0f], got $topP"
        }
        require(topK >= 0) { "topK must be >= 0, got $topK" }
        withSessionHandle { ptr ->
            native.setSampling(ptr, temperature, topP, topK, seed)
        }
    }

    /**
     * Attaches a native MTP draft model directory, or passes `null`/blank to detach.
     * Must be called before prefill or after [reset]. Throws [AegonException] on error.
     */
    public fun setDraftModel(draftModelDir: String?) {
        val normalized = draftModelDir?.takeIf { it.isNotEmpty() }
        withSessionHandle { ptr ->
            native.setDraftModel(ptr, normalized)
        }
    }

    /**
     * Sets the active loop count (`1..max`) and attention cache sharing (`false` = per-loop, `true` = shared).
     * Must be called before prefill or after [reset]; survives [reset]. Throws [AegonException] on error.
     */
    @JvmOverloads
    public fun setLoops(loops: Int, shareAttentionCache: Boolean = false) {
        withSessionHandle { ptr ->
            native.setLoops(ptr, loops, shareAttentionCache)
        }
    }

    /** Returns the active and maximum loop counts (`1` and `1` for models without loops). */
    public fun getLoops(): AegonLoops = withSessionHandle { ptr ->
        val pair = native.getLoops(ptr)
        AegonLoops(loops = pair[0], maxLoops = pair[1])
    }

    /** Prefills [tokens] into the KV cache; throws [AegonContextFullException] or [AegonException]. */
    public fun prefill(tokens: IntArray) {
        withSessionHandle { ptr ->
            native.prefill(ptr, tokens)
        }
    }

    /**
     * Tokenizes and prefills [prompt] with [images]; [AEGON_IMAGE_MARKER] count must equal `images.size`.
     * @throws AegonContextFullException if context is exceeded, or [AegonException] on native error.
     */
    public fun prefillMultimodal(prompt: String, images: List<AegonImage>) {
        withSessionHandle { ptr ->
            native.prefillMultimodal(
                sessionPtr = ptr,
                promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                imagesRgb = Array(images.size) { images[it].rgb },
                widths = IntArray(images.size) { images[it].width },
                heights = IntArray(images.size) { images[it].height },
                strides = IntArray(images.size) { images[it].stride },
                maxTokensPerImage = IntArray(images.size) { images[it].maxTokens },
            )
        }
    }

    /** Decodes and returns the next vocabulary token ID; throws [AegonContextFullException] or [AegonException]. */
    public fun decodeStep(): Int = withSessionHandle { ptr -> native.decodeStep(ptr) }

    /**
     * Prefills [prompt] and streams up to [maxNewTokens] tokens to [callback].
     * @return `true` if stopped early via [callback] or [cancel], `false` on EOS or token limit.
     * @throws AegonContextFullException if context is exceeded, or [AegonException] on native error.
     */
    public fun generate(
        prompt: String,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ): Boolean {
        require(maxNewTokens >= 0) { "maxNewTokens must be >= 0, got $maxNewTokens" }
        return withSessionHandle { ptr ->
            runStreaming(callback) { rawCb ->
                native.generate(
                    sessionPtr = ptr,
                    promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                    maxNewTokens = maxNewTokens,
                    callback = rawCb,
                )
            }
        }
    }

    /**
     * Prefills multimodal [prompt] with [images] and streams up to [maxNewTokens] tokens to [callback].
     * Marker count must equal `images.size` (`images` may be empty).
     * @return `true` if stopped early via [callback] or [cancel], `false` otherwise.
     */
    public fun generateWithImages(
        prompt: String,
        images: List<AegonImage>,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ): Boolean {
        require(maxNewTokens >= 0) { "maxNewTokens must be >= 0, got $maxNewTokens" }
        return withSessionHandle { ptr ->
            runStreaming(callback) { rawCb ->
                native.generateMultimodal(
                    sessionPtr = ptr,
                    promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                    imagesRgb = Array(images.size) { images[it].rgb },
                    widths = IntArray(images.size) { images[it].width },
                    heights = IntArray(images.size) { images[it].height },
                    strides = IntArray(images.size) { images[it].stride },
                    maxTokensPerImage = IntArray(images.size) { images[it].maxTokens },
                    maxNewTokens = maxNewTokens,
                    callback = rawCb,
                )
            }
        }
    }

    /** Thread-safe cooperative cancellation for an active generation; safe even when idle or closed. */
    public fun cancel() {
        activeCancelFlag.get()?.set(true)
        val ptr = synchronized(stateLock) {
            if (nativeHandle == 0L) return
            inFlight += 1
            nativeHandle
        }
        try {
            native.cancelGeneration(ptr)
        } finally {
            releaseInFlight()
        }
    }

    /** Returns cumulative prefill and decode statistics; throws [AegonException] or [IllegalStateException]. */
    public fun getStats(): AegonStats = withSessionHandle { ptr -> native.getStats(ptr).toPublic() }

    /** Returns cumulative speculative decoding statistics; throws [AegonException] or [IllegalStateException]. */
    public fun getSpecStats(): AegonSpecStats =
        withSessionHandle { ptr -> native.getSpecStats(ptr).toPublic() }

    /** Returns cumulative vision encoder statistics; throws [AegonException] or [IllegalStateException]. */
    public fun getVisionStats(): AegonVisionStats =
        withSessionHandle { ptr -> native.getVisionStats(ptr).toPublic() }

    /** Cancels active work and destroys the session once idle; idempotent and thread-safe. */
    override fun close() {
        activeCancelFlag.get()?.set(true)
        var ptrToCancel = 0L
        var ptrToDestroy = 0L
        synchronized(stateLock) {
            if (closed) return
            closed = true
            val ptr = nativeHandle
            if (ptr == 0L) return
            if (inFlight == 0) {
                nativeHandle = 0L
                ptrToDestroy = ptr
            } else {
                inFlight += 1
                ptrToCancel = ptr
            }
        }
        if (ptrToDestroy != 0L) {
            native.cancelGeneration(ptrToDestroy)
            native.destroySession(ptrToDestroy)
        } else if (ptrToCancel != 0L) {
            try {
                native.cancelGeneration(ptrToCancel)
            } finally {
                releaseInFlight()
            }
        }
    }

    private inline fun runStreaming(
        callback: AegonTokenCallback,
        invokeNative: (RawTokenCallback) -> Boolean,
    ): Boolean {
        val runCancel = AtomicBoolean(false)
        val assembler = Utf8PieceAssembler()
        val previousFlag = activeCancelFlag.getAndSet(runCancel)
        previousFlag?.set(true)
        if (closed) {
            runCancel.set(true)
        }

        try {
            val rawCallback = RawTokenCallback { tokenId, pieceBytes ->
                if (runCancel.get()) {
                    return@RawTokenCallback true
                }
                if (pieceBytes.isEmpty() && !assembler.hasPendingBytes) {
                    val stop = callback.onToken(tokenId, "")
                    if (stop) {
                        runCancel.set(true)
                    }
                    return@RawTokenCallback stop || runCancel.get()
                }
                val piece = assembler.push(pieceBytes)
                if (piece.isNotEmpty()) {
                    val stop = callback.onToken(tokenId, piece)
                    if (stop) {
                        runCancel.set(true)
                    }
                    return@RawTokenCallback stop || runCancel.get()
                }
                runCancel.get()
            }

            val nativeCancelled = invokeNative(rawCallback)
            val cancelled = nativeCancelled || runCancel.get()

            if (!cancelled && assembler.hasPendingBytes) {
                val remainder = assembler.flush()
                if (remainder.isNotEmpty()) {
                    val stop = callback.onToken(-1, remainder)
                    if (stop) {
                        runCancel.set(true)
                        return true
                    }
                }
            }
            return cancelled
        } finally {
            activeCancelFlag.compareAndSet(runCancel, null)
        }
    }

    public companion object {
        /** Creates an [AegonSession] for [model]; throws [AegonException] or [IllegalStateException] if closed. */
        @JvmStatic
        @JvmOverloads
        public fun create(
            model: AegonModel,
            options: AegonSessionOptions = AegonSessionOptions(),
        ): AegonSession {
            val ptr = model.native.createSession(
                modelPtr = model.requireHandle(),
                maxContextLen = options.maxContextLen,
                temperature = options.temperature,
                topP = options.topP,
                topK = options.topK,
                seed = options.seed,
                speculativeMode = options.speculativeMode.nativeCode,
            )
            return AegonSession(sessionPtr = ptr, options = options, native = model.native)
        }
    }
}
