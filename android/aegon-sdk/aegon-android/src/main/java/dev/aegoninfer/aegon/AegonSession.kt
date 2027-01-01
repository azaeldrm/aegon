package dev.aegoninfer.aegon

/**
 * Stateful multi-turn inference session attached to an [Aegon] instance.
 * Shares its parent engine's one-job-at-a-time gate, cancel, and hardware yield state.
 */
public class AegonSession internal constructor(
    sessionPtr: Long,
    /** Immutable options used to create this session. */
    public val options: AegonSessionOptions,
    internal val engine: Aegon,
) : AutoCloseable {
    private val stateLock = Any()
    private var nativeHandle: Long = sessionPtr

    @Volatile
    private var closed: Boolean = (sessionPtr == 0L)
    private var inFlight: Int = 0
    private var activeJobId: Long? = null
    private val inFlightDepth = ThreadLocal.withInitial { 0 }

    init {
        if (sessionPtr != 0L) {
            engine.registerSession(this)
        }
    }

    private val native: AegonNativeBridge
        get() = engine.native

    /** Returns `true` after [close] has been called. */
    public val isClosed: Boolean
        get() = closed

    private inline fun <T> withSessionHandle(block: (Long) -> T): T {
        val ptr = synchronized(stateLock) {
            if (closed || nativeHandle == 0L) {
                throw AegonException(ErrorKind.INVALID_USE, false, "AegonSession is closed")
            }
            inFlight += 1
            nativeHandle
        }
        val prevDepth = inFlightDepth.get() ?: 0
        inFlightDepth.set(prevDepth + 1)
        return try {
            block(ptr)
        } finally {
            inFlightDepth.set(prevDepth)
            releaseInFlight()
        }
    }

    private fun releaseInFlight() {
        val ptrToDestroy = synchronized(stateLock) {
            inFlight -= 1
            if (inFlight == 0) {
                (stateLock as Object).notifyAll()
            }
            if (closed && inFlight == 0 && nativeHandle != 0L) {
                val ptr = nativeHandle
                nativeHandle = 0L
                ptr
            } else {
                0L
            }
        }
        if (ptrToDestroy != 0L) {
            native.sessionDestroy(ptrToDestroy)
        }
    }

    /** Clears the KV cache and resets session counters; throws [AegonException] if closed. */
    public fun reset() {
        withSessionHandle { ptr ->
            native.sessionReset(ptr)
        }
    }

    /** Returns the session's effective context length in tokens; throws [AegonException] if closed. */
    public fun maxContext(): Int = withSessionHandle { ptr -> native.sessionMaxContext(ptr) }

    /**
     * Replaces the session sampler without resetting the KV cache or speculative state.
     * @throws IllegalArgumentException on invalid parameters or [AegonException] if closed or failing.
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
            native.sessionSetSampling(ptr, temperature, topP, topK, seed)
        }
    }

    /**
     * Attaches a native MTP draft model directory, or passes `null`/empty to detach.
     * Must be called before prefill or after [reset]. Throws [AegonException] on error.
     */
    public fun setDraftModel(draftModelDir: String?) {
        val normalized = draftModelDir?.takeIf { it.isNotEmpty() }
        withSessionHandle { ptr ->
            native.sessionSetDraftModel(ptr, normalized)
        }
    }

    /**
     * Sets the active loop count and attention cache sharing (`false` = per-loop, `true` = shared).
     * Must be called before prefill or after [reset]; survives [reset]. Throws [AegonException] on error.
     */
    @JvmOverloads
    public fun setLoops(loops: Int, shareAttentionCache: Boolean = false) {
        withSessionHandle { ptr ->
            native.sessionSetLoops(ptr, loops, shareAttentionCache)
        }
    }

    /** Returns the active and maximum loop counts (`1` and `1` for models without loops). */
    public fun getLoops(): AegonLoops = withSessionHandle { ptr ->
        val pair = native.sessionGetLoops(ptr)
        AegonLoops(loops = pair[0], maxLoops = pair[1])
    }

    /** Prefills [tokens] into the KV cache; throws [AegonException] on error or context limit. */
    public fun prefill(tokens: IntArray) {
        withSessionHandle { ptr ->
            native.sessionPrefill(ptr, tokens)
        }
    }

    /**
     * Tokenizes and prefills [prompt] with [images]; [AEGON_IMAGE_MARKER] count must equal `images.size`.
     * @throws AegonException on invalid input, context limit, or native error.
     */
    public fun prefillMultimodal(prompt: String, images: List<AegonImage>) {
        withSessionHandle { ptr ->
            native.sessionPrefillMultimodal(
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

    /** Decodes and returns the next vocabulary token ID; throws [AegonException] on error or context limit. */
    public fun decodeStep(): Int = withSessionHandle { ptr -> native.sessionDecodeStep(ptr) }

    /**
     * Runs a stateful turn for [prompt] (and any `options.images`) and streams pieces to [listener].
     * @throws AegonException on invalid use, busy engine, cancellation, or native errors.
     */
    @JvmOverloads
    public fun generate(
        prompt: String,
        options: GenerateOptions = GenerateOptions(),
        listener: GenerateListener? = null,
    ): GenerateResult {
        Aegon.ensureOffMainThread("AegonSession.generate")
        return withSessionHandle { ptr ->
            val prevJob = synchronized(stateLock) {
                val prev = activeJobId
                activeJobId = options.job
                prev
            }
            try {
                engine.runStreaming(options.job, listener) { rawCb ->
                    native.sessionGenerate(
                        sessionPtr = ptr,
                        promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                        job = options.job,
                        maxNewTokens = options.maxNewTokens,
                        maxContextLen = options.maxContextLen,
                        temperature = options.temperature,
                        topP = options.topP,
                        topK = options.topK,
                        seed = options.seed,
                        speculativeMode = options.speculativeMode.nativeCode,
                        imagesRgb = Array(options.images.size) { options.images[it].rgb },
                        widths = IntArray(options.images.size) { options.images[it].width },
                        heights = IntArray(options.images.size) { options.images[it].height },
                        strides = IntArray(options.images.size) { options.images[it].stride },
                        maxTokensPerImage = IntArray(options.images.size) { options.images[it].maxTokens },
                        callback = rawCb,
                    )
                }
            } finally {
                synchronized(stateLock) {
                    if (activeJobId == options.job) {
                        activeJobId = prevJob
                    }
                }
            }
        }
    }

    /** Thread-safe cooperative cancellation delegated to the parent [Aegon] instance. */
    @JvmOverloads
    public fun cancel(job: Long = Aegon.CURRENT_JOB) {
        engine.cancel(job)
    }

    /** Returns cumulative prefill and decode statistics; throws [AegonException] if closed or failing. */
    public fun getStats(): AegonStats = withSessionHandle { ptr -> native.sessionGetStats(ptr).toPublic() }

    /** Returns cumulative speculative decoding statistics; throws [AegonException] if closed or failing. */
    public fun getSpecStats(): AegonSpecStats =
        withSessionHandle { ptr -> native.sessionGetSpecStats(ptr).toPublic() }

    /** Returns cumulative vision encoder statistics; throws [AegonException] if closed or failing. */
    public fun getVisionStats(): AegonVisionStats =
        withSessionHandle { ptr -> native.sessionGetVisionStats(ptr).toPublic() }

    /** Cancels this session's active job if any, waits for completion, and frees it; idempotent. */
    override fun close() {
        val jobToCancel: Long?
        synchronized(stateLock) {
            if (closed) {
                jobToCancel = null
            } else {
                closed = true
                jobToCancel = activeJobId
            }
        }
        engine.unregisterSession(this)
        if (jobToCancel != null) {
            engine.cancel(jobToCancel)
        }
        val myDepth = inFlightDepth.get() ?: 0
        if (myDepth > 0) {
            return
        }
        var interrupted = false
        val ptrToDestroy = synchronized(stateLock) {
            while (inFlight > 0) {
                try {
                    (stateLock as Object).wait()
                } catch (_: InterruptedException) {
                    interrupted = true
                }
            }
            val ptr = nativeHandle
            nativeHandle = 0L
            ptr
        }
        if (interrupted) {
            Thread.currentThread().interrupt()
        }
        if (ptrToDestroy != 0L) {
            native.sessionDestroy(ptrToDestroy)
        }
    }

    public companion object {
        /** Creates an [AegonSession] attached to [engine]; throws [AegonException] on error. */
        @JvmStatic
        @JvmOverloads
        public fun create(
            engine: Aegon,
            options: AegonSessionOptions = AegonSessionOptions(),
        ): AegonSession {
            val ptr = engine.withEngineHandle { enginePtr ->
                engine.native.sessionCreate(
                    enginePtr = enginePtr,
                    maxContextLen = options.maxContextLen,
                    temperature = options.temperature,
                    topP = options.topP,
                    topK = options.topK,
                    seed = options.seed,
                    speculativeMode = options.speculativeMode.nativeCode,
                )
            }
            return AegonSession(sessionPtr = ptr, options = options, engine = engine)
        }
    }
}
