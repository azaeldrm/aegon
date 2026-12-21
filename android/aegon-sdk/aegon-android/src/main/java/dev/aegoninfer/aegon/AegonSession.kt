package dev.aegoninfer.aegon

import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Stateful inference session (`aegon_session_t`) holding a KV cache, sampling state, and
 * optional speculative decoding drafter.
 *
 * Inference methods ([prefill], [prefillMultimodal], [decodeStep], [generate], [generateWithImages],
 * [reset], [setDraftModel]) are synchronous and should be invoked from a single background worker
 * thread at a time. [cancel] is explicitly thread-safe and may be called from any thread to stop
 * an active [generate] or [generateWithImages] call on the next token boundary.
 */
public class AegonSession internal constructor(
    sessionPtr: Long,
    /** Immutable options used to create this session. */
    public val options: AegonSessionOptions,
    internal val native: AegonNativeBridge,
) : Closeable {
    private val handle = AtomicLong(sessionPtr)
    private val activeCancelFlag = AtomicReference<AtomicBoolean?>(null)

    /** Returns `true` after [close] has been called. */
    public val isClosed: Boolean
        get() = handle.get() == 0L

    internal fun requireHandle(): Long {
        val ptr = handle.get()
        check(ptr != 0L) { "AegonSession is closed" }
        return ptr
    }

    /**
     * Clears the KV cache and resets session performance, speculative, and vision counters.
     *
     * @throws IllegalStateException if this session has been closed.
     */
    public fun reset() {
        native.resetSession(requireHandle())
    }

    /**
     * Attaches a native MTP / draft model directory (for example Gemma 4 Assistant or Qwen3.5 MTP)
     * to accelerate decoding, or passes `null` / blank string to detach an existing draft model.
     *
     * Must be called before prefill or immediately after [reset].
     *
     * @param draftModelDir Directory containing the draft model files, or `null` to detach.
     * @throws AegonException if `aegon_session_set_draft_model` returns an error status.
     * @throws IllegalStateException if this session has been closed.
     */
    public fun setDraftModel(draftModelDir: String?) {
        val normalized = draftModelDir?.takeIf { it.isNotEmpty() }
        native.setDraftModel(requireHandle(), normalized)
    }

    /**
     * Prefills [tokens] into the session KV cache.
     *
     * @param tokens Token IDs obtained from [AegonModel.tokenize].
     * @throws AegonContextFullException if the tokens exceed the session's maximum context length.
     * @throws AegonException on any other native error.
     * @throws IllegalStateException if this session has been closed.
     */
    public fun prefill(tokens: IntArray) {
        native.prefill(requireHandle(), tokens)
    }

    /**
     * Tokenizes and prefills a multimodal [prompt] containing [AEGON_IMAGE_MARKER] placeholders
     * together with [images].
     *
     * The number of [AEGON_IMAGE_MARKER] occurrences in [prompt] must equal `images.size`.
     *
     * @param prompt Prompt text containing one [AEGON_IMAGE_MARKER] per image in order.
     * @param images Decoded RGB images (may be empty for a text-only prefill).
     * @throws AegonContextFullException if the prompt + image tokens exceed the context length.
     * @throws AegonException if the model has no vision encoder or any native error occurs.
     * @throws IllegalStateException if this session has been closed.
     */
    public fun prefillMultimodal(prompt: String, images: List<AegonImage>) {
        val ptr = requireHandle()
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

    /**
     * Decodes a single next token from the current session state.
     *
     * @return The sampled next vocabulary token ID.
     * @throws AegonContextFullException if the KV cache is full.
     * @throws AegonException on any other native error.
     * @throws IllegalStateException if this session has been closed.
     */
    public fun decodeStep(): Int = native.decodeStep(requireHandle())

    /**
     * Prefills [prompt] and streams up to [maxNewTokens] generated tokens to [callback].
     *
     * Multibyte UTF-8 characters split across tokens are automatically assembled before invoking
     * [callback]. Returning `true` from [callback] or calling [cancel] from another thread stops
     * generation cooperatively on the next token boundary.
     *
     * @param prompt Prompt text to prefill.
     * @param maxNewTokens Maximum number of new tokens to decode (must be `>= 0`).
     * @param callback Token listener receiving decoded UTF-8 pieces.
     * @return `true` if generation stopped early via [callback] or [cancel], `false` if it
     *   finished naturally (EOS or [maxNewTokens] reached).
     * @throws AegonContextFullException if the context limit is reached.
     * @throws AegonException on any other native error.
     * @throws IllegalStateException if this session has been closed.
     */
    public fun generate(
        prompt: String,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ): Boolean {
        require(maxNewTokens >= 0) { "maxNewTokens must be >= 0, got $maxNewTokens" }
        val ptr = requireHandle()
        return runStreaming(callback) { rawCb ->
            native.generate(
                sessionPtr = ptr,
                promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                maxNewTokens = maxNewTokens,
                callback = rawCb,
            )
        }
    }

    /**
     * Prefills a multimodal [prompt] with [images] and streams up to [maxNewTokens] generated
     * tokens to [callback].
     *
     * Place one [AEGON_IMAGE_MARKER] in [prompt] for each entry in [images], in order.
     * [images] may be empty for text-only generation.
     *
     * @param prompt Prompt text containing [AEGON_IMAGE_MARKER] placeholders matching [images].
     * @param images Decoded RGB images (may be empty).
     * @param maxNewTokens Maximum number of new tokens to decode (must be `>= 0`).
     * @param callback Token listener receiving decoded UTF-8 pieces.
     * @return `true` if generation stopped early via [callback] or [cancel], `false` otherwise.
     * @throws AegonContextFullException if the context limit is reached.
     * @throws AegonException if the model has no vision encoder or any native error occurs.
     * @throws IllegalStateException if this session has been closed.
     */
    public fun generateWithImages(
        prompt: String,
        images: List<AegonImage>,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ): Boolean {
        require(maxNewTokens >= 0) { "maxNewTokens must be >= 0, got $maxNewTokens" }
        val ptr = requireHandle()
        return runStreaming(callback) { rawCb ->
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

    /**
     * Thread-safe cooperative cancellation for an in-flight [generate] or [generateWithImages] call.
     *
     * Safe to invoke from any thread (for example the UI thread) even if no generation is active
     * or after [close] has been called.
     */
    public fun cancel() {
        activeCancelFlag.get()?.set(true)
        val ptr = handle.get()
        if (ptr != 0L) {
            native.cancelGeneration(ptr)
        }
    }

    /**
     * Returns cumulative prefill and decode statistics for this session (`aegon_session_get_stats`).
     *
     * @throws AegonException if the native call fails.
     * @throws IllegalStateException if this session has been closed.
     */
    public fun getStats(): AegonStats = native.getStats(requireHandle()).toPublic()

    /**
     * Returns cumulative speculative decoding statistics (`aegon_session_get_spec_stats`).
     *
     * @throws AegonException if the native call fails.
     * @throws IllegalStateException if this session has been closed.
     */
    public fun getSpecStats(): AegonSpecStats = native.getSpecStats(requireHandle()).toPublic()

    /**
     * Returns cumulative vision encoder statistics (`aegon_session_get_vision_stats`).
     *
     * @throws AegonException if the native call fails.
     * @throws IllegalStateException if this session has been closed.
     */
    public fun getVisionStats(): AegonVisionStats = native.getVisionStats(requireHandle()).toPublic()

    /**
     * Signals cancellation and destroys the underlying `aegon_session_t` handle.
     * Safe to call multiple times.
     */
    override fun close() {
        activeCancelFlag.get()?.set(true)
        val ptr = handle.getAndSet(0L)
        if (ptr != 0L) {
            native.cancelGeneration(ptr)
            native.destroySession(ptr)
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
        /**
         * Creates a new [AegonSession] for [model].
         *
         * @param model Open [AegonModel] instance.
         * @param options Session context length and sampling options.
         * @throws AegonException if `aegon_session_create` fails.
         * @throws IllegalStateException if [model] has been closed.
         */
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
            )
            return AegonSession(sessionPtr = ptr, options = options, native = model.native)
        }
    }
}
