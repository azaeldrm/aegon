package dev.aegoninfer.aegon

import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * A loaded on-device model (`aegon_model_t`) bound to an [AegonEngine].
 *
 * Use [tokenize] to inspect token IDs, [hasVision] to check whether an embedded vision encoder
 * is present, and [createSession] (or [AegonSession.create]) to allocate an inference session
 * with a KV cache.
 *
 * Call [close] when done to release model weights and device buffers.
 */
public class AegonModel internal constructor(
    modelPtr: Long,
    /** Filesystem path from which this model was loaded. */
    public val path: String,
    internal val native: AegonNativeBridge,
) : Closeable {
    private val handle = AtomicLong(modelPtr)

    /** Returns `true` after [close] has been called. */
    public val isClosed: Boolean
        get() = handle.get() == 0L

    internal fun requireHandle(): Long {
        val ptr = handle.get()
        check(ptr != 0L) { "AegonModel is closed" }
        return ptr
    }

    /**
     * `true` if this model file contains an embedded vision encoder, `false` for text-only models.
     *
     * Note: Aegon embeds vision encoders directly inside the `.aegon` model archive rather than
     * attaching a separate vision model at runtime (there is no `setVisionModel` call in the C ABI).
     * To create a multimodal `.aegon` archive from GGUF files, pass `visionGgufPath` to
     * [AegonPacker.packFile].
     *
     * @throws IllegalStateException if this model has been closed.
     */
    public val hasVision: Boolean
        get() = native.modelHasVision(requireHandle())

    /**
     * Tokenizes [text] into vocabulary token IDs using this model's tokenizer.
     *
     * @param text UTF-8 text to encode.
     * @param addBos Whether to prepend the model's beginning-of-sequence token (default: `true`).
     * @return Array of vocabulary token IDs.
     * @throws AegonException if `aegon_tokenize` fails.
     * @throws IllegalStateException if this model has been closed.
     */
    @JvmOverloads
    public fun tokenize(text: String, addBos: Boolean = true): IntArray =
        native.tokenize(requireHandle(), text.toByteArray(Charsets.UTF_8), addBos)

    /**
     * Creates a new [AegonSession] with its own KV cache and sampling configuration.
     *
     * @param options Session context length and sampling options.
     * @throws AegonException if `aegon_session_create` fails.
     * @throws IllegalStateException if this model has been closed.
     */
    @JvmOverloads
    public fun createSession(options: AegonSessionOptions = AegonSessionOptions()): AegonSession =
        AegonSession.create(this, options)

    /**
     * Frees the underlying `aegon_model_t` handle. Safe to call multiple times.
     *
     * Close all [AegonSession] instances created from this model before closing the model.
     */
    override fun close() {
        val ptr = handle.getAndSet(0L)
        if (ptr != 0L) {
            native.freeModel(ptr)
        }
    }

    public companion object {
        /**
         * Loads a `.aegon` or `.gguf` model file on [engine].
         *
         * @param engine Open [AegonEngine] instance.
         * @param path Filesystem path to the model file.
         * @throws IllegalArgumentException if [path] is blank.
         * @throws AegonException if `aegon_model_load` fails.
         * @throws IllegalStateException if [engine] has been closed.
         */
        @JvmStatic
        public fun load(engine: AegonEngine, path: String): AegonModel {
            require(path.isNotBlank()) { "Model path must not be blank" }
            val ptr = engine.native.loadModel(engine.requireHandle(), path)
            return AegonModel(modelPtr = ptr, path = path, native = engine.native)
        }

        /**
         * Loads a `.aegon` or `.gguf` model [file] on [engine].
         */
        @JvmStatic
        public fun load(engine: AegonEngine, file: File): AegonModel = load(engine, file.absolutePath)
    }
}
