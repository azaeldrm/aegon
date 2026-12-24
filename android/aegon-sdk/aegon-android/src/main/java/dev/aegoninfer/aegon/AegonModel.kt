package dev.aegoninfer.aegon

import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/** Loaded on-device model bound to an [AegonEngine]. Call [close] when finished. */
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

    /** `true` if this model embeds a vision encoder; throws [IllegalStateException] if closed. */
    public val hasVision: Boolean
        get() = native.modelHasVision(requireHandle())

    /**
     * Tokenizes [text] into vocabulary token IDs.
     * @param addBos Whether to prepend the beginning-of-sequence token.
     * @throws AegonException on failure, or [IllegalStateException] if closed.
     */
    @JvmOverloads
    public fun tokenize(text: String, addBos: Boolean = true): IntArray =
        native.tokenize(requireHandle(), text.toByteArray(Charsets.UTF_8), addBos)

    /** Creates an [AegonSession] with its own KV cache; throws [AegonException] or [IllegalStateException]. */
    @JvmOverloads
    public fun createSession(options: AegonSessionOptions = AegonSessionOptions()): AegonSession =
        AegonSession.create(this, options)

    /** Frees the loaded model; idempotent. Close associated [AegonSession] instances first. */
    override fun close() {
        val ptr = handle.getAndSet(0L)
        if (ptr != 0L) {
            native.freeModel(ptr)
        }
    }

    public companion object {
        /**
         * Loads a `.aegon` or `.gguf` model from [path] on [engine].
         * @throws AegonException on load failure, [IllegalArgumentException] if blank, or [IllegalStateException] if closed.
         */
        @JvmStatic
        public fun load(engine: AegonEngine, path: String): AegonModel {
            require(path.isNotBlank()) { "Model path must not be blank" }
            val ptr = engine.native.loadModel(engine.requireHandle(), path)
            return AegonModel(modelPtr = ptr, path = path, native = engine.native)
        }

        /** Loads a `.aegon` or `.gguf` model [file] on [engine]. */
        @JvmStatic
        public fun load(engine: AegonEngine, file: File): AegonModel = load(engine, file.absolutePath)
    }
}
