package dev.aegoninfer.aegon

/**
 * Native status codes returned by the Aegon C ABI.
 *
 * Maps 1:1 to `aegon_status_t` in `include/aegon.h`.
 */
public enum class AegonStatus(
    /** Underlying native `aegon_status_t` integer value. */
    public val nativeCode: Int,
) {
    /** Operation succeeded. */
    OK(0),

    /** One or more arguments were null, out of range, or invalid for the current state. */
    ERR_INVALID_ARG(-1),

    /** Filesystem or I/O error while reading a model or writing an output file. */
    ERR_IO(-2),

    /** Model file format, header, metadata, or tensor layout is invalid or unsupported. */
    ERR_FORMAT(-3),

    /** Hardware backend initialization, dispatch, or runtime failure. */
    ERR_BACKEND(-4),

    /** Memory allocation failed. */
    ERR_OOM(-5),

    /** Session KV cache reached its configured maximum context length. */
    ERR_CONTEXT_FULL(-6),

    /** Operation was cancelled cooperatively by the caller's callback. */
    ERR_CANCELLED(-7),
    ;

    public companion object {
        /**
         * Resolves a native `aegon_status_t` code to its [AegonStatus] entry,
         * or returns `null` if [code] is unrecognized.
         */
        @JvmStatic
        public fun fromNativeCodeOrNull(code: Int): AegonStatus? =
            entries.firstOrNull { it.nativeCode == code }

        /**
         * Resolves a native `aegon_status_t` code to its [AegonStatus] entry.
         *
         * @throws IllegalArgumentException if [code] does not match a known status code.
         */
        @JvmStatic
        public fun fromNativeCode(code: Int): AegonStatus =
            fromNativeCodeOrNull(code)
                ?: throw IllegalArgumentException("Unknown aegon_status_t code: $code")
    }
}
