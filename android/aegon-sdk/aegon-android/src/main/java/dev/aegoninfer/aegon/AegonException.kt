package dev.aegoninfer.aegon

/**
 * Exception thrown when a native Aegon C ABI call returns a non-OK [AegonStatus].
 *
 * The [message] carries the diagnostic text reported by `aegon_last_error()`.
 *
 * Specific recoverable statuses map to typed subclasses:
 * - [AegonStatus.ERR_CANCELLED] -> [AegonCancelledException]
 * - [AegonStatus.ERR_CONTEXT_FULL] -> [AegonContextFullException]
 */
public open class AegonException(
    /** Typed native status code returned by `libaegon.so`. */
    public val status: AegonStatus,
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause) {
    public companion object {
        /**
         * Constructs the most specific [AegonException] subclass for [status].
         */
        @JvmStatic
        public fun fromStatus(status: AegonStatus, message: String): AegonException =
            when (status) {
                AegonStatus.ERR_CANCELLED -> AegonCancelledException(message)
                AegonStatus.ERR_CONTEXT_FULL -> AegonContextFullException(message)
                else -> AegonException(status, message)
            }

        /**
         * Constructs an [AegonException] from a raw native `aegon_status_t` integer code.
         *
         * Invoked directly from `libaegon_jni.so`. Unknown codes map to [AegonStatus.ERR_BACKEND].
         */
        @JvmStatic
        public fun fromNativeCode(statusCode: Int, message: String): AegonException {
            val status = AegonStatus.fromNativeCodeOrNull(statusCode) ?: AegonStatus.ERR_BACKEND
            return fromStatus(status, message)
        }
    }
}

/**
 * Thrown when a native Aegon operation is cancelled cooperatively (for example, when an
 * [AegonPackProgressCallback] returns `true`).
 */
public class AegonCancelledException(
    message: String,
) : AegonException(AegonStatus.ERR_CANCELLED, message)

/**
 * Thrown when a session exceeds its configured maximum context length (`AEGON_ERR_CONTEXT_FULL`).
 * Call [AegonSession.reset] before starting a new prompt.
 */
public class AegonContextFullException(
    message: String,
) : AegonException(AegonStatus.ERR_CONTEXT_FULL, message)
