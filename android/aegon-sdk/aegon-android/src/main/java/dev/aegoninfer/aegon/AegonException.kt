package dev.aegoninfer.aegon

/**
 * Thrown when a native Aegon call returns a non-OK [AegonStatus], with details in [message].
 * Recoverable codes map to [AegonCancelledException] and [AegonContextFullException].
 */
public open class AegonException(
    /** Status code returned by the engine. */
    public val status: AegonStatus,
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause) {
    public companion object {
        /** Constructs the most specific [AegonException] subclass for [status]. */
        @JvmStatic
        public fun fromStatus(status: AegonStatus, message: String): AegonException =
            when (status) {
                AegonStatus.ERR_CANCELLED -> AegonCancelledException(message)
                AegonStatus.ERR_CONTEXT_FULL -> AegonContextFullException(message)
                else -> AegonException(status, message)
            }

        /** Constructs an [AegonException] from a native status code (unknown codes map to [AegonStatus.ERR_BACKEND]). */
        @JvmStatic
        public fun fromNativeCode(statusCode: Int, message: String): AegonException {
            val status = AegonStatus.fromNativeCodeOrNull(statusCode) ?: AegonStatus.ERR_BACKEND
            return fromStatus(status, message)
        }
    }
}

/** Thrown when an operation is cancelled cooperatively by a callback. */
public class AegonCancelledException @JvmOverloads constructor(
    message: String,
    cause: Throwable? = null,
) : AegonException(AegonStatus.ERR_CANCELLED, message, cause)

/** Thrown when a session exceeds its context length; call [AegonSession.reset] before retrying. */
public class AegonContextFullException(
    message: String,
) : AegonException(AegonStatus.ERR_CONTEXT_FULL, message)
