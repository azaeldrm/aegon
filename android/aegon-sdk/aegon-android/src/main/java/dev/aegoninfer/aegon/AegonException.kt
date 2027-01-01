package dev.aegoninfer.aegon

/** Thrown when a native Aegon call fails with a non-OK status code. */
public class AegonException(
    /** Contract error category. */
    public val kind: ErrorKind,
    /** Whether retrying the same call later may succeed without app changes. */
    public val retryable: Boolean = kind.isRetryable,
    /** Diagnostic detail string for logs; may be empty. */
    public val detail: String = "",
    cause: Throwable? = null,
) : RuntimeException(if (detail.isEmpty()) kind.name else detail, cause) {
    public companion object {
        /** Constructs an [AegonException] from a native `aegon_status` integer code and [detail]. */
        @JvmStatic
        public fun fromNativeStatus(status: Int, detail: String): AegonException {
            val kind = ErrorKind.fromNativeValueOrNull(status) ?: ErrorKind.INTERNAL
            return AegonException(
                kind = kind,
                retryable = kind.isRetryable,
                detail = detail,
            )
        }
    }
}
