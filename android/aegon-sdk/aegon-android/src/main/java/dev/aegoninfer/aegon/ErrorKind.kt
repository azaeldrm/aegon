package dev.aegoninfer.aegon

/** Shared error categories corresponding to non-OK `aegon_status` codes. */
public enum class ErrorKind(
    /** Underlying native `aegon_status` integer value. */
    public val nativeValue: Int,
) {
    /** Wrong argument, wrong thread, or closed engine handle. */
    INVALID_USE(1),

    /** Not enough memory to complete the operation. */
    OUT_OF_MEMORY(2),

    /** Model file is missing, damaged, or unsupported. */
    MODEL_INVALID(3),

    /** No usable hardware route succeeded. */
    HARDWARE_FAILED(4),

    /** Another program holds the NPU and no other route may be used. */
    NPU_BUSY(5),

    /** This engine object is already executing a job. */
    ENGINE_BUSY(6),

    /** Operation was ended by `cancel()` or `close()`. */
    CANCELLED(7),

    /** Hardware stopped answering within the expected limit. */
    TIMEOUT(8),

    /** Nothing usable in the supplied input. */
    INPUT(9),

    /** Input exceeds the model context capacity. */
    INPUT_TOO_LONG(10),

    /** App lacks a required permission. */
    PERMISSION(11),

    /** Unexpected internal failure. */
    INTERNAL(12),
    ;

    /** Whether retrying the same call later may succeed without app changes. */
    public val isRetryable: Boolean
        get() = this == NPU_BUSY || this == ENGINE_BUSY

    public companion object {
        /** Returns the [ErrorKind] for [value], or `null` if unrecognized. */
        @JvmStatic
        public fun fromNativeValueOrNull(value: Int): ErrorKind? =
            entries.firstOrNull { it.nativeValue == value }

        /** Returns the [ErrorKind] for [value]; throws [IllegalArgumentException] if unknown. */
        @JvmStatic
        public fun fromNativeValue(value: Int): ErrorKind =
            fromNativeValueOrNull(value)
                ?: throw IllegalArgumentException("Unknown aegon_status value: $value")
    }
}
