package dev.aegoninfer.aegon

/** Diagnostic log severity level. */
public enum class LogLevel(
    /** Underlying native `aegon_log_level` integer value. */
    public val nativeValue: Int,
) {
    /** Informational diagnostic message. */
    INFO(0),

    /** Warning diagnostic message. */
    WARN(1),
    ;

    public companion object {
        /** Returns the [LogLevel] for [value], or `null` if unrecognized. */
        @JvmStatic
        public fun fromNativeValueOrNull(value: Int): LogLevel? =
            entries.firstOrNull { it.nativeValue == value }
    }
}

/** Process-wide diagnostic log listener; never receives prompts or output text. */
public fun interface LogListener {
    /** Receives a single diagnostic log [message] at [level]. */
    public fun onLog(level: LogLevel, message: String)
}
