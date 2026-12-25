package dev.aegoninfer.aegon

/** Memory trim severity levels passed to [AegonEngine.trimMemory]. */
public enum class AegonTrimLevel(
    /** Underlying native `AEGON_TRIM_LEVEL_*` integer value. */
    public val nativeCode: Int,
) {
    /** Shrink reclaimable RAM if below reserve (Android `TRIM_MEMORY_RUNNING_MODERATE`). */
    MODERATE(10),

    /** Shrink reclaimable RAM if needed when UI is hidden (Android `TRIM_MEMORY_UI_HIDDEN`). */
    UI_HIDDEN(20),

    /** Release all reclaimable RAM chunks immediately (Android `TRIM_MEMORY_BACKGROUND`). */
    BACKGROUND(40),

    /** Release all reclaimable RAM chunks immediately (Android `TRIM_MEMORY_COMPLETE`). */
    COMPLETE(80),
    ;

    public companion object {
        /** Returns the [AegonTrimLevel] for [code], or `null` if unrecognized. */
        @JvmStatic
        public fun fromNativeCodeOrNull(code: Int): AegonTrimLevel? =
            entries.firstOrNull { it.nativeCode == code }

        /** Returns the [AegonTrimLevel] for [code]; throws [IllegalArgumentException] if unknown. */
        @JvmStatic
        public fun fromNativeCode(code: Int): AegonTrimLevel =
            fromNativeCodeOrNull(code)
                ?: throw IllegalArgumentException("Unknown AEGON_TRIM_LEVEL_* code: $code")
    }
}
