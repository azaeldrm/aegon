package dev.aegoninfer.aegon

/** Quantization profile used when packing a model into an `.aegon` archive. */
public enum class AegonPackProfile(
    /** Underlying native `aegon_pack_profile_t` integer value. */
    public val nativeCode: Int,
) {
    /** 4-bit quantization profile (highest accuracy). */
    Q4(0),

    /** Mixed 3-bit / 4-bit medium quantization profile (recommended balance of quality and size). */
    Q3_M(1),

    /** Compact 3-bit quantization profile (smallest footprint). */
    Q3_S(2),
    ;

    public companion object {
        /** Returns the [AegonPackProfile] for [code], or `null` if unrecognized. */
        @JvmStatic
        public fun fromNativeCodeOrNull(code: Int): AegonPackProfile? =
            entries.firstOrNull { it.nativeCode == code }

        /** Returns the [AegonPackProfile] for [code]; throws [IllegalArgumentException] if unknown. */
        @JvmStatic
        public fun fromNativeCode(code: Int): AegonPackProfile =
            fromNativeCodeOrNull(code)
                ?: throw IllegalArgumentException("Unknown aegon_pack_profile_t code: $code")
    }
}
