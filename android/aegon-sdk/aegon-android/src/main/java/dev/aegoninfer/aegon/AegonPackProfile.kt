package dev.aegoninfer.aegon

/**
 * Quantization profile used when packing a model into the `.aegon` v1 archive format.
 *
 * Maps 1:1 to `aegon_pack_profile_t` in `include/aegon.h`.
 */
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
        /**
         * Resolves a native `aegon_pack_profile_t` code to its [AegonPackProfile] entry,
         * or returns `null` if [code] is unrecognized.
         */
        @JvmStatic
        public fun fromNativeCodeOrNull(code: Int): AegonPackProfile? =
            entries.firstOrNull { it.nativeCode == code }

        /**
         * Resolves a native `aegon_pack_profile_t` code to its [AegonPackProfile] entry.
         *
         * @throws IllegalArgumentException if [code] does not match a known pack profile.
         */
        @JvmStatic
        public fun fromNativeCode(code: Int): AegonPackProfile =
            fromNativeCodeOrNull(code)
                ?: throw IllegalArgumentException("Unknown aegon_pack_profile_t code: $code")
    }
}
