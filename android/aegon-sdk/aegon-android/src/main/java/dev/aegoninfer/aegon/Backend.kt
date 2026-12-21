package dev.aegoninfer.aegon

/**
 * Execution backend for Aegon inference.
 *
 * Maps 1:1 to `aegon_backend_t` in `include/aegon.h`.
 */
public enum class Backend(
    /** Underlying native `aegon_backend_t` integer value. */
    public val nativeCode: Int,
) {
    /** Automatically select the fastest available backend (Hexagon NPU, then Vulkan GPU, then CPU). */
    AUTO(0),

    /** Run inference on ARM CPU threads. */
    CPU(1),

    /** Run inference on the Qualcomm Hexagon v75 NPU (HVX + UDMA). */
    HEXAGON(2),

    /** Run inference on the mobile GPU via Vulkan Compute shaders. */
    VULKAN(3),

    /** Run Vulkan GPU prefill paired with Hexagon v75 NPU decode. */
    HYBRID(4),
    ;

    public companion object {
        /**
         * Resolves a native `aegon_backend_t` code to its [Backend] enum entry,
         * or returns `null` if [code] is unrecognized.
         */
        @JvmStatic
        public fun fromNativeCodeOrNull(code: Int): Backend? =
            entries.firstOrNull { it.nativeCode == code }

        /**
         * Resolves a native `aegon_backend_t` code to its [Backend] enum entry.
         *
         * @throws IllegalArgumentException if [code] does not match a known backend.
         */
        @JvmStatic
        public fun fromNativeCode(code: Int): Backend =
            fromNativeCodeOrNull(code)
                ?: throw IllegalArgumentException("Unknown aegon_backend_t code: $code")
    }
}
