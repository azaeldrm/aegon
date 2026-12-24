package dev.aegoninfer.aegon

/** Execution backend for Aegon inference. */
public enum class Backend(
    /** Underlying native `aegon_backend_t` integer value. */
    public val nativeCode: Int,
) {
    /** Automatically select the fastest available backend (Hexagon NPU, then Vulkan GPU, then CPU). */
    AUTO(0),

    /** Run inference on ARM CPU threads. */
    CPU(1),

    /** Run inference on the Qualcomm Hexagon NPU. */
    HEXAGON(2),

    /** Run inference on the mobile GPU via Vulkan Compute shaders. */
    VULKAN(3),

    /** Run Vulkan GPU prefill paired with Hexagon v75 NPU decode. */
    HYBRID(4),
    ;

    public companion object {
        /** Returns the [Backend] for [code], or `null` if unrecognized. */
        @JvmStatic
        public fun fromNativeCodeOrNull(code: Int): Backend? =
            entries.firstOrNull { it.nativeCode == code }

        /** Returns the [Backend] for [code]; throws [IllegalArgumentException] if unknown. */
        @JvmStatic
        public fun fromNativeCode(code: Int): Backend =
            fromNativeCodeOrNull(code)
                ?: throw IllegalArgumentException("Unknown aegon_backend_t code: $code")
    }
}
