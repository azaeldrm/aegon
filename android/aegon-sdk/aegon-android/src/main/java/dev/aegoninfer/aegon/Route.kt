package dev.aegoninfer.aegon

/** Hardware execution route for Aegon inference. */
public enum class Route(
    /** Underlying native `aegon_route` integer value. */
    public val nativeValue: Int,
) {
    /** Automatically select the best available route. */
    AUTO(0),

    /** Execute on the Qualcomm Hexagon NPU. */
    NPU(1),

    /** Execute on the mobile GPU via Vulkan Compute shaders. */
    GPU(2),

    /** Execute on CPU threads. */
    CPU(3),
    ;

    public companion object {
        /** Returns the [Route] for [value], or `null` if unrecognized. */
        @JvmStatic
        public fun fromNativeValueOrNull(value: Int): Route? =
            entries.firstOrNull { it.nativeValue == value }

        /** Returns the [Route] for [value]; throws [IllegalArgumentException] if unknown. */
        @JvmStatic
        public fun fromNativeValue(value: Int): Route =
            fromNativeValueOrNull(value)
                ?: throw IllegalArgumentException("Unknown aegon_route value: $value")
    }
}
