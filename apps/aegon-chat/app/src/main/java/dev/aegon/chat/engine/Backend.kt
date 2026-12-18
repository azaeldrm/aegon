package dev.aegon.chat.engine

/**
 * Execution backend supported by `libaegon.so` (maps 1:1 to `aegon_backend_t` in `include/aegon.h`).
 */
enum class Backend(
    val nativeCode: Int,
    val displayLabel: String,
    val badgeLabel: String = displayLabel,
) {
    AUTO(AegonNative.BACKEND_AUTO, "Auto"),
    HYBRID(
        nativeCode = AegonNative.BACKEND_HYBRID,
        displayLabel = "Hybrid (GPU Prefill + NPU Decode)",
        badgeLabel = "Hybrid (GPU+NPU)",
    ),
    HEXAGON(AegonNative.BACKEND_HEXAGON, "Hexagon NPU"),
    VULKAN(AegonNative.BACKEND_VULKAN, "Vulkan GPU"),
    CPU(AegonNative.BACKEND_CPU, "CPU");

    val requiresDspSkeleton: Boolean
        get() = this == AUTO || this == HEXAGON || this == HYBRID

    companion object {
        fun fromNativeCode(code: Int): Backend = when (code) {
            AegonNative.BACKEND_CPU -> CPU
            AegonNative.BACKEND_HEXAGON -> HEXAGON
            AegonNative.BACKEND_VULKAN -> VULKAN
            AegonNative.BACKEND_HYBRID -> HYBRID
            else -> AUTO
        }
    }
}
