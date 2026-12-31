package dev.aegon.chat.engine

enum class Backend(
  val nativeCode: Int,
  val displayLabel: String,
  val badgeLabel: String = displayLabel,
) {
  AUTO(AegonNative.ROUTE_AUTO, "Auto"),
  HEXAGON(AegonNative.ROUTE_NPU, "Hexagon NPU"),
  VULKAN(AegonNative.ROUTE_GPU, "Vulkan GPU"),
  CPU(AegonNative.ROUTE_CPU, "CPU");

  val requiresDspSkeleton: Boolean
    get() = this == AUTO || this == HEXAGON

  companion object {
    fun fromNativeCode(code: Int): Backend = when (code) {
      AegonNative.ROUTE_NPU -> HEXAGON
      AegonNative.ROUTE_GPU -> VULKAN
      AegonNative.ROUTE_CPU -> CPU
      else -> AUTO
    }
  }
}
