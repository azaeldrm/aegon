package dev.aegon.chat.models

import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackNaming
import dev.aegon.chat.engine.PackProfile

/**
 * Decides whether a model fits in this phone's RAM and which backends it supports.
 *
 * Rule: estimated runtime memory = optimized file size + 2.0 GB, and it fits when that is at most
 * 60 % of the phone's total RAM.
 *
 * The weights are memory-mapped, so at worst the whole file is resident. The extra 2.0 GB covers the
 * context cache, the compute buffers and the second copy Hybrid keeps for its GPU half: the highest
 * peak measured in BENCHMARKS.md is Qwen3.5-4B on Hybrid, 3.91 GB for a 1.99 GB file, and Granite
 * 4.2 8B on Vulkan peaks at 4.86 GB for a 4.95 GB file (needs >= 6.1 GB free). The remaining 40 %
 * is left to Android and other apps, which would otherwise push the model out of memory.
 */
object DeviceFit {
  const val RUNTIME_OVERHEAD_BYTES = 2_000_000_000L
  const val USABLE_RAM_FRACTION = 0.60

  fun estimatedRuntimeBytes(optimizedBytes: Long, drafterBytes: Long = 0L): Long =
    optimizedBytes.coerceAtLeast(0L) + drafterBytes.coerceAtLeast(0L) + RUNTIME_OVERHEAD_BYTES

  fun fitsInRam(optimizedBytes: Long, totalRamBytes: Long, drafterBytes: Long = 0L): Boolean =
    estimatedRuntimeBytes(optimizedBytes, drafterBytes) <= totalRamBytes * USABLE_RAM_FRACTION

  fun fitsInRam(preset: ModelPreset, profile: PackProfile, totalRamBytes: Long): Boolean {
    val size = OptimizedSizes.of(preset, profile)
    return fitsInRam(size.bytes, totalRamBytes, drafterBytes = preset.drafter?.expectedBytes ?: 0L)
  }

  /**
   * Returns `false` for Hexagon and Hybrid when [vulkanOnly] is true (e.g. Granite 4.2 8B whose
   * weights exceed the Hexagon 32-bit address window).
   */
  fun supportsBackend(vulkanOnly: Boolean, backend: Backend): Boolean =
    if (!vulkanOnly) true else backend != Backend.HEXAGON && backend != Backend.HYBRID

  /**
   * Resolves the backend Chat should load for a model. For [vulkanOnly] models, routes Hexagon,
   * Hybrid, and Auto directly to Vulkan GPU while still allowing explicit CPU.
   */
  fun resolveChatBackend(vulkanOnly: Boolean, requested: Backend): Backend = when {
    !vulkanOnly -> requested
    requested == Backend.CPU -> Backend.CPU
    else -> Backend.VULKAN
  }
}

data class OptimizedSize(val bytes: Long, val isMeasured: Boolean) {
  /** "0.98 GB" when measured, "~1.34 GB" when estimated. */
  val label: String
    get() = (if (isMeasured) "" else "~") + ByteFormat.formatModelSize(bytes)
}

/**
 * On-device size of a catalog model. For prebuilt `.aegon` presets this is the artifact's actual
 * `.aegon` byte size (using the preset's resolved profile); for custom/GGUF presets it falls back
 * to the packer's size estimate.
 */
object OptimizedSizes {
  fun of(preset: ModelPreset, profile: PackProfile): OptimizedSize {
    val artifact = preset.artifactFor(profile)
    if (artifact != null) {
      return OptimizedSize(
        bytes = artifact.sizeBytes,
        isMeasured = artifact.sha256 != Wave1Artifacts.TODO_SHA,
      )
    }
    if (preset.format == ModelFormat.AEGON) {
      return OptimizedSize(
        bytes = preset.sizeBytes,
        isMeasured = preset.sha256 != Wave1Artifacts.TODO_SHA,
      )
    }
    return OptimizedSize(
      bytes = PackNaming.estimatePackedBytes(preset.sizeBytes, profile),
      isMeasured = false,
    )
  }
}
