package dev.aegon.chat.models

import dev.aegon.chat.engine.PackNaming
import dev.aegon.chat.engine.PackProfile

/**
 * Decides whether a model fits in this phone's RAM.
 *
 * Rule: estimated runtime memory = optimized file size + 2.0 GB, and it fits when that is at most
 * 60 % of the phone's total RAM.
 *
 * The weights are memory-mapped, so at worst the whole file is resident. The extra 2.0 GB covers the
 * context cache, the compute buffers and the second copy Hybrid keeps for its GPU half: the highest
 * peak measured in BENCHMARKS.md is Qwen3.5-4B on Hybrid, 3.91 GB for a 1.99 GB file, and every other
 * model stays further below the estimate. The remaining 40 % is left to Android and other apps, which
 * would otherwise push the model out of memory.
 */
object DeviceFit {
  const val RUNTIME_OVERHEAD_BYTES = 2_000_000_000L
  const val USABLE_RAM_FRACTION = 0.60

  fun estimatedRuntimeBytes(optimizedBytes: Long, drafterBytes: Long = 0L): Long =
    optimizedBytes.coerceAtLeast(0L) + drafterBytes.coerceAtLeast(0L) + RUNTIME_OVERHEAD_BYTES

  fun fitsInRam(optimizedBytes: Long, totalRamBytes: Long, drafterBytes: Long = 0L): Boolean =
    estimatedRuntimeBytes(optimizedBytes, drafterBytes) <= totalRamBytes * USABLE_RAM_FRACTION
}

data class OptimizedSize(val bytes: Long, val isMeasured: Boolean) {
  /** "0.91 GB" when measured, "~1.34 GB" when estimated. */
  val label: String
    get() = (if (isMeasured) "" else "~") + ByteFormat.formatModelSize(bytes)
}

/** Size of a catalogue model after optimizing. Measured sizes come from BENCHMARKS.md, the rest are estimates. */
object OptimizedSizes {
  private val measured: Map<Pair<String, PackProfile>, Long> = mapOf(
    (ModelCatalog.QWEN_35_2B.id to PackProfile.Q3_M) to 910_000_000L,
    (ModelCatalog.QWEN_35_2B.id to PackProfile.Q4) to 1_000_000_000L,
    (ModelCatalog.QWEN_35_4B.id to PackProfile.Q3_M) to 1_990_000_000L,
    (ModelCatalog.GEMMA_4_E2B.id to PackProfile.Q3_M) to 2_270_000_000L,
    (ModelCatalog.GEMMA_4_E2B.id to PackProfile.Q4) to 2_430_000_000L,
    (ModelCatalog.GEMMA_4_E4B.id to PackProfile.Q3_M) to 3_560_000_000L,
    (ModelCatalog.GEMMA_4_E4B.id to PackProfile.Q4) to 3_920_000_000L,
    (ModelCatalog.GEMMA_4_E4B.id to PackProfile.Q3_S) to 3_500_000_000L,
  )

  fun of(preset: ModelPreset, profile: PackProfile): OptimizedSize =
    measured[preset.id to profile]?.let { OptimizedSize(it, isMeasured = true) }
      ?: OptimizedSize(PackNaming.estimatePackedBytes(preset.sizeBytes, profile), isMeasured = false)
}
