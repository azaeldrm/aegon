package dev.aegon.chat.models

import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackProfile
import kotlin.math.ceil

object DeviceFit {
  const val RUNTIME_OVERHEAD_BYTES = 2_000_000_000L
  const val REPORTED_BYTES_PER_GB = 850_000_000L
  const val DENSE_RUNTIME_OVERHEAD_BYTES = 700_000_000L
  const val MOE_ACTIVE_RAM_BYTES = 5_500_000_000L
  const val BASE_CONTEXT_TOKENS = 4096
  const val DEFAULT_KV_BYTES_PER_TOKEN = 163_840L
  const val HEXAGON_Q8_KV_MULTIPLIER = 0.53
  const val USABLE_RAM_FRACTION = 0.60

  val RAM_CLASS_THRESHOLDS: List<Pair<Int, Long>> = listOf(
    6 to 5_620_000_000L,
    8 to 7_620_000_000L,
    12 to 11_620_000_000L,
    16 to 16_100_000_000L,
  )

  fun reportedRamGb(totalRamBytes: Long): Int =
    if (totalRamBytes <= 0L) 0 else (totalRamBytes / REPORTED_BYTES_PER_GB).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()

  fun kvMultiplier(backend: Backend?, vulkanOnly: Boolean): Double {
    if (backend == null) {
      return 1.0
    }
    return when (resolveChatBackend(vulkanOnly, backend)) {
      Backend.HEXAGON -> HEXAGON_Q8_KV_MULTIPLIER
      Backend.VULKAN, Backend.CPU, Backend.AUTO -> 1.0
    }
  }

  fun extraContextBytes(
    contextSize: Int,
    kvBytesPerToken: Long = DEFAULT_KV_BYTES_PER_TOKEN,
    backend: Backend? = null,
    vulkanOnly: Boolean = false,
  ): Long {
    val extraTokens = (contextSize - BASE_CONTEXT_TOKENS).coerceAtLeast(0).toLong()
    if (extraTokens == 0L || kvBytesPerToken <= 0L) return 0L
    val multiplier = kvMultiplier(backend, vulkanOnly)
    return ceil(extraTokens.toDouble() * kvBytesPerToken.toDouble() * multiplier).toLong()
  }

  fun estimatedRuntimeBytes(
    modelBytes: Long,
    drafterBytes: Long = 0L,
    contextSize: Int = BASE_CONTEXT_TOKENS,
    kvBytesPerToken: Long = DEFAULT_KV_BYTES_PER_TOKEN,
    backend: Backend? = null,
    vulkanOnly: Boolean = false,
  ): Long =
    modelBytes.coerceAtLeast(0L) +
      drafterBytes.coerceAtLeast(0L) +
      RUNTIME_OVERHEAD_BYTES +
      extraContextBytes(
        contextSize = contextSize,
        kvBytesPerToken = kvBytesPerToken,
        backend = backend,
        vulkanOnly = vulkanOnly,
      )

  fun fitsInRam(
    modelBytes: Long,
    totalRamBytes: Long,
    drafterBytes: Long = 0L,
    contextSize: Int = BASE_CONTEXT_TOKENS,
    kvBytesPerToken: Long = DEFAULT_KV_BYTES_PER_TOKEN,
    backend: Backend? = null,
    vulkanOnly: Boolean = false,
  ): Boolean =
    estimatedRuntimeBytes(
      modelBytes = modelBytes,
      drafterBytes = drafterBytes,
      contextSize = contextSize,
      kvBytesPerToken = kvBytesPerToken,
      backend = backend,
      vulkanOnly = vulkanOnly,
    ) <= totalRamBytes * USABLE_RAM_FRACTION

  fun fitsInRam(
    preset: ModelPreset,
    profile: PackProfile,
    totalRamBytes: Long,
    contextSize: Int = BASE_CONTEXT_TOKENS,
    backend: Backend? = null,
  ): Boolean {
    if (totalRamBytes <= 0L) return false
    if (reportedRamGb(totalRamBytes) < preset.minRamGb) return false
    val extraContext = extraContextBytes(
      contextSize = contextSize,
      kvBytesPerToken = preset.kvBytesPerToken,
      backend = backend,
      vulkanOnly = preset.vulkanOnly,
    )
    if (preset.isMoE) {
      if (extraContext == 0L) return true
      val activeBytes = preset.activeRamBytes ?: MOE_ACTIVE_RAM_BYTES
      return activeBytes + extraContext <= totalRamBytes * USABLE_RAM_FRACTION
    }
    val size = OptimizedSizes.of(preset, profile)
    val drafterBytes = preset.drafter?.runtimeBytesForBackend(backend) ?: 0L
    val required =
      size.bytes.coerceAtLeast(0L) +
        drafterBytes.coerceAtLeast(0L) +
        DENSE_RUNTIME_OVERHEAD_BYTES +
        extraContext
    return required <= totalRamBytes * USABLE_RAM_FRACTION
  }

  fun maxFittingContext(
    preset: ModelPreset,
    profile: PackProfile,
    totalRamBytes: Long,
    contextSizes: List<Int>,
    backend: Backend? = null,
  ): Int? =
    contextSizes
      .filter { ctx -> fitsInRam(preset, profile, totalRamBytes, ctx, backend) }
      .maxOrNull()

  fun requiredRamLabel(
    preset: ModelPreset,
    profile: PackProfile,
    backend: Backend? = null,
  ): String {
    val minClass = RAM_CLASS_THRESHOLDS.firstOrNull { (_, bytes) ->
      fitsInRam(preset, profile, bytes, BASE_CONTEXT_TOKENS, backend)
    }?.first
    return if (minClass != null) "Needs $minClass GB RAM" else "Needs over 16 GB RAM"
  }

  fun supportsBackend(vulkanOnly: Boolean, backend: Backend): Boolean =
    if (!vulkanOnly) true else backend != Backend.HEXAGON

  fun resolveChatBackend(vulkanOnly: Boolean, requested: Backend): Backend = when {
    !vulkanOnly -> requested
    requested == Backend.CPU -> Backend.CPU
    else -> Backend.VULKAN
  }
}

data class OptimizedSize(val bytes: Long, val isMeasured: Boolean) {
  val label: String
    get() = (if (isMeasured) "" else "~") + ByteFormat.formatModelSize(bytes)
}

object OptimizedSizes {
  fun of(preset: ModelPreset, profile: PackProfile): OptimizedSize {
    val artifact = preset.artifactFor(profile)
    if (artifact != null) {
      return OptimizedSize(
        bytes = artifact.sizeBytes,
        isMeasured = true,
      )
    }
    return OptimizedSize(
      bytes = preset.sizeBytes,
      isMeasured = preset.sha256 != null,
    )
  }
}
