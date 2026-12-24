package dev.aegon.chat.models

import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackProfile
import kotlin.math.ceil

object DeviceFit {
  const val RUNTIME_OVERHEAD_BYTES = 2_000_000_000L
  const val BASE_CONTEXT_TOKENS = 4096
  const val DEFAULT_KV_BYTES_PER_TOKEN = 163_840L
  const val HEXAGON_Q8_KV_MULTIPLIER = 0.53
  const val HYBRID_KV_MULTIPLIER = 1.53
  const val USABLE_RAM_FRACTION = 0.60

  fun kvMultiplier(backend: Backend?, vulkanOnly: Boolean): Double {
    if (backend == null) {
      return if (vulkanOnly) 1.0 else HYBRID_KV_MULTIPLIER
    }
    return when (resolveChatBackend(vulkanOnly, backend)) {
      Backend.HYBRID -> HYBRID_KV_MULTIPLIER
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
    val size = OptimizedSizes.of(preset, profile)
    return fitsInRam(
      modelBytes = size.bytes,
      totalRamBytes = totalRamBytes,
      drafterBytes = preset.drafter?.runtimeBytesForBackend(backend) ?: 0L,
      contextSize = contextSize,
      kvBytesPerToken = preset.kvBytesPerToken,
      backend = backend,
      vulkanOnly = preset.vulkanOnly,
    )
  }

  fun supportsBackend(vulkanOnly: Boolean, backend: Backend): Boolean =
    if (!vulkanOnly) true else backend != Backend.HEXAGON && backend != Backend.HYBRID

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
