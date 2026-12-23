package dev.aegon.chat.models

import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackProfile
import kotlin.math.ceil

/**
 * Decides whether a model fits in this phone's RAM and which backends it supports.
 *
 * Rule: estimated runtime memory = model file size + drafter size + 2.0 GB baseline overhead +
 * per-model KV-cache growth above 4096 tokens, and it fits when that is at most 60 % of the phone's
 * total RAM.
 *
 * The weights are memory-mapped, so at worst the whole file is resident. The extra 2.0 GB covers the
 * default 4096-token context cache, compute buffers, and the second copy Hybrid keeps for its GPU
 * half: the highest peak measured in BENCHMARKS.md is Qwen3.5-4B on Hybrid, 3.91 GB for a 1.99 GB
 * file, and Granite 4.2 8B on Vulkan peaks at 4.86 GB for a 4.95 GB file (needs >= 6.1 GB free).
 * Above 4096 tokens, growth uses each preset's FP16 KV bytes/token (`2 * n_kv * head_dim * 2` per
 * non-shared full-attention layer; unknown/imported models default to 163,840 B/tok). Hybrid holds
 * two KV copies (1.0x + Hexagon Q8 ~0.53x = 1.53x); when the backend is unspecified, models that can
 * run Hybrid use 1.53x and `vulkanOnly` models use 1.0x. The remaining 40 % is left to Android and
 * other apps, which would otherwise push the model out of memory.
 */
object DeviceFit {
  const val RUNTIME_OVERHEAD_BYTES = 2_000_000_000L
  const val BASE_CONTEXT_TOKENS = 4096
  /** Fallback FP16 KV bytes/token for unknown or imported models (matches Granite 4.2 8B). */
  const val DEFAULT_KV_BYTES_PER_TOKEN = 163_840L
  /** Hexagon Q8_G32 KV size relative to FP16 (~0.53x). */
  const val HEXAGON_Q8_KV_MULTIPLIER = 0.53
  /** Hybrid holds both a primary KV copy and Hexagon Q8 KV (1.0x + 0.53x). */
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
 * On-device size of a catalog model: returns the prebuilt `.aegon` artifact's exact byte size
 * for the preset's resolved profile.
 */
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
