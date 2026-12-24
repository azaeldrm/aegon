package dev.aegoninfer.aegon

/** Controls speculative decoding behavior for an [AegonEngine] or [AegonSession]. */
public enum class SpeculativeMode(public val nativeCode: Int) {
    /** Engine: fall back to read-only `AEGON_SPECULATIVE` env (else ON). Session: inherit engine setting. */
    DEFAULT(0),

    /** Explicitly enable speculative decoding. */
    ON(1),

    /** Explicitly disable speculative decoding. */
    OFF(2),
}

/** Configuration options for creating an [AegonEngine]. */
public data class AegonEngineOptions @JvmOverloads constructor(
    /** Preferred hardware execution backend. */
    public val backend: Backend = Backend.AUTO,
    /** CPU worker thread count, or `0` for automatic selection. */
    public val numThreads: Int = 0,
    /** Model-load context cap in tokens, or `0` for default (8192; 4096 for MoE on Hexagon/Hybrid). */
    public val maxContextLen: Int = 0,
    /** Engine-level speculative decoding mode. */
    public val speculativeMode: SpeculativeMode = SpeculativeMode.DEFAULT,
    /** Optional Vulkan pipeline cache file path (`null` uses app cache directory). */
    public val vkCachePath: String? = null,
) {
    init {
        require(numThreads >= 0) { "numThreads must be >= 0, got $numThreads" }
        require(maxContextLen >= 0) { "maxContextLen must be >= 0, got $maxContextLen" }
    }
}

/** Sampling and context configuration for an [AegonSession]. */
public data class AegonSessionOptions @JvmOverloads constructor(
    /** Maximum KV-cache context length in tokens, or `0` for default (2048). */
    public val maxContextLen: Int = 0,
    /** Sampling temperature (`0.0f` selects greedy decoding). */
    public val temperature: Float = 0.0f,
    /** Nucleus sampling cumulative probability threshold in `[0.0f, 1.0f]`. */
    public val topP: Float = 0.95f,
    /** Top-k sampling limit (`0` disables top-k filtering). */
    public val topK: Int = 64,
    /** PRNG seed for stochastic sampling. */
    public val seed: Long = 0L,
    /** Session-level speculative mode ([SpeculativeMode.DEFAULT] inherits engine setting). */
    public val speculativeMode: SpeculativeMode = SpeculativeMode.DEFAULT,
) {
    init {
        require(maxContextLen >= 0) { "maxContextLen must be >= 0, got $maxContextLen" }
        require(temperature.isFinite() && temperature >= 0.0f) {
            "temperature must be finite and >= 0.0f, got $temperature"
        }
        require(topP.isFinite() && topP >= 0.0f && topP <= 1.0f) {
            "topP must be finite and in [0.0f, 1.0f], got $topP"
        }
        require(topK >= 0) { "topK must be >= 0, got $topK" }
    }
}
