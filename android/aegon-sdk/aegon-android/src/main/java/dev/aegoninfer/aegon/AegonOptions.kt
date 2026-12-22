package dev.aegoninfer.aegon

/**
 * Controls speculative decoding behavior for an [AegonEngine] or [AegonSession].
 *
 * Maps 1:1 to `aegon_speculative_mode_t` in `include/aegon.h`.
 */
public enum class SpeculativeMode(public val nativeCode: Int) {
    /** Engine: fall back to read-only `AEGON_SPECULATIVE` env (else ON). Session: inherit engine setting. */
    DEFAULT(0),
    /** Explicitly enable speculative decoding. */
    ON(1),
    /** Explicitly disable speculative decoding. */
    OFF(2),
}

/**
 * Configuration options for creating an [AegonEngine].
 *
 * The Hexagon DSP skeleton is bundled inside the SDK AAR and extracted automatically by
 * [AegonEngine.create]; callers never need to manage `dsp_lib_dir`.
 *
 * @property backend Preferred hardware execution backend (default: [Backend.AUTO]).
 * @property numThreads Number of CPU worker threads, or `0` for automatic selection.
 * @property maxContextLen Model-load context cap in tokens, or `0` for native default (8192, or 4096 for MoE models on Hexagon and Hybrid, reduced if the model allows less).
 * @property speculativeMode Engine-level speculative decoding mode (default: [SpeculativeMode.DEFAULT]).
 * @property vkCachePath Optional explicit Vulkan pipeline cache file path (`null` uses app cacheDir).
 */
public data class AegonEngineOptions @JvmOverloads constructor(
    public val backend: Backend = Backend.AUTO,
    public val numThreads: Int = 0,
    public val maxContextLen: Int = 0,
    public val speculativeMode: SpeculativeMode = SpeculativeMode.DEFAULT,
    public val vkCachePath: String? = null,
) {
    init {
        require(numThreads >= 0) { "numThreads must be >= 0, got $numThreads" }
        require(maxContextLen >= 0) { "maxContextLen must be >= 0, got $maxContextLen" }
    }
}

/**
 * Sampling and context configuration for an [AegonSession].
 *
 * Maps 1:1 to `aegon_session_opts_t` in `include/aegon.h`.
 *
 * @property maxContextLen Maximum KV-cache context length in tokens, or `0` for the native default (2048).
 * @property temperature Sampling temperature (`0.0f` selects greedy argmax decoding).
 * @property topP Nucleus sampling cumulative probability threshold in `[0.0f, 1.0f]` (e.g. `0.95f`).
 * @property topK Top-k sampling limit (`0` disables top-k filtering).
 * @property seed PRNG seed for stochastic sampling.
 * @property speculativeMode Session-level speculative mode ([SpeculativeMode.DEFAULT] inherits engine setting).
 */
public data class AegonSessionOptions @JvmOverloads constructor(
    public val maxContextLen: Int = 0,
    public val temperature: Float = 0.0f,
    public val topP: Float = 0.95f,
    public val topK: Int = 64,
    public val seed: Long = 0L,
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
