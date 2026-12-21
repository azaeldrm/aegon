package dev.aegoninfer.aegon

/**
 * Configuration options for creating an [AegonEngine].
 *
 * The Hexagon DSP skeleton is bundled inside the SDK AAR and extracted automatically by
 * [AegonEngine.create]; callers never need to manage `dsp_lib_dir`.
 *
 * @property backend Preferred hardware execution backend (default: [Backend.AUTO]).
 * @property numThreads Number of CPU worker threads, or `0` for automatic selection.
 */
public data class AegonEngineOptions @JvmOverloads constructor(
    public val backend: Backend = Backend.AUTO,
    public val numThreads: Int = 0,
) {
    init {
        require(numThreads >= 0) { "numThreads must be >= 0, got $numThreads" }
    }
}

/**
 * Sampling and context configuration for an [AegonSession].
 *
 * Maps 1:1 to `aegon_session_opts_t` in `include/aegon.h`.
 *
 * @property maxContextLen Maximum KV-cache context length in tokens, or `0` for the native default (4096).
 * @property temperature Sampling temperature (`0.0f` selects greedy argmax decoding).
 * @property topP Nucleus sampling cumulative probability threshold in `[0.0f, 1.0f]` (e.g. `0.95f`).
 * @property topK Top-k sampling limit (`0` disables top-k filtering).
 * @property seed PRNG seed for stochastic sampling.
 */
public data class AegonSessionOptions @JvmOverloads constructor(
    public val maxContextLen: Int = 0,
    public val temperature: Float = 0.0f,
    public val topP: Float = 0.95f,
    public val topK: Int = 64,
    public val seed: Long = 0L,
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
