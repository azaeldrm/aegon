package dev.aegoninfer.aegon

import java.util.concurrent.atomic.AtomicLong

private const val MAX_JS_SAFE_JOB_ID: Long = (1L shl 53) - 1L
private val jobIdCounter = AtomicLong(0L)

/** Returns the next monotonically increasing job ID, starting at `1` and staying below `2^53`. */
public fun nextJob(): Long = nextJobFrom(jobIdCounter)

internal fun nextJobFrom(counter: AtomicLong): Long {
    while (true) {
        val current = counter.get()
        val next = if (current >= MAX_JS_SAFE_JOB_ID || current < 0L) 1L else current + 1L
        if (counter.compareAndSet(current, next)) {
            return next
        }
    }
}

/** Controls speculative decoding behavior for an [Aegon] instance or [AegonSession]. */
public enum class SpeculativeMode(
    /** Underlying native `aegon_speculative_mode` integer value. */
    public val nativeCode: Int,
) {
    /** Engine: fall back to read-only `AEGON_SPECULATIVE` env (else ON). Session: inherit engine setting. */
    DEFAULT(0),

    /** Explicitly enable speculative decoding. */
    ON(1),

    /** Explicitly disable speculative decoding. */
    OFF(2),
}

/** Configuration options passed to [Aegon.load]. */
public data class AegonOptions @JvmOverloads constructor(
    /** Preferred hardware execution route. */
    public val route: Route = Route.AUTO,
    /** CPU worker thread count, or `0` to let the engine choose. */
    public val threads: Int = 0,
    /** Best-effort low-priority GPU queue to keep the UI responsive. */
    public val lowPriority: Boolean = true,
    /** Wall-clock wait budget in milliseconds for a busy NPU. */
    public val npuWaitMs: Int = 2000,
    /** Routes that [Route.AUTO] never probes, loads, or uses. */
    public val skipRoutes: Set<Route> = emptySet(),
    /** Optional directory containing Hexagon DSP skeletons (`null` extracts bundled assets). */
    public val dspLibDir: String? = null,
    /** Optional Vulkan pipeline cache file path (`null` uses app cache directory). */
    public val vkCachePath: String? = null,
    /** Model-load context cap in tokens, or `0` for backend default. */
    public val maxContextLen: Int = 0,
    /** Engine-level speculative decoding mode. */
    public val speculativeMode: SpeculativeMode = SpeculativeMode.DEFAULT,
    /** Active MoE experts per token, or `0` for model default. */
    public val moeTopK: Int = 0,
) {
    init {
        require(threads >= 0) { "threads must be >= 0, got $threads" }
        require(npuWaitMs >= 0) { "npuWaitMs must be >= 0, got $npuWaitMs" }
        require(maxContextLen >= 0) { "maxContextLen must be >= 0, got $maxContextLen" }
        require(moeTopK >= 0) { "moeTopK must be >= 0, got $moeTopK" }
    }
}

internal const val VALID_SKIP_ROUTES_MASK: Int =
    (1 shl 1) or (1 shl 2) or (1 shl 3)

internal fun validateAndEncodeSkipRoutes(skipRoutes: Set<Route>): Int {
    var mask = 0
    for (route in skipRoutes) {
        if (route == Route.AUTO) {
            throw AegonException(
                ErrorKind.INVALID_USE,
                false,
                "skipRoutes must not contain Route.AUTO",
            )
        }
        mask = mask or (1 shl route.nativeValue)
    }
    if ((mask and VALID_SKIP_ROUTES_MASK.inv()) != 0 || mask == VALID_SKIP_ROUTES_MASK) {
        throw AegonException(
            ErrorKind.INVALID_USE,
            false,
            "skipRoutes cannot exclude all routes (NPU, GPU, and CPU)",
        )
    }
    return mask
}

/** Per-call options passed to [Aegon.generate] or [AegonSession.generate]. */
public data class GenerateOptions @JvmOverloads constructor(
    /** Caller-assigned job identifier, defaulting to [nextJob]. */
    public val job: Long = nextJob(),
    /** Maximum number of new tokens to generate. */
    public val maxNewTokens: Int = 256,
    /** Context cap in tokens for standalone generation, or `0` for model default. */
    public val maxContextLen: Int = 0,
    /** Sampling temperature (`0.0f` selects greedy decoding). */
    public val temperature: Float = 0.0f,
    /** Nucleus sampling cumulative probability threshold in `[0.0f, 1.0f]`. */
    public val topP: Float = 0.95f,
    /** Top-k sampling limit (`0` disables top-k filtering). */
    public val topK: Int = 64,
    /** PRNG seed for stochastic sampling. */
    public val seed: Long = 0L,
    /** Speculative decoding mode ([SpeculativeMode.DEFAULT] inherits engine setting). */
    public val speculativeMode: SpeculativeMode = SpeculativeMode.DEFAULT,
    /** Optional images corresponding in order to [AEGON_IMAGE_MARKER] placeholders in the prompt. */
    public val images: List<AegonImage> = emptyList(),
) {
    init {
        require(job >= 0L) { "job must be >= 0, got $job" }
        require(maxNewTokens >= 0) { "maxNewTokens must be >= 0, got $maxNewTokens" }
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

/** Sampling and context configuration for an [AegonSession]. */
public data class AegonSessionOptions @JvmOverloads constructor(
    /** Maximum KV-cache context length in tokens, or `0` for default. */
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
