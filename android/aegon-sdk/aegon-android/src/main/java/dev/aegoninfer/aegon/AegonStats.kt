package dev.aegoninfer.aegon

/** Metadata describing a model loaded in an [Aegon] instance. */
public data class ModelInfo(
    /** Model identifier (file name without extension for files outside [AegonCatalog]). */
    public val id: String,
    /** Human-readable model name. */
    public val name: String,
    /** Model architecture or chat template family. */
    public val family: String,
    /** License identifier, or empty if unknown. */
    public val license: String,
    /** Approximate RAM bytes used while loaded, or `0` if unknown. */
    public val memoryBytes: Long = 0L,
    /** Maximum supported context length in tokens, or `0` if unknown. */
    public val maxContextLen: Int = 0,
    /** Tokenizer vocabulary size in tokens, or `0` if unknown. */
    public val vocabSize: Int = 0,
    /** Whether the model embeds a vision encoder. */
    public val hasVision: Boolean = false,
    /** Whether the model uses a mixture-of-experts architecture. */
    public val isMoE: Boolean = false,
    /** Maximum supported loop count (`1` for non-looped models). */
    public val maxLoops: Int = 1,
    /** Hexagon VTCM scratchpad bytes allocated, or `0` when not using the NPU. */
    public val vtcmBytes: Long = 0L,
)

/** Timing and outcome summary returned by [Aegon.generate] and [AegonSession.generate]. */
public data class GenerateResult(
    /** Resolved job identifier for this generation call. */
    public val job: Long,
    /** Hardware route that executed this generation call. */
    public val route: Route,
    /** Whether this job fell back from its preferred route. */
    public val fellBack: Boolean,
    /** Cause of fallback, or `null` if no fallback occurred. */
    public val fallbackReason: HardwareReason?,
    /** Time in milliseconds spent waiting for hardware availability. */
    public val hardwareWaitMs: Double,
    /** Time in milliseconds from call start to first emitted output piece. */
    public val firstOutputMs: Double,
    /** Total wall-clock duration of the generation call in milliseconds. */
    public val totalMs: Double,
    /** `true` if the listener stopped generation early by returning `false`. */
    public val stopped: Boolean,
    /** Prompt tokens prefilled during this call. */
    public val prefillTokens: Int = 0,
    /** Time in milliseconds spent prefilling the prompt. */
    public val prefillMs: Double = 0.0,
    /** Output tokens decoded during this call. */
    public val decodeTokens: Int = 0,
    /** Time in milliseconds spent decoding output tokens. */
    public val decodeMs: Double = 0.0,
    /** Hexagon VTCM scratchpad bytes allocated, or `0` when not using the NPU. */
    public val vtcmBytes: Long = 0L,
)

/** Cumulative prefill and decode performance statistics for an [AegonSession]. */
public data class AegonStats(
    /** Resolved hardware route currently executing this session. */
    public val route: Route,
    /** Cumulative prompt tokens prefilled since the last reset. */
    public val prefillTokens: Int,
    /** Cumulative prefill time in milliseconds. */
    public val prefillMs: Double,
    /** Cumulative output tokens decoded since the last reset. */
    public val decodeTokens: Int,
    /** Cumulative decode time in milliseconds. */
    public val decodeMs: Double,
    /** Hexagon VTCM scratchpad bytes allocated, or `0` when not using the NPU. */
    public val vtcmBytes: Long,
) {
    /** Average prefill throughput in tokens per second, or `0.0` if [prefillMs] is non-positive. */
    public val prefillTokensPerSec: Double
        get() = if (prefillMs > 0.0) prefillTokens * 1000.0 / prefillMs else 0.0

    /** Average decode throughput in tokens per second, or `0.0` if [decodeMs] is non-positive. */
    public val decodeTokensPerSec: Double
        get() = if (decodeMs > 0.0) decodeTokens * 1000.0 / decodeMs else 0.0
}

/** Cumulative speculative decoding statistics for an [AegonSession]. */
public data class AegonSpecStats(
    /** Number of n-gram speculative decoding rounds executed. */
    public val ngramRounds: Long,
    /** Total draft tokens proposed by the n-gram drafter. */
    public val ngramDrafted: Long,
    /** Total n-gram draft tokens accepted by target verification. */
    public val ngramAccepted: Long,
    /** Number of native MTP / draft-model speculative decoding rounds executed. */
    public val mtpRounds: Long,
    /** Total draft tokens proposed by the MTP / draft model. */
    public val mtpDrafted: Long,
    /** Total MTP / draft-model tokens accepted by target verification. */
    public val mtpAccepted: Long,
    /** Number of non-speculative (plain) target decode steps. */
    public val plainSteps: Long,
    /** Cumulative time spent generating draft tokens, in milliseconds. */
    public val draftMs: Double,
    /** Cumulative time spent verifying drafted batches on the target model, in milliseconds. */
    public val verifyMs: Double,
    /** Cumulative time spent in plain target decode steps, in milliseconds. */
    public val plainMs: Double,
)

/** Cumulative vision encoder statistics for an [AegonSession]. */
public data class AegonVisionStats(
    /** Number of images encoded since the last session reset. */
    public val images: Int,
    /** Cumulative visual tokens injected into the prompt. */
    public val imageTokens: Int,
    /** Cumulative image resize + vision encoder time in milliseconds (excluded from [AegonStats.prefillMs]). */
    public val encodeMs: Double,
    /** Time in milliseconds spent loading the embedded vision encoder on the first image. */
    public val loadMs: Double,
    /** Route that executed the vision encoder (typically [Route.GPU] or [Route.CPU]). */
    public val encoderRoute: Route,
)

/** Active and maximum loop counts for an [AegonSession]. */
public data class AegonLoops(
    /** Active loop count for this session (`1` for models without loops). */
    public val loops: Int,
    /** Maximum supported loop count for this model (`1` for models without loops). */
    public val maxLoops: Int,
)
