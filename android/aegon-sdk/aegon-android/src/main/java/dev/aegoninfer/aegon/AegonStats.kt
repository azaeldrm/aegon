package dev.aegoninfer.aegon

/** Cumulative prefill and decode performance statistics for an [AegonSession]. */
public data class AegonStats(
    /** Resolved hardware backend currently executing this session. */
    public val activeBackend: Backend,
    /** Cumulative prompt tokens prefilled since the last reset. */
    public val prefillTokens: Int,
    /** Cumulative prefill time in milliseconds. */
    public val prefillMs: Double,
    /** Cumulative output tokens decoded since the last reset. */
    public val decodeTokens: Int,
    /** Cumulative decode time in milliseconds. */
    public val decodeMs: Double,
    /** Hexagon VTCM scratchpad bytes allocated, or `0` when not using Hexagon. */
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
    /** Backend that executed the vision encoder (typically [Backend.VULKAN] or [Backend.CPU]). */
    public val encoderBackend: Backend,
)

/** Active and maximum loop counts for an [AegonSession]. */
public data class AegonLoops(
    /** Active loop count for this session (`1` for models without loops). */
    public val loops: Int,
    /** Maximum supported loop count for this model (`1` for models without loops). */
    public val maxLoops: Int,
)
