package dev.aegon.chat.engine

/**
 * Telemetry snapshot for a generation turn (or cumulative session stats).
 */
data class EngineStats(
    val activeBackend: Backend,
    val prefillTokens: Int,
    val prefillMs: Double,
    val decodeTokens: Int,
    val decodeMs: Double,
    val vtcmBytes: Long = 0L,
    val ttftMs: Double = prefillMs,
    val outputTokens: Int = decodeTokens,
    val cancelled: Boolean = false,
    val imageTokens: Int = 0,
    val imageEncodeMs: Double = 0.0,
) {
    val prefillTokensPerSec: Double
        get() = if (prefillMs > 0.0) prefillTokens * 1000.0 / prefillMs else 0.0

    val decodeTokensPerSec: Double
        get() = if (decodeMs > 0.0) decodeTokens * 1000.0 / decodeMs else 0.0

    val backendBadge: String
        get() = activeBackend.badgeLabel
}
