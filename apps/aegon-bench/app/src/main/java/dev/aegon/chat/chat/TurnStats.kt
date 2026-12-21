package dev.aegon.chat.chat

import dev.aegon.chat.engine.Backend
import java.util.Locale

data class TurnStats(
  val backendLabel: String? = null,
  val ttftMs: Double? = null,
  val prefillTokensPerSec: Double? = null,
  val decodeTokensPerSec: Double? = null,
  val promptTokens: Int? = null,
  val outputTokens: Int? = null,
  val promptTokensEstimated: Boolean = false,
  val stopped: Boolean = false,
  /** Tokens held in the context window after this turn. */
  val contextTokens: Int? = null,
  val contextTokensEstimated: Boolean = false,
)

object TurnStatsFormatter {
  fun computeFallbackTokPerSec(tokenCount: Int, durationSec: Double): Double? {
    if (tokenCount <= 0 || durationSec <= 0.0 || !durationSec.isFinite()) return null
    val rate = tokenCount / durationSec
    return if (rate.isFinite() && rate > 0.0) rate else null
  }

  /**
   * The one line kept under an answer: length, decode speed and backend. Hybrid names both phases,
   * because they ran in different places. [format] holds every number.
   */
  fun formatCompact(stats: TurnStats): String {
    val parts = ArrayList<String>(4)
    if (stats.stopped) parts += "stopped"
    stats.outputTokens?.takeIf { it > 0 }?.let { parts += "$it tok" }
    val decode = stats.decodeTokensPerSec?.takeIf { it.isFinite() && it > 0.0 }
    val prefill = stats.prefillTokensPerSec?.takeIf { it.isFinite() && it > 0.0 }
    val backend = shortBackend(stats.backendLabel)
    if (backend == Backend.HYBRID.name && prefill != null && decode != null) {
      parts += String.format(Locale.US, "prefill VULKAN %.1f tok/s", prefill)
      parts += String.format(Locale.US, "decode HEXAGON %.2f tok/s", decode)
    } else {
      if (decode != null) parts += String.format(Locale.US, "%.2f tok/s", decode)
      if (backend != null) parts += backend
    }
    return parts.joinToString(" · ")
  }

  private fun shortBackend(label: String?): String? {
    val trimmed = label?.trim()?.takeIf { it.isNotEmpty() } ?: return null
    return Backend.entries.firstOrNull { it.badgeLabel == trimmed }?.name ?: trimmed.uppercase(Locale.US)
  }

  fun format(stats: TurnStats): String {
    val parts = ArrayList<String>(6)
    if (stats.stopped) {
      parts += "Stopped"
    }
    stats.backendLabel
      ?.trim()
      ?.takeIf { it.isNotEmpty() }
      ?.let { label ->
        parts += label
      }
    stats.ttftMs
      ?.takeIf { it.isFinite() && it >= 0.0 }
      ?.let { ms ->
        parts += String.format(Locale.US, "TTFT %.2f s", ms / 1000.0)
      }
    stats.prefillTokensPerSec
      ?.takeIf { it.isFinite() && it > 0.0 }
      ?.let { rate ->
        parts += if (rate >= 100.0) {
          String.format(Locale.US, "prefill %.0f tok/s", rate)
        } else {
          String.format(Locale.US, "prefill %.1f tok/s", rate)
        }
      }
    stats.decodeTokensPerSec
      ?.takeIf { it.isFinite() && it > 0.0 }
      ?.let { rate ->
        parts += String.format(Locale.US, "decode %.1f tok/s", rate)
      }

    val prompt = stats.promptTokens?.takeIf { it > 0 }
    val output = stats.outputTokens?.takeIf { it > 0 }
    val prefix = if (stats.promptTokensEstimated) "~" else ""
    when {
      prompt != null && output != null -> parts += "$prefix$prompt → $output tok"
      prompt != null -> parts += "$prefix$prompt prompt tok"
      output != null -> parts += "$output tok"
    }

    return parts.joinToString(" · ")
  }
}
