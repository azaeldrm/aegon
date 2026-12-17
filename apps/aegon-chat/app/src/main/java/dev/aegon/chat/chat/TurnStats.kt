package dev.aegon.chat.chat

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
)

object TurnStatsFormatter {
  fun computeFallbackTokPerSec(tokenCount: Int, durationSec: Double): Double? {
    if (tokenCount <= 0 || durationSec <= 0.0 || !durationSec.isFinite()) return null
    val rate = tokenCount / durationSec
    return if (rate.isFinite() && rate > 0.0) rate else null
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
