package dev.aegon.chat.chat

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class TurnStatsFormatterTest {

  @Test
  fun formatsCompleteTurnStatsMatchingQuietTelemetrySpec() {
    val stats = TurnStats(
      backendLabel = "Hexagon NPU",
      ttftMs = 420.0,
      prefillTokensPerSec = 512.0,
      decodeTokensPerSec = 28.1,
      promptTokens = 123,
      outputTokens = 456,
    )
    assertEquals(
      "Hexagon NPU · TTFT 0.42 s · prefill 512 tok/s · decode 28.1 tok/s · 123 → 456 tok",
      TurnStatsFormatter.format(stats),
    )
  }

  @Test
  fun formatsSubHundredPrefillWithOneDecimalAndStoppedPrefix() {
    val stats = TurnStats(
      backendLabel = "Vulkan GPU",
      ttftMs = 350.0,
      prefillTokensPerSec = 76.9,
      decodeTokensPerSec = 36.4,
      promptTokens = 98,
      outputTokens = 42,
      promptTokensEstimated = true,
      stopped = true,
    )
    assertEquals(
      "Stopped · Vulkan GPU · TTFT 0.35 s · prefill 76.9 tok/s · decode 36.4 tok/s · ~98 → 42 tok",
      TurnStatsFormatter.format(stats),
    )
  }

  @Test
  fun omitsMissingOrInvalidMetrics() {
    val invalid = TurnStats(
      backendLabel = "   ",
      ttftMs = Double.NaN,
      prefillTokensPerSec = -5.0,
      decodeTokensPerSec = 0.0,
      promptTokens = null,
      outputTokens = 0,
    )
    assertEquals("", TurnStatsFormatter.format(invalid))

    val promptOnly = TurnStats(
      backendLabel = "CPU",
      ttftMs = 1250.0,
      promptTokens = 500,
    )
    assertEquals("CPU · TTFT 1.25 s · 500 prompt tok", TurnStatsFormatter.format(promptOnly))

    val outputOnly = TurnStats(
      decodeTokensPerSec = 15.0,
      outputTokens = 80,
    )
    assertEquals("decode 15.0 tok/s · 80 tok", TurnStatsFormatter.format(outputOnly))
  }

  @Test
  fun computesFallbackTokensPerSecondSafely() {
    assertEquals(40.0, TurnStatsFormatter.computeFallbackTokPerSec(80, 2.0)!!, 1e-6)
    assertNull(TurnStatsFormatter.computeFallbackTokPerSec(0, 2.0))
    assertNull(TurnStatsFormatter.computeFallbackTokPerSec(10, 0.0))
    assertNull(TurnStatsFormatter.computeFallbackTokPerSec(10, Double.NaN))
    assertNull(TurnStatsFormatter.computeFallbackTokPerSec(10, Double.POSITIVE_INFINITY))
  }

  @Test
  fun compactLineShowsLengthSpeedAndBackend() {
    val stats = TurnStats(
      backendLabel = "Hexagon NPU",
      prefillTokensPerSec = 132.8,
      decodeTokensPerSec = 19.07,
      promptTokens = 31,
      outputTokens = 61,
    )
    assertEquals("61 tok · 19.07 tok/s · HEXAGON", TurnStatsFormatter.formatCompact(stats))
    assertEquals(
      "stopped · 61 tok · 19.07 tok/s · HEXAGON",
      TurnStatsFormatter.formatCompact(stats.copy(stopped = true)),
    )
    assertEquals("", TurnStatsFormatter.formatCompact(TurnStats(decodeTokensPerSec = Double.NaN)))
  }

  @Test
  fun compactLineNamesBothPhasesOnHybrid() {
    val stats = TurnStats(
      backendLabel = "Hybrid (GPU+NPU)",
      prefillTokensPerSec = 536.2,
      decodeTokensPerSec = 22.28,
      outputTokens = 14,
    )
    assertEquals(
      "14 tok · prefill VULKAN 536.2 tok/s · decode HEXAGON 22.28 tok/s",
      TurnStatsFormatter.formatCompact(stats),
    )
  }
}
