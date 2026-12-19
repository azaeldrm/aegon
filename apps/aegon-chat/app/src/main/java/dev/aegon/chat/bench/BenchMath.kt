package dev.aegon.chat.bench

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.pow

/** Speed when [token] tokens (1 to 128) had been written. */
data class SpeedPoint(val token: Int, val rate: Double)

/** Three round, evenly spaced labels that enclose the data. */
data class SpeedAxis(val low: Double, val high: Double) {
  val middle: Double get() = (low + high) / 2

  fun label(value: Double): String {
    val step = (high - low) / 2
    val decimals = if (step >= 0.999) 0 else if (step >= 0.0999) 1 else 2
    return "%.${decimals}f".format(java.util.Locale.US, value)
  }

  /** 0 at the bottom of the chart, 1 at the top. */
  fun position(rate: Double): Float = ((rate - low) / (high - low)).toFloat().coerceIn(0f, 1f)
}

object BenchMath {
  /** The line shows the average over this many tokens up to each point (fewer at the very start). */
  const val WINDOW = 8

  private const val MIN_SPAN = 0.2
  private val STEPS = listOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
  private val SECONDS = listOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)

  fun rate(tokens: Int, ns: Long): Double? = if (tokens > 0 && ns > 0L) tokens * 1e9 / ns else null

  /** Average speed over the last [WINDOW] tokens, once [count] tokens are there. */
  fun trailingRate(count: Int, timeOf: (Int) -> Long): Double? {
    val span = minOf(WINDOW, count - 1)
    return if (span < 1) null else rate(span, timeOf(count - 1) - timeOf(count - 1 - span))
  }

  fun speedLine(tokenNs: List<Long>): List<SpeedPoint> = speedLine(tokenNs.size) { tokenNs[it] }

  fun speedLine(count: Int, timeOf: (Int) -> Long): List<SpeedPoint> =
    (2..count).mapNotNull { n -> trailingRate(n, timeOf)?.let { SpeedPoint(n, it) } }

  /**
   * The tightest axis with round labels around [lines]; null while there is nothing to draw. It always
   * spans a fifth of the highest speed, so tiny differences are not blown up into big waves.
   */
  fun speedAxis(lines: List<List<SpeedPoint>>): SpeedAxis? {
    val rates = lines.flatten().map { it.rate }
    if (rates.isEmpty()) return null
    val min = rates.min()
    val max = rates.max()
    for (power in -2..5) {
      for (digit in STEPS) {
        val step = digit * 10.0.pow(power)
        val low = floor(min / step + 1e-9) * step
        val high = low + 2 * step
        // A hair of tolerance, so 36.0 does not need an axis that ends above 36.
        if (high >= max - abs(max) * 1e-9 && high - low >= max * MIN_SPAN) return SpeedAxis(low, high)
      }
    }
    return SpeedAxis(0.0, max)
  }

  /** End of the live time scale: the next round number, so a bar first fills it and then it grows. */
  fun timeScale(longestSeconds: Double): Double {
    for (power in -1..4) {
      for (digit in SECONDS) {
        val end = digit * 10.0.pow(power)
        if (end >= longestSeconds) return end
      }
    }
    return longestSeconds
  }
}
