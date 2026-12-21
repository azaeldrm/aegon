package dev.aegon.chat.bench

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchMathTest {
  private val ms = 1_000_000L

  private fun line(vararg rates: Double) = listOf(rates.mapIndexed { i, r -> SpeedPoint(i + 2, r) })

  private fun labels(vararg rates: Double) =
    BenchMath.speedAxis(line(*rates))!!.let { listOf(it.label(it.low), it.label(it.middle), it.label(it.high)) }

  @Test
  fun readingAndWritingAreTokensOverMeasuredTime() {
    val m = BenchMeasurement(
      loadNs = 900 * ms,
      promptNs = 1_000 * ms,
      firstTokenNs = 1_905 * ms,
      tokenNs = (0 until 128).map { it * 50 * ms },
      peakMemoryBytes = null,
      startTempC = null,
    )
    assertEquals(512.0, m.readingRate, 1e-9)
    // 127 tokens after the first one, 50 ms each. Counting 128 would claim 20.16.
    assertEquals(20.0, m.writingRate, 1e-9)
    assertEquals(0.9, m.loadSeconds, 1e-9)
    assertEquals(1.905, m.firstTokenSeconds, 1e-9)
    assertEquals(127, m.speedLine.size)
    assertTrue(m.speedLine.all { it.rate in 19.999..20.001 })
  }

  @Test
  fun theLineAveragesTheLastEightTokens() {
    // Ten tokens at 10 ms, then 20 ms each.
    val times = (0..9).map { it * 10 * ms } + (1..20).map { 90 * ms + it * 20 * ms }
    val line = BenchMath.speedLine(times)
    assertEquals(SpeedPoint(2, 100.0), line.first())
    assertEquals(100.0, line.first { it.token == 10 }.rate, 1e-9)
    // One slow step among eight: 8 / (7 * 10 + 20) ms.
    assertEquals(8_000.0 / 90, line.first { it.token == 11 }.rate, 1e-9)
    assertEquals(50.0, line.first { it.token == 18 }.rate, 1e-9)
    assertEquals(30, line.last().token)
  }

  @Test
  fun tokensThatArriveTogetherShareTheirTime() {
    // A draft model: groups of 4, 1, 3, 2 tokens, 20 ms per token, microseconds apart within a group.
    val times = mutableListOf(0L)
    var ready = 0L
    repeat(8) {
      for (group in listOf(4, 1, 3, 2)) {
        ready += group * 20 * ms
        repeat(group) { i -> times += ready + i * 5_000L }
      }
    }
    val line = BenchMath.speedLine(times)
    assertEquals(times.size - 1, line.size)
    assertTrue("$line", line.all { it.rate in 49.9..50.1 })
    assertEquals(50.0, BenchMath.trailingRate(times.size) { times[it] }!!, 0.1)
    // Live, a group can be seen before all of it is there. It must not look endlessly fast.
    for (n in 2..times.size) assertTrue(BenchMath.trailingRate(n) { times[it] }!! <= 50.1)
  }

  @Test
  fun noTimeOrNoTokensGiveNoSpeed() {
    assertNull(BenchMath.rate(0, 10))
    assertNull(BenchMath.rate(10, 0))
    assertEquals(emptyList<SpeedPoint>(), BenchMath.speedLine(listOf(0L)))
    assertNull(BenchMath.speedAxis(emptyList()))
    assertNull(BenchMath.speedAxis(listOf(emptyList())))
  }

  @Test
  fun speedAxisHasRoundLabelsThatEncloseTheData() {
    assertEquals(listOf("18", "21", "24"), labels(18.4, 23.9))
    assertEquals(listOf("0", "5", "10"), labels(0.4, 9.7))
    assertEquals(listOf("0", "50", "100"), labels(4.0, 98.0))
    assertEquals(listOf("2.1", "2.4", "2.7"), labels(2.1, 2.7))
  }

  @Test
  fun smallDifferencesAreNotBlownUp() {
    val axis = BenchMath.speedAxis(line(20.00, 20.02))!!
    assertTrue(axis.high - axis.low >= 4.0)
  }

  @Test
  fun everyAxisEnclosesItsData() {
    for (i in 1..400) {
      val low = i * 0.37
      for (spread in listOf(1.0, 1.01, 1.4, 3.0, 12.0)) {
        val axis = BenchMath.speedAxis(line(low, low * spread))!!
        assertTrue("$low x $spread: $axis", axis.low <= low + 1e-6 && axis.high >= low * spread - 1e-6)
        assertEquals(0f, axis.position(axis.low), 0f)
        assertEquals(1f, axis.position(axis.high), 0f)
      }
    }
  }

  @Test
  fun theTimeScaleGrowsInRoundSteps() {
    assertEquals(2.0, BenchMath.timeScale(1.2), 1e-9)
    assertEquals(3.0, BenchMath.timeScale(2.01), 1e-9)
    assertEquals(10.0, BenchMath.timeScale(8.5), 1e-9)
    assertEquals(60.0, BenchMath.timeScale(55.0), 1e-9)
  }
}
