package dev.aegon.chat.bench

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

class BenchTraceTest {
  private val ms = 1_000_000L
  private val origin = 5_000 * ms

  private fun at(trace: BenchTrace, msAfterStart: Long) = BenchMoment.of(trace, origin + msAfterStart * ms)

  @Test
  fun theClockRunsThroughLoadAndReadingAndStopsAtTheFirstToken() {
    val trace = BenchTrace(outputTokens = 4)
    assertEquals(BenchStage.STARTING, BenchMoment.of(null, origin).stage)
    assertEquals(BenchStage.STARTING, at(trace, 0).stage)

    trace.onStart(origin)
    val loading = at(trace, 300)
    assertEquals(BenchStage.LOADING, loading.stage)
    assertEquals(300 * ms, loading.clockNs)
    assertEquals(300 * ms, loading.loadNs)

    trace.onLoaded(origin + 800 * ms)
    trace.onPromptStart(origin + 802 * ms)
    val reading = at(trace, 1_000)
    assertEquals(BenchStage.READING, reading.stage)
    assertEquals(1_000 * ms, reading.clockNs)
    assertEquals("the load timer stands still", 800 * ms, reading.loadNs)
    assertNull(reading.readingRate)

    trace.onToken(origin + 1_826 * ms)
    val hold = at(trace, 1_900)
    assertEquals(BenchStage.HOLDING, hold.stage)
    assertEquals("the measured time, not the time of drawing", 1_826 * ms, hold.clockNs)
    assertEquals(500.0, hold.readingRate!!, 1e-9)
    assertEquals(1_826 * ms, at(trace, 60_000).clockNs)
  }

  @Test
  fun theHoldIsOnlyOnTheScreen() {
    val trace = BenchTrace(outputTokens = 4)
    trace.onStart(origin)
    trace.onLoaded(origin + 10 * ms)
    trace.onPromptStart(origin + 10 * ms)
    for (i in 0..2) trace.onToken(origin + (20 + 50 * i) * ms)
    // Tokens keep arriving while the clock is held.
    assertEquals(BenchStage.HOLDING, at(trace, 130).stage)
    assertEquals(3, at(trace, 130).tokens)
    val writing = at(trace, 20 + BenchMoment.HOLD_NS / ms)
    assertEquals(BenchStage.WRITING, writing.stage)
    assertEquals(20.0, writing.writingRate!!, 1e-9)
    assertEquals(BenchStage.WRITING, BenchMoment.of(trace, origin + 21 * ms, holdNs = 0).stage)
  }

  @Test
  fun theLastValueShownIsTheMeasuredOne() {
    val trace = BenchTrace()
    trace.onStart(origin)
    trace.onLoaded(origin + 700 * ms)
    trace.onPromptStart(origin + 701 * ms)
    var now = origin + 1_900 * ms
    repeat(128) { i ->
      trace.onToken(now)
      now += (40 + i % 7) * ms
    }
    val shown = at(trace, 100_000)
    val m = trace.measurement(123L, 31.5)
    assertEquals(m.writingRate, shown.writingRate!!, 1e-9)
    assertEquals(m.readingRate, shown.readingRate!!, 1e-9)
    assertEquals(m.loadNs, shown.loadNs)
    assertEquals(m.firstTokenNs, shown.clockNs)
    assertEquals(0L, m.tokenNs.first())
    assertEquals(128, m.tokenNs.size)
  }

  @Test
  fun halfATestIsNotAResult() {
    val trace = BenchTrace()
    trace.onStart(origin)
    trace.onToken(origin + 1)
    assertThrows(IllegalStateException::class.java) { trace.measurement(null, null) }
  }
}
