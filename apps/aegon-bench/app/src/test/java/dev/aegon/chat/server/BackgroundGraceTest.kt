package dev.aegon.chat.server

import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class BackgroundGraceTest {

  @Test
  fun waits15SecondsInBackgroundBeforeReleasing() = runTest {
    var releases = 0
    val grace = BackgroundGraceController(
      scope = this,
      isServerActive = { false },
      shouldSchedule = { true },
      onRelease = { releases++ },
    )

    assertTrue(grace.onBackground())
    assertTrue(grace.hasPendingRelease)

    advanceTimeBy(14_999L)
    runCurrent()
    assertEquals(0, releases)
    assertTrue(grace.hasPendingRelease)

    advanceTimeBy(1L)
    runCurrent()
    assertEquals(1, releases)
    assertFalse(grace.hasPendingRelease)
  }

  @Test
  fun returningToForegroundCancelsPendingRelease() = runTest {
    var releases = 0
    val grace = BackgroundGraceController(
      scope = this,
      isServerActive = { false },
      shouldSchedule = { true },
      onRelease = { releases++ },
    )

    assertTrue(grace.onBackground())
    advanceTimeBy(5_000L)
    runCurrent()
    grace.onForeground()
    assertFalse(grace.hasPendingRelease)

    advanceTimeBy(30_000L)
    runCurrent()
    assertEquals(0, releases)
  }

  @Test
  fun respectsServerActiveAndIdleConditionsAndKeepsExistingTimerOnTurnComplete() = runTest {
    var serverActive = true
    var shouldSchedule = true
    var releases = 0
    val grace = BackgroundGraceController(
      scope = this,
      isServerActive = { serverActive },
      shouldSchedule = { shouldSchedule },
      onRelease = { releases++ },
    )

    assertFalse(grace.onBackground())
    assertFalse(grace.hasPendingRelease)

    serverActive = false
    shouldSchedule = false
    assertFalse(grace.onBackground())
    assertFalse(grace.hasPendingRelease)

    shouldSchedule = true
    assertTrue(grace.onBackground())
    advanceTimeBy(10_000L)
    runCurrent()
    assertTrue(grace.onTurnCompletedInBackground())

    advanceTimeBy(5_000L)
    runCurrent()
    assertEquals(1, releases)
  }

  @Test
  fun immediateMemoryPressureCancelsGraceTimerAndReleasesImmediately() = runTest {
    var serverActive = false
    var releases = 0
    val grace = BackgroundGraceController(
      scope = this,
      isServerActive = { serverActive },
      shouldSchedule = { true },
      onRelease = { releases++ },
    )

    assertTrue(grace.onBackground())
    assertTrue(grace.onImmediateMemoryPressure())
    assertEquals(1, releases)
    assertFalse(grace.hasPendingRelease)

    advanceTimeBy(30_000L)
    runCurrent()
    assertEquals(1, releases)

    serverActive = true
    assertFalse(grace.onImmediateMemoryPressure())
    assertEquals(1, releases)
  }
}
