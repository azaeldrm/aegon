package dev.aegon.chat.server

import java.util.concurrent.CopyOnWriteArrayList
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.async
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class EngineGateTest {

  @Test
  fun servesWaitersInFifoOrderAndTracksOwnerLastUserAndUseCount() = runTest {
    val gate = EngineGate()
    val entered1 = CompletableDeferred<Unit>()
    val release1 = CompletableDeferred<Unit>()
    val order = CopyOnWriteArrayList<String>()

    assertNull(gate.owner.value)
    assertNull(gate.lastUser)
    assertEquals(0L, gate.useCount)

    val j1 = launch {
      gate.withEngine(EngineOwner.SERVER) {
        order += "1"
        assertEquals(EngineOwner.SERVER, gate.owner.value)
        assertEquals(EngineOwner.SERVER, gate.lastUser)
        assertEquals(1L, gate.useCount)
        entered1.complete(Unit)
        release1.await()
      }
    }
    entered1.await()

    val j2 = launch {
      gate.withEngine(EngineOwner.CHAT) {
        order += "2"
        assertEquals(EngineOwner.CHAT, gate.owner.value)
        assertEquals(2L, gate.useCount)
      }
    }
    runCurrent()
    assertEquals(1, gate.waitingCount.value)

    val j3 = launch {
      gate.withEngine(EngineOwner.BENCH) {
        order += "3"
        assertEquals(EngineOwner.BENCH, gate.owner.value)
        assertEquals(3L, gate.useCount)
      }
    }
    runCurrent()
    assertEquals(2, gate.waitingCount.value)

    release1.complete(Unit)
    j1.join()
    j2.join()
    j3.join()

    assertEquals(listOf("1", "2", "3"), order)
    assertNull(gate.owner.value)
    assertEquals(EngineOwner.BENCH, gate.lastUser)
    assertEquals(3L, gate.useCount)
    assertEquals(0, gate.waitingCount.value)
  }

  @Test
  fun cancellingMiddleWaiterRemovesItImmediatelyWithoutLeakingLock() = runTest {
    val gate = EngineGate()
    val entered1 = CompletableDeferred<Unit>()
    val release1 = CompletableDeferred<Unit>()
    val order = CopyOnWriteArrayList<String>()

    val j1 = launch {
      gate.withEngine(EngineOwner.SERVER) {
        order += "1"
        entered1.complete(Unit)
        release1.await()
      }
    }
    entered1.await()

    val j2 = launch {
      gate.withEngine(EngineOwner.SERVER) {
        order += "2"
      }
    }
    runCurrent()
    val j3 = launch {
      gate.withEngine(EngineOwner.CHAT) {
        order += "3"
      }
    }
    runCurrent()
    assertEquals(2, gate.waitingCount.value)

    j2.cancel()
    assertEquals(1, gate.waitingCount.value)

    release1.complete(Unit)
    j1.join()
    j2.join()
    j3.join()

    assertEquals(listOf("1", "3"), order)
    assertNull(gate.owner.value)
    assertEquals(0, gate.waitingCount.value)
  }

  @Test
  fun cancellingWaiterAfterGrantBeforeResumeDoesNotLeakLock() = runTest {
    val gate = EngineGate()
    val entered1 = CompletableDeferred<Unit>()
    val release1 = CompletableDeferred<Unit>()
    val order = CopyOnWriteArrayList<String>()

    val j1 = launch {
      gate.withEngine(EngineOwner.SERVER) {
        order += "1"
        entered1.complete(Unit)
        release1.await()
      }
    }
    entered1.await()

    val j2 = launch {
      gate.withEngine(EngineOwner.SERVER) {
        order += "2"
      }
    }
    runCurrent()
    val j3 = launch {
      gate.withEngine(EngineOwner.SERVER) {
        order += "3"
      }
    }
    runCurrent()

    // Release 1 (which grants to j2 and schedules j2), then cancel j2 before j2 runs.
    release1.complete(Unit)
    j2.cancel()
    j1.join()
    j2.join()
    j3.join()

    assertEquals(listOf("1", "3"), order)
    assertNull(gate.owner.value)
  }

  @Test
  fun withEngineOrNullTimesOutAndLeavesGateUsable() = runTest {
    val gate = EngineGate()
    val entered1 = CompletableDeferred<Unit>()
    val release1 = CompletableDeferred<Unit>()

    val j1 = launch {
      gate.withEngine(EngineOwner.CHAT) {
        entered1.complete(Unit)
        release1.await()
      }
    }
    entered1.await()

    val timedOut = async {
      gate.withEngineOrNull(EngineOwner.SERVER, timeoutMs = 500L) { "ok" }
    }
    runCurrent()
    assertEquals(1, gate.waitingCount.value)

    advanceTimeBy(500L)
    runCurrent()
    assertNull(timedOut.await())
    assertEquals(0, gate.waitingCount.value)

    release1.complete(Unit)
    j1.join()

    val acquired = gate.withEngineOrNull(EngineOwner.SERVER, timeoutMs = 500L) { "ok" }
    assertEquals("ok", acquired)
    assertNull(gate.owner.value)
  }

  @Test
  fun tryWithEngineRejectsQueueFullAndBenchOwner() = runTest {
    val gate = EngineGate()
    val entered = CompletableDeferred<Unit>()
    val release = CompletableDeferred<Unit>()

    val holder = launch {
      gate.withEngine(EngineOwner.SERVER) {
        entered.complete(Unit)
        release.await()
      }
    }
    entered.await()

    val waiter1 = async {
      gate.tryWithEngine(
        owner = EngineOwner.SERVER,
        maxWaiting = 1,
        timeoutMs = 5_000L,
        rejectIfOwner = EngineOwner.BENCH,
      ) { "w1" }
    }
    runCurrent()

    val rejected = gate.tryWithEngine(
      owner = EngineOwner.SERVER,
      maxWaiting = 1,
      timeoutMs = 5_000L,
      rejectIfOwner = EngineOwner.BENCH,
    ) { "w2" }
    assertEquals(EngineAcquireResult.QueueFull, rejected)

    release.complete(Unit)
    holder.join()
    assertEquals(EngineAcquireResult.Acquired("w1"), waiter1.await())

    val benchEntered = CompletableDeferred<Unit>()
    val benchRelease = CompletableDeferred<Unit>()
    val benchJob = launch {
      gate.withEngine(EngineOwner.BENCH) {
        benchEntered.complete(Unit)
        benchRelease.await()
      }
    }
    benchEntered.await()

    val blocked = gate.tryWithEngine(
      owner = EngineOwner.SERVER,
      maxWaiting = 4,
      timeoutMs = 5_000L,
      rejectIfOwner = EngineOwner.BENCH,
    ) { "nope" }
    assertEquals(EngineAcquireResult.BlockedBy(EngineOwner.BENCH), blocked)

    benchRelease.complete(Unit)
    benchJob.join()
  }

  @Test
  fun benchAcquiringGateRejectsQueuedServerWaitersImmediately() = runTest {
    val gate = EngineGate()
    val entered1 = CompletableDeferred<Unit>()
    val release1 = CompletableDeferred<Unit>()
    val benchEntered = CompletableDeferred<Unit>()
    val benchRelease = CompletableDeferred<Unit>()

    val j1 = launch {
      gate.withEngine(EngineOwner.SERVER) {
        entered1.complete(Unit)
        release1.await()
      }
    }
    entered1.await()

    val bench = launch {
      gate.withEngine(EngineOwner.BENCH) {
        benchEntered.complete(Unit)
        benchRelease.await()
      }
    }
    runCurrent()

    var waitEnded = false
    val queuedServer = async {
      gate.tryWithEngine(
        owner = EngineOwner.SERVER,
        maxWaiting = 4,
        timeoutMs = 60_000L,
        rejectIfOwner = EngineOwner.BENCH,
        onWaitEnd = { waitEnded = true },
      ) { "should not run" }
    }
    runCurrent()

    release1.complete(Unit)
    j1.join()
    benchEntered.await()

    assertEquals(EngineAcquireResult.BlockedBy(EngineOwner.BENCH), queuedServer.await())
    assertTrue(waitEnded)

    benchRelease.complete(Unit)
    bench.join()
    assertNull(gate.owner.value)
  }

  @Test
  fun exceptionInsideBlockReleasesLock() = runTest {
    val gate = EngineGate()
    val failed = runCatching {
      gate.withEngine(EngineOwner.SERVER) {
        throw IllegalStateException("boom")
      }
    }
    assertTrue(failed.isFailure)
    assertNull(gate.owner.value)

    val next = gate.withEngine(EngineOwner.CHAT) { "recovered" }
    assertEquals("recovered", next)
  }
}
