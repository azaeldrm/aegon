package dev.aegon.chat.bench

import android.app.Application
import dev.aegon.chat.engine.AegonNative
import dev.aegon.chat.engine.AegonNativeException
import dev.aegon.chat.server.EngineGate
import dev.aegon.chat.server.EngineOwner
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File

@OptIn(ExperimentalCoroutinesApi::class)
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class)
class BenchControllerTest {
  @get:Rule
  val folder = TemporaryFolder()

  private val model = BenchModel("m.aegon", "/models/m.aegon", "Gemma 4 E2B", "q3_m", 1L)
  private val three = BenchProcessor.DEFAULT

  private inner class Setup(
    scope: TestScope,
    val gate: EngineGate = EngineGate(),
    serverWaitTimeoutMs: Long = BenchController.SERVER_WAIT_TIMEOUT_MS,
    makeRoom: suspend () -> Boolean = { true },
  ) {
    val clock = { scope.testScheduler.currentTime * 1_000_000L + 1L }
    val probe = FakeProbe()
    val engine = FakeBenchEngine(clock)
    val file = File(folder.root, "bench-runs.json")
    val controller = BenchController(
      engine, probe, BenchStore(file), scope, makeRoom,
      io = StandardTestDispatcher(scope.testScheduler),
      clockNs = clock,
      wallMs = { 1_000_000L + scope.testScheduler.currentTime },
      gate = gate,
      serverWaitTimeoutMs = serverWaitTimeoutMs,
    )
    val state get() = controller.state.value
  }

  @Test
  fun processorsRunOneAfterAnotherInAFixedOrder() = runTest {
    val s = Setup(this)
    s.controller.start(model, setOf(BenchProcessor.CPU, BenchProcessor.HYBRID, BenchProcessor.HEXAGON))
    advanceUntilIdle()
    assertEquals(listOf(BenchProcessor.HEXAGON, BenchProcessor.HYBRID, BenchProcessor.CPU), s.engine.tested)
    val run = s.state.runs.single()
    assertTrue(run.complete)
    assertEquals(run.id, s.state.freshRunId)
    assertNull(s.state.live)
    val m = run.entries.first().measurement!!
    assertEquals(0.1, m.loadSeconds, 1e-9)
    assertEquals(0.3, m.firstTokenSeconds, 1e-9)
    assertEquals(2560.0, m.readingRate, 1e-6)
    assertEquals(100.0, m.writingRate, 1e-6)
    assertEquals(listOf(run), BenchStore(s.file).load())
  }

  @Test
  fun chatsModelIsFreedBeforeTheFirstTest() = runTest {
    val order = mutableListOf<String>()
    lateinit var s: Setup
    s = Setup(this) { order += "room ${s.engine.tested.size}"; true }
    s.engine.onTest = { order += it.id }
    s.controller.start(model, setOf(BenchProcessor.VULKAN))
    advanceUntilIdle()
    assertEquals(listOf("room 0", "vulkan"), order)
  }

  @Test
  fun withoutRoomNothingIsMeasured() = runTest {
    val s = Setup(this) { false }
    s.controller.start(model, three)
    advanceUntilIdle()
    assertEquals(emptyList<BenchProcessor>(), s.engine.tested)
    assertEquals(BenchText.NO_ROOM, s.state.notice)
    assertFalse(s.controller.isRunning)
  }

  @Test
  fun onlyOneRunAtATimeAndAtLeastOneProcessor() = runTest {
    val s = Setup(this)
    assertNull(s.controller.start(model, emptySet()))
    assertNotNull(s.controller.start(model, setOf(BenchProcessor.CPU)))
    assertEquals(model.id, s.controller.modelInUse)
    assertNull(s.controller.start(model, three))
    advanceUntilIdle()
    assertEquals(listOf(BenchProcessor.CPU), s.engine.tested)
    assertNull(s.controller.modelInUse)
  }

  @Test
  fun aFailedProcessorSaysSoAndTheNextOneStillRuns() = runTest {
    val s = Setup(this)
    s.engine.failing = mapOf(BenchProcessor.VULKAN to AegonNativeException(AegonNative.STATUS_ERR_OOM, "alloc failed"))
    s.controller.start(model, three)
    advanceUntilIdle()
    val run = s.state.runs.single()
    assertEquals(three.toList(), s.engine.tested)
    assertEquals("Not enough memory for this model", (run.entries[1].result as BenchResult.Failed).message)
    assertTrue(run.entries[2].result is BenchResult.Done)
    assertTrue("every processor had its turn", run.complete)
  }

  @Test
  fun stopKeepsWhatIsFinishedAndMarksTheRunIncomplete() = runTest {
    val s = Setup(this)
    s.engine.onTest = { if (it == BenchProcessor.VULKAN) s.controller.stop() }
    s.controller.start(model, three)
    advanceUntilIdle()
    assertEquals(listOf(BenchProcessor.HEXAGON, BenchProcessor.VULKAN), s.engine.tested)
    val run = s.state.runs.single()
    assertFalse(run.complete)
    assertEquals(listOf(BenchProcessor.HEXAGON), run.done.map { it.processor })
    assertEquals(BenchResult.NotRun, run.entries[1].result)
    assertFalse(BenchStore(s.file).load().single().complete)
    assertNull(s.state.notice)
  }

  @Test
  fun stoppingBeforeAnythingFinishedKeepsNothing() = runTest {
    val s = Setup(this)
    s.engine.onTest = { s.controller.stop() }
    s.controller.start(model, three)
    advanceUntilIdle()
    assertEquals(emptyList<BenchRun>(), s.state.runs)
    assertNull(s.state.freshRunId)
    assertEquals(BenchText.STOPPED_EMPTY, s.state.notice)
  }

  @Test
  fun leavingTheAppEndsTheRunAndSaysWhy() = runTest {
    val s = Setup(this)
    s.engine.onTest = { if (it == BenchProcessor.HYBRID) s.controller.onBackground() }
    s.controller.start(model, three)
    advanceUntilIdle()
    assertEquals(2, s.state.runs.single().done.size)
    assertEquals(BenchText.BACKGROUND_STOP, s.state.notice)
    s.controller.dismissNotice()
    assertNull(s.state.notice)
    // Without a run there is nothing to say.
    s.controller.onBackground()
    assertNull(s.state.notice)
  }

  @Test
  fun stopAlsoEndsTheCooling() = runTest {
    val s = Setup(this)
    s.controller.start(model, three)
    advanceTimeBy(5_000)
    assertTrue(s.state.live!!.step is BenchStep.CoolingDown)
    assertEquals(BenchProcessor.VULKAN, s.state.live!!.processor)
    s.controller.stop()
    assertTrue(s.state.live!!.stopping)
    advanceTimeBy(1_000)
    assertNull(s.state.live)
    assertEquals(listOf(BenchProcessor.HEXAGON), s.engine.tested)
  }

  @Test
  fun coolingTakesAtLeastTenSecondsAndWaitsForTheTemperature() = runTest {
    val s = Setup(this)
    s.engine.onTest = { s.probe.temp = 33.0 }
    s.controller.start(model, setOf(BenchProcessor.HEXAGON, BenchProcessor.VULKAN))
    advanceTimeBy(20_000)
    assertEquals("still 3 °C too warm", 1, s.engine.tested.size)
    assertEquals(33.0, s.state.live!!.batteryTempC!!, 0.0)
    s.probe.temp = 31.0
    advanceTimeBy(500)
    assertEquals(2, s.engine.tested.size)
    advanceUntilIdle()
    // The first test started at 30 °C, the second at 31 °C.
    assertEquals(listOf(30.0, 31.0), s.state.runs.single().entries.map { it.measurement!!.startTempC })
  }

  @Test
  fun skipEndsTheCoolingAtOnce() = runTest {
    val s = Setup(this)
    s.controller.start(model, setOf(BenchProcessor.HEXAGON, BenchProcessor.VULKAN))
    advanceTimeBy(3_000)
    assertEquals(1, s.engine.tested.size)
    s.controller.skipCooling()
    advanceTimeBy(300)
    assertEquals(2, s.engine.tested.size)
    advanceUntilIdle()
  }

  @Test
  fun theCoolingRule() {
    val s = 1_000_000_000L
    assertFalse(Cooling.isDone(9 * s, 30.0, 30.0))
    assertTrue(Cooling.isDone(10 * s, 30.0, 31.0))
    assertFalse(Cooling.isDone(10 * s, 30.0, 31.1))
    assertTrue(Cooling.isDone(60 * s, 30.0, 40.0))
    assertFalse("no sensor: full time", Cooling.isDone(30 * s, null, null))
    assertTrue(Cooling.isDone(60 * s, null, null))
  }

  @Test
  fun memoryIsThePeakOfEachTestAlone() = runTest {
    val s = Setup(this)
    s.engine.onTest = {
      s.probe.memory = if (it == BenchProcessor.HEXAGON) {
        ProcessMemory(3_000_000_000L, 4_000_000_000L)
      } else {
        ProcessMemory(1_000_000_000L, 4_000_000_000L)
      }
    }
    s.controller.start(model, setOf(BenchProcessor.HEXAGON, BenchProcessor.VULKAN))
    advanceTimeBy(2_000)
    // Given back after the first test.
    s.probe.memory = ProcessMemory(400_000_000L, 4_000_000_000L)
    advanceUntilIdle()
    assertEquals(
      listOf(3_000_000_000L, 1_000_000_000L),
      s.state.runs.single().entries.map { it.measurement!!.peakMemoryBytes },
    )
  }

  @Test
  fun runIdsGrowEvenWhenThePhoneClockWasSetBack() = runTest {
    val s = Setup(this)
    BenchStore(s.file).save(listOf(BenchFakes.run(9_000_000_000_000L, true, BenchProcessor.CPU to BenchResult.Failed("x"))))
    val later = Setup(this)
    later.controller.start(model, setOf(BenchProcessor.CPU))
    advanceUntilIdle()
    assertEquals(9_000_000_000_001L, later.state.runs.first().id)
    assertEquals(2, later.state.runs.size)
  }

  @Test
  fun benchHoldsGateFromMakeRoomThroughFinishAndReleasesOnStopAndFailure() = runTest {
    val gate = EngineGate()
    val ownersDuringRun = mutableListOf<EngineOwner?>()
    val s = Setup(this, gate = gate) {
      ownersDuringRun += gate.owner.value
      true
    }
    s.engine.onTest = { ownersDuringRun += gate.owner.value }

    s.controller.start(model, setOf(BenchProcessor.HEXAGON))
    advanceUntilIdle()
    assertEquals(listOf<EngineOwner?>(EngineOwner.BENCH, EngineOwner.BENCH), ownersDuringRun)
    assertNull("Gate must be released after normal completion", gate.owner.value)

    // Stop mid-run releases the gate.
    s.engine.onTest = { s.controller.stop() }
    s.controller.start(model, three)
    advanceUntilIdle()
    assertNull("Gate must be released after user stop", gate.owner.value)

    // makeRoom failure releases the gate.
    val noRoom = Setup(this, gate = gate) {
      assertEquals(EngineOwner.BENCH, gate.owner.value)
      false
    }
    noRoom.controller.start(model, setOf(BenchProcessor.CPU))
    advanceUntilIdle()
    assertEquals(BenchText.NO_ROOM, noRoom.state.notice)
    assertNull("Gate must be released when makeRoom fails", gate.owner.value)
  }

  @Test
  fun benchWaitsForServerAndTimesOutWithPlainMessage() = runTest {
    val gate = EngineGate()
    val s = Setup(this, gate = gate, serverWaitTimeoutMs = 5_000L)

    // Server holds the gate longer than the wait timeout -> Bench fails with plain notice.
    val entered = CompletableDeferred<Unit>()
    val release = CompletableDeferred<Unit>()
    val serverJob = launch {
      gate.withEngine(EngineOwner.SERVER) {
        entered.complete(Unit)
        release.await()
      }
    }
    entered.await()

    s.controller.start(model, setOf(BenchProcessor.CPU))
    advanceTimeBy(6_000L)
    runCurrent()
    assertFalse(s.controller.isRunning)
    assertEquals(BenchText.SERVER_BUSY, s.state.notice)
    assertTrue(s.engine.tested.isEmpty())
    assertEquals("Server still owns gate", EngineOwner.SERVER, gate.owner.value)

    release.complete(Unit)
    serverJob.join()
    assertNull(gate.owner.value)
  }

  @Test
  fun benchProceedsOnceServerReleasesGateBeforeTimeout() = runTest {
    val gate = EngineGate()
    val s = Setup(this, gate = gate, serverWaitTimeoutMs = 30_000L)

    val entered = CompletableDeferred<Unit>()
    val release = CompletableDeferred<Unit>()
    val serverJob = launch {
      gate.withEngine(EngineOwner.SERVER) {
        entered.complete(Unit)
        release.await()
      }
    }
    entered.await()

    s.controller.start(model, setOf(BenchProcessor.CPU))
    advanceTimeBy(2_000L)
    assertTrue(s.controller.isRunning)
    assertTrue(s.engine.tested.isEmpty())

    release.complete(Unit)
    serverJob.join()
    advanceUntilIdle()

    assertEquals(listOf(BenchProcessor.CPU), s.engine.tested)
    assertNull(s.state.notice)
    assertNull(gate.owner.value)
  }

  @Test
  fun stoppingBenchWhileWaitingForServerEndsWaitImmediately() = runTest {
    val gate = EngineGate()
    val s = Setup(this, gate = gate, serverWaitTimeoutMs = 30_000L)

    val entered = CompletableDeferred<Unit>()
    val release = CompletableDeferred<Unit>()
    val serverJob = launch {
      gate.withEngine(EngineOwner.SERVER) {
        entered.complete(Unit)
        release.await()
      }
    }
    entered.await()

    s.controller.start(model, setOf(BenchProcessor.CPU))
    advanceTimeBy(500L)
    assertTrue(s.controller.isRunning)

    s.controller.stop()
    runCurrent()
    assertFalse("Stop should end the gate wait immediately", s.controller.isRunning)
    assertEquals(BenchText.STOPPED_EMPTY, s.state.notice)
    assertEquals(EngineOwner.SERVER, gate.owner.value)

    release.complete(Unit)
    serverJob.join()
    assertNull(gate.owner.value)
  }
}
