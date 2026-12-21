package dev.aegon.chat.bench

import android.util.Log
import dev.aegon.chat.server.EngineGate
import dev.aegon.chat.server.EngineOwner
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** The rule between two tests: long enough to settle, cool enough to compare, never endless. */
object Cooling {
  const val MIN_NS = 10_000_000_000L
  const val MAX_NS = 60_000_000_000L
  const val TOLERANCE_C = 1.0

  fun isDone(waitedNs: Long, firstStartC: Double?, nowC: Double?): Boolean = when {
    waitedNs < MIN_NS -> false
    waitedNs >= MAX_NS -> true
    // Without a sensor nothing shows that the phone cooled down, so it gets the full time.
    firstStartC == null || nowC == null -> false
    else -> nowC <= firstStartC + TOLERANCE_C + 1e-6
  }
}

sealed interface BenchStep {
  /** Making room: Chat's model is freed first. */
  data object Preparing : BenchStep
  data class Testing(val trace: BenchTrace) : BenchStep
  data class CoolingDown(val sinceNs: Long) : BenchStep
}

data class LiveBench(
  val run: BenchRun,
  val processor: BenchProcessor,
  val step: BenchStep = BenchStep.Preparing,
  val batteryTempC: Double? = null,
  /** Stop was asked for; the engine finishes the call it is in. */
  val stopping: Boolean = false,
)

data class BenchState(
  val live: LiveBench? = null,
  val runs: List<BenchRun> = emptyList(),
  /** A run that just ended and has not been shown yet. */
  val freshRunId: Long? = null,
  val notice: String? = null,
)

/**
 * Runs one benchmark at a time, one processor after another. It lives as long as the app, so a run goes on
 * while the user looks at another tab or turns the phone. Call it from the main thread.
 */
class BenchController internal constructor(
  private val engine: BenchEngine,
  private val probe: DeviceProbe,
  private val store: BenchStore,
  private val scope: CoroutineScope,
  /** Frees Chat's model and pauses other heavy work. False when that did not work out. */
  private val makeRoom: suspend () -> Boolean,
  private val io: CoroutineDispatcher = Dispatchers.IO,
  private val clockNs: () -> Long = System::nanoTime,
  private val wallMs: () -> Long = System::currentTimeMillis,
  private val gate: EngineGate = EngineGate(),
  /** Stops Chat's own turn before waiting for [gate] so Bench never waits on Chat after user confirmation. */
  private val stopChatBeforeBench: () -> Unit = {},
  private val serverWaitTimeoutMs: Long = SERVER_WAIT_TIMEOUT_MS,
) {
  private enum class Stop { USER, BACKGROUND }

  private val _state = MutableStateFlow(BenchState())
  val state: StateFlow<BenchState> = _state.asStateFlow()

  @Volatile private var stop: Stop? = null
  @Volatile private var skipCooling = false
  private val gateWaitLock = Any()
  private var gateWaitJob: Job? = null
  private var holdingGate: Boolean = false
  private val loading: Job = scope.launch {
    val runs = withContext(io) { store.load() }
    _state.update { it.copy(runs = runs) }
  }

  val isRunning: Boolean
    get() = _state.value.live != null

  /** The model being tested right now; it must not be deleted. */
  val modelInUse: String?
    get() = _state.value.live?.run?.modelId

  fun start(model: BenchModel, processors: Set<BenchProcessor>): Job? {
    val order = BenchProcessor.entries.filter { it in processors && model.supports(it) }
    if (isRunning || order.isEmpty()) return null
    val now = wallMs()
    val run = BenchRun(
      id = now,
      startedAtMs = now,
      modelId = model.id,
      modelName = model.name,
      profile = model.profile,
      entries = order.map { BenchEntry(it) },
      complete = false,
    )
    stop = null
    skipCooling = false
    _state.update { it.copy(live = LiveBench(run, order.first()), notice = null, freshRunId = null) }
    return scope.launch {
      loading.join()
      // Ids order the list, so they only ever grow, even if the phone's clock was set back.
      val newest = _state.value.runs.maxOfOrNull { it.id } ?: 0L
      var current = if (run.id > newest) run else run.copy(id = newest + 1)
      var problem: String? = null
      try {
        stopChatBeforeBench()
        if (stop == null) {
          val acquired = acquireGateOrStop {
            if (stop != null) {
              current
            } else if (!makeRoom()) {
              problem = BenchText.NO_ROOM
              current
            } else {
              runAll(current, model, order)
            }
          }
          if (acquired != null) {
            current = acquired
          } else if (stop == null) {
            problem = BenchText.SERVER_BUSY
          }
        }
      } catch (t: Throwable) {
        Log.e(TAG, "Benchmark ended unexpectedly", t)
        current = _state.value.live?.run ?: current
        problem = "The benchmark ended unexpectedly."
        if (t is CancellationException) throw t
      } finally {
        finish(current, problem)
      }
    }
  }

  fun stop() = requestStop(Stop.USER)

  /** The app left the screen: the system slows it down there, so the numbers would not be comparable. */
  fun onBackground() = requestStop(Stop.BACKGROUND)

  fun skipCooling() {
    skipCooling = true
  }

  fun dismissNotice() = _state.update { it.copy(notice = null) }

  fun onFreshRunShown() = _state.update { it.copy(freshRunId = null) }

  private fun requestStop(reason: Stop) {
    if (!isRunning) return
    if (stop == null) stop = reason
    updateLive { it.copy(stopping = true) }
    val waitToCancel = synchronized(gateWaitLock) {
      if (!holdingGate) gateWaitJob else null
    }
    waitToCancel?.cancel()
  }

  private suspend fun <T> acquireGateOrStop(block: suspend () -> T): T? {
    var enteredBlock = false
    return try {
      coroutineScope {
        val deferred = async {
          gate.withEngineOrNull(EngineOwner.BENCH, serverWaitTimeoutMs) {
            synchronized(gateWaitLock) {
              holdingGate = true
              gateWaitJob = null
            }
            enteredBlock = true
            try {
              block()
            } finally {
              synchronized(gateWaitLock) {
                holdingGate = false
              }
            }
          }
        }
        synchronized(gateWaitLock) {
          if (stop != null && !holdingGate) {
            deferred.cancel()
          } else if (!holdingGate) {
            gateWaitJob = deferred
          }
        }
        try {
          deferred.await()
        } finally {
          synchronized(gateWaitLock) {
            if (gateWaitJob === deferred) gateWaitJob = null
            holdingGate = false
          }
        }
      }
    } catch (ce: CancellationException) {
      if (stop != null && !enteredBlock) null else throw ce
    }
  }

  private suspend fun runAll(start: BenchRun, model: BenchModel, order: List<BenchProcessor>): BenchRun {
    var run = start
    var firstStartC: Double? = null
    for ((index, processor) in order.withIndex()) {
      if (stop != null) return run
      if (index > 0) {
        coolDown(run, processor, firstStartC)
        if (stop != null) return run
      }
      val startC = withContext(io) { probe.batteryTempC() }
      if (index == 0) firstStartC = startC
      val result = test(run, model, processor, startC) ?: return run
      run = run.with(processor, result).copy(complete = processor == order.last())
      updateLive { it.copy(run = run) }
      // Kept right away: a phone that runs out of memory on the next test must not lose this one.
      keep(run)
    }
    return run
  }

  /** Null when the test was stopped: half a test is not a result. */
  private suspend fun test(
    run: BenchRun,
    model: BenchModel,
    processor: BenchProcessor,
    startC: Double?,
  ): BenchResult? = coroutineScope {
    val trace = BenchTrace()
    val peak = PeakMemory(withContext(io) { probe.memory() })
    updateLive { it.copy(run = run, processor = processor, step = BenchStep.Testing(trace), batteryTempC = startC) }
    val sampler = launch(io) { sample(trace, peak) }
    val finished = try {
      Result.success(engine.test(model.path, processor, trace) { stop != null })
    } catch (e: kotlinx.coroutines.CancellationException) {
      throw e
    } catch (t: Throwable) {
      Log.w(TAG, "${processor.id} failed", t)
      Result.failure(t)
    }
    sampler.cancelAndJoin()
    finished.fold(
      onSuccess = { done ->
        if (!done) return@fold null
        val bytes = withContext(io) { peak.apply { add(probe.memory()) }.bytes }
        BenchResult.Done(trace.measurement(bytes, startC))
      },
      onFailure = { if (stop != null) null else BenchText.failure(it, trace) },
    )
  }

  /** Runs beside the engine on another thread; the engine never waits for it. */
  private suspend fun sample(trace: BenchTrace, peak: PeakMemory) = coroutineScope {
    var tick = 0
    while (isActive) {
      peak.add(probe.memory())
      trace.peakMemoryBytes = peak.bytes
      if (++tick % TEMPERATURE_EVERY == 0) showTemperature(probe.batteryTempC())
      delay(SAMPLE_MS)
    }
  }

  private suspend fun coolDown(run: BenchRun, next: BenchProcessor, firstStartC: Double?) {
    skipCooling = false
    val since = clockNs()
    updateLive { it.copy(run = run, processor = next, step = BenchStep.CoolingDown(since)) }
    while (stop == null && !skipCooling) {
      val now = withContext(io) { probe.batteryTempC() }
      showTemperature(now)
      if (Cooling.isDone(clockNs() - since, firstStartC, now)) return
      delay(COOLING_POLL_MS)
    }
  }

  private fun showTemperature(celsius: Double?) {
    if (_state.value.live?.batteryTempC != celsius) updateLive { it.copy(batteryTempC = celsius) }
  }

  private suspend fun keep(run: BenchRun) {
    val runs = (listOf(run) + _state.value.runs.filterNot { it.id == run.id }).take(BenchStore.MAX_RUNS)
    _state.update { it.copy(runs = runs) }
    withContext(io) {
      runCatching { store.save(runs) }.onFailure { Log.w(TAG, "Run not saved: ${it.message}") }
    }
  }

  private fun finish(run: BenchRun, problem: String?) {
    val reason = stop
    _state.update {
      it.copy(
        live = null,
        freshRunId = run.id.takeUnless { run.isEmpty },
        notice = when {
          problem != null -> problem
          reason == Stop.BACKGROUND && !run.complete -> BenchText.BACKGROUND_STOP
          reason == Stop.USER && run.isEmpty -> BenchText.STOPPED_EMPTY
          else -> null
        },
      )
    }
  }

  private fun updateLive(change: (LiveBench) -> LiveBench) =
    _state.update { state -> state.copy(live = state.live?.let(change)) }

  companion object {
    internal const val SERVER_WAIT_TIMEOUT_MS = 30_000L
    private const val TAG = "AegonBench"
    private const val SAMPLE_MS = 100L
    private const val TEMPERATURE_EVERY = 10
    private const val COOLING_POLL_MS = 250L
  }
}
