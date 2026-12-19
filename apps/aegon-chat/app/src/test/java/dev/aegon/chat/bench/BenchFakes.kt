package dev.aegon.chat.bench

import kotlinx.coroutines.delay

/** Finished tests with steady but not perfectly even token times. */
internal object BenchFakes {
  fun measurement(
    load: Double,
    firstToken: Double,
    writing: Double,
    memoryGb: Double? = 2.1,
    startC: Double? = 31.4,
    wave: Int = 0,
  ): BenchMeasurement {
    val step = 1e9 / writing
    // Waves cancel out over the whole answer, so the average stays [writing].
    val steps = (0 until BenchPlan.OUTPUT_TOKENS - 1).map { i -> 1 + 0.05 * Math.sin((i + wave) / 5.0) - 0.06 * Math.cos(i / 17.0) }
    val scale = steps.size / steps.sum()
    var at = 0.0
    val times = listOf(0L) + steps.map { s -> at += s * scale * step; at.toLong() }
    return BenchMeasurement(
      loadNs = (load * 1e9).toLong(),
      promptNs = ((firstToken - load - 0.002) * 1e9).toLong(),
      firstTokenNs = (firstToken * 1e9).toLong(),
      tokenNs = times,
      peakMemoryBytes = memoryGb?.let { (it * 1e9).toLong() },
      startTempC = startC,
    )
  }

  fun run(id: Long, complete: Boolean = true, vararg results: Pair<BenchProcessor, BenchResult>) = BenchRun(
    id = id,
    startedAtMs = id,
    modelId = "gemma-4-E2B-it-q3_m.aegon",
    modelName = "gemma-4-e2b",
    profile = "q3_m",
    entries = results.map { (p, r) -> BenchEntry(p, r) },
    complete = complete,
  )

  fun trace(start: Long, m: BenchMeasurement, tokens: Int): BenchTrace = BenchTrace().apply {
    onStart(start)
    onLoaded(start + m.loadNs)
    onPromptStart(start + m.firstTokenNs - m.promptNs)
    m.tokenNs.take(tokens).forEach { onToken(start + m.firstTokenNs + it) }
  }
}

internal class FakeProbe : DeviceProbe {
  @Volatile var temp: Double? = 30.0
  @Volatile var memory: ProcessMemory? = ProcessMemory(500_000_000L, 4_000_000_000L)
  override fun memory() = memory
  override fun batteryTempC() = temp
}

/** Plays a test on the given clock: 100 ms load, 200 ms reading, 10 ms per token. */
internal class FakeBenchEngine(private val clockNs: () -> Long) : BenchEngine {
  val tested = mutableListOf<BenchProcessor>()
  var failing = emptyMap<BenchProcessor, Throwable>()
  var onTest: (BenchProcessor) -> Unit = {}
  var running = 0

  override suspend fun test(
    modelPath: String,
    processor: BenchProcessor,
    trace: BenchTrace,
    isStopped: () -> Boolean,
  ): Boolean {
    check(++running == 1) { "two tests at once" }
    try {
      tested += processor
      trace.onStart(clockNs())
      delay(100)
      failing[processor]?.let { throw it }
      trace.onLoaded(clockNs())
      trace.onPromptStart(clockNs())
      onTest(processor)
      delay(200)
      trace.onToken(clockNs())
      repeat(trace.outputTokens - 1) {
        if (isStopped()) return false
        delay(10)
        trace.onToken(clockNs())
      }
      return true
    } finally {
      running--
    }
  }
}
