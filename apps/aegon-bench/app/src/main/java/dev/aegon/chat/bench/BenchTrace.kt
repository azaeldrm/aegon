package dev.aegon.chat.bench

class BenchTrace(val outputTokens: Int = BenchPlan.OUTPUT_TOKENS) {
  @Volatile var startNs: Long = 0L
    private set

  @Volatile var loadedNs: Long = 0L
    private set

  @Volatile var promptStartNs: Long = 0L
    private set

  @Volatile var tokenCount: Int = 0
    private set

  @Volatile var peakMemoryBytes: Long? = null

  private val times = LongArray(outputTokens)

  fun onStart(ns: Long) { startNs = ns }
  fun onLoaded(ns: Long) { loadedNs = ns }
  fun onPromptStart(ns: Long) { promptStartNs = ns }

  fun onToken(ns: Long) {
    val index = tokenCount
    times[index] = ns
    tokenCount = index + 1
  }

  fun tokenNs(index: Int): Long = times[index]

  fun measurement(peakMemoryBytes: Long?, startTempC: Double?): BenchMeasurement {
    check(tokenCount == outputTokens) { "Only $tokenCount of $outputTokens tokens were written" }
    val first = times[0]
    return BenchMeasurement(
      loadNs = loadedNs - startNs,
      promptNs = first - promptStartNs,
      firstTokenNs = first - startNs,
      tokenNs = times.map { it - first },
      peakMemoryBytes = peakMemoryBytes,
      startTempC = startTempC,
    )
  }
}

enum class BenchStage {
  STARTING,
  LOADING,
  READING,

  HOLDING,
  WRITING,
}

data class BenchMoment(
  val stage: BenchStage,
  val clockNs: Long = 0L,
  val loadNs: Long = 0L,
  val readingRate: Double? = null,
  val tokens: Int = 0,
  val writingRate: Double? = null,
) {
  companion object {
    const val HOLD_NS = 700_000_000L

    fun of(trace: BenchTrace?, nowNs: Long, holdNs: Long = HOLD_NS): BenchMoment {
      val start = trace?.startNs ?: 0L
      if (trace == null || start == 0L) return BenchMoment(BenchStage.STARTING)
      val tokens = trace.tokenCount
      val loaded = trace.loadedNs
      if (tokens == 0) {
        val clock = (nowNs - start).coerceAtLeast(0L)
        return if (loaded == 0L) {
          BenchMoment(BenchStage.LOADING, clock, clock)
        } else {
          BenchMoment(BenchStage.READING, clock.coerceAtLeast(loaded - start), loaded - start)
        }
      }
      val first = trace.tokenNs(0)
      val all = tokens == trace.outputTokens
      return BenchMoment(
        stage = if (nowNs - first < holdNs) BenchStage.HOLDING else BenchStage.WRITING,
        clockNs = first - start,
        loadNs = loaded - start,
        readingRate = BenchMath.rate(BenchPlan.PROMPT_TOKENS, first - trace.promptStartNs),
        tokens = tokens,
        writingRate = if (all) {
          BenchMath.rate(tokens - 1, trace.tokenNs(tokens - 1) - first)
        } else {
          BenchMath.trailingRate(tokens, trace::tokenNs)
        },
      )
    }
  }
}
