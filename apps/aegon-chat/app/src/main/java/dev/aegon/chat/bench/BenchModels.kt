package dev.aegon.chat.bench

import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelNaming
import dev.aegon.chat.models.profileLabel
import dev.aegon.chat.models.shortName

/** What every processor is given: the same prompt length, answer length and context. */
object BenchPlan {
  const val PROMPT_TOKENS = 512
  const val OUTPUT_TOKENS = 128
  const val NEEDED_TOKENS = PROMPT_TOKENS + OUTPUT_TOKENS

  /** The longest context the NPU offers, so every processor is set up alike. Chat's own setting is not used. */
  const val CONTEXT_TOKENS = 2048
  const val SEED = 42L
}

/** A processor that can be tested, in the order the tests run. [id] is stored on disk: never change it. */
enum class BenchProcessor(val id: String, val backend: Backend, val label: String, val hint: String) {
  HEXAGON("hexagon", Backend.HEXAGON, "HEXAGON", "NPU"),
  VULKAN("vulkan", Backend.VULKAN, "VULKAN", "GPU"),
  HYBRID("hybrid", Backend.HYBRID, "HYBRID", "GPU + NPU"),
  CPU("cpu", Backend.CPU, "CPU", "slowest"),
  ;

  /** For sentences and screen readers. */
  val spoken: String
    get() = if (this == CPU) "CPU" else label.lowercase().replaceFirstChar { it.uppercase() }

  companion object {
    val DEFAULT = setOf(HEXAGON, VULKAN, HYBRID)
    fun byId(id: String): BenchProcessor? = entries.firstOrNull { it.id == id }
  }
}

data class BenchModel(
  val id: String,
  val path: String,
  val name: String,
  val profile: String,
  val sizeBytes: Long,
  val vulkanOnly: Boolean = false,
) {
  val badge: String?
    get() = ModelNaming.badge(name)

  fun supports(processor: BenchProcessor): Boolean =
    DeviceFit.supportsBackend(vulkanOnly, processor.backend)

  companion object {
    /** Null when parts of the model are missing, because it cannot run. */
    fun of(model: InstalledModel): BenchModel? =
      if (!model.completeShards) null
      else BenchModel(
        id = model.id,
        path = model.file.absolutePath,
        name = model.shortName,
        profile = model.profileLabel,
        sizeBytes = model.sizeBytes,
        vulkanOnly = model.vulkanOnly,
      )
  }
}

/**
 * One finished test. Times are measured on the engine's own thread with one monotonic clock.
 * [tokenNs] holds when each written token was ready, counted from the first one (so it starts with 0).
 */
data class BenchMeasurement(
  val loadNs: Long,
  val promptNs: Long,
  val firstTokenNs: Long,
  val tokenNs: List<Long>,
  val peakMemoryBytes: Long?,
  val startTempC: Double?,
) {
  val loadSeconds: Double get() = loadNs / 1e9
  val firstTokenSeconds: Double get() = firstTokenNs / 1e9
  val readingRate: Double get() = BenchMath.rate(BenchPlan.PROMPT_TOKENS, promptNs) ?: 0.0

  /** The first token comes from reading the prompt, so writing covers the ones after it. */
  val writingRate: Double get() = BenchMath.rate(tokenNs.size - 1, tokenNs.last() - tokenNs.first()) ?: 0.0
  val speedLine: List<SpeedPoint> get() = BenchMath.speedLine(tokenNs)
}

sealed interface BenchResult {
  /** Waiting for its turn, or never reached because the run ended early. */
  data object NotRun : BenchResult
  data class Done(val measurement: BenchMeasurement) : BenchResult

  /** [message] is the plain sentence on the screen, [detail] what the engine said. */
  data class Failed(val message: String, val detail: String? = null) : BenchResult
}

data class BenchEntry(val processor: BenchProcessor, val result: BenchResult = BenchResult.NotRun) {
  val measurement: BenchMeasurement?
    get() = (result as? BenchResult.Done)?.measurement
}

/** One run: a model, and what each chosen processor did with it. */
data class BenchRun(
  val id: Long,
  val startedAtMs: Long,
  val modelId: String,
  val modelName: String,
  val profile: String,
  val entries: List<BenchEntry>,
  /** True once every chosen processor had its turn, whether it worked or failed. */
  val complete: Boolean,
) {
  val done: List<BenchEntry> get() = entries.filter { it.result is BenchResult.Done }
  val isEmpty: Boolean get() = entries.all { it.result is BenchResult.NotRun }

  fun with(processor: BenchProcessor, result: BenchResult) =
    copy(entries = entries.map { if (it.processor == processor) it.copy(result = result) else it })

  /**
   * The largest Qwen4 models do not fit on two processors at once. Hybrid then loads each one while it
   * reads the prompt, so that time counts as reading and not as load.
   */
  val hybridLoadsWhileReading: Boolean
    get() = modelName.startsWith("qwen4", ignoreCase = true) && ModelNaming.badge(modelName) == "MoE" &&
      entries.any { it.processor == BenchProcessor.HYBRID && it.result is BenchResult.Done }
}
