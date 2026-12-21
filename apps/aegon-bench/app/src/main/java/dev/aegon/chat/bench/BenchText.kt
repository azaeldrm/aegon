package dev.aegon.chat.bench

import dev.aegon.chat.engine.AegonNative
import dev.aegon.chat.engine.AegonNativeException
import dev.aegon.chat.models.UserText
import java.io.FileNotFoundException
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

/** Numbers and sentences of Bench, in one place so every screen says them the same way. */
object BenchText {
  const val BACKGROUND_STOP =
    "The benchmark stopped because Aegon left the screen. Numbers from the background could not be compared."
  const val STOPPED_EMPTY = "Stopped before a processor was finished, so there is nothing to keep."
  const val NO_ROOM = "The benchmark could not start because the model being prepared did not pause. Try again."
  const val SERVER_BUSY =
    "The benchmark could not start because the local server is still answering a request. Try again when it finishes."
  const val MEMORY_NOTE =
    "Memory is what the app itself used. Memory that only the GPU or the NPU can see is not included."
  const val HYBRID_LOAD_NOTE =
    "This model is too large for both processors at once, so hybrid loads them during prefill. " +
      "That time counts as prefill, not as load."

  fun writing(rate: Double): String = number(rate, 2)
  fun reading(rate: Double): String = number(rate, 1)
  fun seconds(seconds: Double): String = number(seconds, 2)
  fun shortSeconds(seconds: Double): String = number(seconds, 1) + " s"
  fun clock(ns: Long): String = number(ns / 1e9, 3)

  /** GB as in the rest of the app: a billion bytes. */
  fun gigabytes(bytes: Long): String = number(bytes / 1e9, 2)
  fun temperature(celsius: Double): String = number(celsius, 1)

  private fun number(value: Double, decimals: Int) = String.format(Locale.US, "%.${decimals}f", value)

  fun processors(run: BenchRun): String {
    val all = run.entries.size
    val noun = if (all == 1) "processor" else "processors"
    return if (run.complete) "$all $noun" else "${run.done.size} of $all $noun · incomplete"
  }

  fun date(ms: Long, nowMs: Long, zone: ZoneId, use24Hours: Boolean): String {
    val then = Instant.ofEpochMilli(ms).atZone(zone)
    val today = Instant.ofEpochMilli(nowMs).atZone(zone).toLocalDate()
    val day = when (then.toLocalDate()) {
      today -> "Today"
      today.minusDays(1) -> "Yesterday"
      else -> then.format(DateTimeFormatter.ofPattern(if (then.year == today.year) "d MMM" else "d MMM yyyy", Locale.US))
    }
    return "$day ${then.format(DateTimeFormatter.ofPattern(if (use24Hours) "HH:mm" else "h:mm a", Locale.US))}"
  }

  /** A failed test in plain words. [trace] tells how far it came. */
  fun failure(error: Throwable, trace: BenchTrace): BenchResult.Failed {
    val said = error.message.orEmpty()
    val status = (error as? AegonNativeException)?.statusCode
    val message = when {
      error is FileNotFoundException || status == AegonNative.STATUS_ERR_IO -> "The model could not be read"
      error is OutOfMemoryError || status == AegonNative.STATUS_ERR_OOM ||
        said.contains("out of memory", ignoreCase = true) -> "Not enough memory for this model"
      said.contains("context full") || said.contains("context length exceeded") ->
        "This model has no room for the ${BenchPlan.NEEDED_TOKENS} tokens of the test"
      trace.loadedNs == 0L -> "Could not load this model"
      trace.tokenCount == 0 -> "Failed during prefill"
      else -> "Failed during decode"
    }
    return BenchResult.Failed(message, UserText.plain(said).trim().takeIf { it.isNotEmpty() })
  }

  /** The text behind "Copy numbers". */
  fun copy(run: BenchRun, processor: BenchProcessor, m: BenchMeasurement, device: String, date: String): String =
    buildString {
      appendLine("${run.modelName} · ${run.profile} on ${processor.label}")
      appendLine("Prefill: ${reading(m.readingRate)} tok/s (${BenchPlan.PROMPT_TOKENS} tokens)")
      appendLine("Decode: ${writing(m.writingRate)} tok/s (${BenchPlan.OUTPUT_TOKENS} tokens)")
      appendLine("Load: ${seconds(m.loadSeconds)} s")
      appendLine("Time to first token: ${seconds(m.firstTokenSeconds)} s")
      m.peakMemoryBytes?.let { appendLine("Peak memory: ${gigabytes(it)} GB (app only, without GPU and NPU memory)") }
      m.startTempC?.let { appendLine("Battery at start: ${temperature(it)} °C") }
      append("$device · $date")
    }
}
