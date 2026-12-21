package dev.aegon.chat.bench

import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream

/**
 * Keeps the newest runs in one small file. A run that cannot be read is skipped; a file that cannot be read
 * at all is set aside, so a damaged file never stops Bench and is never silently overwritten.
 */
class BenchStore(private val file: File) {
  @Synchronized
  fun load(): List<BenchRun> {
    if (!file.exists()) return emptyList()
    return try {
      val root = JSONObject(file.readText())
      val version = root.getInt("version")
      require(version == VERSION) { "Unknown version $version" }
      val runs = root.getJSONArray("runs")
      (0 until runs.length())
        .mapNotNull { i -> runCatching { readRun(runs.getJSONObject(i)) }.getOrNull() }
        .distinctBy { it.id }
        .sortedByDescending { it.id }
        .take(MAX_RUNS)
    } catch (e: Exception) {
      Log.w(TAG, "Past runs could not be read: ${e.message}")
      val aside = File(file.parentFile, "${file.name}.damaged")
      aside.delete()
      file.renameTo(aside)
      emptyList()
    }
  }

  @Synchronized
  fun save(runs: List<BenchRun>) {
    val root = JSONObject()
      .put("version", VERSION)
      .put("runs", JSONArray(runs.sortedByDescending { it.id }.take(MAX_RUNS).map(::writeRun)))
    file.parentFile?.mkdirs()
    val tmp = File(file.parentFile, "${file.name}.tmp")
    FileOutputStream(tmp).use {
      it.write(root.toString().toByteArray())
      it.fd.sync()
    }
    if (!tmp.renameTo(file)) {
      tmp.delete()
      throw java.io.IOException("Could not replace ${file.name}")
    }
  }

  private fun writeRun(run: BenchRun) = JSONObject()
    .put("id", run.id)
    .put("startedAtMs", run.startedAtMs)
    .put("modelId", run.modelId)
    .put("modelName", run.modelName)
    .put("profile", run.profile)
    .put("complete", run.complete)
    .put("entries", JSONArray(run.entries.map(::writeEntry)))

  private fun writeEntry(entry: BenchEntry): JSONObject {
    val json = JSONObject().put("processor", entry.processor.id)
    when (val result = entry.result) {
      BenchResult.NotRun -> json.put("result", "not_run")
      is BenchResult.Failed -> json.put("result", "failed").put("message", result.message).put("detail", result.detail)
      is BenchResult.Done -> {
        val m = result.measurement
        json.put("result", "done")
          .put("loadNs", m.loadNs)
          .put("promptNs", m.promptNs)
          .put("firstTokenNs", m.firstTokenNs)
          .put("tokenNs", JSONArray(m.tokenNs))
          .put("peakMemoryBytes", m.peakMemoryBytes)
          .put("startTempC", m.startTempC)
      }
    }
    return json
  }

  private fun readRun(json: JSONObject): BenchRun {
    val entries = json.getJSONArray("entries")
    return BenchRun(
      id = json.getLong("id"),
      startedAtMs = json.getLong("startedAtMs"),
      modelId = json.getString("modelId"),
      modelName = json.getString("modelName"),
      profile = json.getString("profile"),
      complete = json.getBoolean("complete"),
      entries = (0 until entries.length()).map { readEntry(entries.getJSONObject(it)) },
    ).also { require(!it.isEmpty) }
  }

  private fun readEntry(json: JSONObject): BenchEntry {
    val processor = requireNotNull(BenchProcessor.byId(json.getString("processor")))
    val result = when (val kind = json.getString("result")) {
      "not_run" -> BenchResult.NotRun
      "failed" -> BenchResult.Failed(json.getString("message"), json.optString("detail").takeIf { it.isNotEmpty() })
      "done" -> BenchResult.Done(readMeasurement(json))
      else -> throw IllegalArgumentException("Unknown result $kind")
    }
    return BenchEntry(processor, result)
  }

  private fun readMeasurement(json: JSONObject): BenchMeasurement {
    val times = json.getJSONArray("tokenNs")
    val tokenNs = (0 until times.length()).map { times.getLong(it) }
    require(tokenNs.size == BenchPlan.OUTPUT_TOKENS && tokenNs.zipWithNext().all { (a, b) -> b >= a })
    return BenchMeasurement(
      loadNs = json.getLong("loadNs"),
      promptNs = json.getLong("promptNs"),
      firstTokenNs = json.getLong("firstTokenNs"),
      tokenNs = tokenNs,
      peakMemoryBytes = if (json.isNull("peakMemoryBytes")) null else json.getLong("peakMemoryBytes"),
      startTempC = if (json.isNull("startTempC")) null else json.getDouble("startTempC"),
    ).also { require(it.loadNs > 0 && it.promptNs > 0 && it.firstTokenNs >= it.loadNs && tokenNs.last() > 0) }
  }

  companion object {
    const val VERSION = 1
    const val MAX_RUNS = 50
    private const val TAG = "AegonBench"
  }
}
