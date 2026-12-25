package dev.aegon.chat.bench

import android.app.Application
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class)
class BenchStoreTest {
  @get:Rule
  val folder = TemporaryFolder()

  private val file get() = File(folder.root, "bench-runs.json")
  private val store get() = BenchStore(file)
  private val done = BenchResult.Done(BenchFakes.measurement(0.9, 2.1, 20.0))

  private fun run(id: Long) = BenchFakes.run(id, true, BenchProcessor.HEXAGON to done)

  @Test
  fun everyKindOfResultComesBackUnchanged() {
    val runs = listOf(
      BenchFakes.run(
        3, false,
        BenchProcessor.HEXAGON to done,
        BenchProcessor.VULKAN to BenchResult.Failed("Could not load this model", "no device"),
        BenchProcessor.CPU to BenchResult.NotRun,
      ),
      BenchFakes.run(
        2, true,
        BenchProcessor.HEXAGON to BenchResult.Failed("Failed during decode"),
      ),
      BenchFakes.run(1, true, BenchProcessor.CPU to BenchResult.Done(BenchFakes.measurement(1.0, 9.0, 3.0, null, null))),
    )
    store.save(runs)
    assertEquals(runs, store.load())
    assertEquals(listOf("bench-runs.json"), folder.root.list()!!.toList())
  }

  @Test
  fun onlyTheNewestFiftyAreKept() {
    store.save((1L..60L).map(::run))
    val ids = store.load().map { it.id }
    assertEquals((60L downTo 11L).toList(), ids)
    assertTrue("small file", file.length() < 200_000)
  }

  @Test
  fun aMissingFileIsAnEmptyList() = assertEquals(emptyList<BenchRun>(), store.load())

  @Test
  fun aDamagedFileIsSetAsideAndBenchGoesOn() {
    store.save(listOf(run(1)))
    val cut = file.readText().dropLast(40)
    file.writeText(cut)
    assertEquals(emptyList<BenchRun>(), store.load())
    assertFalse(file.exists())
    assertEquals(cut, File(folder.root, "bench-runs.json.damaged").readText())
    store.save(listOf(run(2)))
    assertEquals(listOf(2L), store.load().map { it.id })
  }

  @Test
  fun oneDamagedRunDoesNotTakeTheOthersWithIt() {
    store.save((1L..4L).map(::run))
    val json = JSONObject(file.readText())
    val runs = json.getJSONArray("runs")
    runs.getJSONObject(0).remove("modelName")
    runs.getJSONObject(1).getJSONArray("entries").getJSONObject(0).put("processor", "toaster")
    runs.getJSONObject(2).getJSONArray("entries").getJSONObject(0).getJSONArray("tokenNs").put(5, -1)
    file.writeText(json.toString())
    assertEquals(listOf(1L), store.load().map { it.id })
  }

  @Test
  fun aFileFromANewerAppIsNotOverwritten() {
    file.writeText("""{"version":2,"runs":[]}""")
    assertEquals(emptyList<BenchRun>(), store.load())
    assertTrue(File(folder.root, "bench-runs.json.damaged").exists())
  }

  @Test
  fun storedProcessorIdsAndRunOrderRemainStable() {
    assertEquals(
      "BenchProcessor.id values are persisted in bench-runs.json and must never change or reorder",
      listOf("hexagon", "vulkan", "cpu"),
      BenchProcessor.entries.map { it.id },
    )
    file.writeText(
      """{"version":1,"runs":[{"id":7,"startedAtMs":1000,"modelId":"m","modelName":"m","profile":"q4","complete":true,"entries":[""" +
        """{"processor":"hexagon","result":"failed","message":"skip"},""" +
        """{"processor":"vulkan","result":"not_run"},""" +
        """{"processor":"cpu","result":"not_run"}]}]}""",
    )
    val loaded = store.load()
    assertEquals(1, loaded.size)
    assertEquals(
      listOf(BenchProcessor.HEXAGON, BenchProcessor.VULKAN, BenchProcessor.CPU),
      loaded[0].entries.map { it.processor },
    )
  }

  @Test
  fun retiredHybridEntriesAreSkippedWithoutLosingOtherResults() {
    store.save(
      listOf(
        BenchFakes.run(10, true, BenchProcessor.HEXAGON to done, BenchProcessor.VULKAN to done),
        BenchFakes.run(9, true, BenchProcessor.HEXAGON to done),
      ),
    )
    val json = JSONObject(file.readText())
    val runs = json.getJSONArray("runs")
    val firstEntries = runs.getJSONObject(0).getJSONArray("entries")
    val hybridDone = JSONObject(firstEntries.getJSONObject(0).toString()).put("processor", "hybrid")
    firstEntries.put(hybridDone)
    runs.getJSONObject(1).getJSONArray("entries").getJSONObject(0).put("processor", "hybrid")
    file.writeText(json.toString())

    val loaded = store.load()
    assertEquals(1, loaded.size)
    assertEquals(10L, loaded[0].id)
    assertEquals(listOf(BenchProcessor.HEXAGON, BenchProcessor.VULKAN), loaded[0].entries.map { it.processor })
    assertFalse(File(folder.root, "bench-runs.json.damaged").exists())
  }
}
