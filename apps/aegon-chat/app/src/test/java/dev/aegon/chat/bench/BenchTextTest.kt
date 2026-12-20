package dev.aegon.chat.bench

import dev.aegon.chat.engine.AegonNative
import dev.aegon.chat.engine.AegonNativeException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test
import java.io.FileNotFoundException
import java.time.LocalDateTime
import java.time.ZoneOffset

class BenchTextTest {
  private fun ms(text: String) = LocalDateTime.parse(text).toInstant(ZoneOffset.UTC).toEpochMilli()
  private fun date(then: String, use24: Boolean = true) =
    BenchText.date(ms(then), ms("2026-03-02T12:00:00"), ZoneOffset.UTC, use24)

  @Test
  fun datesAreShort() {
    assertEquals("Today 09:04", date("2026-03-02T09:04:00"))
    assertEquals("Today 9:04 PM", date("2026-03-02T21:04:00", use24 = false))
    assertEquals("Yesterday 21:04", date("2026-03-01T21:04:00"))
    assertEquals("14 Feb 08:00", date("2026-02-14T08:00:00"))
    assertEquals("30 Dec 2025 08:00", date("2025-12-30T08:00:00"))
  }

  @Test
  fun failuresAreSaidInPlainWords() {
    val notLoaded = BenchTrace()
    val loaded = BenchTrace().apply { onStart(1); onLoaded(2) }
    val writing = BenchTrace().apply { onStart(1); onLoaded(2); onToken(3) }
    fun said(e: Throwable, trace: BenchTrace) = BenchText.failure(e, trace).message
    val engine = AegonNativeException(-99, "dsp says no")
    assertEquals("Could not load this model", said(engine, notLoaded))
    assertEquals("Failed during prefill", said(engine, loaded))
    assertEquals("Failed during decode", said(engine, writing))
    assertEquals("The model could not be read", said(FileNotFoundException("x"), notLoaded))
    assertEquals("Not enough memory for this model", said(AegonNativeException(AegonNative.STATUS_ERR_OOM, ""), loaded))
    assertNull(BenchText.failure(AegonNativeException(AegonNative.STATUS_ERR_OOM, ""), loaded).detail)
    assertEquals(
      "This model has no room for the 640 tokens of the test",
      said(AegonNativeException(-6, "prefill failed: context length exceeded"), loaded),
    )
    // The same status code is also used for other trouble, which must not be blamed on the context.
    assertEquals("Failed during prefill", said(AegonNativeException(-6, "device lost"), loaded))
  }

  @Test
  fun copiedNumbersSayWhatTheyAre() {
    val m = BenchFakes.measurement(0.91, 2.13, 19.07)
    val run = BenchFakes.run(1, true, BenchProcessor.HEXAGON to BenchResult.Done(m))
    val text = BenchText.copy(run, BenchProcessor.HEXAGON, m, "Galaxy S24 Ultra · 12 GB", "Today 21:04")
    assertEquals(
      """
      gemma-4-e2b · q3_m on HEXAGON
      Prefill: 420.4 tok/s (512 tokens)
      Decode: 19.07 tok/s (128 tokens)
      Load: 0.91 s
      Time to first token: 2.13 s
      Peak memory: 2.10 GB (app only, without GPU and NPU memory)
      Battery at start: 31.4 °C
      Galaxy S24 Ultra · 12 GB · Today 21:04
      """.trimIndent(),
      text,
    )
  }

  @Test
  fun onlyTheLargestQwenModelsLoadWhileReading() {
    val done = BenchResult.Done(BenchFakes.measurement(0.1, 9.0, 5.0))
    fun notes(name: String, processor: BenchProcessor) =
      BenchFakes.run(1, true, processor to done).copy(modelName = name).hybridLoadsWhileReading
    assertEquals(true, notes("qwen4-35b-a3b", BenchProcessor.HYBRID))
    assertEquals(false, notes("qwen4-35b-a3b", BenchProcessor.VULKAN))
    assertEquals(false, notes("qwen3.5-2b", BenchProcessor.HYBRID))
  }

  @Test
  fun thePromptIsAlwaysExactlyAsLong() {
    val words: (String) -> IntArray = { text -> text.split(" ").indices.toList().toIntArray() }
    val prompt = BenchPrompt.tokens(words)
    assertEquals(512, prompt.size)
    assertEquals("the start marker stays", 0, prompt.first())
    // A tokenizer with very long tokens gets more text.
    assertEquals(512, BenchPrompt.tokens { IntArray(it.length / 60) }.size)
    assertThrows(IllegalStateException::class.java) { BenchPrompt.tokens { IntArray(1) } }
  }

  @Test
  fun thePromptKeepsItsQuestionAndDoesNotRepeatItself() {
    // About four tokens for three words, like the supported models.
    val pieces = mutableListOf<String>()
    val prompt = BenchPrompt.tokens { text ->
      pieces.clear()
      text.split(" ").forEachIndexed { i, word -> pieces += word; if (i % 3 == 0) pieces += "" }
      pieces.indices.toList().toIntArray()
    }
    assertEquals(512, prompt.size)
    val read = prompt.map { pieces[it] }.filter { it.isNotEmpty() }
    assertEquals("Answer:", read.last().substringAfterLast('\n'))
    // Text that comes back word for word could be copied instead of written.
    val runs = read.windowed(6)
    assertEquals(runs.size, runs.toSet().size)
  }

  @Test
  fun memoryReadsTheSystemsReport() {
    val status = "Name:\tchat\nVmHWM:\t 3000000 kB\nVmRSS:\t  2000000 kB\nThreads:\t30\n"
    assertEquals(ProcessMemory(2_048_000_000L, 3_072_000_000L), ProcessMemory.parse(status))
    assertNull(ProcessMemory.parse("Name:\tchat\n"))
  }

  @Test
  fun theSystemsRecordOnlyCountsWhenThisTestSetIt() {
    val peak = PeakMemory(ProcessMemory(100, 900))
    peak.add(ProcessMemory(300, 900))
    peak.add(ProcessMemory(200, 900))
    assertEquals(300L, peak.bytes)
    peak.add(ProcessMemory(250, 950))
    assertEquals(950L, peak.bytes)
  }
}
