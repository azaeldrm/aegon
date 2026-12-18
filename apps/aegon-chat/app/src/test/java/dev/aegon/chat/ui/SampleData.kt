package dev.aegon.chat.ui

import dev.aegon.chat.chat.ChatRole
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.chat.ChatUiMessage
import dev.aegon.chat.chat.TurnStats
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelFormat
import java.io.File

/** State for the screen renders. The numbers match the design deck so both can be compared side by side. */
internal object SampleData {
  val device = DeviceProfile(
    name = "Galaxy S24 Ultra",
    totalRamBytes = 11_700_000_000L,
    ramLabel = "12 GB RAM",
    chipLabel = "Hexagon NPU",
  )

  fun model(
    family: String,
    fileName: String,
    size: Long,
    quant: String? = "q3_m",
    format: ModelFormat = ModelFormat.AEGON,
  ) = InstalledModel(
    id = fileName,
    file = File("/data/models/$fileName"),
    allFiles = listOf(File("/data/models/$fileName")),
    format = format,
    sizeBytes = size,
    familyLabel = family,
    quantTag = quant,
    templateFamily = ChatTemplateFamily.AUTO,
  )

  val gemma = model("Gemma 4 E2B", "gemma-4-E2B-it-q3_m.aegon", 2_270_000_000L)
  val qwen = model("Qwen3.5-2B", "Qwen3.5-2B-q3_m.aegon", 910_000_000L)
  val oldRaw = model("Qwen3.5-4B", "Qwen3.5-4B-Q4_K_M.gguf", 2_740_937_888L, "Q4_K_M", ModelFormat.GGUF)

  val question = ChatUiMessage(1, ChatRole.USER, "Explain what the KV cache does, briefly.")
  private const val ANSWER = "The KV cache keeps the keys and values already computed for earlier tokens, so each " +
    "new token only attends to them instead of re-reading the whole prompt. It trades memory for speed: decode " +
    "stays fast, and the cache grows with the context."

  private val stats = TurnStats(
    backendLabel = Backend.HEXAGON.badgeLabel,
    ttftMs = 230.0,
    prefillTokensPerSec = 132.8,
    decodeTokensPerSec = 19.07,
    promptTokens = 31,
    outputTokens = 61,
    contextTokens = 92,
  )

  val thinking = listOf(question, ChatUiMessage(2, ChatRole.ASSISTANT, "", isStreaming = true))
  val streaming = listOf(question, ChatUiMessage(2, ChatRole.ASSISTANT, ANSWER.take(82), isStreaming = true))
  val done = listOf(question, ChatUiMessage(2, ChatRole.ASSISTANT, ANSWER, stats = stats))
  val failed = listOf(
    question,
    ChatUiMessage(2, ChatRole.ASSISTANT, "", error = "Failed to map /data/models/gemma-4-E2B-it-q3_m.aegon: out of memory"),
  )
  val markdown = listOf(
    ChatUiMessage(1, ChatRole.USER, "Show me the formatting."),
    ChatUiMessage(
      2,
      ChatRole.ASSISTANT,
      """
      ## Reverse a list
      Use `asReversed()` for a **view**, or build a new list:

      ```kotlin
      fun <T> reverse(items: List<T>): List<T> {
        val out = ArrayList<T>(items.size)
        for (i in items.indices.reversed()) out += items[i]
        return out
      }
      ```

      - Constant memory for the view
      - A copy needs *O(n)* memory
        - but it is independent

      1. Pick one
      2. Measure it

      > A view changes when the original changes.

      | Way | Memory | Copies |
      |:----|:------:|------:|
      | view | O(1) | 0 |
      | copy | O(n) | 1 |
      """.trimIndent(),
      stats = stats.copy(
        backendLabel = Backend.HYBRID.badgeLabel,
        prefillTokensPerSec = 536.2,
        decodeTokensPerSec = 22.28,
        outputTokens = 140,
      ),
    ),
  )
}
