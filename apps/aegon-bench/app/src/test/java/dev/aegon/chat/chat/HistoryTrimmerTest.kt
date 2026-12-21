package dev.aegon.chat.chat

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class HistoryTrimmerTest {
  private val onePerChar: (String) -> Int = { it.length }

  @Test
  fun keepsAllHistoryWhenWithinBudget() {
    val history = listOf(
      ChatMessage(ChatRole.USER, "hello"),
      ChatMessage(ChatRole.ASSISTANT, "hi there"),
      ChatMessage(ChatRole.USER, "how are you?"),
      ChatMessage(ChatRole.ASSISTANT, "doing well"),
    )
    val result = HistoryTrimmer.trimToBudget(
      systemPrompt = "Be concise.",
      priorHistory = history,
      nextUserMessage = "tell me a joke",
      contextWindowTokens = 4096,
      maxOutputTokens = 512,
      tokenCounter = onePerChar,
    )

    assertEquals(history, result.keptMessages)
    assertEquals(0, result.droppedMessages)
    assertTrue(result.estimatedPromptTokens <= 4096 - 512 - HistoryTrimmer.DEFAULT_SAFETY_MARGIN_TOKENS)

    val promptMessages = result.toPromptMessages("Be concise.", "tell me a joke")
    assertEquals(6, promptMessages.size)
    assertEquals(ChatMessage(ChatRole.SYSTEM, "Be concise."), promptMessages.first())
    assertEquals(ChatMessage(ChatRole.USER, "tell me a joke"), promptMessages.last())
  }

  @Test
  fun dropsOldestTurnsFirstAndKeepsNewestPairs() {
    val history = listOf(
      ChatMessage(ChatRole.USER, "u1_" + "a".repeat(80)),
      ChatMessage(ChatRole.ASSISTANT, "m1_" + "b".repeat(80)),
      ChatMessage(ChatRole.USER, "u2_" + "c".repeat(80)),
      ChatMessage(ChatRole.ASSISTANT, "m2_" + "d".repeat(80)),
      ChatMessage(ChatRole.USER, "u3_" + "e".repeat(80)),
      ChatMessage(ChatRole.ASSISTANT, "m3_" + "f".repeat(80)),
    )
    val result = HistoryTrimmer.trimToBudget(
      systemPrompt = "s".repeat(20),
      priorHistory = history,
      nextUserMessage = "n".repeat(10),
      contextWindowTokens = 500,
      maxOutputTokens = 100,
      safetyMarginTokens = 20,
      tokenCounter = onePerChar,
    )

    assertEquals(listOf(history[4], history[5]), result.keptMessages)
    assertEquals(4, result.droppedMessages)
    assertEquals(ChatRole.USER, result.keptMessages.first().role)
    assertTrue(result.estimatedPromptTokens <= 380)
  }

  @Test
  fun reservesRoomForLargerMaxOutputTokens() {
    val history = listOf(
      ChatMessage(ChatRole.USER, "u".repeat(100)),
      ChatMessage(ChatRole.ASSISTANT, "m".repeat(100)),
      ChatMessage(ChatRole.USER, "u".repeat(100)),
      ChatMessage(ChatRole.ASSISTANT, "m".repeat(100)),
    )
    val smallOutput = HistoryTrimmer.trimToBudget(
      systemPrompt = "",
      priorHistory = history,
      nextUserMessage = "question",
      contextWindowTokens = 1000,
      maxOutputTokens = 256,
      safetyMarginTokens = 64,
      tokenCounter = onePerChar,
    )
    val largeOutput = HistoryTrimmer.trimToBudget(
      systemPrompt = "",
      priorHistory = history,
      nextUserMessage = "question",
      contextWindowTokens = 1000,
      maxOutputTokens = 600,
      safetyMarginTokens = 64,
      tokenCounter = onePerChar,
    )

    assertEquals(4, smallOutput.keptMessages.size)
    assertEquals(2, largeOutput.keptMessages.size)
  }

  @Test
  fun skipsUnansweredOrBlankAssistantTurnsToKeepValidAlternation() {
    val history = listOf(
      ChatMessage(ChatRole.USER, "first"),
      ChatMessage(ChatRole.ASSISTANT, "reply1"),
      ChatMessage(ChatRole.USER, "failed_turn_with_no_reply"),
      ChatMessage(ChatRole.USER, "blank_reply_user"),
      ChatMessage(ChatRole.ASSISTANT, "   "),
      ChatMessage(ChatRole.USER, "second"),
      ChatMessage(ChatRole.ASSISTANT, "reply2"),
      ChatMessage(ChatRole.USER, "trailing_failed_user"),
    )
    val result = HistoryTrimmer.trimToBudget(
      systemPrompt = "",
      priorHistory = history,
      nextUserMessage = "third",
      contextWindowTokens = 4096,
      maxOutputTokens = 512,
      tokenCounter = onePerChar,
    )

    assertEquals(
      listOf(
        ChatMessage(ChatRole.USER, "first"),
        ChatMessage(ChatRole.ASSISTANT, "reply1"),
        ChatMessage(ChatRole.USER, "second"),
        ChatMessage(ChatRole.ASSISTANT, "reply2"),
      ),
      result.keptMessages,
    )
  }

  @Test
  fun dropsAllHistoryWhenSystemAndNextUserFillBudget() {
    val history = listOf(
      ChatMessage(ChatRole.USER, "old"),
      ChatMessage(ChatRole.ASSISTANT, "reply"),
    )
    val result = HistoryTrimmer.trimToBudget(
      systemPrompt = "x".repeat(300),
      priorHistory = history,
      nextUserMessage = "y".repeat(300),
      contextWindowTokens = 1000,
      maxOutputTokens = 500,
      safetyMarginTokens = 64,
      tokenCounter = onePerChar,
    )

    assertTrue(result.keptMessages.isEmpty())
    assertEquals(2, result.droppedMessages)
  }

  @Test
  fun toPromptMessagesOmitsBlankSystemPrompt() {
    val trimmed = HistoryTrimmer.trimToBudget(
      systemPrompt = "   ",
      priorHistory = emptyList(),
      nextUserMessage = "Hello",
    )
    assertEquals(
      listOf(ChatMessage(ChatRole.USER, "Hello")),
      trimmed.toPromptMessages("   ", "Hello"),
    )
  }

  @Test
  fun countsGemma280AndQwen512ImageCostsAndRequestLimits() {
    assertEquals(280, HistoryTrimmer.tokensPerImage(ChatTemplateFamily.GEMMA4))
    assertEquals(512, HistoryTrimmer.tokensPerImage(ChatTemplateFamily.QWEN35))
    assertEquals(0, HistoryTrimmer.maxImageTokensRequest(ChatTemplateFamily.GEMMA4))
    assertEquals(512, HistoryTrimmer.maxImageTokensRequest(ChatTemplateFamily.QWEN35))

    val img = ChatImageAttachment("1", "/cache/1.jpg", 640, 480)
    val history = listOf(
      ChatMessage(ChatRole.USER, "first", listOf(img)),
      ChatMessage(ChatRole.ASSISTANT, "reply1"),
      ChatMessage(ChatRole.USER, "second", listOf(img)),
      ChatMessage(ChatRole.ASSISTANT, "reply2"),
    )

    // Budget = 1200 - 200 - 64 = 936 tokens.
    // Gemma (280/img): fixed = 4 + (8 + 4 + 280) = 296; turn2 = (8+6+280)+(8+6) = 308 (total 604);
    // turn1 = (8+5+280)+(8+6) = 307 (total 911 <= 936) => keeps ALL 4 messages!
    val gemmaTrimmed = HistoryTrimmer.trimToBudget(
      systemPrompt = "",
      priorHistory = history,
      nextUserMessage = "next",
      contextWindowTokens = 1200,
      maxOutputTokens = 200,
      safetyMarginTokens = 64,
      tokenCounter = onePerChar,
      nextUserImageCount = 1,
      tokensPerImage = HistoryTrimmer.tokensPerImage(ChatTemplateFamily.GEMMA4),
    )
    assertEquals(4, gemmaTrimmed.keptMessages.size)
    assertEquals(0, gemmaTrimmed.droppedMessages)

    // Qwen (512/img): fixed = 4 + (8 + 4 + 512) = 528; turn2 = (8+6+512)+(8+6) = 540 => 1068 > 936 => drops all!
    val qwenTrimmed = HistoryTrimmer.trimToBudget(
      systemPrompt = "",
      priorHistory = history,
      nextUserMessage = "next",
      contextWindowTokens = 1200,
      maxOutputTokens = 200,
      safetyMarginTokens = 64,
      tokenCounter = onePerChar,
      nextUserImageCount = 1,
      tokensPerImage = HistoryTrimmer.tokensPerImage(ChatTemplateFamily.QWEN35),
    )
    assertEquals(0, qwenTrimmed.keptMessages.size)
    assertEquals(4, qwenTrimmed.droppedMessages)
  }
}
