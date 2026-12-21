package dev.aegon.chat.chat

import kotlin.math.max

data class TrimmedHistory(
  val keptMessages: List<ChatMessage>,
  val droppedMessages: Int,
  val estimatedPromptTokens: Int,
) {
  /**
   * Builds the full message list ready for [ChatTemplate.format]:
   * optional leading system message, kept prior turns, and the next user message.
   */
  fun toPromptMessages(
    systemPrompt: String,
    nextUserMessage: String,
    nextUserImages: List<ChatImageAttachment> = emptyList(),
  ): List<ChatMessage> {
    val result = ArrayList<ChatMessage>(keptMessages.size + 2)
    val trimmedSystem = systemPrompt.trim()
    if (trimmedSystem.isNotEmpty()) {
      result += ChatMessage(ChatRole.SYSTEM, trimmedSystem)
    }
    result.addAll(keptMessages)
    result += ChatMessage(ChatRole.USER, nextUserMessage, nextUserImages)
    return result
  }
}

object HistoryTrimmer {
  const val DEFAULT_CONTEXT_WINDOW_TOKENS = 4096
  const val BOS_OVERHEAD_TOKENS = 4
  const val TURN_OVERHEAD_TOKENS = 8
  const val DEFAULT_SAFETY_MARGIN_TOKENS = 64
  const val GEMMA_IMAGE_TOKENS = 280
  const val QWEN_IMAGE_TOKENS = 512
  const val DEFAULT_IMAGE_TOKENS = 512

  fun tokensPerImage(family: ChatTemplateFamily): Int = when (family) {
    ChatTemplateFamily.GEMMA4 -> GEMMA_IMAGE_TOKENS
    ChatTemplateFamily.QWEN35, ChatTemplateFamily.QWEN4 -> QWEN_IMAGE_TOKENS
    ChatTemplateFamily.AUTO,
    ChatTemplateFamily.LFM3,
    ChatTemplateFamily.MINICPM5,
    ChatTemplateFamily.GRANITE4,
    ChatTemplateFamily.CHATML,
    -> DEFAULT_IMAGE_TOKENS
  }

  /** Value passed as `aegon_image_t.max_tokens`: 0 uses Gemma's built-in 280 default; Qwen caps at 512. */
  fun maxImageTokensRequest(family: ChatTemplateFamily): Int = when (family) {
    ChatTemplateFamily.GEMMA4 -> 0
    ChatTemplateFamily.QWEN35, ChatTemplateFamily.QWEN4 -> QWEN_IMAGE_TOKENS
    ChatTemplateFamily.AUTO,
    ChatTemplateFamily.LFM3,
    ChatTemplateFamily.MINICPM5,
    ChatTemplateFamily.GRANITE4,
    ChatTemplateFamily.CHATML,
    -> QWEN_IMAGE_TOKENS
  }

  fun estimateTextTokens(text: String): Int {
    if (text.isEmpty()) return 0
    return (text.length + 2) / 3 + 1
  }

  fun estimateMessageTokens(
    message: ChatMessage,
    tokenCounter: (String) -> Int = ::estimateTextTokens,
    tokensPerImage: Int = DEFAULT_IMAGE_TOKENS,
  ): Int = TURN_OVERHEAD_TOKENS + tokenCounter(message.content) + message.images.size * tokensPerImage

  fun trimToBudget(
    systemPrompt: String,
    priorHistory: List<ChatMessage>,
    nextUserMessage: String,
    contextWindowTokens: Int = DEFAULT_CONTEXT_WINDOW_TOKENS,
    maxOutputTokens: Int = 512,
    safetyMarginTokens: Int = DEFAULT_SAFETY_MARGIN_TOKENS,
    tokenCounter: (String) -> Int = ::estimateTextTokens,
    nextUserImageCount: Int = 0,
    tokensPerImage: Int = DEFAULT_IMAGE_TOKENS,
  ): TrimmedHistory {
    val reservedForAnswer = maxOutputTokens.coerceAtLeast(1)
    val promptBudget = max(128, contextWindowTokens - reservedForAnswer - safetyMarginTokens)

    val trimmedSystem = systemPrompt.trim()
    val systemTokens = if (trimmedSystem.isEmpty()) {
      0
    } else {
      TURN_OVERHEAD_TOKENS + tokenCounter(trimmedSystem)
    }
    val nextUserTokens = TURN_OVERHEAD_TOKENS +
      tokenCounter(nextUserMessage) +
      nextUserImageCount.coerceAtLeast(0) * tokensPerImage
    val fixedTokens = BOS_OVERHEAD_TOKENS + systemTokens + nextUserTokens

    val normalizedHistory = normalizeAlternatingPairs(priorHistory)

    if (normalizedHistory.isEmpty() || fixedTokens >= promptBudget) {
      return TrimmedHistory(
        keptMessages = emptyList(),
        droppedMessages = priorHistory.size,
        estimatedPromptTokens = fixedTokens,
      )
    }

    var usedTokens = fixedTokens
    var keepFromIndex = normalizedHistory.size
    for (i in normalizedHistory.lastIndex downTo 0) {
      val cost = estimateMessageTokens(normalizedHistory[i], tokenCounter, tokensPerImage)
      if (usedTokens + cost > promptBudget) {
        break
      }
      usedTokens += cost
      keepFromIndex = i
    }

    while (keepFromIndex < normalizedHistory.size && normalizedHistory[keepFromIndex].role != ChatRole.USER) {
      usedTokens -= estimateMessageTokens(normalizedHistory[keepFromIndex], tokenCounter, tokensPerImage)
      keepFromIndex++
    }

    val kept = normalizedHistory.subList(keepFromIndex, normalizedHistory.size).toList()
    return TrimmedHistory(
      keptMessages = kept,
      droppedMessages = priorHistory.size - kept.size,
      estimatedPromptTokens = usedTokens,
    )
  }

  private fun normalizeAlternatingPairs(history: List<ChatMessage>): List<ChatMessage> {
    if (history.isEmpty()) return emptyList()
    val result = ArrayList<ChatMessage>(history.size)
    var i = 0
    while (i < history.size) {
      val cur = history[i]
      if (cur.role == ChatRole.USER) {
        val next = history.getOrNull(i + 1)
        if (next != null && next.role == ChatRole.ASSISTANT && next.content.isNotBlank()) {
          result.add(cur)
          result.add(next)
          i += 2
        } else {
          i += 1
        }
      } else {
        i += 1
      }
    }
    return result
  }
}
