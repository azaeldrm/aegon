package dev.aegon.chat.chat

import dev.aegon.chat.models.AegonHeaderReader
import java.io.File
import java.util.Locale

enum class ChatTemplateFamily {
  AUTO,
  GEMMA4,
  QWEN35,
  QWEN4,
  LFM3,
  MINICPM5,
  GRANITE4,
  DORY2,
  CHATML,
}

data class FormatChatOptions(
  val template: ChatTemplateFamily = ChatTemplateFamily.AUTO,
  val modelPath: String? = null,
  val enableThinking: Boolean = false,
  val addGenerationPrompt: Boolean = true,
)

object ChatTemplate {
  const val IMAGE_MARKER = "<__aegon_image__>"
  private const val THINK_OPEN = "<think>"
  private const val THINK_CLOSE = "</think>"

  private fun isPythonWhitespace(ch: Char): Boolean {
    val code = ch.code
    return code in 0x0009..0x000D ||
      code in 0x001C..0x0020 ||
      code == 0x0085 ||
      code == 0x00A0 ||
      code == 0x1680 ||
      code in 0x2000..0x200A ||
      code == 0x2028 ||
      code == 0x2029 ||
      code == 0x202F ||
      code == 0x205F ||
      code == 0x3000
  }

  private fun trimWs(text: String): String {
    var start = 0
    var end = text.length
    while (start < end && isPythonWhitespace(text[start])) start++
    while (end > start && isPythonWhitespace(text[end - 1])) end--
    return if (start == 0 && end == text.length) text else text.substring(start, end)
  }

  private fun repairThink(content: String): String =
    if (THINK_CLOSE in content && THINK_OPEN !in content) THINK_OPEN + content else content

  private fun splitReasoning(content: String): Pair<String, String> {
    if (THINK_CLOSE !in content) return "" to content
    val reasoning = content
      .substringBefore(THINK_CLOSE)
      .trimEnd('\n')
      .substringAfterLast(THINK_OPEN)
      .trimStart('\n')
    val answer = content
      .substringAfterLast(THINK_CLOSE)
      .trimStart('\n')
    return reasoning to answer
  }

  private fun stripChannel(content: String): String =
    trimWs(content.split("<channel|>").joinToString("") { it.substringBefore("<|channel>") })

  private fun roleTag(role: ChatRole): String = when (role) {
    ChatRole.SYSTEM -> "system"
    ChatRole.USER -> "user"
    ChatRole.ASSISTANT -> "assistant"
  }

  private fun StringBuilder.appendTurn(role: String, content: String) {
    append("<|im_start|>")
    append(role)
    append('\n')
    append(content)
    append("<|im_end|>\n")
  }

  fun stripImageMarkers(text: String): String =
    if (text.contains(IMAGE_MARKER)) text.replace(IMAGE_MARKER, "") else text

  private fun formatMessageContent(msg: ChatMessage): String {
    val clean = stripImageMarkers(msg.content)
    if (msg.role != ChatRole.USER || msg.images.isEmpty()) return clean
    return formatUserContent(clean, msg.images.size)
  }

  private fun formatUserContent(rawContent: String, imageCount: Int): String {
    val clean = stripImageMarkers(rawContent)
    if (imageCount <= 0) return clean
    return buildString(IMAGE_MARKER.length * imageCount + clean.length) {
      repeat(imageCount) { append(IMAGE_MARKER) }
      append(clean)
    }
  }

  fun detect(file: File): ChatTemplateFamily =
    AegonHeaderReader.detectTemplateFamily(file) ?: detect(file.name)

  fun detect(modelPath: String?): ChatTemplateFamily {
    val lower = modelPath.orEmpty().lowercase(Locale.US)
    if (lower.contains("gemma")) {
      return ChatTemplateFamily.GEMMA4
    }
    if (lower.contains("qwen4") || lower.contains("qwen-4") || lower.contains("qwen_4")) {
      return ChatTemplateFamily.QWEN4
    }
    if (lower.contains("qwen3.5") || lower.contains("qwen3_5") || lower.contains("qwen")) {
      return ChatTemplateFamily.QWEN35
    }
    if (lower.contains("lfm3") || lower.contains("lfm-3") || lower.contains("lfm_3")) {
      return ChatTemplateFamily.LFM3
    }
    if (lower.contains("minicpm5") || lower.contains("minicpm-5") || lower.contains("minicpm_5") || lower.contains("minicpm")) {
      return ChatTemplateFamily.MINICPM5
    }
    if (lower.contains("granite")) {
      return ChatTemplateFamily.GRANITE4
    }
    if (lower.contains("dory2") || lower.contains("dory-2") || lower.contains("dory_2")) {
      return ChatTemplateFamily.DORY2
    }
    return ChatTemplateFamily.CHATML
  }

  private fun assistantThinkingSuffix(family: ChatTemplateFamily, enableThinking: Boolean): String =
    when (family) {
      ChatTemplateFamily.QWEN35, ChatTemplateFamily.MINICPM5 -> if (enableThinking) "<think>\n" else "<think>\n\n</think>\n\n"
      ChatTemplateFamily.QWEN4, ChatTemplateFamily.LFM3 -> if (enableThinking) "<think>" else "<think></think>"
      ChatTemplateFamily.GRANITE4, ChatTemplateFamily.DORY2 -> if (enableThinking) "<think>\n" else "<think></think>"
      ChatTemplateFamily.GEMMA4, ChatTemplateFamily.CHATML, ChatTemplateFamily.AUTO -> ""
    }

  fun format(
    messages: List<ChatMessage>,
    options: FormatChatOptions = FormatChatOptions(),
  ): String {
    val family = if (options.template == ChatTemplateFamily.AUTO) {
      detect(options.modelPath)
    } else {
      options.template
    }
    val hasSystem = messages.isNotEmpty() && messages[0].role == ChatRole.SYSTEM
    val systemMessage = if (hasSystem) formatMessageContent(messages[0]) else null
    val body = if (hasSystem) messages.subList(1, messages.size) else messages

    if (family == ChatTemplateFamily.GEMMA4) {
      return buildString {
        if (options.enableThinking || systemMessage != null) {
          append("<|turn>system\n")
          if (options.enableThinking) append("<|think|>\n")
          append(trimWs(systemMessage.orEmpty()))
          append("<turn|>\n")
        }
        for (i in body.indices) {
          val msg = body[i]
          val isAssistant = msg.role == ChatRole.ASSISTANT
          val prevIsAssistant = i > 0 && body[i - 1].role == ChatRole.ASSISTANT
          val nextIsAssistant = i + 1 < body.size && body[i + 1].role == ChatRole.ASSISTANT
          if (!(isAssistant && prevIsAssistant)) {
            append("<|turn>")
            append(if (isAssistant) "model" else roleTag(msg.role))
            append('\n')
          }
          val content = formatMessageContent(msg)
          append(if (isAssistant) stripChannel(content) else trimWs(content))
          if (!(isAssistant && nextIsAssistant)) {
            append("<turn|>\n")
          }
        }
        if (options.addGenerationPrompt) {
          append("<|turn>model\n")
        }
      }
    }

    var lastUserIdx = -1
    for (i in body.indices) {
      if (body[i].role != ChatRole.USER) continue
      if (family == ChatTemplateFamily.QWEN35) {
        val trimmed = trimWs(formatMessageContent(body[i]))
        if (trimmed.startsWith("<tool_response>") && trimmed.endsWith("</tool_response>")) {
          continue
        }
      }
      lastUserIdx = i
    }

    return buildString {
      if (family == ChatTemplateFamily.LFM3) {
        append("<|startoftext|>")
      }
      when (family) {
        ChatTemplateFamily.GRANITE4, ChatTemplateFamily.DORY2 ->
          appendTurn("system", systemMessage.orEmpty())
        ChatTemplateFamily.QWEN4 -> {
          val effort = if (options.enableThinking) "high" else "off"
          appendTurn("system", "Reasoning effort is set to $effort.")
          if (systemMessage != null) appendTurn("system", systemMessage)
        }
        ChatTemplateFamily.LFM3 -> {
          if (!systemMessage.isNullOrEmpty()) appendTurn("system", systemMessage)
        }
        else -> {
          if (systemMessage != null) {
            appendTurn("system", if (family == ChatTemplateFamily.QWEN35) trimWs(systemMessage) else systemMessage)
          }
        }
      }
      for (i in body.indices) {
        val msg = body[i]
        val raw = formatMessageContent(msg)
        if (msg.role != ChatRole.ASSISTANT) {
          appendTurn(roleTag(msg.role), if (family == ChatTemplateFamily.QWEN35) trimWs(raw) else raw)
          continue
        }
        var content = if (family != ChatTemplateFamily.CHATML) repairThink(raw) else raw
        when (family) {
          ChatTemplateFamily.QWEN35 -> {
            val (reasoning, answer) = splitReasoning(trimWs(content))
            content = if (i > lastUserIdx) {
              "$THINK_OPEN\n${trimWs(reasoning)}\n$THINK_CLOSE\n\n$answer"
            } else {
              answer
            }
          }
          ChatTemplateFamily.QWEN4 -> {
            val (reasoning, answer) = if (THINK_CLOSE in content) splitReasoning(content) else "" to content
            content = "$THINK_OPEN${trimWs(reasoning)}$THINK_CLOSE${trimWs(answer)}"
          }
          ChatTemplateFamily.MINICPM5 -> {
            val (reasoning, answer) = splitReasoning(content)
            content = when {
              reasoning.isNotEmpty() -> "$THINK_OPEN\n${reasoning.trim('\n')}\n$THINK_CLOSE\n\n${answer.trimStart('\n')}"
              THINK_OPEN !in answer && THINK_CLOSE !in answer -> "$THINK_OPEN\n\n$THINK_CLOSE\n\n${answer.trimStart('\n')}"
              else -> answer
            }
          }
          ChatTemplateFamily.LFM3 -> {
            content = if (i < lastUserIdx) {
              val tail = if (THINK_CLOSE in content) trimWs(content.substringAfterLast(THINK_CLOSE)) else content
              "$THINK_OPEN$THINK_CLOSE$tail"
            } else if (THINK_CLOSE !in content) {
              "$THINK_OPEN$THINK_CLOSE$content"
            } else {
              content
            }
          }
          ChatTemplateFamily.GRANITE4, ChatTemplateFamily.DORY2 -> {
            if (THINK_OPEN !in content && THINK_CLOSE !in content) {
              content = "$THINK_OPEN$THINK_CLOSE$content"
            }
            if (i < lastUserIdx && THINK_OPEN in content && THINK_CLOSE in content) {
              content = "$THINK_OPEN$THINK_CLOSE${content.substringAfterLast(THINK_CLOSE)}"
            }
            content = trimWs(content)
          }
          ChatTemplateFamily.CHATML, ChatTemplateFamily.GEMMA4, ChatTemplateFamily.AUTO -> Unit
        }
        appendTurn("assistant", content)
      }
      if (options.addGenerationPrompt) {
        append("<|im_start|>assistant\n")
        append(assistantThinkingSuffix(family, options.enableThinking))
      }
    }
  }

  fun format(
    messages: List<ChatMessage>,
    template: ChatTemplateFamily = ChatTemplateFamily.AUTO,
    modelPath: String? = null,
    enableThinking: Boolean = false,
    addGenerationPrompt: Boolean = true,
  ): String = format(
    messages = messages,
    options = FormatChatOptions(
      template = template,
      modelPath = modelPath,
      enableThinking = enableThinking,
      addGenerationPrompt = addGenerationPrompt,
    ),
  )

  fun formatIncrementalTurn(
    userMessage: String,
    options: FormatChatOptions = FormatChatOptions(),
    imageCount: Int = 0,
  ): String {
    val family = if (options.template == ChatTemplateFamily.AUTO) {
      detect(options.modelPath)
    } else {
      options.template
    }
    val body = formatUserContent(userMessage, imageCount)

    if (family == ChatTemplateFamily.GEMMA4) {
      return "<turn|>\n<|turn>user\n${trimWs(body)}<turn|>\n<|turn>model\n"
    }

    return buildString {
      append("<|im_end|>\n")
      appendTurn("user", if (family == ChatTemplateFamily.QWEN35) trimWs(body) else body)
      append("<|im_start|>assistant\n")
      append(assistantThinkingSuffix(family, options.enableThinking))
    }
  }
}
