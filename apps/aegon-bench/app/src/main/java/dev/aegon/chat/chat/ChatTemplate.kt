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
  CHATML,
}

data class FormatChatOptions(
  val template: ChatTemplateFamily = ChatTemplateFamily.AUTO,
  val modelPath: String? = null,
  val enableThinking: Boolean = false,
)

/**
 * Chat prompt templates for Aegon-supported `.aegon` models
 * (Gemma 4, Qwen3.5, Qwen4 MoE, LFM3, MiniCPM5, Granite 4.2, ChatML).
 *
 * Ports `bindings/expo-aegon/src/chatTemplate.ts` exactly.
 */
object ChatTemplate {
  const val IMAGE_MARKER = "<__aegon_image__>"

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

  /**
   * Infer the chat template family from a model [file]: reads the `.aegon` v1 binary header
   * (`arch_id` and config JSON) first so renamed packs still get the right template, falling
   * back to [detect] on [File.getName] for non-`.aegon` files or unrecognized generic headers.
   */
  fun detect(file: File): ChatTemplateFamily =
    AegonHeaderReader.detectTemplateFamily(file) ?: detect(file.name)

  /**
   * Infer the chat template family from an `.aegon` model filename or path.
   * Always returns a concrete family (never [ChatTemplateFamily.AUTO]).
   */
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
    return ChatTemplateFamily.CHATML
  }

  private fun assistantThinkingSuffix(family: ChatTemplateFamily, enableThinking: Boolean): String =
    when (family) {
      ChatTemplateFamily.QWEN35, ChatTemplateFamily.QWEN4 ->
        if (enableThinking) "" else "<think>\n</think>\n"
      ChatTemplateFamily.LFM3 ->
        if (enableThinking) "<think>" else "<think></think>"
      ChatTemplateFamily.MINICPM5 ->
        if (enableThinking) "<think>\n" else "<think>\n\n</think>\n\n"
      ChatTemplateFamily.GRANITE4 ->
        if (enableThinking) "<think>\n" else "<think></think>"
      ChatTemplateFamily.GEMMA4, ChatTemplateFamily.CHATML, ChatTemplateFamily.AUTO -> ""
    }

  /**
   * Format a conversation into the raw prompt string expected by the model's tokenizer.
   */
  fun format(
    messages: List<ChatMessage>,
    options: FormatChatOptions = FormatChatOptions(),
  ): String {
    val family = if (options.template == ChatTemplateFamily.AUTO) {
      detect(options.modelPath)
    } else {
      options.template
    }

    if (family == ChatTemplateFamily.GEMMA4) {
      return buildString {
        for (msg in messages) {
          val roleTag = when (msg.role) {
            ChatRole.SYSTEM -> "system"
            ChatRole.USER -> "user"
            ChatRole.ASSISTANT -> "model"
          }
          append("<|turn>")
          append(roleTag)
          append('\n')
          append(formatMessageContent(msg))
          append("<turn|>\n")
        }
        append("<|turn>model\n")
      }
    }

    // Qwen3.5, Qwen4 MoE, LFM3, MiniCPM5, Granite 4.2, and generic ChatML
    return buildString {
      for (msg in messages) {
        val roleTag = when (msg.role) {
          ChatRole.SYSTEM -> "system"
          ChatRole.USER -> "user"
          ChatRole.ASSISTANT -> "assistant"
        }
        append("<|im_start|>")
        append(roleTag)
        append('\n')
        append(formatMessageContent(msg))
        append("<|im_end|>\n")
      }
      append("<|im_start|>assistant\n")
      append(assistantThinkingSuffix(family, options.enableThinking))
    }
  }

  fun format(
    messages: List<ChatMessage>,
    template: ChatTemplateFamily = ChatTemplateFamily.AUTO,
    modelPath: String? = null,
    enableThinking: Boolean = false,
  ): String = format(
    messages = messages,
    options = FormatChatOptions(
      template = template,
      modelPath = modelPath,
      enableThinking = enableThinking,
    ),
  )

  /**
   * Formats an incremental follow-up user turn to append directly onto an existing KV cache
   * whose previous assistant answer stopped at EOS (before the end-of-turn marker was fed).
   * Closes the previous assistant turn, appends the new user turn, and opens the next assistant turn.
   */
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
      return "<turn|>\n<|turn>user\n$body<turn|>\n<|turn>model\n"
    }

    return buildString {
      append("<|im_end|>\n")
      append("<|im_start|>user\n")
      append(body)
      append("<|im_end|>\n")
      append("<|im_start|>assistant\n")
      append(assistantThinkingSuffix(family, options.enableThinking))
    }
  }
}
