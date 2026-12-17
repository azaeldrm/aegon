package dev.aegon.chat.chat

import org.junit.Assert.assertEquals
import org.junit.Test

class ChatTemplateTest {

  @Test
  fun detectsFamilyFromModelPathMatchingTypeScriptContract() {
    assertEquals(ChatTemplateFamily.GEMMA4, ChatTemplate.detect("gemma-4-E2B-it-Q4_K_M.gguf"))
    assertEquals(ChatTemplateFamily.GEMMA4, ChatTemplate.detect("/data/models/Gemma-4-E4B-q3_m.aegon"))
    assertEquals(ChatTemplateFamily.QWEN4, ChatTemplate.detect("Qwen4-35B-A3B-Q2_G32.aegon"))
    assertEquals(ChatTemplateFamily.QWEN4, ChatTemplate.detect("qwen-4-moe.gguf"))
    assertEquals(ChatTemplateFamily.QWEN4, ChatTemplate.detect("qwen_4_test.gguf"))
    assertEquals(ChatTemplateFamily.QWEN35, ChatTemplate.detect("Qwen3.5-2B-Q4_K_M.gguf"))
    assertEquals(ChatTemplateFamily.QWEN35, ChatTemplate.detect("qwen3_5-4b-q3_m.aegon"))
    assertEquals(ChatTemplateFamily.QWEN35, ChatTemplate.detect("Qwen2.5-3B-Instruct.gguf"))
    assertEquals(ChatTemplateFamily.CHATML, ChatTemplate.detect("Llama-3.2-3B-Instruct-Q4_K_M.gguf"))
    assertEquals(ChatTemplateFamily.CHATML, ChatTemplate.detect(null))
    assertEquals(ChatTemplateFamily.CHATML, ChatTemplate.detect(""))
  }

  @Test
  fun formatsGemma4ConversationExactly() {
    val messages = listOf(
      ChatMessage(ChatRole.SYSTEM, "Be concise."),
      ChatMessage(ChatRole.USER, "Hi"),
      ChatMessage(ChatRole.ASSISTANT, "Hello!"),
      ChatMessage(ChatRole.USER, "How are you?"),
    )
    val formatted = ChatTemplate.format(
      messages,
      FormatChatOptions(template = ChatTemplateFamily.GEMMA4),
    )
    val expected =
      "<|turn>system\nBe concise.<turn|>\n" +
        "<|turn>user\nHi<turn|>\n" +
        "<|turn>model\nHello!<turn|>\n" +
        "<|turn>user\nHow are you?<turn|>\n" +
        "<|turn>model\n"
    assertEquals(expected, formatted)
  }

  @Test
  fun formatsQwen35WithThinkingOffByDefaultAndThinkingOnWhenRequested() {
    val messages = listOf(
      ChatMessage(ChatRole.SYSTEM, "You are helpful."),
      ChatMessage(ChatRole.USER, "What is 2+2?"),
    )

    val thinkingOff = ChatTemplate.format(
      messages,
      FormatChatOptions(template = ChatTemplateFamily.AUTO, modelPath = "Qwen3.5-2B-Q4_K_M.gguf"),
    )
    val expectedOff =
      "<|im_start|>system\nYou are helpful.<|im_end|>\n" +
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n" +
        "<|im_start|>assistant\n<think>\n</think>\n"
    assertEquals(expectedOff, thinkingOff)

    val thinkingOn = ChatTemplate.format(
      messages,
      FormatChatOptions(
        template = ChatTemplateFamily.QWEN35,
        enableThinking = true,
      ),
    )
    val expectedOn =
      "<|im_start|>system\nYou are helpful.<|im_end|>\n" +
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n" +
        "<|im_start|>assistant\n"
    assertEquals(expectedOn, thinkingOn)
  }

  @Test
  fun formatsQwen4WithThinkingOffAndOn() {
    val messages = listOf(
      ChatMessage(ChatRole.USER, "Hello"),
      ChatMessage(ChatRole.ASSISTANT, "Hi there"),
      ChatMessage(ChatRole.USER, "Explain MoE"),
    )

    val thinkingOff = ChatTemplate.format(
      messages,
      FormatChatOptions(modelPath = "Qwen4-35B-A3B-Q2_G32.aegon"),
    )
    val expectedOff =
      "<|im_start|>user\nHello<|im_end|>\n" +
        "<|im_start|>assistant\nHi there<|im_end|>\n" +
        "<|im_start|>user\nExplain MoE<|im_end|>\n" +
        "<|im_start|>assistant\n<think>\n</think>\n"
    assertEquals(expectedOff, thinkingOff)

    val thinkingOn = ChatTemplate.format(
      messages,
      template = ChatTemplateFamily.QWEN4,
      enableThinking = true,
    )
    val expectedOn =
      "<|im_start|>user\nHello<|im_end|>\n" +
        "<|im_start|>assistant\nHi there<|im_end|>\n" +
        "<|im_start|>user\nExplain MoE<|im_end|>\n" +
        "<|im_start|>assistant\n"
    assertEquals(expectedOn, thinkingOn)
  }

  @Test
  fun formatsChatMlWithoutThinkBlock() {
    val messages = listOf(
      ChatMessage(ChatRole.SYSTEM, "Stay brief."),
      ChatMessage(ChatRole.USER, "Ping"),
    )
    val formatted = ChatTemplate.format(
      messages,
      FormatChatOptions(template = ChatTemplateFamily.CHATML, enableThinking = false),
    )
    val expected =
      "<|im_start|>system\nStay brief.<|im_end|>\n" +
        "<|im_start|>user\nPing<|im_end|>\n" +
        "<|im_start|>assistant\n"
    assertEquals(expected, formatted)
  }

  @Test
  fun autoTemplateResolvesGemma4FromModelPath() {
    val messages = listOf(ChatMessage(ChatRole.USER, "Ping"))
    val formatted = ChatTemplate.format(
      messages,
      modelPath = "/files/models/gemma-4-E2B-it-q3_m.aegon",
    )
    assertEquals("<|turn>user\nPing<turn|>\n<|turn>model\n", formatted)
  }
}
