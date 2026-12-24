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
    assertEquals(ChatTemplateFamily.LFM3, ChatTemplate.detect("LFM3-1.7B-q4.aegon"))
    assertEquals(ChatTemplateFamily.MINICPM5, ChatTemplate.detect("MiniCPM5-2B-q4.aegon"))
    assertEquals(ChatTemplateFamily.GRANITE4, ChatTemplate.detect("granite-4.2-3b-q4.aegon"))
    assertEquals(ChatTemplateFamily.GRANITE4, ChatTemplate.detect("granite-4.2-8b-q4.aegon"))
    assertEquals(ChatTemplateFamily.DORY2, ChatTemplate.detect("nemotron-dory2-4b-q4.aegon"))
    assertEquals(ChatTemplateFamily.DORY2, ChatTemplate.detect("dory-2-4b.aegon"))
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

  @Test
  fun placesImageMarkersBeforeUserTextAndStripsUserTypedMarkers() {
    val img1 = ChatImageAttachment("1", "/cache/1.jpg", 512, 512)
    val img2 = ChatImageAttachment("2", "/cache/2.jpg", 512, 512)

    val gemmaMessages = listOf(
      ChatMessage(ChatRole.SYSTEM, "Ignore ${ChatTemplate.IMAGE_MARKER} here."),
      ChatMessage(ChatRole.USER, "Compare ${ChatTemplate.IMAGE_MARKER} these", listOf(img1, img2)),
      ChatMessage(ChatRole.ASSISTANT, "Done ${ChatTemplate.IMAGE_MARKER}."),
      ChatMessage(ChatRole.USER, "Plain ${ChatTemplate.IMAGE_MARKER} follow up"),
    )
    val gemmaPrompt = ChatTemplate.format(
      gemmaMessages,
      FormatChatOptions(template = ChatTemplateFamily.GEMMA4),
    )
    assertEquals(
      "<|turn>system\nIgnore  here.<turn|>\n" +
        "<|turn>user\n<__aegon_image__><__aegon_image__>Compare  these<turn|>\n" +
        "<|turn>model\nDone .<turn|>\n" +
        "<|turn>user\nPlain  follow up<turn|>\n" +
        "<|turn>model\n",
      gemmaPrompt,
    )

    val qwenIncremental = ChatTemplate.formatIncrementalTurn(
      userMessage = "Look at ${ChatTemplate.IMAGE_MARKER}this",
      options = FormatChatOptions(template = ChatTemplateFamily.QWEN35),
      imageCount = 1,
    )
    assertEquals(
      "<|im_end|>\n<|im_start|>user\n<__aegon_image__>Look at this<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
      qwenIncremental,
    )

    val strippedNoImages = ChatTemplate.formatIncrementalTurn(
      userMessage = "No image ${ChatTemplate.IMAGE_MARKER} allowed",
      options = FormatChatOptions(template = ChatTemplateFamily.GEMMA4),
      imageCount = 0,
    )
    assertEquals("<turn|>\n<|turn>user\nNo image  allowed<turn|>\n<|turn>model\n", strippedNoImages)
  }

  @Test
  fun formatsLfm3MiniCpm5AndGranite42WithOfficialThinkingTags() {
    val msgs = listOf(ChatMessage(ChatRole.USER, "Hello"))

    assertEquals(
      "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>",
      ChatTemplate.format(msgs, modelPath = "LFM3-1.7B-q4.aegon", enableThinking = false),
    )
    assertEquals(
      "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
      ChatTemplate.format(msgs, modelPath = "LFM3-1.7B-q4.aegon", enableThinking = true),
    )

    assertEquals(
      "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
      ChatTemplate.format(msgs, modelPath = "MiniCPM5-2B-q4.aegon", enableThinking = false),
    )
    assertEquals(
      "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
      ChatTemplate.format(msgs, modelPath = "MiniCPM5-2B-q4.aegon", enableThinking = true),
    )

    assertEquals(
      "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>",
      ChatTemplate.format(msgs, modelPath = "granite-4.2-8b-q4.aegon", enableThinking = false),
    )
    assertEquals(
      "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think></think>",
      ChatTemplate.formatIncrementalTurn("Next", FormatChatOptions(modelPath = "granite-4.2-3b-q4.aegon")),
    )
  }

  @Test
  fun formatsDory2SingleAndMultiTurnMatchingJinja() {
    val single = listOf(ChatMessage(ChatRole.USER, "Hello"))
    assertEquals(
      "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>",
      ChatTemplate.format(single, template = ChatTemplateFamily.DORY2, enableThinking = false),
    )
    assertEquals(
      "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
      ChatTemplate.format(single, template = ChatTemplateFamily.DORY2, enableThinking = true),
    )

    val withSys = listOf(
      ChatMessage(ChatRole.SYSTEM, "Be brief."),
      ChatMessage(ChatRole.USER, "Hello"),
    )
    assertEquals(
      "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>",
      ChatTemplate.format(withSys, template = ChatTemplateFamily.DORY2, enableThinking = false),
    )

    val multi = listOf(
      ChatMessage(ChatRole.SYSTEM, "Math."),
      ChatMessage(ChatRole.USER, "2+2?"),
      ChatMessage(ChatRole.ASSISTANT, "<think>\n2 plus 2 is 4.\n</think>\n4"),
      ChatMessage(ChatRole.USER, "And +1?"),
    )
    assertEquals(
      "<|im_start|>system\nMath.<|im_end|>\n" +
        "<|im_start|>user\n2+2?<|im_end|>\n" +
        "<|im_start|>assistant\n<think></think>\n4<|im_end|>\n" +
        "<|im_start|>user\nAnd +1?<|im_end|>\n" +
        "<|im_start|>assistant\n<think>\n",
      ChatTemplate.format(multi, template = ChatTemplateFamily.DORY2, enableThinking = true),
    )

    val multiPlain = listOf(
      ChatMessage(ChatRole.USER, "Hi"),
      ChatMessage(ChatRole.ASSISTANT, "Hello!"),
      ChatMessage(ChatRole.USER, "How are you?"),
    )
    assertEquals(
      "<|im_start|>system\n<|im_end|>\n" +
        "<|im_start|>user\nHi<|im_end|>\n" +
        "<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n" +
        "<|im_start|>user\nHow are you?<|im_end|>\n" +
        "<|im_start|>assistant\n<think></think>",
      ChatTemplate.format(multiPlain, template = ChatTemplateFamily.DORY2, enableThinking = false),
    )

    assertEquals(
      "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think></think>",
      ChatTemplate.formatIncrementalTurn("Next", FormatChatOptions(template = ChatTemplateFamily.DORY2)),
    )
  }
}
