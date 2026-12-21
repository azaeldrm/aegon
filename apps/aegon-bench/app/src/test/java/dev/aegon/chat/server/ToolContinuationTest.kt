package dev.aegon.chat.server

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import org.junit.Assert.assertEquals
import org.junit.Test

class ToolContinuationTest {

  private val allFamilies = listOf(
    ChatTemplateFamily.LFM3,
    ChatTemplateFamily.MINICPM5,
    ChatTemplateFamily.GRANITE4,
    ChatTemplateFamily.GEMMA4,
    ChatTemplateFamily.QWEN35,
    ChatTemplateFamily.QWEN4,
    ChatTemplateFamily.CHATML,
  )

  private val weatherTool: ApiTool = run {
    val raw = MiniJson.parse(
      """
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get weather for a city.",
          "parameters": {
            "type": "object",
            "properties": {
              "city": {"type": "string"}
            },
            "required": ["city"]
          }
        }
      }
      """.trimIndent(),
    ) as MiniJsonValue.Obj
    val fn = raw.entries["function"] as MiniJsonValue.Obj
    ApiTool(
      name = "get_weather",
      description = "Get weather for a city.",
      parameters = fn.entries["parameters"] as MiniJsonValue.Obj,
      raw = raw,
    )
  }

  /**
   * Raw text that a model of [family] outputs for [answer] after the template's generation prompt
   * (excluding the final end-of-turn token, which is sampled but not fed into the KV cache).
   */
  private fun rawModelOutputFor(family: ChatTemplateFamily, answer: ApiMessage): String {
    if (answer.toolCalls.isEmpty()) return answer.content
    return when (family) {
      ChatTemplateFamily.LFM3 -> buildString {
        append(answer.content)
        answer.toolCalls.forEachIndexed { idx, tc ->
          if (idx > 0) append("\n\n")
          append("<tool_call>\n<function=${tc.name}>\n")
          for ((k, v) in tc.arguments.entries) {
            append("<parameter=$k>\n${if (v is MiniJsonValue.Str) v.value else toJson(v)}\n</parameter>\n")
          }
          append("</function>\n</tool_call>")
        }
      }
      ChatTemplateFamily.QWEN4 -> buildString {
        append(answer.content)
        for (tc in answer.toolCalls) {
          append("<tool_call>\n<function=${tc.name}>\n")
          for ((k, v) in tc.arguments.entries) {
            append("<parameter=$k>\n${if (v is MiniJsonValue.Str) v.value else toJson(v)}\n</parameter>\n")
          }
          append("</function>\n</tool_call>")
        }
      }
      ChatTemplateFamily.QWEN35 -> buildString {
        append(answer.content)
        answer.toolCalls.forEachIndexed { idx, tc ->
          if (idx == 0) {
            if (answer.content.isNotEmpty()) append("\n\n")
          } else {
            append('\n')
          }
          append("<tool_call>\n<function=${tc.name}>\n")
          for ((k, v) in tc.arguments.entries) {
            append("<parameter=$k>\n${pythonScalarStr(v)}\n</parameter>\n")
          }
          append("</function>\n</tool_call>")
        }
      }
      ChatTemplateFamily.GRANITE4 -> buildString {
        append(answer.content)
        append('\n')
        for (tc in answer.toolCalls) {
          append("<tool_call>\n<function=${tc.name}>\n")
          for ((k, v) in tc.arguments.entries) {
            append("<parameter=$k>\n${pythonScalarStr(v)}\n</parameter>\n")
          }
          append("</function>\n</tool_call>\n")
        }
      }
      ChatTemplateFamily.MINICPM5 -> buildString {
        append(answer.content)
        answer.toolCalls.forEachIndexed { idx, tc ->
          if ((idx == 0 && answer.content.isNotEmpty()) || idx > 0) append('\n')
          append("<function name=\"${tc.name}\">")
          for ((k, v) in tc.arguments.entries) {
            append("<param name=\"$k\">${pythonStr(v)}</param>")
          }
          append("</function>")
        }
      }
      ChatTemplateFamily.GEMMA4 -> buildString {
        for (tc in answer.toolCalls) {
          append("<|tool_call>call:${tc.name}{")
          val sorted = tc.arguments.entries.entries.sortedBy { it.key.lowercase() }
          sorted.forEachIndexed { idx, (k, v) ->
            if (idx > 0) append(',')
            append(k)
            append(':')
            when (v) {
              is MiniJsonValue.Str -> append("<|\"|>${v.value}<|\"|>")
              else -> append(toJson(v))
            }
          }
          append("}<tool_call|>")
        }
      }
      ChatTemplateFamily.CHATML, ChatTemplateFamily.AUTO -> buildString {
        append(answer.content)
        answer.toolCalls.forEachIndexed { idx, tc ->
          if ((idx == 0 && answer.content.isNotEmpty()) || idx > 0) append('\n')
          append("<tool_call>\n{\"name\": \"${tc.name}\", \"arguments\": ${toJson(tc.arguments)}}\n</tool_call>")
        }
      }
    }
  }

  @Test
  fun textAnswerFollowedByUserMatchesFullPrompt() {
    val before = listOf(
      ApiMessage(ApiRole.SYSTEM, "Be concise."),
      ApiMessage(ApiRole.USER, "Hi"),
    )
    val answer = ApiMessage(ApiRole.ASSISTANT, "Hello! How can I help?")
    val added = listOf(ApiMessage(ApiRole.USER, "What is 2+2?"))

    for (family in allFamilies) {
      val tpl = ToolTemplates.of(family)
      val incremental = tpl.prompt(before, emptyList(), ApiToolChoice.Auto) +
        rawModelOutputFor(family, answer) +
        tpl.continuation(answer, added, emptyList(), ApiToolChoice.Auto)
      val full = tpl.prompt(before + answer + added, emptyList(), ApiToolChoice.Auto)

      if (family == ChatTemplateFamily.QWEN35) {
        // Known accepted difference: Qwen3.5 drops `<think>\n\n</think>\n\n` on older assistant turns
        // once a newer user turn exists, while the KV cache already holds that prefilled think block.
        val normalized = incremental.replaceFirst(
          "<|im_start|>assistant\n<think>\n\n</think>\n\n${answer.content}<|im_end|>\n",
          "<|im_start|>assistant\n${answer.content}<|im_end|>\n",
        )
        assertEquals("Qwen3.5 continuation mismatch after known think-block drop", full, normalized)
      } else {
        assertEquals("Continuation mismatch for $family", full, incremental)
      }
    }
  }

  @Test
  fun singleToolCallFollowedByToolResultMatchesFullPrompt() {
    val tools = listOf(weatherTool)
    val before = listOf(
      ApiMessage(ApiRole.SYSTEM, "Use tools."),
      ApiMessage(ApiRole.USER, "Weather in Paris?"),
    )
    val answer = ApiMessage(
      role = ApiRole.ASSISTANT,
      content = "",
      toolCalls = listOf(
        ApiToolCall("c1", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris")))),
      ),
    )
    val added = listOf(
      ApiMessage(ApiRole.TOOL, "Sunny, 22C", toolCallId = "c1", name = "get_weather"),
    )

    for (family in allFamilies) {
      val tpl = ToolTemplates.of(family)
      val incremental = tpl.prompt(before, tools, ApiToolChoice.Auto) +
        rawModelOutputFor(family, answer) +
        tpl.continuation(answer, added, tools, ApiToolChoice.Auto)
      val full = tpl.prompt(before + answer + added, tools, ApiToolChoice.Auto)
      assertEquals("Tool continuation mismatch for $family", full, incremental)
    }
  }

  @Test
  fun parallelToolCallsFollowedByTwoResultsMatchesFullPrompt() {
    val tools = listOf(weatherTool)
    val before = listOf(ApiMessage(ApiRole.USER, "Compare Paris and Tokyo."))
    val answer = ApiMessage(
      role = ApiRole.ASSISTANT,
      content = "",
      toolCalls = listOf(
        ApiToolCall("c1", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris")))),
        ApiToolCall("c2", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Tokyo")))),
      ),
    )
    val added = listOf(
      ApiMessage(ApiRole.TOOL, "Sunny, 22C", toolCallId = "c1", name = "get_weather"),
      ApiMessage(ApiRole.TOOL, "Rainy, 18C", toolCallId = "c2", name = "get_weather"),
    )

    for (family in allFamilies) {
      val tpl = ToolTemplates.of(family)
      val incremental = tpl.prompt(before, tools, ApiToolChoice.Auto) +
        rawModelOutputFor(family, answer) +
        tpl.continuation(answer, added, tools, ApiToolChoice.Auto)
      val full = tpl.prompt(before + answer + added, tools, ApiToolChoice.Auto)
      assertEquals("Parallel tool continuation mismatch for $family", full, incremental)
    }
  }

  @Test
  fun toolResultThenFinalAnswerThenNewUserMatchesFullPrompt() {
    val tools = listOf(weatherTool)
    val before = listOf(ApiMessage(ApiRole.USER, "Weather in Paris?"))
    val answer = ApiMessage(
      role = ApiRole.ASSISTANT,
      content = "",
      toolCalls = listOf(
        ApiToolCall("c1", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris")))),
      ),
    )
    val added = listOf(
      ApiMessage(ApiRole.TOOL, "Sunny, 22C", toolCallId = "c1", name = "get_weather"),
      ApiMessage(ApiRole.ASSISTANT, "It is sunny and 22C in Paris."),
      ApiMessage(ApiRole.USER, "What about tomorrow?"),
    )

    for (family in allFamilies) {
      val tpl = ToolTemplates.of(family)
      val incremental = tpl.prompt(before, tools, ApiToolChoice.Auto) +
        rawModelOutputFor(family, answer) +
        tpl.continuation(answer, added, tools, ApiToolChoice.Auto)
      val full = tpl.prompt(before + answer + added, tools, ApiToolChoice.Auto)

      if (family == ChatTemplateFamily.QWEN35) {
        val rawCall = rawModelOutputFor(family, answer)
        val normalized = incremental.replaceFirst(
          "<|im_start|>assistant\n<think>\n\n</think>\n\n$rawCall<|im_end|>\n",
          "<|im_start|>assistant\n$rawCall<|im_end|>\n",
        )
        assertEquals("Qwen3.5 multi-step continuation mismatch", full, normalized)
      } else {
        assertEquals("Multi-step continuation mismatch for $family", full, incremental)
      }
    }
  }

  @Test
  fun forcedCallOutputAlreadyHasPrefixInCache() {
    val tools = listOf(weatherTool)
    val before = listOf(ApiMessage(ApiRole.USER, "Weather in Paris?"))
    val answer = ApiMessage(
      role = ApiRole.ASSISTANT,
      content = "",
      toolCalls = listOf(
        ApiToolCall("c1", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris")))),
      ),
    )
    val added = listOf(
      ApiMessage(ApiRole.TOOL, "Sunny, 22C", toolCallId = "c1", name = "get_weather"),
    )

    for (choice in listOf(ApiToolChoice.Required, ApiToolChoice.Named("get_weather"))) {
      for (family in allFamilies) {
        val tpl = ToolTemplates.of(family)
        val promptWithPrefix = tpl.prompt(before, tools, choice)
        val prefix = tpl.assistantPrefix(tools, choice)
        val rawFull = rawModelOutputFor(family, answer)

        // Granite's history puts a newline between `<think></think>` and `<tool_call>`, while forced
        // prefix starts directly at `<tool_call>`.
        val rawWithoutGraniteLeadNewline = if (family == ChatTemplateFamily.GRANITE4) {
          rawFull.removePrefix("\n")
        } else {
          rawFull
        }
        val modelSuffix = rawWithoutGraniteLeadNewline.removePrefix(prefix)
        assertEquals(
          "Expected raw call to begin with prefix for $family/$choice",
          rawWithoutGraniteLeadNewline,
          prefix + modelSuffix,
        )

        val incremental = promptWithPrefix +
          modelSuffix +
          tpl.continuation(answer, added, tools, ApiToolChoice.Auto)
        val full = tpl.prompt(before + answer + added, tools, ApiToolChoice.Auto)

        if (family == ChatTemplateFamily.GRANITE4) {
          val normalized = incremental.replaceFirst(
            "<|im_start|>assistant\n<think></think><tool_call>",
            "<|im_start|>assistant\n<think></think>\n<tool_call>",
          )
          assertEquals("Granite forced-call continuation mismatch ($choice)", full, normalized)
        } else {
          assertEquals("Forced-call continuation mismatch for $family/$choice", full, incremental)
        }
      }
    }
  }

  @Test
  fun continuationWithForcedNextCallAppendsPrefix() {
    val tools = listOf(weatherTool)
    val answer = ApiMessage(ApiRole.ASSISTANT, "Sure!")
    val added = listOf(ApiMessage(ApiRole.USER, "Check Paris now."))
    for (family in allFamilies) {
      val tpl = ToolTemplates.of(family)
      val baseCont = tpl.continuation(answer, added, tools, ApiToolChoice.Auto)
      val forcedCont = tpl.continuation(answer, added, tools, ApiToolChoice.Named("get_weather"))
      assertEquals(
        baseCont + tpl.assistantPrefix(tools, ApiToolChoice.Named("get_weather")),
        forcedCont,
      )
    }
  }

  @Test
  fun qwen4ContinuationReordersOutOfOrderToolResults() {
    val tools = listOf(weatherTool)
    val tpl = ToolTemplates.of(ChatTemplateFamily.QWEN4)
    val answer = ApiMessage(
      role = ApiRole.ASSISTANT,
      content = "",
      toolCalls = listOf(
        ApiToolCall("c1", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris")))),
        ApiToolCall("c2", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Tokyo")))),
      ),
    )
    val inOrder = listOf(
      ApiMessage(ApiRole.TOOL, "Paris: Sunny", toolCallId = "c1"),
      ApiMessage(ApiRole.TOOL, "Tokyo: Rainy", toolCallId = "c2"),
    )
    val reversed = listOf(
      ApiMessage(ApiRole.TOOL, "Tokyo: Rainy", toolCallId = "c2"),
      ApiMessage(ApiRole.TOOL, "Paris: Sunny", toolCallId = "c1"),
    )
    assertEquals(
      tpl.continuation(answer, inOrder, tools, ApiToolChoice.Auto),
      tpl.continuation(answer, reversed, tools, ApiToolChoice.Auto),
    )
  }

  @Test
  fun gemmaContinuationOpensModelTurnAfterClosedToolCallWithText() {
    val tools = listOf(weatherTool)
    val tpl = ToolTemplates.of(ChatTemplateFamily.GEMMA4)

    // Case A: after plain text answer, `added` ends with text + tool call + tool result (closed turn).
    val beforeA = listOf(ApiMessage(ApiRole.USER, "Hi"))
    val answerA = ApiMessage(ApiRole.ASSISTANT, "Hello!")
    val addedA = listOf(
      ApiMessage(ApiRole.USER, "Weather in Paris?"),
      ApiMessage(
        role = ApiRole.ASSISTANT,
        content = "Let me check.",
        toolCalls = listOf(
          ApiToolCall("c1", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris")))),
        ),
      ),
      ApiMessage(ApiRole.TOOL, "Sunny, 22C", toolCallId = "c1", name = "get_weather"),
    )
    val contA = tpl.continuation(answerA, addedA, tools, ApiToolChoice.Auto)
    assertEquals(
      true,
      contA.endsWith("Let me check.<turn|>\n<|turn>model\n"),
    )
    assertEquals(
      tpl.prompt(beforeA + answerA + addedA, tools, ApiToolChoice.Auto),
      tpl.prompt(beforeA, tools, ApiToolChoice.Auto) + rawModelOutputFor(ChatTemplateFamily.GEMMA4, answerA) + contA,
    )

    // Case B: after a tool call answer, `added` has its tool result + a second assistant call with text + tool result.
    val beforeB = listOf(ApiMessage(ApiRole.USER, "Check Paris then Tokyo."))
    val answerB = ApiMessage(
      role = ApiRole.ASSISTANT,
      content = "",
      toolCalls = listOf(
        ApiToolCall("c1", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris")))),
      ),
    )
    val addedB = listOf(
      ApiMessage(ApiRole.TOOL, "Sunny, 22C", toolCallId = "c1", name = "get_weather"),
      ApiMessage(
        role = ApiRole.ASSISTANT,
        content = "Now checking Tokyo.",
        toolCalls = listOf(
          ApiToolCall("c2", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Tokyo")))),
        ),
      ),
      ApiMessage(ApiRole.TOOL, "Rainy, 18C", toolCallId = "c2", name = "get_weather"),
    )
    val contB = tpl.continuation(answerB, addedB, tools, ApiToolChoice.Auto)
    assertEquals(
      true,
      contB.endsWith("Now checking Tokyo.<turn|>\n<|turn>model\n"),
    )
    assertEquals(
      tpl.prompt(beforeB + answerB + addedB, tools, ApiToolChoice.Auto),
      tpl.prompt(beforeB, tools, ApiToolChoice.Auto) + rawModelOutputFor(ChatTemplateFamily.GEMMA4, answerB) + contB,
    )
  }
}
