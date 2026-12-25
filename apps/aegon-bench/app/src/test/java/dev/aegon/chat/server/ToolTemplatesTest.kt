package dev.aegon.chat.server

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ToolTemplatesTest {

  private data class FixtureCase(
    val id: String,
    val messages: List<ApiMessage>,
    val tools: List<ApiTool>,
  )

  private val goldenFamilies = listOf(
    ChatTemplateFamily.LFM3 to "lfm3",
    ChatTemplateFamily.MINICPM5 to "minicpm5",
    ChatTemplateFamily.GRANITE4 to "granite4",
    ChatTemplateFamily.DORY2 to "dory2",
    ChatTemplateFamily.GEMMA4 to "gemma4",
    ChatTemplateFamily.QWEN35 to "qwen35",
    ChatTemplateFamily.QWEN4 to "qwen4",
    ChatTemplateFamily.CHATML to "chatml",
  )

  private fun readResource(path: String): String {
    val stream = requireNotNull(javaClass.classLoader?.getResourceAsStream(path)) {
      "Missing test resource: $path"
    }
    return stream.bufferedReader(Charsets.UTF_8).use { it.readText() }
  }

  private fun loadCases(): List<FixtureCase> {
    val arr = MiniJson.parse(readResource("server-templates/cases.json")) as MiniJsonValue.Arr
    return arr.items.map { item ->
      val obj = item as MiniJsonValue.Obj
      val id = (obj.entries["id"] as MiniJsonValue.Str).value
      val msgsArr = obj.entries["messages"] as MiniJsonValue.Arr
      val toolsArr = obj.entries["tools"] as MiniJsonValue.Arr
      FixtureCase(
        id = id,
        messages = msgsArr.items.map { parseMessage(it as MiniJsonValue.Obj) },
        tools = toolsArr.items.map { parseTool(it as MiniJsonValue.Obj) },
      )
    }
  }

  private fun parseMessage(obj: MiniJsonValue.Obj): ApiMessage {
    val role = when ((obj.entries["role"] as MiniJsonValue.Str).value) {
      "system", "developer" -> ApiRole.SYSTEM
      "user" -> ApiRole.USER
      "assistant" -> ApiRole.ASSISTANT
      "tool" -> ApiRole.TOOL
      else -> error("Unknown role in fixture")
    }
    val content = (obj.entries["content"] as? MiniJsonValue.Str)?.value.orEmpty()
    val toolCalls = (obj.entries["tool_calls"] as? MiniJsonValue.Arr)?.items?.map { tcVal ->
      val tcObj = tcVal as MiniJsonValue.Obj
      val fn = tcObj.entries["function"] as MiniJsonValue.Obj
      ApiToolCall(
        id = (tcObj.entries["id"] as MiniJsonValue.Str).value,
        name = (fn.entries["name"] as MiniJsonValue.Str).value,
        arguments = fn.entries["arguments"] as MiniJsonValue.Obj,
      )
    }.orEmpty()
    val toolCallId = (obj.entries["tool_call_id"] as? MiniJsonValue.Str)?.value
    val name = (obj.entries["name"] as? MiniJsonValue.Str)?.value
    return ApiMessage(
      role = role,
      content = content,
      toolCalls = toolCalls,
      toolCallId = toolCallId,
      name = name,
    )
  }

  private fun parseTool(raw: MiniJsonValue.Obj): ApiTool {
    val fn = raw.entries["function"] as MiniJsonValue.Obj
    return ApiTool(
      name = (fn.entries["name"] as MiniJsonValue.Str).value,
      description = (fn.entries["description"] as? MiniJsonValue.Str)?.value,
      parameters = fn.entries["parameters"] as? MiniJsonValue.Obj,
      raw = raw,
    )
  }

  @Test
  fun matchesAllGoldenFixturesByteForByte() {
    val cases = loadCases()
    assertEquals(11, cases.size)
    for ((family, dir) in goldenFamilies) {
      val template = ToolTemplates.of(family)
      for (c in cases) {
        val official = readResource("server-templates/$dir/${c.id}.txt")
        val actual = template.prompt(c.messages, c.tools, ApiToolChoice.Auto)
        if (family == ChatTemplateFamily.GEMMA4 && c.id == "07_call_with_text_tool_result") {
          assertTrue(official.endsWith("<turn|>\n"))
          assertEquals("Gemma closed-turn generation prompt deviation", "$official<|turn>model\n", actual)
        } else {
          assertEquals("Mismatch for $family / ${c.id}", official, actual)
        }
      }
    }
  }

  @Test
  fun autoFamilyMapsToChatMl() {
    val cases = loadCases()
    val auto = ToolTemplates.of(ChatTemplateFamily.AUTO)
    val chatml = ToolTemplates.of(ChatTemplateFamily.CHATML)
    for (c in cases) {
      assertEquals(
        chatml.prompt(c.messages, c.tools, ApiToolChoice.Auto),
        auto.prompt(c.messages, c.tools, ApiToolChoice.Auto),
      )
    }
  }

  @Test
  fun mergesNonLeadingAndMultipleSystemMessagesInOrder() {
    val tool = loadCases().first { it.id == "04_one_tool_no_system" }.tools
    for ((family, _) in goldenFamilies) {
      val tpl = ToolTemplates.of(family)

      val nonLeading = listOf(
        ApiMessage(ApiRole.USER, "Hi"),
        ApiMessage(ApiRole.SYSTEM, "Be concise."),
      )
      val canonicalSingle = listOf(
        ApiMessage(ApiRole.SYSTEM, "Be concise."),
        ApiMessage(ApiRole.USER, "Hi"),
      )
      assertEquals(
        "Non-leading system merge for $family",
        tpl.prompt(canonicalSingle, tool, ApiToolChoice.Auto),
        tpl.prompt(nonLeading, tool, ApiToolChoice.Auto),
      )

      val scattered = listOf(
        ApiMessage(ApiRole.SYSTEM, "Rule 1."),
        ApiMessage(ApiRole.USER, "Hi"),
        ApiMessage(ApiRole.SYSTEM, "Rule 2."),
        ApiMessage(ApiRole.ASSISTANT, "Hello"),
        ApiMessage(ApiRole.SYSTEM, "Rule 3."),
        ApiMessage(ApiRole.USER, "Next"),
      )
      val canonicalMulti = listOf(
        ApiMessage(ApiRole.SYSTEM, "Rule 1.\n\nRule 2.\n\nRule 3."),
        ApiMessage(ApiRole.USER, "Hi"),
        ApiMessage(ApiRole.ASSISTANT, "Hello"),
        ApiMessage(ApiRole.USER, "Next"),
      )
      assertEquals(
        "Multiple system merge for $family",
        tpl.prompt(canonicalMulti, tool, ApiToolChoice.Auto),
        tpl.prompt(scattered, tool, ApiToolChoice.Auto),
      )
    }
  }

  @Test
  fun toolChoiceNoneOmitsToolsAndPrefix() {
    val caseWithTools = loadCases().first { it.id == "05_tools_with_system" }
    for ((family, _) in goldenFamilies) {
      val tpl = ToolTemplates.of(family)
      assertEquals("", tpl.assistantPrefix(caseWithTools.tools, ApiToolChoice.None))
      assertEquals(
        "ToolChoice.None mismatch for $family",
        tpl.prompt(caseWithTools.messages, emptyList(), ApiToolChoice.Auto),
        tpl.prompt(caseWithTools.messages, caseWithTools.tools, ApiToolChoice.None),
      )
    }
  }

  @Test
  fun forcedCallPrefixesAppendedToPrompt() {
    val caseWithTools = loadCases().first { it.id == "04_one_tool_no_system" }
    val expectedPrefixes = mapOf(
      ChatTemplateFamily.LFM3 to ("<tool_call>\n<function=" to "<tool_call>\n<function=get_weather>\n"),
      ChatTemplateFamily.QWEN35 to ("<tool_call>\n<function=" to "<tool_call>\n<function=get_weather>\n"),
      ChatTemplateFamily.QWEN4 to ("<tool_call>\n<function=" to "<tool_call>\n<function=get_weather>\n"),
      ChatTemplateFamily.GRANITE4 to ("<tool_call>\n<function=" to "<tool_call>\n<function=get_weather>\n"),
      ChatTemplateFamily.DORY2 to ("<tool_call>\n<function=" to "<tool_call>\n<function=get_weather>\n"),
      ChatTemplateFamily.MINICPM5 to ("<function name=\"" to "<function name=\"get_weather\">"),
      ChatTemplateFamily.GEMMA4 to ("<|tool_call>call:" to "<|tool_call>call:get_weather{"),
      ChatTemplateFamily.CHATML to (
        "<tool_call>\n{\"name\": \"" to "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
        ),
    )

    for ((family, pair) in expectedPrefixes) {
      val (reqPrefix, namedPrefix) = pair
      val tpl = ToolTemplates.of(family)
      val base = tpl.prompt(caseWithTools.messages, caseWithTools.tools, ApiToolChoice.Auto)

      assertEquals("", tpl.assistantPrefix(caseWithTools.tools, ApiToolChoice.Auto))
      assertEquals("", tpl.assistantPrefix(emptyList(), ApiToolChoice.Required))
      assertEquals("", tpl.assistantPrefix(emptyList(), ApiToolChoice.Named("get_weather")))

      assertEquals(reqPrefix, tpl.assistantPrefix(caseWithTools.tools, ApiToolChoice.Required))
      assertEquals(
        base + reqPrefix,
        tpl.prompt(caseWithTools.messages, caseWithTools.tools, ApiToolChoice.Required),
      )

      assertEquals(namedPrefix, tpl.assistantPrefix(caseWithTools.tools, ApiToolChoice.Named("get_weather")))
      assertEquals(
        base + namedPrefix,
        tpl.prompt(caseWithTools.messages, caseWithTools.tools, ApiToolChoice.Named("get_weather")),
      )
    }
  }

  @Test
  fun gemmaHandlesNullDescriptionMissingParamTypeAndUnionTypeCleanly() {
    val rawTool = MiniJson.parse(
      """
      {
        "type": "function",
        "function": {
          "name": "weird_tool",
          "description": null,
          "parameters": {
            "properties": {
              "opt": {"type": ["string", "null"], "description": "Optional text"}
            }
          }
        }
      }
      """.trimIndent(),
    ) as MiniJsonValue.Obj
    val tool = ApiTool(
      name = "weird_tool",
      description = null,
      parameters = (rawTool.entries["function"] as MiniJsonValue.Obj).entries["parameters"] as MiniJsonValue.Obj,
      raw = rawTool,
    )
    val rendered = ToolTemplates.of(ChatTemplateFamily.GEMMA4).prompt(
      messages = listOf(ApiMessage(ApiRole.USER, "Run it")),
      tools = listOf(tool),
      choice = ApiToolChoice.Auto,
    )
    assertFalse("Should not emit Python None", rendered.contains("None"))
    assertTrue(
      "Should emit clean empty description and closed parameters object: $rendered",
      rendered.contains(
        "<|tool>declaration:weird_tool{description:<|\"|><|\"|>,parameters:{properties:{opt:{description:<|\"|>Optional text<|\"|>,nullable:true,type:<|\"|>STRING<|\"|>}}}}<tool|>",
      ),
    )
  }

  @Test
  fun edgeCaseConversationsDoNotCrashInAnyFamily() {
    for ((family, _) in goldenFamilies) {
      val tpl = ToolTemplates.of(family)
      val emptyOut = tpl.prompt(emptyList(), emptyList(), ApiToolChoice.Auto)
      assertTrue("Empty conversation should open assistant turn for $family", emptyOut.isNotEmpty())

      val sysOnly = tpl.prompt(
        listOf(ApiMessage(ApiRole.SYSTEM, "Hello system.")),
        emptyList(),
        ApiToolChoice.Auto,
      )
      assertTrue(sysOnly.contains("Hello system."))

      val leadTool = tpl.prompt(
        listOf(ApiMessage(ApiRole.TOOL, "raw result", toolCallId = "c1")),
        emptyList(),
        ApiToolChoice.Auto,
      )
      if (family != ChatTemplateFamily.GEMMA4) {
        assertTrue("Leading tool message rendered for $family", leadTool.contains("raw result"))
      }
    }
  }

  @Test
  fun qwen4ReordersOutOfOrderToolResultsByToolCallId() {
    val tpl = ToolTemplates.of(ChatTemplateFamily.QWEN4)
    val tools = loadCases().first { it.id == "04_one_tool_no_system" }.tools
    val baseMsgs = listOf(
      ApiMessage(ApiRole.USER, "Check Paris and Tokyo."),
      ApiMessage(
        role = ApiRole.ASSISTANT,
        content = "",
        toolCalls = listOf(
          ApiToolCall("c1", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris")))),
          ApiToolCall("c2", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Tokyo")))),
        ),
      ),
    )
    val inOrder = baseMsgs + listOf(
      ApiMessage(ApiRole.TOOL, "Paris: Sunny", toolCallId = "c1", name = "get_weather"),
      ApiMessage(ApiRole.TOOL, "Tokyo: Rainy", toolCallId = "c2", name = "get_weather"),
    )
    val reversed = baseMsgs + listOf(
      ApiMessage(ApiRole.TOOL, "Tokyo: Rainy", toolCallId = "c2", name = "get_weather"),
      ApiMessage(ApiRole.TOOL, "Paris: Sunny", toolCallId = "c1", name = "get_weather"),
    )
    assertEquals(
      tpl.prompt(inOrder, tools, ApiToolChoice.Auto),
      tpl.prompt(reversed, tools, ApiToolChoice.Auto),
    )
  }

  @Test
  fun dory2MatchesOfficialJinjaForThinkingHistoryAndExtraSchemaKeys() {
    val rawTool = MiniJson.parse(
      """
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get weather.",
          "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false
          }
        }
      }
      """.trimIndent(),
    ) as MiniJsonValue.Obj
    val fn = rawTool.entries["function"] as MiniJsonValue.Obj
    val tool = ApiTool(
      name = "get_weather",
      description = "Get weather.",
      parameters = fn.entries["parameters"] as MiniJsonValue.Obj,
      raw = rawTool,
    )
    val messages = listOf(
      ApiMessage(ApiRole.SYSTEM, "Be brief."),
      ApiMessage(ApiRole.USER, "First Q"),
      ApiMessage(ApiRole.ASSISTANT, "<think>\nsecret thought 1\n</think>Answer 1"),
      ApiMessage(ApiRole.USER, "Weather in Paris?"),
      ApiMessage(
        role = ApiRole.ASSISTANT,
        content = "<think>\ncheck paris\n</think>Checking.",
        toolCalls = listOf(
          ApiToolCall("c1", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris")))),
        ),
      ),
      ApiMessage(ApiRole.TOOL, "Sunny 22C", toolCallId = "c1", name = "get_weather"),
      ApiMessage(ApiRole.ASSISTANT, "<think>\nfinalizing\n</think>It is sunny."),
      ApiMessage(ApiRole.USER, "Now Tokyo?"),
      ApiMessage(
        role = ApiRole.ASSISTANT,
        content = "<think>\ncheck tokyo\n</think>Checking Tokyo.",
        toolCalls = listOf(
          ApiToolCall("c2", "get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Tokyo")))),
        ),
      ),
      ApiMessage(ApiRole.TOOL, "Rainy 18C", toolCallId = "c2", name = "get_weather"),
    )

    val expectedPrefix = "<|im_start|>system\nBe brief.\n\n# Tools\n\nYou have access to the following functions:\n\n" +
      "<tools>\n<function>\n<name>get_weather</name>\n<description>Get weather.</description>\n<parameters>\n" +
      "<parameter>\n<name>city</name>\n<type>string</type>\n</parameter>\n" +
      "<additionalProperties>False</additionalProperties>\n<required>[\"city\"]</required>\n</parameters>\n" +
      "</function>\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n" +
      "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" +
      "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n" +
      "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" +
      "- Required parameters MUST be specified\n" +
      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n" +
      "</IMPORTANT><|im_end|>\n" +
      "<|im_start|>user\nFirst Q<|im_end|>\n" +
      "<|im_start|>assistant\n<think></think>Answer 1<|im_end|>\n" +
      "<|im_start|>user\nWeather in Paris?<|im_end|>\n" +
      "<|im_start|>assistant\n<think></think>Checking.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n" +
      "<|im_start|>user\n<tool_response>\nSunny 22C\n</tool_response>\n<|im_end|>\n" +
      "<|im_start|>assistant\n<think></think>It is sunny.<|im_end|>\n" +
      "<|im_start|>user\nNow Tokyo?<|im_end|>\n" +
      "<|im_start|>assistant\n<think>\ncheck tokyo\n</think>Checking Tokyo.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n" +
      "<|im_start|>user\n<tool_response>\nRainy 18C\n</tool_response>\n<|im_end|>\n"

    assertEquals(
      expectedPrefix + "<|im_start|>assistant\n<think></think>",
      Dory2ToolTemplate.prompt(messages, listOf(tool), ApiToolChoice.Auto, enableThinking = false),
    )
    assertEquals(
      expectedPrefix + "<|im_start|>assistant\n<think>\n",
      Dory2ToolTemplate.prompt(messages, listOf(tool), ApiToolChoice.Auto, enableThinking = true),
    )
  }

  @Test
  fun thinkingToggleMatchesHonestTemplateCapabilitiesAndParsesReasoning() {
    val thinkingFamilies = listOf(
      ChatTemplateFamily.QWEN35 to "<|im_start|>assistant\n<think>\n",
      ChatTemplateFamily.MINICPM5 to "<|im_start|>assistant\n<think>\n",
      ChatTemplateFamily.GRANITE4 to "<|im_start|>assistant\n<think>\n",
      ChatTemplateFamily.DORY2 to "<|im_start|>assistant\n<think>\n",
      ChatTemplateFamily.LFM3 to "<|im_start|>assistant\n<think>",
    )
    val nonThinkingFamilies = listOf(
      ChatTemplateFamily.GEMMA4,
      ChatTemplateFamily.QWEN4,
      ChatTemplateFamily.CHATML,
      ChatTemplateFamily.AUTO,
    )
    val messages = listOf(ApiMessage(ApiRole.USER, "2 + 2?"))
    val tool = loadCases().first { it.id == "04_one_tool_no_system" }.tools

    for ((family, expectedSuffix) in thinkingFamilies) {
      val tpl = ToolTemplates.of(family)
      assertTrue("$family should support thinking", tpl.supportsThinking)
      assertTrue(
        "$family chat_template descriptor must contain enable_thinking",
        ToolTemplates.chatTemplateDescriptor(family).contains("enable_thinking"),
      )

      val promptOn = tpl.prompt(messages, emptyList(), ApiToolChoice.Auto, enableThinking = true)
      assertTrue("$family prompt with thinking should end with $expectedSuffix", promptOn.endsWith(expectedSuffix))

      val contOn = tpl.continuation(
        answer = ApiMessage(ApiRole.ASSISTANT, "4"),
        added = listOf(ApiMessage(ApiRole.USER, "And 3 + 3?")),
        tools = emptyList(),
        choice = ApiToolChoice.Auto,
        enableThinking = true,
      )
      assertTrue("$family continuation with thinking should end with $expectedSuffix", contOn.endsWith(expectedSuffix))

      val forced = tpl.prompt(messages, tool, ApiToolChoice.Required, enableThinking = true)
      assertEquals(
        "$family forced tool choice must not emit open <think> before tool prefix",
        tpl.prompt(messages, tool, ApiToolChoice.Required, enableThinking = false),
        forced,
      )

      val parser = tpl.parser(emptyList(), ApiToolChoice.Auto, enableThinking = true)
      val parts = parser.feed("let me think</think>The answer is 4.") + parser.finish()
      val reasoning = parts.filterIsInstance<ParsedPart.Reasoning>().joinToString("") { it.text }.trim()
      val content = parts.filterIsInstance<ParsedPart.Content>().joinToString("") { it.text }.trim()
      assertEquals("let me think", reasoning)
      assertEquals("The answer is 4.", content)
    }

    for (family in nonThinkingFamilies) {
      val tpl = ToolTemplates.of(family)
      assertFalse("$family must not advertise thinking toggle", tpl.supportsThinking)
      assertFalse(
        "$family chat_template descriptor must not contain enable_thinking",
        ToolTemplates.chatTemplateDescriptor(family).contains("enable_thinking"),
      )
      assertEquals(
        "$family must ignore enableThinking gracefully",
        tpl.prompt(messages, emptyList(), ApiToolChoice.Auto, enableThinking = false),
        tpl.prompt(messages, emptyList(), ApiToolChoice.Auto, enableThinking = true),
      )
    }
  }
}
