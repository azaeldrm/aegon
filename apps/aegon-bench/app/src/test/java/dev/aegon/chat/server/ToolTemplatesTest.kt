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
          // Official Gemma 4 template closes `<turn|>\n` when an assistant message has both text
          // and tool calls followed by a trailing tool result, omitting `<|turn>model\n`. We open
          // the model turn so the model does not emit `<|turn>model` as answer text.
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
      // Empty conversation
      val emptyOut = tpl.prompt(emptyList(), emptyList(), ApiToolChoice.Auto)
      assertTrue("Empty conversation should open assistant turn for $family", emptyOut.isNotEmpty())

      // System-only conversation (Qwen3.5 Jinja would raise 'No user query found')
      val sysOnly = tpl.prompt(
        listOf(ApiMessage(ApiRole.SYSTEM, "Hello system.")),
        emptyList(),
        ApiToolChoice.Auto,
      )
      assertTrue(sysOnly.contains("Hello system."))

      // Leading tool message (Granite/Qwen3.5 Jinja would omit <|im_start|>user)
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
}
