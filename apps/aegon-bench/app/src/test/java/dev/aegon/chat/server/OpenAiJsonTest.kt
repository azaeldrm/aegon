package dev.aegon.chat.server

import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class OpenAiJsonTest {
  private fun expectBadRequest(expectedParam: String? = null, json: String): ApiException {
    try {
      OpenAiJson.decodeChatRequest(json)
      fail("Expected ApiException(400) for: $json")
      error("unreachable")
    } catch (e: ApiException) {
      assertEquals(400, e.status)
      assertEquals("invalid_request_error", e.type)
      if (expectedParam != null) {
        assertEquals(expectedParam, e.param)
      }
      return e
    }
  }

  @Test
  fun decodesMinimalRequestAndIgnoresUnknownFieldsAndExplicitNulls() {
    val req = OpenAiJson.decodeChatRequest(
      """
      {
        "model": null,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": null,
        "tool_choice": null,
        "max_completion_tokens": null,
        "max_tokens": null,
        "temperature": null,
        "top_p": null,
        "seed": null,
        "stop": null,
        "stream": null,
        "stream_options": null,
        "n": null,
        "frequency_penalty": 0.5,
        "metadata": {"trace": "abc"}
      }
      """.trimIndent(),
    )
    assertNull(req.model)
    assertEquals(1, req.messages.size)
    assertEquals(ApiRole.USER, req.messages[0].role)
    assertEquals("hi", req.messages[0].content)
    assertTrue(req.tools.isEmpty())
    assertEquals(ApiToolChoice.Auto, req.toolChoice)
    assertNull(req.maxTokens)
    assertNull(req.temperature)
    assertNull(req.topP)
    assertNull(req.seed)
    assertTrue(req.stop.isEmpty())
    assertFalse(req.stream)
    assertFalse(req.includeUsage)
  }

  @Test
  fun decodesAllMessageRolesContentPartsAndToolCalls() {
    val req = OpenAiJson.decodeChatRequest(
      """
      {
        "model": "qwen3",
        "messages": [
          {"role": "developer", "content": "Be brief."},
          {"role": "system", "content": null},
          {"role": "user", "content": [{"type": "text", "text": "Part 1 "}, {"type": "text", "text": "Part 2"}]},
          {
            "role": "assistant",
            "content": null,
            "tool_calls": [
              {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{\"z\":1,\"a\":2}"}},
              {"id": "call_2", "type": "function", "function": {"name": "ping", "arguments": ""}},
              {"id": "call_3", "type": "function", "function": {"name": "obj", "arguments": {"b": true, "a": 3}}},
              {"id": "call_4", "type": "function", "function": {"name": "no_args"}},
              {"id": "call_5", "type": "function", "function": {"name": "null_args", "arguments": null}}
            ]
          },
          {"role": "tool", "tool_call_id": "call_1", "name": "search", "content": "result"}
        ]
      }
      """.trimIndent(),
    )
    assertEquals("qwen3", req.model)
    assertEquals(5, req.messages.size)
    assertEquals(ApiRole.SYSTEM, req.messages[0].role)
    assertEquals("Be brief.", req.messages[0].content)
    assertEquals(ApiRole.SYSTEM, req.messages[1].role)
    assertEquals("", req.messages[1].content)
    assertEquals("Part 1 Part 2", req.messages[2].content)

    val assistant = req.messages[3]
    assertEquals(ApiRole.ASSISTANT, assistant.role)
    assertEquals("", assistant.content)
    assertEquals(5, assistant.toolCalls.size)
    assertEquals(listOf("z", "a"), assistant.toolCalls[0].arguments.entries.keys.toList())
    assertEquals(emptyMap<String, MiniJsonValue>(), assistant.toolCalls[1].arguments.entries)
    assertEquals(listOf("b", "a"), assistant.toolCalls[2].arguments.entries.keys.toList())
    assertEquals(emptyMap<String, MiniJsonValue>(), assistant.toolCalls[3].arguments.entries)
    assertEquals(emptyMap<String, MiniJsonValue>(), assistant.toolCalls[4].arguments.entries)

    val toolMsg = req.messages[4]
    assertEquals(ApiRole.TOOL, toolMsg.role)
    assertEquals("call_1", toolMsg.toolCallId)
    assertEquals("search", toolMsg.name)
    assertEquals("result", toolMsg.content)
  }

  @Test
  fun rejectsNonTextContentPartsWithExactMessage() {
    val samples = listOf(
      """{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:..."}}]}]}""",
      """{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"..."}}]}]}""",
      """{"messages":[{"role":"user","content":[{"type":"file","file":{"file_id":"f1"}}]}]}""",
    )
    for (sample in samples) {
      val e = expectBadRequest("messages", sample)
      assertEquals("This server only takes text.", e.message)
    }
  }

  @Test
  fun validatesMessagesAndToolCallArguments() {
    expectBadRequest("messages", """{}""")
    expectBadRequest("messages", """{"messages":[]}""")
    expectBadRequest("messages", """{"messages":[{"role":"unknown","content":"hi"}]}""")
    expectBadRequest("messages", """{"messages":[{"role":"tool","content":"ok"}]}""")
    expectBadRequest(
      "messages",
      """{"messages":[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"[1,2]"}}]}]}""",
    )
    expectBadRequest(
      "messages",
      """{"messages":[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{bad"}}]}]}""",
    )
    expectBadRequest(
      "messages",
      """{"messages":[{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":42}}]}]}""",
    )
  }

  @Test
  fun decodesAndValidatesToolsAndToolChoicePreservingRawKeyOrder() {
    val req = OpenAiJson.decodeChatRequest(
      """
      {
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [
          {
            "type": "function",
            "function": {
              "name": "get_weather",
              "description": "Lookup weather",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            },
            "strict": true
          }
        ],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
      }
      """.trimIndent(),
    )
    assertEquals(1, req.tools.size)
    assertEquals("get_weather", req.tools[0].name)
    assertEquals("Lookup weather", req.tools[0].description)
    assertEquals(listOf("type", "function", "strict"), req.tools[0].raw.entries.keys.toList())
    assertEquals(ApiToolChoice.Named("get_weather"), req.toolChoice)

    expectBadRequest(
      "tool_choice",
      """{"messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}""",
    )
    expectBadRequest(
      "tool_choice",
      """{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":{"type":"function","function":{"name":"b"}}}""",
    )
  }

  @Test
  fun validatesSamplingParametersLimitsAndStreamOptions() {
    val req = OpenAiJson.decodeChatRequest(
      """
      {
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 128,
        "max_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": -42,
        "stop": ["END", "STOP"],
        "stream": true,
        "stream_options": {"include_usage": true},
        "n": 1
      }
      """.trimIndent(),
    )
    assertEquals(128, req.maxTokens)
    assertEquals(0.0f, req.temperature)
    assertEquals(1.0f, req.topP)
    assertEquals(-42L, req.seed)
    assertEquals(listOf("END", "STOP"), req.stop)
    assertTrue(req.stream)
    assertTrue(req.includeUsage)

    val fallback = OpenAiJson.decodeChatRequest(
      """{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":null,"max_tokens":55,"stop":"HALT"}""",
    )
    assertEquals(55, fallback.maxTokens)
    assertEquals(listOf("HALT"), fallback.stop)

    expectBadRequest("max_completion_tokens", """{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}""")
    expectBadRequest("max_tokens", """{"messages":[{"role":"user","content":"hi"}],"max_tokens":-5}""")
    expectBadRequest("temperature", """{"messages":[{"role":"user","content":"hi"}],"temperature":2.1}""")
    expectBadRequest("temperature", """{"messages":[{"role":"user","content":"hi"}],"temperature":-0.1}""")
    expectBadRequest("top_p", """{"messages":[{"role":"user","content":"hi"}],"top_p":0}""")
    expectBadRequest("top_p", """{"messages":[{"role":"user","content":"hi"}],"top_p":1.1}""")
    expectBadRequest("seed", """{"messages":[{"role":"user","content":"hi"}],"seed":1.5}""")
    expectBadRequest("stop", """{"messages":[{"role":"user","content":"hi"}],"stop":""}""")
    expectBadRequest("stop", """{"messages":[{"role":"user","content":"hi"}],"stop":["1","2","3","4","5"]}""")
    expectBadRequest("stop", """{"messages":[{"role":"user","content":"hi"}],"stop":["ok",""]}""")
    expectBadRequest("n", """{"messages":[{"role":"user","content":"hi"}],"n":2}""")
    expectBadRequest("stream", """{"messages":[{"role":"user","content":"hi"}],"stream":"yes"}""")
    expectBadRequest("stream_options", """{"messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":"yes"}}""")
  }

  @Test
  fun encodesCompletionWithToolCallsAndNullContentAndReasoning() {
    val args = MiniJsonValue.Obj(linkedMapOf("b" to MiniJsonValue.Num("2"), "a" to MiniJsonValue.Str("x")))
    val call = ApiToolCall(id = "call_1", name = "lookup", arguments = args)
    val json = OpenAiJson.encodeChatCompletion(
      id = "chatcmpl-1",
      createdSec = 1700000000L,
      modelId = "qwen3-4b",
      content = "",
      reasoning = "thinking",
      toolCalls = listOf(call),
      finishReason = ApiFinishReason.TOOL_CALLS,
      usage = ApiUsage(promptTokens = 12, completionTokens = 8, cachedTokens = 5),
    )

    val parsed = MiniJson.parse(json) as MiniJsonValue.Obj
    assertEquals("chat.completion", (parsed.entries["object"] as MiniJsonValue.Str).value)
    val choice = ((parsed.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj)
    assertEquals("tool_calls", (choice.entries["finish_reason"] as MiniJsonValue.Str).value)
    val msg = choice.entries["message"] as MiniJsonValue.Obj
    assertEquals(MiniJsonValue.Null, msg.entries["content"])
    assertEquals("thinking", (msg.entries["reasoning_content"] as MiniJsonValue.Str).value)
    val tc = ((msg.entries["tool_calls"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj)
    val fn = tc.entries["function"] as MiniJsonValue.Obj
    assertEquals("""{"b":2,"a":"x"}""", (fn.entries["arguments"] as MiniJsonValue.Str).value)

    val usage = parsed.entries["usage"] as MiniJsonValue.Obj
    assertEquals("20", (usage.entries["total_tokens"] as MiniJsonValue.Num).raw)
    val details = usage.entries["prompt_tokens_details"] as MiniJsonValue.Obj
    assertEquals("5", (details.entries["cached_tokens"] as MiniJsonValue.Num).raw)
  }

  @Test
  fun surrogateBufferJoinsSplitPairsAndReplacesUnpairedSurrogates() {
    val buf = SurrogateBuffer()
    val emoji = "\uD83D\uDE00"
    assertEquals("Hi ", buf.push("Hi \uD83D"))
    assertEquals("", buf.push(""))
    assertEquals("$emoji!", buf.push("\uDE00!"))
    assertEquals("", buf.flush())

    assertEquals("", buf.push("\uD83D"))
    assertEquals("\uFFFDx", buf.push("x"))

    assertEquals("a", buf.push("a\uD83D"))
    assertEquals("\uFFFD", buf.flush())
    assertEquals("", buf.flush())

    assertEquals("\uFFFDb", buf.push("\uDE00b"))
  }

  @Test
  fun decodesChatTemplateKwargsAndModelActionRequests() {
    val thinkingOn = OpenAiJson.decodeChatRequest(
      """{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true,"ignored_key":123}}""",
    )
    assertTrue(thinkingOn.enableThinking)

    val thinkingOff = OpenAiJson.decodeChatRequest(
      """{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}}""",
    )
    assertFalse(thinkingOff.enableThinking)

    val thinkingNull = OpenAiJson.decodeChatRequest(
      """{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":null}""",
    )
    assertFalse(thinkingNull.enableThinking)

    expectBadRequest("chat_template_kwargs", """{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":"bad"}""")
    expectBadRequest(
      "chat_template_kwargs",
      """{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":"yes"}}""",
    )

    assertEquals("qwen3.5-4b.aegon", OpenAiJson.decodeModelActionRequest("""{"model":"  qwen3.5-4b.aegon  "}"""))
    for (bad in listOf("{}", """{"model":""}""", """{"model":"   "}""", """{"model":42}""", "[]", "{bad")) {
      try {
        OpenAiJson.decodeModelActionRequest(bad)
        fail("Expected 400 for: $bad")
      } catch (e: ApiException) {
        assertEquals(400, e.status)
      }
    }
  }

  @Test
  fun encodesRouterModelCatalogPropsAndSseStatusEvents() {
    val modelsJson = OpenAiJson.encodeModelList(
      listOf(
        ApiModel(
          id = "qwen3.5-4b.aegon",
          createdSec = 1700000000L,
          loaded = true,
          status = ApiModelLoadState.LOADED,
          failed = false,
          contextLen = 8192,
          hasVision = true,
          backend = "cpu",
        ),
        ApiModel(
          id = "gemma-4-e2b.aegon",
          createdSec = 1700000100L,
          loaded = false,
          status = ApiModelLoadState.UNLOADED,
          failed = true,
          error = "not enough pinned memory",
          contextLen = 4096,
          hasVision = false,
        ),
      ),
    )
    val parsed = MiniJson.parse(modelsJson) as MiniJsonValue.Obj
    assertEquals("list", (parsed.entries["object"] as MiniJsonValue.Str).value)
    val items = (parsed.entries["data"] as MiniJsonValue.Arr).items
    assertEquals(2, items.size)

    val first = items[0] as MiniJsonValue.Obj
    assertEquals("preset", (first.entries["source"] as MiniJsonValue.Str).value)
    val st0 = first.entries["status"] as MiniJsonValue.Obj
    assertEquals("loaded", (st0.entries["value"] as MiniJsonValue.Str).value)
    assertEquals(false, (st0.entries["failed"] as MiniJsonValue.Bool).value)
    assertEquals(listOf("--ctx-size", "8192"), (st0.entries["args"] as MiniJsonValue.Arr).items.map { (it as MiniJsonValue.Str).value })
    val meta0 = first.entries["meta"] as MiniJsonValue.Obj
    assertEquals("8192", (meta0.entries["n_ctx"] as MiniJsonValue.Num).raw)
    assertEquals("cpu", (meta0.entries["backend"] as MiniJsonValue.Str).value)
    val arch0 = first.entries["architecture"] as MiniJsonValue.Obj
    assertEquals(listOf("text", "image"), (arch0.entries["input_modalities"] as MiniJsonValue.Arr).items.map { (it as MiniJsonValue.Str).value })
    assertEquals(listOf("text"), (arch0.entries["output_modalities"] as MiniJsonValue.Arr).items.map { (it as MiniJsonValue.Str).value })

    val second = items[1] as MiniJsonValue.Obj
    val st1 = second.entries["status"] as MiniJsonValue.Obj
    assertEquals("unloaded", (st1.entries["value"] as MiniJsonValue.Str).value)
    assertEquals(true, (st1.entries["failed"] as MiniJsonValue.Bool).value)
    assertEquals("not enough pinned memory", (st1.entries["error"] as MiniJsonValue.Str).value)
    val arch1 = second.entries["architecture"] as MiniJsonValue.Obj
    assertEquals(listOf("text"), (arch1.entries["input_modalities"] as MiniJsonValue.Arr).items.map { (it as MiniJsonValue.Str).value })

    val propsJson = OpenAiJson.encodeProps(
      ApiModelProps(
        modelsAutoload = true,
        totalSlots = 1,
        modelAlias = "qwen3.5-4b.aegon",
        chatTemplate = "{% if enable_thinking %}<think>{% endif %}",
        hasVision = true,
        contextLen = 8192,
      ),
    )
    val props = MiniJson.parse(propsJson) as MiniJsonValue.Obj
    assertEquals(true, (props.entries["models_autoload"] as MiniJsonValue.Bool).value)
    assertEquals("1", (props.entries["total_slots"] as MiniJsonValue.Num).raw)
    assertEquals("qwen3.5-4b.aegon", (props.entries["model_alias"] as MiniJsonValue.Str).value)
    assertTrue((props.entries["chat_template"] as MiniJsonValue.Str).value.contains("enable_thinking"))
    val modalities = props.entries["modalities"] as MiniJsonValue.Obj
    assertEquals(true, (modalities.entries["vision"] as MiniJsonValue.Bool).value)
    assertEquals(false, (modalities.entries["audio"] as MiniJsonValue.Bool).value)
    val genSettings = props.entries["default_generation_settings"] as MiniJsonValue.Obj
    assertEquals("8192", (genSettings.entries["n_ctx"] as MiniJsonValue.Num).raw)

    val sseJson = OpenAiJson.encodeModelStatusEvent(
      ApiModelStatusEvent(
        model = "qwen3.5-4b.aegon",
        status = ApiModelLoadState.LOADING,
        progress = ApiModelLoadProgress("model", 0.5),
      ),
    )
    val sseObj = MiniJson.parse(sseJson) as MiniJsonValue.Obj
    assertEquals("qwen3.5-4b.aegon", (sseObj.entries["model"] as MiniJsonValue.Str).value)
    assertEquals("model_status", (sseObj.entries["event"] as MiniJsonValue.Str).value)
    val sseData = sseObj.entries["data"] as MiniJsonValue.Obj
    assertEquals("loading", (sseData.entries["status"] as MiniJsonValue.Str).value)
    val progress = sseData.entries["progress"] as MiniJsonValue.Obj
    assertEquals("model", (progress.entries["stage"] as MiniJsonValue.Str).value)
    assertEquals("0.5", (progress.entries["value"] as MiniJsonValue.Num).raw)
  }

  @Test
  fun decodesPiRoamPayloadAndWhitespaceToolCallArguments() {
    val req = OpenAiJson.decodeChatRequest(
      """
      {
        "model": "qwen3.5-4b.aegon",
        "messages": [
          {"role": "system", "content": "You are a coding assistant."},
          {"role": "user", "content": "List files"},
          {
            "role": "assistant",
            "content": "",
            "tool_calls": [
              {"id": "call_ws", "type": "function", "function": {"name": "ls", "arguments": "   \n\t  "}}
            ]
          },
          {"role": "tool", "tool_call_id": "call_ws", "content": "README.md"}
        ],
        "tools": [
          {
            "type": "function",
            "function": {
              "name": "ls",
              "description": "List directory",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
          }
        ],
        "tool_choice": "auto",
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_completion_tokens": 1024,
        "store": false,
        "parallel_tool_calls": false,
        "user": "pi-roam",
        "extra_body": {"custom": true}
      }
      """.trimIndent(),
    )
    assertEquals("qwen3.5-4b.aegon", req.model)
    assertEquals(1024, req.maxTokens)
    assertTrue(req.stream)
    assertTrue(req.includeUsage)
    assertEquals(1, req.tools.size)
    assertEquals(ApiToolChoice.Auto, req.toolChoice)
    assertEquals(emptyMap<String, MiniJsonValue>(), req.messages[2].toolCalls[0].arguments.entries)
  }
}
