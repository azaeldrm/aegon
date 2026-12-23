package dev.aegon.chat.server

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

class ToolOutputParsersTest {

  private val typedTool: ApiTool = makeTool(
    """
    {
      "type": "function",
      "function": {
        "name": "typed_op",
        "description": "Tests every JSON Schema parameter type.",
        "parameters": {
          "type": "object",
          "properties": {
            "str_param": {"type": "string"},
            "int_param": {"type": "integer"},
            "num_param": {"type": "number"},
            "bool_param": {"type": "boolean"},
            "obj_param": {"type": "object"},
            "arr_param": {"type": "array", "items": {"type": "integer"}},
            "null_param": {"type": "null"},
            "union_param": {"type": ["integer", "null"]},
            "any_param": {"description": "No type specified"}
          }
        }
      }
    }
    """.trimIndent(),
  )

  private val weatherTool: ApiTool = makeTool(
    """
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get weather.",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"}
          },
          "required": ["city"]
        }
      }
    }
    """.trimIndent(),
  )

  private fun makeTool(json: String): ApiTool {
    val raw = MiniJson.parse(json) as MiniJsonValue.Obj
    val fn = raw.entries["function"] as MiniJsonValue.Obj
    return ApiTool(
      name = (fn.entries["name"] as MiniJsonValue.Str).value,
      description = (fn.entries["description"] as? MiniJsonValue.Str)?.value,
      parameters = fn.entries["parameters"] as? MiniJsonValue.Obj,
      raw = raw,
    )
  }

  private fun mergeAdjacent(parts: List<ParsedPart>): List<ParsedPart> {
    val out = ArrayList<ParsedPart>()
    for (p in parts) {
      val prev = out.lastOrNull()
      when {
        p is ParsedPart.Content && prev is ParsedPart.Content ->
          out[out.lastIndex] = ParsedPart.Content(prev.text + p.text)
        p is ParsedPart.Reasoning && prev is ParsedPart.Reasoning ->
          out[out.lastIndex] = ParsedPart.Reasoning(prev.text + p.text)
        else -> out.add(p)
      }
    }
    return out
  }

  private fun parseWhole(
    family: ChatTemplateFamily,
    text: String,
    tools: List<ApiTool> = listOf(weatherTool, typedTool),
    choice: ApiToolChoice = ApiToolChoice.Auto,
  ): List<ParsedPart> {
    val p = ToolTemplates.of(family).parser(tools, choice)
    return mergeAdjacent(p.feed(text) + p.finish())
  }

  private fun parseCharByChar(
    family: ChatTemplateFamily,
    text: String,
    tools: List<ApiTool> = listOf(weatherTool, typedTool),
    choice: ApiToolChoice = ApiToolChoice.Auto,
  ): List<ParsedPart> {
    val p = ToolTemplates.of(family).parser(tools, choice)
    val out = ArrayList<ParsedPart>()
    for (ch in text) {
      out.addAll(p.feed(ch.toString()))
    }
    out.addAll(p.finish())
    return mergeAdjacent(out)
  }

  private fun parseRandomSplits(
    family: ChatTemplateFamily,
    text: String,
    seed: Long,
    tools: List<ApiTool> = listOf(weatherTool, typedTool),
    choice: ApiToolChoice = ApiToolChoice.Auto,
  ): List<ParsedPart> {
    val rng = Random(seed)
    val p = ToolTemplates.of(family).parser(tools, choice)
    val out = ArrayList<ParsedPart>()
    var i = 0
    while (i < text.length) {
      val step = rng.nextInt(1, 9).coerceAtMost(text.length - i)
      out.addAll(p.feed(text.substring(i, i + step)))
      i += step
    }
    out.addAll(p.finish())
    return mergeAdjacent(out)
  }

  private fun assertParsesIdenticallyAcrossSplits(
    family: ChatTemplateFamily,
    text: String,
    expected: List<ParsedPart>,
    tools: List<ApiTool> = listOf(weatherTool, typedTool),
    choice: ApiToolChoice = ApiToolChoice.Auto,
  ) {
    assertEquals("Whole parse ($family)", expected, parseWhole(family, text, tools, choice))
    assertEquals("Char-by-char ($family)", expected, parseCharByChar(family, text, tools, choice))
    for (seed in listOf(1L, 42L, 999L)) {
      assertEquals(
        "Random splits seed=$seed ($family)",
        expected,
        parseRandomSplits(family, text, seed, tools, choice),
      )
    }
  }

  @Test
  fun plainTextStreamsImmediatelyWithoutWaitingForFinish() {
    for (family in ChatTemplateFamily.entries) {
      val parser = ToolTemplates.of(family).parser(listOf(weatherTool), ApiToolChoice.Auto)
      val first = parser.feed("Hello world")
      assertEquals(
        "Plain text must stream immediately for $family",
        listOf(ParsedPart.Content("Hello world")),
        first,
      )
      val second = parser.feed("! Plain a < b and c > d")
      assertEquals(
        "Non-marker `<` must stream immediately once disambiguated for $family",
        listOf(ParsedPart.Content("! Plain a < b and c > d")),
        mergeAdjacent(second),
      )
      assertEquals(emptyList<ParsedPart>(), parser.finish())
    }
  }

  @Test
  fun parsesXmlToolCallsAcrossFamiliesAndTolerances() {
    val xmlFamilies = listOf(
      ChatTemplateFamily.QWEN35,
      ChatTemplateFamily.QWEN4,
      ChatTemplateFamily.GRANITE4,
      ChatTemplateFamily.LFM3,
    )
    val standard =
      "Let me check.\n\n" +
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n\n" +
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n<|im_end|>"
    val expected = listOf(
      ParsedPart.Content("Let me check."),
      ParsedPart.Call(
        "get_weather",
        MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris"), "days" to MiniJsonValue.Num("3"))),
      ),
      ParsedPart.Call(
        "get_weather",
        MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Tokyo"))),
      ),
    )

    for (family in xmlFamilies) {
      assertParsesIdenticallyAcrossSplits(family, standard, expected)

      // Missing closing </tool_call>
      val missingClose = "<tool_call><function=get_weather><parameter=city>Paris</parameter></function>"
      assertParsesIdenticallyAcrossSplits(
        family,
        missingClose,
        listOf(ParsedPart.Call("get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris"))))),
      )

      // Missing opening <tool_call>
      val missingOpen = "<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n</function>\n</tool_call>"
      assertParsesIdenticallyAcrossSplits(
        family,
        missingOpen,
        listOf(ParsedPart.Call("get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("London"))))),
      )
    }
  }

  @Test
  fun xmlParameterStripsExactlyOneNewlineAtEachEnd() {
    val text = "<tool_call>\n<function=typed_op>\n" +
      "<parameter=str_param>\n\nkeep outer blank lines\n\n</parameter>\n" +
      "<parameter=any_param>\n\n</parameter>\n" +
      "</function>\n</tool_call>"
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.QWEN35,
      text,
      listOf(
        ParsedPart.Call(
          "typed_op",
          MiniJsonValue.Obj(
            mapOf(
              "str_param" to MiniJsonValue.Str("\nkeep outer blank lines\n"),
              "any_param" to MiniJsonValue.Str(""),
            ),
          ),
        ),
      ),
    )
  }

  @Test
  fun xmlSchemaGuidedTypeConversionMatchesRules() {
    val text = """
      <tool_call>
      <function=typed_op>
      <parameter=str_param>
      42
      </parameter>
      <parameter=int_param>
      17
      </parameter>
      <parameter=num_param>
      -3.5
      </parameter>
      <parameter=bool_param>
      true
      </parameter>
      <parameter=obj_param>
      {"k": [1, 2]}
      </parameter>
      <parameter=arr_param>
      [10, 20]
      </parameter>
      <parameter=null_param>
      null
      </parameter>
      <parameter=union_param>
      null
      </parameter>
      <parameter=any_param>
      "quoted"
      </parameter>
      </function>
      </tool_call>
    """.trimIndent()

    val expectedArgs = MiniJsonValue.Obj(
      linkedMapOf(
        "str_param" to MiniJsonValue.Str("42"),
        "int_param" to MiniJsonValue.Num("17"),
        "num_param" to MiniJsonValue.Num("-3.5"),
        "bool_param" to MiniJsonValue.Bool(true),
        "obj_param" to MiniJsonValue.Obj(
          mapOf("k" to MiniJsonValue.Arr(listOf(MiniJsonValue.Num("1"), MiniJsonValue.Num("2")))),
        ),
        "arr_param" to MiniJsonValue.Arr(listOf(MiniJsonValue.Num("10"), MiniJsonValue.Num("20"))),
        "null_param" to MiniJsonValue.Null,
        "union_param" to MiniJsonValue.Null,
        // Missing type: JSON string stays raw text (only non-string JSON is parsed).
        "any_param" to MiniJsonValue.Str("\"quoted\""),
      ),
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.LFM3,
      text,
      listOf(ParsedPart.Call("typed_op", expectedArgs)),
    )

    // Conversion failure falls back to text (float for integer, bad JSON for object, text for boolean).
    val fallbackText = """
      <tool_call>
      <function=typed_op>
      <parameter=int_param>
      3.14
      </parameter>
      <parameter=bool_param>
      not_a_bool
      </parameter>
      <parameter=obj_param>
      [1, 2]
      </parameter>
      <parameter=any_param>
      99
      </parameter>
      </function>
      </tool_call>
    """.trimIndent()
    val fallbackExpected = MiniJsonValue.Obj(
      linkedMapOf(
        "int_param" to MiniJsonValue.Str("3.14"),
        "bool_param" to MiniJsonValue.Str("not_a_bool"),
        "obj_param" to MiniJsonValue.Str("[1, 2]"),
        "any_param" to MiniJsonValue.Num("99"),
      ),
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.QWEN4,
      fallbackText,
      listOf(ParsedPart.Call("typed_op", fallbackExpected)),
    )
  }

  @Test
  fun xmlSchemaAcceptsPythonTrueFalseNoneAccordingToSchemaRules() {
    // Boolean and null accept True/False/None case-insensitively; string stays text;
    // union and missing types accept exact True/False/None only.
    val xmlExact = """
      <tool_call>
      <function=typed_op>
      <parameter=str_param>
      True
      </parameter>
      <parameter=bool_param>
      TRUE
      </parameter>
      <parameter=null_param>
      NONE
      </parameter>
      <parameter=union_param>
      None
      </parameter>
      <parameter=any_param>
      False
      </parameter>
      </function>
      </tool_call>
    """.trimIndent()
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.QWEN35,
      xmlExact,
      listOf(
        ParsedPart.Call(
          "typed_op",
          MiniJsonValue.Obj(
            linkedMapOf(
              "str_param" to MiniJsonValue.Str("True"),
              "bool_param" to MiniJsonValue.Bool(true),
              "null_param" to MiniJsonValue.Null,
              "union_param" to MiniJsonValue.Null,
              "any_param" to MiniJsonValue.Bool(false),
            ),
          ),
        ),
      ),
    )

    // Case-insensitive False/none on boolean/null, while non-exact TRUE/none stay text on union/missing.
    val xmlMixedCase = """
      <tool_call>
      <function=typed_op>
      <parameter=str_param>
      None
      </parameter>
      <parameter=bool_param>
      fAlSe
      </parameter>
      <parameter=null_param>
      none
      </parameter>
      <parameter=union_param>
      none
      </parameter>
      <parameter=any_param>
      TRUE
      </parameter>
      </function>
      </tool_call>
    """.trimIndent()
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.GRANITE4,
      xmlMixedCase,
      listOf(
        ParsedPart.Call(
          "typed_op",
          MiniJsonValue.Obj(
            linkedMapOf(
              "str_param" to MiniJsonValue.Str("None"),
              "bool_param" to MiniJsonValue.Bool(false),
              "null_param" to MiniJsonValue.Null,
              "union_param" to MiniJsonValue.Str("none"),
              "any_param" to MiniJsonValue.Str("TRUE"),
            ),
          ),
        ),
      ),
    )

    // MiniCPM5 <param> uses the same conversion rules (including exact True on missing type).
    val miniCpm =
      "<function name=\"typed_op\">" +
        "<param name=\"str_param\">False</param>" +
        "<param name=\"bool_param\">True</param>" +
        "<param name=\"null_param\">None</param>" +
        "<param name=\"union_param\">True</param>" +
        "<param name=\"any_param\">None</param>" +
        "</function>"
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.MINICPM5,
      miniCpm,
      listOf(
        ParsedPart.Call(
          "typed_op",
          MiniJsonValue.Obj(
            linkedMapOf(
              "str_param" to MiniJsonValue.Str("False"),
              "bool_param" to MiniJsonValue.Bool(true),
              "null_param" to MiniJsonValue.Null,
              "union_param" to MiniJsonValue.Bool(true),
              "any_param" to MiniJsonValue.Null,
            ),
          ),
        ),
      ),
    )
  }

  @Test
  fun parsesMiniCpm5CallsWithCdataAndParallelCalls() {
    val text =
      "Checking now.\n" +
        "<function name=\"typed_op\">" +
        "<param name=\"str_param\"><![CDATA[a < b & c\n</param></function>]]></param>" +
        "<param name=\"int_param\">42</param>" +
        "<param name=\"bool_param\">false</param>" +
        "</function>\n" +
        "<function name=\"get_weather\"><param name=\"city\">Paris</param></function><|im_end|>"

    val expected = listOf(
      ParsedPart.Content("Checking now."),
      ParsedPart.Call(
        "typed_op",
        MiniJsonValue.Obj(
          linkedMapOf(
            "str_param" to MiniJsonValue.Str("a < b & c\n</param></function>"),
            "int_param" to MiniJsonValue.Num("42"),
            "bool_param" to MiniJsonValue.Bool(false),
          ),
        ),
      ),
      ParsedPart.Call(
        "get_weather",
        MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris"))),
      ),
    )
    assertParsesIdenticallyAcrossSplits(ChatTemplateFamily.MINICPM5, text, expected)
  }

  @Test
  fun parsesGemmaCallsWithNestingAndSpecialDelimitersInStrings() {
    val text =
      "<|channel>thought\nPlan the call.\n<channel|>" +
        "<|tool_call>call:typed_op{" +
        "arr_param:[1,2,-3.5,true,false,null]," +
        "obj_param:{inner:{k:<|\"|>v } ] <tool_call|> , :<|\"|>},list:[<|\"|>a<|\"|>]}," +
        "str_param:<|\"|>café\nline2<|\"|>" +
        "}<tool_call|>" +
        "<|tool_call>call:ping{}<tool_call|><|tool_response>"

    val expected = listOf(
      ParsedPart.Reasoning("Plan the call.\n"),
      ParsedPart.Call(
        "typed_op",
        MiniJsonValue.Obj(
          linkedMapOf(
            "arr_param" to MiniJsonValue.Arr(
              listOf(
                MiniJsonValue.Num("1"),
                MiniJsonValue.Num("2"),
                MiniJsonValue.Num("-3.5"),
                MiniJsonValue.Bool(true),
                MiniJsonValue.Bool(false),
                MiniJsonValue.Null,
              ),
            ),
            "obj_param" to MiniJsonValue.Obj(
              linkedMapOf(
                "inner" to MiniJsonValue.Obj(
                  mapOf("k" to MiniJsonValue.Str("v } ] <tool_call|> , :")),
                ),
                "list" to MiniJsonValue.Arr(listOf(MiniJsonValue.Str("a"))),
              ),
            ),
            "str_param" to MiniJsonValue.Str("café\nline2"),
          ),
        ),
      ),
      ParsedPart.Call("ping", MiniJsonValue.Obj(emptyMap())),
    )
    assertParsesIdenticallyAcrossSplits(ChatTemplateFamily.GEMMA4, text, expected)
  }

  @Test
  fun parsesHermesJsonCallsAndToleratesMissingClosingTag() {
    val text =
      "Calling tool.\n\n" +
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}\n</tool_call>\n" +
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}"

    val expected = listOf(
      ParsedPart.Content("Calling tool."),
      ParsedPart.Call(
        "get_weather",
        MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris"), "days" to MiniJsonValue.Num("2"))),
      ),
      ParsedPart.Call(
        "get_weather",
        MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Rome"))),
      ),
    )
    assertParsesIdenticallyAcrossSplits(ChatTemplateFamily.CHATML, text, expected)
    assertParsesIdenticallyAcrossSplits(ChatTemplateFamily.AUTO, text, expected)
  }

  @Test
  fun reasoningBlocksEmptyAndUnclosed() {
    // Empty <think> blocks produce nothing
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.QWEN35,
      "<think></think><think>\n\n</think>Answer<|im_end|>",
      listOf(ParsedPart.Content("Answer")),
    )
    // Non-empty <think> block
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.LFM3,
      "<think>step 1</think>Final<|im_end|>",
      listOf(ParsedPart.Reasoning("step 1"), ParsedPart.Content("Final")),
    )
    // Unclosed <think> at EOF stays reasoning (and strips leftover end token)
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.MINICPM5,
      "<think>still thinking<|im_end|>",
      listOf(ParsedPart.Reasoning("still thinking")),
    )
    // Gemma empty and unclosed thought channels
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.GEMMA4,
      "<|channel>thought\n<channel|>Hello<turn|>",
      listOf(ParsedPart.Content("Hello")),
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.GEMMA4,
      "<|channel>thought\nunfinished thought<turn|>",
      listOf(ParsedPart.Reasoning("unfinished thought")),
    )
  }

  @Test
  fun callMarkupIsPlainContentWhenNoToolsOrChoiceNone() {
    val xmlCall = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.QWEN35,
      xmlCall,
      listOf(ParsedPart.Content(xmlCall)),
      tools = emptyList(),
      choice = ApiToolChoice.Auto,
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.QWEN35,
      xmlCall,
      listOf(ParsedPart.Content(xmlCall)),
      tools = listOf(weatherTool),
      choice = ApiToolChoice.None,
    )

    val gemmaCall = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>"
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.GEMMA4,
      gemmaCall,
      listOf(ParsedPart.Content(gemmaCall)),
      tools = listOf(weatherTool),
      choice = ApiToolChoice.None,
    )
  }

  @Test
  fun forcedCallParsersAccountForAssistantPrefix() {
    val tools = listOf(weatherTool)
    val expectedCall = listOf(
      ParsedPart.Call(
        "get_weather",
        MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris"))),
      ),
    )

    // XML_TOOL_CALL families
    for (family in listOf(
      ChatTemplateFamily.LFM3,
      ChatTemplateFamily.QWEN35,
      ChatTemplateFamily.QWEN4,
      ChatTemplateFamily.GRANITE4,
    )) {
      assertParsesIdenticallyAcrossSplits(
        family,
        "get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        expectedCall,
        tools = tools,
        choice = ApiToolChoice.Required,
      )
      assertParsesIdenticallyAcrossSplits(
        family,
        "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        expectedCall,
        tools = tools,
        choice = ApiToolChoice.Named("get_weather"),
      )
    }

    // MiniCPM5
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.MINICPM5,
      "get_weather\"><param name=\"city\">Paris</param></function>",
      expectedCall,
      tools = tools,
      choice = ApiToolChoice.Required,
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.MINICPM5,
      "<param name=\"city\">Paris</param></function>",
      expectedCall,
      tools = tools,
      choice = ApiToolChoice.Named("get_weather"),
    )

    // Gemma 4
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.GEMMA4,
      "get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
      expectedCall,
      tools = tools,
      choice = ApiToolChoice.Required,
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.GEMMA4,
      "city:<|\"|>Paris<|\"|>}<tool_call|>",
      expectedCall,
      tools = tools,
      choice = ApiToolChoice.Named("get_weather"),
    )

    // ChatML Hermes JSON
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.CHATML,
      "get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
      expectedCall,
      tools = tools,
      choice = ApiToolChoice.Required,
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.CHATML,
      "{\"city\": \"Paris\"}}\n</tool_call>",
      expectedCall,
      tools = tools,
      choice = ApiToolChoice.Named("get_weather"),
    )
  }

  @Test
  fun unknownFunctionStillEmitsCallAndBrokenCallsFallBackToContent() {
    val unknownCall = "<tool_call>\n<function=mystery_fn>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>"
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.QWEN35,
      unknownCall,
      listOf(ParsedPart.Call("mystery_fn", MiniJsonValue.Obj(mapOf("n" to MiniJsonValue.Num("5"))))),
    )

    // Broken call followed by valid call: broken opener becomes content, valid call still parses.
    val brokenThenValid =
      "Intro <tool_call>oops\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.QWEN35,
      brokenThenValid,
      listOf(
        ParsedPart.Content("Intro <tool_call>oops"),
        ParsedPart.Call("get_weather", MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Oslo")))),
      ),
    )

    // Truncated/unfinished calls across all 4 formats become content with nothing lost,
    // while leftover end tokens are still stripped.
    val truncatedCases = listOf(
      ChatTemplateFamily.QWEN35 to "Hi <tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
      ChatTemplateFamily.MINICPM5 to "Hi <function name=\"get_weather\"><param name=\"city\">Par",
      ChatTemplateFamily.GEMMA4 to "Hi <|tool_call>call:get_weather{city:<|\"|>Par",
      ChatTemplateFamily.CHATML to "Hi <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":",
    )
    for ((family, raw) in truncatedCases) {
      assertParsesIdenticallyAcrossSplits(family, raw, listOf(ParsedPart.Content(raw)))
      assertParsesIdenticallyAcrossSplits(family, "$raw<|im_end|>", listOf(ParsedPart.Content(raw)))
    }
  }

  @Test
  fun toleratesMissingAndExtraWhitespaceAcrossAllFormats() {
    val expected = listOf(
      ParsedPart.Call(
        "get_weather",
        MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris"), "days" to MiniJsonValue.Num("3"))),
      ),
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.QWEN35,
      "<tool_call>  <function= get_weather >  <parameter= city >Paris</parameter>  <parameter= days >3</parameter>  </function>  </tool_call>",
      expected,
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.MINICPM5,
      "<function  name = \"get_weather\" > <param  name = 'city' >Paris</param> <param name=\"days\">3</param> </function>",
      expected,
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.GEMMA4,
      "<|tool_call>  call:get_weather{ city : <|\"|>Paris<|\"|> , days : 3 }  <tool_call|>",
      expected,
    )
    assertParsesIdenticallyAcrossSplits(
      ChatTemplateFamily.CHATML,
      "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"days\":3}}</tool_call>",
      expected,
    )
  }

  @Test
  fun fuzzBrokenAndMixedInputsNeverThrowAndAreSplitInvariant() {
    val rng = Random(20261221L)
    val fragments = arrayOf(
      "<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>",
      "<function name=\"x\">", "<param name=\"k\">", "</param>", "<![CDATA[", "]]>",
      "<|tool_call>", "call:f{", "<tool_call|>", "<|\"|>", "<|channel>thought\n", "<channel|>",
      "<think>", "</think>", "<|im_end|>", "<turn|>", "<|tool_response>",
      "{", "}", "[", "]", ":", ",", "\"", "\\", "\n", " ", "hello", "123", "true", "null", "<", ">",
      "{\"name\": \"f\", \"arguments\": {\"a\": 1}}",
      "<function=f><parameter=a>1</parameter></function>",
    )

    val families = listOf(
      ChatTemplateFamily.LFM3,
      ChatTemplateFamily.MINICPM5,
      ChatTemplateFamily.GRANITE4,
      ChatTemplateFamily.GEMMA4,
      ChatTemplateFamily.QWEN35,
      ChatTemplateFamily.QWEN4,
      ChatTemplateFamily.CHATML,
    )

    for (family in families) {
      repeat(80) { iter ->
        val count = rng.nextInt(1, 20)
        val input = buildString {
          repeat(count) {
            append(fragments[rng.nextInt(fragments.size)])
          }
        }
        val whole = parseWhole(family, input)
        val byChar = parseCharByChar(family, input)
        val randomSplit = parseRandomSplits(family, input, seed = iter.toLong() + 100L)

        assertEquals("Fuzz char-by-char mismatch ($family iter=$iter) on: $input", whole, byChar)
        assertEquals("Fuzz random-split mismatch ($family iter=$iter) on: $input", whole, randomSplit)

        // Verify no leftover end tokens leak into emitted content or reasoning.
        for (part in whole) {
          val text = when (part) {
            is ParsedPart.Content -> part.text
            is ParsedPart.Reasoning -> part.text
            is ParsedPart.Call -> continue
          }
          assertTrue(
            "Leaked end token in $family iter=$iter: $text",
            "<|im_end|>" !in text && "<turn|>" !in text && "<|tool_response>" !in text,
          )
        }
      }
    }
  }

  @Test
  fun orphanReasoningCloserNeverLeaksAcrossAllTemplateFamiliesAndChunkSplits() {
    data class FamilyMarkers(
      val family: ChatTemplateFamily,
      val open: String,
      val close: String,
      val partial: String,
      val toolCall: String,
    )

    val xmlCall =
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    val miniCpmCall =
      "<function name=\"get_weather\"><param name=\"city\">Paris</param></function>"
    val gemmaCall =
      "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>"
    val hermesCall =
      "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>"

    val specs = listOf(
      FamilyMarkers(ChatTemplateFamily.QWEN35, "<think>", "</think>", "</thin", xmlCall),
      FamilyMarkers(ChatTemplateFamily.QWEN4, "<think>", "</think>", "</thin", xmlCall),
      FamilyMarkers(ChatTemplateFamily.LFM3, "<think>", "</think>", "</thin", xmlCall),
      FamilyMarkers(ChatTemplateFamily.GRANITE4, "<think>", "</think>", "</thin", xmlCall),
      FamilyMarkers(ChatTemplateFamily.MINICPM5, "<think>", "</think>", "</thin", miniCpmCall),
      FamilyMarkers(ChatTemplateFamily.CHATML, "<think>", "</think>", "</thin", hermesCall),
      FamilyMarkers(ChatTemplateFamily.AUTO, "<think>", "</think>", "</thin", hermesCall),
      FamilyMarkers(ChatTemplateFamily.GEMMA4, "<|channel>thought\n", "<channel|>", "<channel|", gemmaCall),
    )
    assertEquals(ChatTemplateFamily.entries.toSet(), specs.map { it.family }.toSet())

    val expectedCall = ParsedPart.Call(
      "get_weather",
      MiniJsonValue.Obj(mapOf("city" to MiniJsonValue.Str("Paris"))),
    )

    fun parseTwoChunks(
      family: ChatTemplateFamily,
      first: String,
      second: String,
      tools: List<ApiTool> = listOf(weatherTool),
    ): List<ParsedPart> {
      val p = ToolTemplates.of(family).parser(tools, ApiToolChoice.Auto)
      return mergeAdjacent(p.feed(first) + p.feed(second) + p.finish())
    }

    for (spec in specs) {
      val f = spec.family
      val open = spec.open
      val close = spec.close
      val partial = spec.partial

      // 1. Orphan closer at start, middle, end, and alone (both with and without tools).
      for (tools in listOf(listOf(weatherTool), emptyList())) {
        assertParsesIdenticallyAcrossSplits(f, "${close}Answer", listOf(ParsedPart.Content("Answer")), tools = tools)
        assertParsesIdenticallyAcrossSplits(f, "Before ${close}after", listOf(ParsedPart.Content("Before after")), tools = tools)
        assertParsesIdenticallyAcrossSplits(f, "Answer$close", listOf(ParsedPart.Content("Answer")), tools = tools)
        assertParsesIdenticallyAcrossSplits(f, close, emptyList(), tools = tools)
        assertParsesIdenticallyAcrossSplits(f, "${close}${close}Clean", listOf(ParsedPart.Content("Clean")), tools = tools)
      }

      // 2. Orphan closer split across 2 chunks at EVERY single character boundary inside `close`.
      for (split in 1 until close.length) {
        val left = close.substring(0, split)
        val right = close.substring(split)
        assertEquals(
          "Split at $split ($f) start",
          listOf(ParsedPart.Content("Answer")),
          parseTwoChunks(f, left, "${right}Answer"),
        )
        assertEquals(
          "Split at $split ($f) middle",
          listOf(ParsedPart.Content("Hello world")),
          parseTwoChunks(f, "Hello $left", "${right}world"),
        )
        assertEquals(
          "Split at $split ($f) end",
          listOf(ParsedPart.Content("Done")),
          parseTwoChunks(f, "Done$left", right),
        )
      }

      // 3. Orphan closer right before a tool call (with and without surrounding text/whitespace).
      assertParsesIdenticallyAcrossSplits(
        f,
        "${close}${spec.toolCall}",
        listOf(expectedCall),
        tools = listOf(weatherTool),
      )
      assertParsesIdenticallyAcrossSplits(
        f,
        "Checking.\n${close}\n${spec.toolCall}",
        listOf(ParsedPart.Content("Checking."), expectedCall),
        tools = listOf(weatherTool),
      )

      // 4. Normal reasoning block remains completely unchanged (and trailing duplicate closer is dropped).
      assertParsesIdenticallyAcrossSplits(
        f,
        "${open}step 1${close}Final",
        listOf(ParsedPart.Reasoning("step 1"), ParsedPart.Content("Final")),
      )
      assertParsesIdenticallyAcrossSplits(
        f,
        "${open}step 1${close}${close}Final",
        listOf(ParsedPart.Reasoning("step 1"), ParsedPart.Content("Final")),
      )

      // 5. Lone '<' or partial closer at EOF still comes out as plain text content.
      assertParsesIdenticallyAcrossSplits(f, "<", listOf(ParsedPart.Content("<")))
      assertParsesIdenticallyAcrossSplits(f, "hello<", listOf(ParsedPart.Content("hello<")))
      assertParsesIdenticallyAcrossSplits(f, partial, listOf(ParsedPart.Content(partial)))
      assertParsesIdenticallyAcrossSplits(f, "hello$partial", listOf(ParsedPart.Content("hello$partial")))
      assertParsesIdenticallyAcrossSplits(f, "a${partial}x", listOf(ParsedPart.Content("a${partial}x")))
      assertParsesIdenticallyAcrossSplits(f, "<$close", listOf(ParsedPart.Content("<")))
    }
  }
}
