package dev.aegon.chat.server

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue

internal object ToolTemplates {
  fun of(family: ChatTemplateFamily): ToolTemplate = when (family) {
    ChatTemplateFamily.LFM3 -> Lfm3ToolTemplate
    ChatTemplateFamily.MINICPM5 -> MiniCpm5ToolTemplate
    ChatTemplateFamily.GRANITE4 -> Granite4ToolTemplate
    ChatTemplateFamily.DORY2 -> Dory2ToolTemplate
    ChatTemplateFamily.GEMMA4 -> Gemma4ToolTemplate
    ChatTemplateFamily.QWEN35 -> Qwen35ToolTemplate
    ChatTemplateFamily.QWEN4 -> Qwen4ToolTemplate
    ChatTemplateFamily.CHATML, ChatTemplateFamily.AUTO -> ChatMlToolTemplate
  }

  fun chatTemplateDescriptor(
    family: ChatTemplateFamily,
    supportsThinking: Boolean = of(family).supportsThinking,
  ): String {
    if (!supportsThinking) {
      return when (family) {
        ChatTemplateFamily.GEMMA4 ->
          "{%- for m in messages -%}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{%- endfor -%}<|turn>model\n"
        else ->
          "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}<|im_start|>assistant\n"
      }
    }
    val suffix = when (family) {
      ChatTemplateFamily.LFM3 ->
        "{%- if enable_thinking %}<think>{%- else %}<think></think>{%- endif %}"
      ChatTemplateFamily.MINICPM5, ChatTemplateFamily.QWEN35 ->
        "{%- if enable_thinking %}<think>\n{%- else %}<think>\n\n</think>\n\n{%- endif %}"
      else ->
        "{%- if enable_thinking %}<think>\n{%- else %}<think></think>{%- endif %}"
    }
    return "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}<|im_start|>assistant\n$suffix"
  }
}

internal fun mergeSystemMessages(messages: List<ApiMessage>): List<ApiMessage> {
  val systems = ArrayList<String>()
  val others = ArrayList<ApiMessage>(messages.size)
  for (msg in messages) {
    if (msg.role == ApiRole.SYSTEM) {
      systems.add(msg.content)
    } else {
      others.add(msg)
    }
  }
  if (systems.isEmpty()) return messages
  val nonEmpty = systems.filter { it.isNotEmpty() }
  val merged = if (nonEmpty.isNotEmpty()) nonEmpty.joinToString("\n\n") else ""
  val out = ArrayList<ApiMessage>(others.size + 1)
  out.add(ApiMessage(ApiRole.SYSTEM, merged))
  out.addAll(others)
  return out
}

internal fun effectiveTools(tools: List<ApiTool>, choice: ApiToolChoice): List<ApiTool> =
  if (choice is ApiToolChoice.None) emptyList() else tools

internal fun toJson(value: MiniJsonValue): String = buildString {
  appendJson(value)
}

internal fun StringBuilder.appendJson(value: MiniJsonValue) {
  when (value) {
    is MiniJsonValue.Obj -> {
      append('{')
      var first = true
      for ((k, v) in value.entries) {
        if (!first) append(", ")
        first = false
        append(MiniJson.quoteString(k))
        append(": ")
        appendJson(v)
      }
      append('}')
    }
    is MiniJsonValue.Arr -> {
      append('[')
      for (i in value.items.indices) {
        if (i > 0) append(", ")
        appendJson(value.items[i])
      }
      append(']')
    }
    is MiniJsonValue.Str -> append(MiniJson.quoteString(value.value))
    is MiniJsonValue.Num -> append(value.raw)
    is MiniJsonValue.Bool -> append(if (value.value) "true" else "false")
    MiniJsonValue.Null -> append("null")
  }
}

internal fun pythonScalarStr(value: MiniJsonValue): String = when (value) {
  is MiniJsonValue.Str -> value.value
  is MiniJsonValue.Num -> value.raw
  is MiniJsonValue.Bool -> if (value.value) "True" else "False"
  MiniJsonValue.Null -> "None"
  is MiniJsonValue.Obj, is MiniJsonValue.Arr -> toJson(value)
}

internal fun pythonStr(value: MiniJsonValue): String = when (value) {
  is MiniJsonValue.Str -> value.value
  else -> buildString { appendPythonRepr(value) }
}

private fun StringBuilder.appendPythonRepr(value: MiniJsonValue) {
  when (value) {
    is MiniJsonValue.Str -> appendPythonQuote(value.value)
    is MiniJsonValue.Num -> append(value.raw)
    is MiniJsonValue.Bool -> append(if (value.value) "True" else "False")
    MiniJsonValue.Null -> append("None")
    is MiniJsonValue.Arr -> {
      append('[')
      for (i in value.items.indices) {
        if (i > 0) append(", ")
        appendPythonRepr(value.items[i])
      }
      append(']')
    }
    is MiniJsonValue.Obj -> {
      append('{')
      var first = true
      for ((k, v) in value.entries) {
        if (!first) append(", ")
        first = false
        appendPythonQuote(k)
        append(": ")
        appendPythonRepr(v)
      }
      append('}')
    }
  }
}

private fun StringBuilder.appendPythonQuote(s: String) {
  val quote = if (s.contains('\'') && !s.contains('"')) '"' else '\''
  append(quote)
  for (ch in s) {
    when (ch) {
      '\\' -> append("\\\\")
      '\t' -> append("\\t")
      '\n' -> append("\\n")
      '\r' -> append("\\r")
      quote -> {
        append('\\')
        append(quote)
      }
      else -> {
        if (ch.code < 0x20 || ch.code == 0x7F) {
          append("\\x")
          append(ch.code.toString(16).padStart(2, '0'))
        } else {
          append(ch)
        }
      }
    }
  }
  append(quote)
}

private fun isTruthyFlag(obj: MiniJsonValue.Obj?, key: String): Boolean {
  val v = obj?.entries?.get(key) ?: return false
  return when (v) {
    is MiniJsonValue.Bool -> v.value
    is MiniJsonValue.Num -> v.raw != "0" && v.raw != "0.0"
    is MiniJsonValue.Str -> v.value.isNotEmpty()
    is MiniJsonValue.Arr -> v.items.isNotEmpty()
    is MiniJsonValue.Obj -> v.entries.isNotEmpty()
    MiniJsonValue.Null -> false
  }
}

private fun unwrapFunctionObj(tool: ApiTool): MiniJsonValue.Obj =
  (tool.raw.entries["function"] as? MiniJsonValue.Obj) ?: tool.raw

private fun filterObjKeys(obj: MiniJsonValue.Obj, exclude: Set<String>): MiniJsonValue.Obj {
  val out = LinkedHashMap<String, MiniJsonValue>(obj.entries.size)
  for ((k, v) in obj.entries) {
    if (k !in exclude) out[k] = v
  }
  return MiniJsonValue.Obj(out)
}

private fun xmlForcedPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String {
  if (tools.isEmpty()) return ""
  return when (choice) {
    ApiToolChoice.Auto, ApiToolChoice.None -> ""
    ApiToolChoice.Required -> "<tool_call>\n<function="
    is ApiToolChoice.Named -> "<tool_call>\n<function=${choice.name}>\n"
  }
}

private object Lfm3ToolTemplate : ToolTemplate {
  private val EXCLUDE_TOOL_KEYS = setOf("defer_loading")

  override val supportsThinking: Boolean = true

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = prompt(messages, tools, choice, enableThinking = false)

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String {
    val norm = mergeSystemMessages(messages)
    val effTools = effectiveTools(tools, choice)
    var systemPrompt = ""
    val body: List<ApiMessage>
    if (norm.isNotEmpty() && norm[0].role == ApiRole.SYSTEM) {
      systemPrompt = norm[0].content
      body = norm.subList(1, norm.size)
    } else {
      body = norm
    }

    if (effTools.isNotEmpty()) {
      val toolLines = ArrayList<String>(effTools.size)
      for (tool in effTools) {
        val fn = unwrapFunctionObj(tool)
        if (!isTruthyFlag(fn, "defer_loading") && !isTruthyFlag(tool.raw, "defer_loading")) {
          toolLines.add(toJson(filterObjKeys(fn, EXCLUDE_TOOL_KEYS)))
        }
      }
      if (toolLines.isNotEmpty()) {
        val block = "<tools>\n${toolLines.joinToString("\n")}\n</tools>"
        systemPrompt = if (systemPrompt.isNotEmpty()) "$systemPrompt\n\n$block" else block
      }
    }

    val forcedPrefix = assistantPrefix(tools, choice)
    val effectiveThinking = enableThinking && forcedPrefix.isEmpty()

    return buildString {
      if (systemPrompt.isNotEmpty()) {
        append("<|im_start|>system\n")
        append(systemPrompt)
        append("<|im_end|>\n")
      }
      appendMessages(body)
      if (effectiveThinking) {
        append("<|im_start|>assistant\n<think>")
      } else {
        append("<|im_start|>assistant\n<think></think>")
      }
      append(forcedPrefix)
    }
  }

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = continuation(answer, added, tools, choice, enableThinking = false)

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String {
    val forcedPrefix = assistantPrefix(tools, choice)
    val effectiveThinking = enableThinking && forcedPrefix.isEmpty()
    return buildString {
      append("<|im_end|>\n")
      appendMessages(added)
      if (effectiveThinking) {
        append("<|im_start|>assistant\n<think>")
      } else {
        append("<|im_start|>assistant\n<think></think>")
      }
      append(forcedPrefix)
    }
  }

  override fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String =
    xmlForcedPrefix(tools, choice)

  override fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser =
    parser(tools, choice, enableThinking = false)

  override fun parser(
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): ToolOutputParser {
    val forcedPrefix = assistantPrefix(tools, choice)
    val initialPrefix = if (enableThinking && forcedPrefix.isEmpty()) "<think>" else forcedPrefix
    return StreamingToolOutputParser(
      format = CallFormat.XML_TOOL_CALL,
      reasoningStyle = ReasoningStyle.THINK_TAG,
      tools = tools,
      choice = choice,
      initialPrefix = initialPrefix,
    )
  }

  private fun StringBuilder.appendMessages(messages: List<ApiMessage>) {
    var lastUserIndex = -1
    for (i in messages.indices) {
      if (messages[i].role == ApiRole.USER) lastUserIndex = i
    }

    val pendingToolTexts = ArrayList<String>()
    for (i in messages.indices) {
      val msg = messages[i]
      val next = messages.getOrNull(i + 1)
      val mergeWithNext = msg.role == ApiRole.TOOL &&
        next != null && next.role == ApiRole.TOOL &&
        !msg.toolCallId.isNullOrEmpty() && next.toolCallId == msg.toolCallId

      if (mergeWithNext) {
        if (msg.content.isNotEmpty()) pendingToolTexts.add(msg.content)
        continue
      }

      when (msg.role) {
        ApiRole.ASSISTANT -> {
          append("<|im_start|>assistant\n")
          val keepThinking = i > lastUserIndex
          var content = msg.content
          if (!keepThinking) {
            if ("</think>" in content) {
              content = content.substringAfterLast("</think>").trim()
            }
            content = "<think></think>$content"
          } else if ("</think>" !in content) {
            content = "<think></think>$content"
          }
          append(content)
          if (msg.toolCalls.isNotEmpty()) {
            appendLfmToolCalls(msg.toolCalls)
          }
          append("<|im_end|>\n")
        }
        ApiRole.TOOL -> {
          append("<|im_start|>tool\n")
          if (pendingToolTexts.isNotEmpty()) {
            if (msg.content.isNotEmpty()) pendingToolTexts.add(msg.content)
            append("<tool_response>\n")
            append(pendingToolTexts.joinToString("\n"))
            append("\n</tool_response>")
            pendingToolTexts.clear()
          } else if ("<tool_response>" in msg.content) {
            append(msg.content)
          } else {
            append("<tool_response>\n")
            append(msg.content)
            append("\n</tool_response>")
          }
          append("<|im_end|>\n")
        }
        ApiRole.USER -> {
          append("<|im_start|>user\n")
          append(msg.content)
          append("<|im_end|>\n")
        }
        ApiRole.SYSTEM -> {
          append("<|im_start|>system\n")
          append(msg.content)
          append("<|im_end|>\n")
        }
      }
    }
  }

  private fun StringBuilder.appendLfmToolCalls(toolCalls: List<ApiToolCall>) {
    for (idx in toolCalls.indices) {
      if (idx > 0) append("\n\n")
      val tc = toolCalls[idx]
      append("<tool_call>\n<function=")
      append(tc.name)
      append(">\n")
      for ((k, v) in tc.arguments.entries) {
        append("<parameter=")
        append(k)
        append(">\n")
        append(renderLfmValue(v))
        append("\n</parameter>\n")
      }
      append("</function>\n</tool_call>")
    }
  }

  private fun renderLfmValue(v: MiniJsonValue): String = when (v) {
    is MiniJsonValue.Str -> v.value
    is MiniJsonValue.Bool -> if (v.value) "true" else "false"
    MiniJsonValue.Null -> "null"
    is MiniJsonValue.Num -> v.raw
    is MiniJsonValue.Obj, is MiniJsonValue.Arr -> toJson(v)
  }
}

private object MiniCpm5ToolTemplate : ToolTemplate {
  private const val TOOL_GUIDELINES =
    "\n</tools>\n\nTool usage guidelines:\n" +
      "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n" +
      "- When calling a function, return an XML object within <function ... </function> using:\n" +
      "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n" +
      "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>"

  override val supportsThinking: Boolean = true

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = prompt(messages, tools, choice, enableThinking = false)

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String {
    val norm = mergeSystemMessages(messages)
    val effTools = effectiveTools(tools, choice)
    val hasLeadingSystem = norm.isNotEmpty() && norm[0].role == ApiRole.SYSTEM
    val forcedPrefix = assistantPrefix(tools, choice)
    val effectiveThinking = enableThinking && forcedPrefix.isEmpty()

    return buildString {
      if (effTools.isNotEmpty()) {
        val toolDefs = buildString {
          append("# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>")
          for (tool in effTools) {
            append('\n')
            appendJson(tool.raw)
          }
          append(TOOL_GUIDELINES)
        }
        append("<|im_start|>system\n")
        if (hasLeadingSystem) {
          val sysContent = norm[0].content
          if ("<tool_def_sep>" in sysContent) {
            append(sysContent.replace("<tool_def_sep>", toolDefs))
          } else {
            append(sysContent)
            append("\n\n")
            append(toolDefs)
          }
        } else {
          append(toolDefs.trimStart())
        }
        append("<|im_end|>\n")
      } else if (hasLeadingSystem) {
        append("<|im_start|>system\n")
        append(norm[0].content)
        append("<|im_end|>\n")
      }

      val body = if (hasLeadingSystem) norm.subList(1, norm.size) else norm
      appendMessages(body)
      if (effectiveThinking) {
        append("<|im_start|>assistant\n<think>\n")
      } else {
        append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
      }
      append(forcedPrefix)
    }
  }

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = continuation(answer, added, tools, choice, enableThinking = false)

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String {
    val forcedPrefix = assistantPrefix(tools, choice)
    val effectiveThinking = enableThinking && forcedPrefix.isEmpty()
    return buildString {
      append("<|im_end|>\n")
      appendMessages(added)
      if (effectiveThinking) {
        append("<|im_start|>assistant\n<think>\n")
      } else {
        append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
      }
      append(forcedPrefix)
    }
  }

  override fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String {
    if (tools.isEmpty()) return ""
    return when (choice) {
      ApiToolChoice.Auto, ApiToolChoice.None -> ""
      ApiToolChoice.Required -> "<function name=\""
      is ApiToolChoice.Named -> "<function name=\"${choice.name}\">"
    }
  }

  override fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser =
    parser(tools, choice, enableThinking = false)

  override fun parser(
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): ToolOutputParser {
    val forcedPrefix = assistantPrefix(tools, choice)
    val initialPrefix = if (enableThinking && forcedPrefix.isEmpty()) "<think>\n" else forcedPrefix
    return StreamingToolOutputParser(
      format = CallFormat.MINICPM_XML,
      reasoningStyle = ReasoningStyle.THINK_TAG,
      tools = tools,
      choice = choice,
      initialPrefix = initialPrefix,
    )
  }

  private fun StringBuilder.appendMessages(messages: List<ApiMessage>) {
    for (i in messages.indices) {
      val msg = messages[i]
      when (msg.role) {
        ApiRole.USER, ApiRole.SYSTEM -> {
          val tag = if (msg.role == ApiRole.USER) "user" else "system"
          append("<|im_start|>")
          append(tag)
          append('\n')
          append(msg.content)
          append("<|im_end|>\n")
        }
        ApiRole.ASSISTANT -> {
          var content = msg.content
          var reasoning = ""
          if ("</think>" in content) {
            reasoning = content.substringBefore("</think>").trimEnd('\n')
              .substringAfterLast("<think>").trimStart('\n')
            content = content.substringAfterLast("</think>").trimStart('\n')
          }
          if (reasoning.isNotEmpty()) {
            append("<|im_start|>assistant\n<think>\n")
            append(reasoning.trim('\n'))
            append("\n</think>\n\n")
            append(content.trimStart('\n'))
          } else if ("<think>" !in content && "</think>" !in content) {
            append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            append(content.trimStart('\n'))
          } else {
            append("<|im_start|>assistant\n")
            append(content)
          }
          if (msg.toolCalls.isNotEmpty()) {
            for (idx in msg.toolCalls.indices) {
              if ((idx == 0 && content.isNotEmpty()) || idx > 0) {
                append('\n')
              }
              val tc = msg.toolCalls[idx]
              append("<function name=\"")
              append(tc.name)
              append("\">")
              for ((k, v) in tc.arguments.entries) {
                append("<param name=\"")
                append(k)
                append("\">")
                if (v is MiniJsonValue.Str && ('<' in v.value || '&' in v.value || '\n' in v.value)) {
                  append("<![CDATA[")
                  append(v.value)
                  append("]]>")
                } else {
                  append(pythonStr(v))
                }
                append("</param>")
              }
              append("</function>")
            }
          }
          append("<|im_end|>\n")
        }
        ApiRole.TOOL -> {
          if (i == 0 || messages[i - 1].role != ApiRole.TOOL) {
            append("<|im_start|>user")
          }
          append("\n<tool_response>\n")
          append(msg.content)
          append("\n</tool_response>")
          if (i == messages.lastIndex || messages[i + 1].role != ApiRole.TOOL) {
            append("<|im_end|>\n")
          }
        }
      }
    }
  }
}

private object Granite4ToolTemplate : ToolTemplate {
  private val EXCLUDE_TOOL_KEYS = setOf("defer_loading", "strict")
  private const val TOOL_INSTRUCTIONS =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n" +
      "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" +
      "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n" +
      "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" +
      "- Required parameters MUST be specified\n" +
      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n" +
      "</IMPORTANT>"

  override val supportsThinking: Boolean = true

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = prompt(messages, tools, choice, enableThinking = false)

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String {
    val norm = mergeSystemMessages(messages)
    val effTools = effectiveTools(tools, choice)
    val systemMessage: String
    val loopMessages: List<ApiMessage>
    if (norm.isNotEmpty() && norm[0].role == ApiRole.SYSTEM) {
      systemMessage = norm[0].content
      loopMessages = norm.subList(1, norm.size)
    } else {
      systemMessage = ""
      loopMessages = norm
    }
    val forcedPrefix = assistantPrefix(tools, choice)
    val effectiveThinking = enableThinking && forcedPrefix.isEmpty()

    return buildString {
      append("<|im_start|>system\n")
      append(systemMessage)
      if (effTools.isNotEmpty()) {
        if (systemMessage.isNotEmpty()) append("\n\n")
        append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for (tool in effTools) {
          val fn = unwrapFunctionObj(tool)
          if (!isTruthyFlag(fn, "defer_loading")) {
            append('\n')
            appendJson(filterObjKeys(fn, EXCLUDE_TOOL_KEYS))
          }
        }
        append("\n</tools>")
        append(TOOL_INSTRUCTIONS)
      }
      append("<|im_end|>\n")

      appendMessages(loopMessages)
      if (effectiveThinking) {
        append("<|im_start|>assistant\n<think>\n")
      } else {
        append("<|im_start|>assistant\n<think></think>")
      }
      append(forcedPrefix)
    }
  }

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = continuation(answer, added, tools, choice, enableThinking = false)

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String {
    val forcedPrefix = assistantPrefix(tools, choice)
    val effectiveThinking = enableThinking && forcedPrefix.isEmpty()
    return buildString {
      append("<|im_end|>\n")
      appendMessages(added)
      if (effectiveThinking) {
        append("<|im_start|>assistant\n<think>\n")
      } else {
        append("<|im_start|>assistant\n<think></think>")
      }
      append(forcedPrefix)
    }
  }

  override fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String =
    xmlForcedPrefix(tools, choice)

  override fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser =
    parser(tools, choice, enableThinking = false)

  override fun parser(
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): ToolOutputParser {
    val forcedPrefix = assistantPrefix(tools, choice)
    val initialPrefix = if (enableThinking && forcedPrefix.isEmpty()) "<think>\n" else forcedPrefix
    return StreamingToolOutputParser(
      format = CallFormat.XML_TOOL_CALL,
      reasoningStyle = ReasoningStyle.THINK_TAG,
      tools = tools,
      choice = choice,
      initialPrefix = initialPrefix,
    )
  }

  private fun StringBuilder.appendMessages(messages: List<ApiMessage>) {
    var lastUserIdx = -1
    for (i in messages.indices) {
      if (messages[i].role == ApiRole.USER) lastUserIdx = i
    }

    for (i in messages.indices) {
      val msg = messages[i]
      when (msg.role) {
        ApiRole.ASSISTANT -> {
          val rawContent = msg.content
          val content = if ("<think>" !in rawContent && "</think>" !in rawContent) {
            "<think></think>$rawContent"
          } else {
            rawContent
          }
          val truncate = i < lastUserIdx

          if (msg.toolCalls.isNotEmpty()) {
            append("<|im_start|>assistant\n")
            if (content.trim().isNotEmpty()) {
              if (!truncate) {
                append(content.trim())
                append('\n')
              } else {
                var c = content
                if ("</think>" in c) {
                  c = c.substringAfterLast("</think>")
                } else if ("<think>" in c) {
                  c = c.substringBefore("<think>")
                }
                c = "<think></think>${c.trim()}"
                if (c.isNotEmpty()) {
                  append(c)
                  append('\n')
                }
              }
            } else {
              append("<think></think>")
            }
            for (tc in msg.toolCalls) {
              append("<tool_call>\n<function=")
              append(tc.name)
              append(">\n")
              for ((k, v) in tc.arguments.entries) {
                append("<parameter=")
                append(k)
                append(">\n")
                append(pythonScalarStr(v))
                append("\n</parameter>\n")
              }
              append("</function>\n</tool_call>\n")
            }
            append("<|im_end|>\n")
          } else {
            append("<|im_start|>assistant\n")
            if (!truncate) {
              append(content.trim())
            } else {
              var c = content
              if ("<think>" in c && "</think>" in c) {
                c = "<think></think>${c.substringAfterLast("</think>")}"
              }
              append(c.trim())
            }
            append("<|im_end|>\n")
          }
        }
        ApiRole.USER, ApiRole.SYSTEM -> {
          val tag = if (msg.role == ApiRole.USER) "user" else "system"
          append("<|im_start|>")
          append(tag)
          append('\n')
          append(msg.content)
          append("<|im_end|>\n")
        }
        ApiRole.TOOL -> {
          if (i == 0 || messages[i - 1].role != ApiRole.TOOL) {
            append("<|im_start|>user\n")
          }
          append("<tool_response>\n")
          append(msg.content)
          append("\n</tool_response>\n")
          if (i == messages.lastIndex || messages[i + 1].role != ApiRole.TOOL) {
            append("<|im_end|>\n")
          }
        }
      }
    }
  }
}

private object Qwen35ToolTemplate : ToolTemplate {
  private const val TOOL_INSTRUCTIONS =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n" +
      "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" +
      "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n" +
      "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" +
      "- Required parameters MUST be specified\n" +
      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n" +
      "</IMPORTANT>"

  override val supportsThinking: Boolean = true

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = prompt(messages, tools, choice, enableThinking = false)

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String {
    val norm = mergeSystemMessages(messages)
    val effTools = effectiveTools(tools, choice)
    val hasLeadingSystem = norm.isNotEmpty() && norm[0].role == ApiRole.SYSTEM
    val forcedPrefix = assistantPrefix(tools, choice)
    val effectiveThinking = enableThinking && forcedPrefix.isEmpty()

    return buildString {
      if (effTools.isNotEmpty()) {
        append("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for (tool in effTools) {
          append('\n')
          appendJson(tool.raw)
        }
        append("\n</tools>")
        append(TOOL_INSTRUCTIONS)
        if (hasLeadingSystem) {
          val sysContent = norm[0].content.trim()
          if (sysContent.isNotEmpty()) {
            append("\n\n")
            append(sysContent)
          }
        }
        append("<|im_end|>\n")
      } else if (hasLeadingSystem) {
        append("<|im_start|>system\n")
        append(norm[0].content.trim())
        append("<|im_end|>\n")
      }

      val lastQueryIndex = findLastQueryIndex(norm, defaultIfNone = norm.size - 1)
      appendMessages(norm, skipLeadingSystem = hasLeadingSystem, lastQueryIndex = lastQueryIndex)
      if (effectiveThinking) {
        append("<|im_start|>assistant\n<think>\n")
      } else {
        append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
      }
      append(forcedPrefix)
    }
  }

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = continuation(answer, added, tools, choice, enableThinking = false)

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String {
    val lastQueryIndex = findLastQueryIndex(added, defaultIfNone = -1)
    val forcedPrefix = assistantPrefix(tools, choice)
    val effectiveThinking = enableThinking && forcedPrefix.isEmpty()
    return buildString {
      append("<|im_end|>\n")
      appendMessages(added, skipLeadingSystem = false, lastQueryIndex = lastQueryIndex)
      if (effectiveThinking) {
        append("<|im_start|>assistant\n<think>\n")
      } else {
        append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
      }
      append(forcedPrefix)
    }
  }

  override fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String =
    xmlForcedPrefix(tools, choice)

  override fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser =
    parser(tools, choice, enableThinking = false)

  override fun parser(
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): ToolOutputParser {
    val forcedPrefix = assistantPrefix(tools, choice)
    val initialPrefix = if (enableThinking && forcedPrefix.isEmpty()) "<think>\n" else forcedPrefix
    return StreamingToolOutputParser(
      format = CallFormat.XML_TOOL_CALL,
      reasoningStyle = ReasoningStyle.THINK_TAG,
      tools = tools,
      choice = choice,
      initialPrefix = initialPrefix,
    )
  }

  private fun findLastQueryIndex(messages: List<ApiMessage>, defaultIfNone: Int): Int {
    for (i in messages.indices.reversed()) {
      val m = messages[i]
      if (m.role == ApiRole.USER) {
        val c = m.content.trim()
        if (!(c.startsWith("<tool_response>") && c.endsWith("</tool_response>"))) {
          return i
        }
      }
    }
    return defaultIfNone
  }

  private fun StringBuilder.appendMessages(
    messages: List<ApiMessage>,
    skipLeadingSystem: Boolean,
    lastQueryIndex: Int,
  ) {
    for (i in messages.indices) {
      val msg = messages[i]
      if (msg.role == ApiRole.SYSTEM && i == 0 && skipLeadingSystem) continue
      var content = msg.content.trim()
      when (msg.role) {
        ApiRole.USER -> {
          append("<|im_start|>user\n")
          append(content)
          append("<|im_end|>\n")
        }
        ApiRole.SYSTEM -> {
          append("<|im_start|>system\n")
          append(content)
          append("<|im_end|>\n")
        }
        ApiRole.ASSISTANT -> {
          var reasoning = ""
          if ("</think>" in content) {
            reasoning = content.substringBefore("</think>").trimEnd('\n')
              .substringAfterLast("<think>").trimStart('\n')
            content = content.substringAfterLast("</think>").trimStart('\n')
          }
          reasoning = reasoning.trim()
          if (i > lastQueryIndex) {
            append("<|im_start|>assistant\n<think>\n")
            append(reasoning)
            append("\n</think>\n\n")
            append(content)
          } else {
            append("<|im_start|>assistant\n")
            append(content)
          }
          if (msg.toolCalls.isNotEmpty()) {
            for (idx in msg.toolCalls.indices) {
              val tc = msg.toolCalls[idx]
              if (idx == 0) {
                if (content.trim().isNotEmpty()) append("\n\n")
              } else {
                append('\n')
              }
              append("<tool_call>\n<function=")
              append(tc.name)
              append(">\n")
              for ((k, v) in tc.arguments.entries) {
                append("<parameter=")
                append(k)
                append(">\n")
                append(pythonScalarStr(v))
                append("\n</parameter>\n")
              }
              append("</function>\n</tool_call>")
            }
          }
          append("<|im_end|>\n")
        }
        ApiRole.TOOL -> {
          if (i == 0 || messages[i - 1].role != ApiRole.TOOL) {
            append("<|im_start|>user")
          }
          append("\n<tool_response>\n")
          append(content)
          append("\n</tool_response>")
          if (i == messages.lastIndex || messages[i + 1].role != ApiRole.TOOL) {
            append("<|im_end|>\n")
          }
        }
      }
    }
  }
}

private object Qwen4ToolTemplate : ToolTemplate {
  private const val EFFORT_OFF_INSTRUCTION = "Reasoning effort is set to off."

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String {
    val norm = reorderToolResults(mergeSystemMessages(messages), precedingToolCalls = emptyList())
    val effTools = effectiveTools(tools, choice)

    return buildString {
      append("<|im_start|>system\n")
      append(EFFORT_OFF_INSTRUCTION)
      if (effTools.isNotEmpty()) {
        append("\n\n")
        appendToolsBlock(effTools)
      }
      append("<|im_end|>\n")

      appendMessages(norm)
      append("<|im_start|>assistant\n<think></think>")
      append(assistantPrefix(tools, choice))
    }
  }

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String {
    val ordered = reorderToolResults(added, precedingToolCalls = answer.toolCalls)
    return buildString {
      append("<|im_end|>\n")
      appendMessages(ordered)
      append("<|im_start|>assistant\n<think></think>")
      append(assistantPrefix(tools, choice))
    }
  }

  override fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String =
    xmlForcedPrefix(tools, choice)

  override fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser =
    StreamingToolOutputParser(
      format = CallFormat.XML_TOOL_CALL,
      reasoningStyle = ReasoningStyle.THINK_TAG,
      tools = tools,
      choice = choice,
      initialPrefix = assistantPrefix(tools, choice),
    )

  private fun normalizeTool(tool: ApiTool): MiniJsonValue.Obj {
    val raw = tool.raw
    val typeVal = raw.entries["type"] as? MiniJsonValue.Str
    if (typeVal?.value == "function" && "function" in raw.entries) return raw
    val fn = raw.entries["function"] ?: raw
    val map = LinkedHashMap<String, MiniJsonValue>(2)
    map["type"] = MiniJsonValue.Str("function")
    map["function"] = fn
    return MiniJsonValue.Obj(map)
  }

  private fun StringBuilder.appendToolsBlock(tools: List<ApiTool>) {
    append("# Tools\n\n")
    append("You may call one or more functions to assist with the user query.\n\n")
    append("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
    for (tool in tools) {
      appendJson(normalizeTool(tool))
      append('\n')
    }
    append("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
    append("<tool_call>\n")
    append("<function={function-name}>\n")
    append("<parameter={parameter-name}>\n")
    append("{parameter-value}\n")
    append("</parameter>\n")
    append("</function>\n")
    append("</tool_call>")
  }

  private fun StringBuilder.appendMessages(messages: List<ApiMessage>) {
    for (msg in messages) {
      when (msg.role) {
        ApiRole.SYSTEM -> {
          append("<|im_start|>system\n")
          append(msg.content)
          append("<|im_end|>\n")
        }
        ApiRole.USER -> {
          append("<|im_start|>user\n")
          append(msg.content)
          append("<|im_end|>\n")
        }
        ApiRole.TOOL -> {
          append("<|im_start|>tool\n")
          append(msg.content)
          append("\n<|im_end|>\n")
        }
        ApiRole.ASSISTANT -> {
          append("<|im_start|>assistant\n<think></think>")
          val trimmed = msg.content.trim()
          if (trimmed.isNotEmpty()) append(trimmed)
          for (tc in msg.toolCalls) {
            append("<tool_call>\n<function=")
            append(tc.name)
            append(">\n")
            for ((k, v) in tc.arguments.entries) {
              append("<parameter=")
              append(k)
              append(">\n")
              append(if (v is MiniJsonValue.Str) v.value else toJson(v))
              append("\n</parameter>\n")
            }
            append("</function>\n</tool_call>")
          }
          append("<|im_end|>\n")
        }
      }
    }
  }

  private fun reorderToolResults(
    messages: List<ApiMessage>,
    precedingToolCalls: List<ApiToolCall>,
  ): List<ApiMessage> {
    val out = ArrayList<ApiMessage>(messages.size)
    var idIndex = buildCallIdIndex(precedingToolCalls)
    var i = 0
    while (i < messages.size) {
      val m = messages[i]
      if (m.role == ApiRole.ASSISTANT) {
        idIndex = buildCallIdIndex(m.toolCalls)
        out.add(m)
        i++
        continue
      }
      if (m.role != ApiRole.TOOL) {
        out.add(m)
        i++
        continue
      }
      val run = ArrayList<Triple<Int?, Int, ApiMessage>>()
      var unresolved = false
      var off = 0
      while (i < messages.size && messages[i].role == ApiRole.TOOL) {
        val tm = messages[i]
        val pos = tm.toolCallId?.let { idIndex[it] }
        if (pos == null) unresolved = true
        run.add(Triple(pos, off, tm))
        off++
        i++
      }
      if (unresolved) {
        for (entry in run) out.add(entry.third)
      } else {
        run.sortWith(compareBy({ it.first }, { it.second }))
        for (entry in run) out.add(entry.third)
      }
    }
    return out
  }

  private fun buildCallIdIndex(toolCalls: List<ApiToolCall>): Map<String, Int> {
    if (toolCalls.isEmpty()) return emptyMap()
    val map = HashMap<String, Int>(toolCalls.size)
    for (idx in toolCalls.indices) {
      val id = toolCalls[idx].id
      if (id !in map) map[id] = idx
    }
    return map
  }
}

private object ChatMlToolTemplate : ToolTemplate {
  private const val TOOL_HEADER =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
  private const val TOOL_FOOTER =
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n" +
      "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String {
    val norm = mergeSystemMessages(messages)
    val effTools = effectiveTools(tools, choice)
    val hasLeadingSystem = norm.isNotEmpty() && norm[0].role == ApiRole.SYSTEM

    return buildString {
      if (effTools.isNotEmpty()) {
        append("<|im_start|>system\n")
        if (hasLeadingSystem && norm[0].content.isNotEmpty()) {
          append(norm[0].content)
          append("\n\n")
        }
        append(TOOL_HEADER)
        for (tool in effTools) {
          append('\n')
          appendJson(tool.raw)
        }
        append(TOOL_FOOTER)
        append("<|im_end|>\n")
      } else if (hasLeadingSystem) {
        append("<|im_start|>system\n")
        append(norm[0].content)
        append("<|im_end|>\n")
      }

      val body = if (hasLeadingSystem) norm.subList(1, norm.size) else norm
      appendMessages(body)
      append("<|im_start|>assistant\n")
      append(assistantPrefix(tools, choice))
    }
  }

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = buildString {
    append("<|im_end|>\n")
    appendMessages(added)
    append("<|im_start|>assistant\n")
    append(assistantPrefix(tools, choice))
  }

  override fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String {
    if (tools.isEmpty()) return ""
    return when (choice) {
      ApiToolChoice.Auto, ApiToolChoice.None -> ""
      ApiToolChoice.Required -> "<tool_call>\n{\"name\": \""
      is ApiToolChoice.Named -> "<tool_call>\n{\"name\": ${MiniJson.quoteString(choice.name)}, \"arguments\": "
    }
  }

  override fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser =
    StreamingToolOutputParser(
      format = CallFormat.HERMES_JSON,
      reasoningStyle = ReasoningStyle.THINK_TAG,
      tools = tools,
      choice = choice,
      initialPrefix = assistantPrefix(tools, choice),
    )

  private fun StringBuilder.appendMessages(messages: List<ApiMessage>) {
    for (i in messages.indices) {
      val msg = messages[i]
      when (msg.role) {
        ApiRole.USER, ApiRole.SYSTEM -> {
          val tag = if (msg.role == ApiRole.USER) "user" else "system"
          append("<|im_start|>")
          append(tag)
          append('\n')
          append(msg.content)
          append("<|im_end|>\n")
        }
        ApiRole.ASSISTANT -> {
          append("<|im_start|>assistant\n")
          append(msg.content)
          if (msg.toolCalls.isNotEmpty()) {
            for (idx in msg.toolCalls.indices) {
              if ((idx == 0 && msg.content.isNotEmpty()) || idx > 0) append('\n')
              val tc = msg.toolCalls[idx]
              append("<tool_call>\n{\"name\": ")
              append(MiniJson.quoteString(tc.name))
              append(", \"arguments\": ")
              appendJson(tc.arguments)
              append("}\n</tool_call>")
            }
          }
          append("<|im_end|>\n")
        }
        ApiRole.TOOL -> {
          if (i == 0 || messages[i - 1].role != ApiRole.TOOL) {
            append("<|im_start|>user")
          }
          append("\n<tool_response>\n")
          append(msg.content)
          append("\n</tool_response>")
          if (i == messages.lastIndex || messages[i + 1].role != ApiRole.TOOL) {
            append("<|im_end|>\n")
          }
        }
      }
    }
  }
}
