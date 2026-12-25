package dev.aegon.chat.server

import dev.aegon.chat.models.MiniJsonValue

internal object Dory2ToolTemplate : ToolTemplate {
  private val PARAM_HANDLED_KEYS = setOf("name", "type", "description", "enum")
  private val PARAMS_HANDLED_KEYS = setOf("type", "properties", "required")
  private val TOOL_HANDLED_KEYS = setOf("type", "name", "description", "parameters")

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
          appendFunctionSchema(tool)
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

  override fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String {
    if (tools.isEmpty()) return ""
    return when (choice) {
      ApiToolChoice.Auto, ApiToolChoice.None -> ""
      ApiToolChoice.Required -> "<tool_call>\n<function="
      is ApiToolChoice.Named -> "<tool_call>\n<function=${choice.name}>\n"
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
      format = CallFormat.XML_TOOL_CALL,
      reasoningStyle = ReasoningStyle.THINK_TAG,
      tools = tools,
      choice = choice,
      initialPrefix = initialPrefix,
    )
  }

  private fun StringBuilder.appendFunctionSchema(tool: ApiTool) {
    val fn = (tool.raw.entries["function"] as? MiniJsonValue.Obj) ?: tool.raw
    val fnName = (fn.entries["name"] as? MiniJsonValue.Str)?.value ?: tool.name
    append("\n<function>\n<name>")
    append(fnName)
    append("</name>")

    val desc = fn.entries["description"]
    if (desc != null) {
      append("\n<description>")
      append(pythonScalarStr(desc).trim())
      append("</description>")
    }

    append("\n<parameters>")
    val params = fn.entries["parameters"] as? MiniJsonValue.Obj
    if (params != null) {
      val props = params.entries["properties"] as? MiniJsonValue.Obj
      if (props != null) {
        for ((paramName, paramVal) in props.entries) {
          append("\n<parameter>\n<name>")
          append(paramName)
          append("</name>")
          if (paramVal is MiniJsonValue.Obj) {
            val typeVal = paramVal.entries["type"]
            if (typeVal != null) {
              append("\n<type>")
              append(pythonStr(typeVal))
              append("</type>")
            }
            val paramDesc = paramVal.entries["description"]
            if (paramDesc != null) {
              append("\n<description>")
              append(pythonScalarStr(paramDesc).trim())
              append("</description>")
            }
            val enumVal = paramVal.entries["enum"]
            if (enumVal != null) {
              append("\n<enum>")
              appendJson(enumVal)
              append("</enum>")
            }
            appendExtraKeys(paramVal, PARAM_HANDLED_KEYS)
          }
          append("\n</parameter>")
        }
      }
      appendExtraKeys(params, PARAMS_HANDLED_KEYS)
      val required = params.entries["required"]
      if (required != null) {
        append("\n<required>")
        appendJson(required)
        append("</required>")
      }
    }
    append("\n</parameters>")
    appendExtraKeys(fn, TOOL_HANDLED_KEYS)
    append("\n</function>")
  }

  private fun StringBuilder.appendExtraKeys(obj: MiniJsonValue.Obj, handledKeys: Set<String>) {
    for ((k, v) in obj.entries) {
      if (k in handledKeys) continue
      append('\n')
      append('<')
      append(k)
      append('>')
      if (v is MiniJsonValue.Obj || v is MiniJsonValue.Arr) {
        appendJson(v)
      } else {
        append(pythonScalarStr(v))
      }
      append("</")
      append(k)
      append('>')
    }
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
                c = "<think></think>$c"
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
