package dev.aegon.chat.server

import dev.aegon.chat.models.MiniJsonValue
import java.util.Locale

/** Gemma 4 tool template matching `gemma-4-E2B-it/chat_template.jinja` (thinking off, no BOS). */
internal object Gemma4ToolTemplate : ToolTemplate {
  private val STANDARD_PARAM_KEYS = setOf("description", "type", "properties", "required", "nullable")

  override fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String {
    val norm = mergeSystemMessages(messages)
    val effTools = effectiveTools(tools, choice)
    val hasLeadingSystem = norm.isNotEmpty() && norm[0].role == ApiRole.SYSTEM
    val loopMessages = if (hasLeadingSystem) norm.subList(1, norm.size) else norm

    return buildString {
      if (effTools.isNotEmpty() || hasLeadingSystem) {
        append("<|turn>system\n")
        if (hasLeadingSystem) {
          append(norm[0].content.trim())
        }
        if (effTools.isNotEmpty()) {
          for (tool in effTools) {
            append("<|tool>")
            append(formatFunctionDeclaration(tool).trim())
            append("<tool|>")
          }
        }
        append("<turn|>\n")
      }

      val turnOpen = appendLoopMessages(
        loopMessages = loopMessages,
        initialPrevNonToolRole = null,
      )

      // Open a model turn whenever the prompt ends on a closed turn (including assistant
      // text + tool_call + tool_response, where the official template closes with `<turn|>`
      // without opening the next model turn).
      if (!turnOpen) {
        append("<|turn>model\n")
      }
      append(assistantPrefix(tools, choice))
    }
  }

  override fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String = buildString {
    if (answer.toolCalls.isNotEmpty()) {
      // After tool calls, Gemma stops at `<|tool_response>` leaving the model turn open.
      var idx = 0
      var emittedToolResponse = false
      while (idx < added.size && added[idx].role == ApiRole.TOOL) {
        val follow = added[idx]
        val toolName = resolveToolName(answer.toolCalls, follow)
        appendToolResponseBlock(toolName, follow.content)
        emittedToolResponse = true
        idx++
      }
      val rest = added.subList(idx, added.size)
      if (!emittedToolResponse) {
        append("<|tool_response>")
        if (rest.isEmpty()) {
          append(assistantPrefix(tools, choice))
          return@buildString
        }
        val turnOpen = appendLoopMessages(
          loopMessages = rest,
          initialPrevNonToolRole = ApiRole.ASSISTANT,
        )
        if (!turnOpen) {
          append("<|turn>model\n")
        }
        append(assistantPrefix(tools, choice))
        return@buildString
      }

      if (rest.isEmpty()) {
        // Model turn stays open directly after `<tool_response|>`.
        append(assistantPrefix(tools, choice))
        return@buildString
      }

      val nextRole = rest[0].role
      if (nextRole != ApiRole.ASSISTANT) {
        append("<turn|>\n")
      }
      val turnOpen = appendLoopMessages(
        loopMessages = rest,
        initialPrevNonToolRole = ApiRole.ASSISTANT,
      )
      if (!turnOpen) {
        append("<|turn>model\n")
      }
      append(assistantPrefix(tools, choice))
    } else {
      val nextIsAssistant = added.firstOrNull { it.role != ApiRole.TOOL }?.role == ApiRole.ASSISTANT
      if (!nextIsAssistant) {
        append("<turn|>\n")
      }
      val turnOpen = appendLoopMessages(
        loopMessages = added,
        initialPrevNonToolRole = ApiRole.ASSISTANT,
      )
      if (!turnOpen) {
        append("<|turn>model\n")
      }
      append(assistantPrefix(tools, choice))
    }
  }

  override fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String {
    if (tools.isEmpty()) return ""
    return when (choice) {
      ApiToolChoice.Auto, ApiToolChoice.None -> ""
      ApiToolChoice.Required -> "<|tool_call>call:"
      is ApiToolChoice.Named -> "<|tool_call>call:${choice.name}{"
    }
  }

  override fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser =
    StreamingToolOutputParser(
      format = CallFormat.GEMMA,
      reasoningStyle = ReasoningStyle.GEMMA_CHANNEL,
      tools = tools,
      choice = choice,
      initialPrefix = assistantPrefix(tools, choice),
    )

  /** Returns true when the last rendered turn was left open (no trailing `<turn|>\n`). */
  private fun StringBuilder.appendLoopMessages(
    loopMessages: List<ApiMessage>,
    initialPrevNonToolRole: ApiRole?,
  ): Boolean {
    var prevNonToolRole = initialPrevNonToolRole
    var turnOpen = false

    for (i in loopMessages.indices) {
      val msg = loopMessages[i]
      if (msg.role == ApiRole.TOOL) continue

      var prevMessageType: String? = null
      val role = when (msg.role) {
        ApiRole.ASSISTANT -> "model"
        ApiRole.USER -> "user"
        ApiRole.SYSTEM -> "system"
        ApiRole.TOOL -> continue
      }
      val continueSameModelTurn = role == "model" && prevNonToolRole == ApiRole.ASSISTANT
      if (!continueSameModelTurn) {
        append("<|turn>")
        append(role)
        append('\n')
      }

      if (msg.toolCalls.isNotEmpty()) {
        for (tc in msg.toolCalls) {
          append("<|tool_call>call:")
          append(tc.name)
          append('{')
          var first = true
          for ((k, v) in dictSort(tc.arguments)) {
            if (!first) append(',')
            first = false
            append(k)
            append(':')
            appendArgument(v, escapeKeys = false)
          }
          append("}<tool_call|>")
        }
        prevMessageType = "tool_call"
      }

      var emittedToolResponse = false
      if (msg.toolCalls.isNotEmpty()) {
        var k = i + 1
        while (k < loopMessages.size && loopMessages[k].role == ApiRole.TOOL) {
          val follow = loopMessages[k]
          val toolName = resolveToolName(msg.toolCalls, follow)
          appendToolResponseBlock(toolName, follow.content)
          emittedToolResponse = true
          prevMessageType = "tool_response"
          k++
        }
      }

      val capturedContent = if (role == "model") stripThinking(msg.content) else msg.content.trim()
      append(capturedContent)
      val hasContent = capturedContent.trim().isNotEmpty()

      var nextNonToolRole: ApiRole? = null
      for (j in (i + 1) until loopMessages.size) {
        if (loopMessages[j].role != ApiRole.TOOL) {
          nextNonToolRole = loopMessages[j].role
          break
        }
      }

      val continuesIntoNext = role == "model" &&
        nextNonToolRole == ApiRole.ASSISTANT &&
        (msg.toolCalls.isEmpty() || emittedToolResponse)

      if (prevMessageType == "tool_call" && !emittedToolResponse) {
        append("<|tool_response>")
        turnOpen = true
      } else if (continuesIntoNext) {
        // Stay inside the open model turn.
        turnOpen = true
      } else if (!(emittedToolResponse && !hasContent && nextNonToolRole == null)) {
        append("<turn|>\n")
        turnOpen = false
      } else {
        turnOpen = true
      }

      prevNonToolRole = msg.role
    }
    return turnOpen
  }

  private fun resolveToolName(toolCalls: List<ApiToolCall>, follow: ApiMessage): String {
    var name = follow.name?.takeIf { it.isNotEmpty() } ?: "unknown"
    val callId = follow.toolCallId
    if (callId != null) {
      for (tc in toolCalls) {
        if (tc.id == callId) {
          name = tc.name
        }
      }
    }
    return name
  }

  private fun StringBuilder.appendToolResponseBlock(toolName: String, content: String) {
    append("<|tool_response>response:")
    append(toolName)
    append("{value:<|\"|>")
    append(content)
    append("<|\"|>}<tool_response|>")
  }

  private fun stripThinking(text: String): String {
    val sb = StringBuilder()
    for (part in text.split("<channel|>")) {
      if ("<|channel>" in part) {
        sb.append(part.substringBefore("<|channel>"))
      } else {
        sb.append(part)
      }
    }
    return sb.toString().trim()
  }

  private fun formatFunctionDeclaration(tool: ApiTool): String = buildString {
    val fn = (tool.raw.entries["function"] as? MiniJsonValue.Obj) ?: tool.raw
    val name = (fn.entries["name"] as? MiniJsonValue.Str)?.value ?: tool.name
    val description = (fn.entries["description"] as? MiniJsonValue.Str)?.value
      ?: tool.description.orEmpty()
    val params = (fn.entries["parameters"] as? MiniJsonValue.Obj) ?: tool.parameters

    append("declaration:")
    append(name)
    append("{description:<|\"|>")
    append(description)
    append("<|\"|>")

    if (params != null && params.entries.isNotEmpty()) {
      append(",parameters:{")
      var wroteAny = false
      val props = params.entries["properties"] as? MiniJsonValue.Obj
      if (props != null && props.entries.isNotEmpty()) {
        append("properties:{")
        appendParameters(props, filterKeys = false)
        append('}')
        wroteAny = true
      }
      val req = params.entries["required"] as? MiniJsonValue.Arr
      if (req != null && req.items.isNotEmpty()) {
        if (wroteAny) append(',')
        append("required:[")
        appendStringArray(req)
        append(']')
        wroteAny = true
      }
      val typeStr = (params.entries["type"] as? MiniJsonValue.Str)?.value
      if (!typeStr.isNullOrEmpty()) {
        if (wroteAny) append(',')
        append("type:<|\"|>")
        append(typeStr.uppercase(Locale.ROOT))
        append("<|\"|>")
      }
      append('}')
    }

    val response = fn.entries["response"] as? MiniJsonValue.Obj
    if (response != null) {
      append(",response:{")
      var wroteResp = false
      val respDesc = (response.entries["description"] as? MiniJsonValue.Str)?.value
      if (!respDesc.isNullOrEmpty()) {
        append("description:<|\"|>")
        append(respDesc)
        append("<|\"|>")
        wroteResp = true
      }
      val respType = (response.entries["type"] as? MiniJsonValue.Str)?.value
      if (respType != null && respType.uppercase(Locale.ROOT) == "OBJECT") {
        if (wroteResp) append(',')
        append("type:<|\"|>OBJECT<|\"|>")
      }
      append('}')
    }
    append('}')
  }

  private fun StringBuilder.appendParameters(properties: MiniJsonValue.Obj, filterKeys: Boolean) {
    var foundFirst = false
    for ((key, rawVal) in dictSort(properties)) {
      if (filterKeys && key in STANDARD_PARAM_KEYS) continue
      if (foundFirst) append(',')
      foundFirst = true

      val value = rawVal as? MiniJsonValue.Obj
      append(key)
      append(":{")
      var addComma = false

      val desc = (value?.entries?.get("description") as? MiniJsonValue.Str)?.value
      if (!desc.isNullOrEmpty()) {
        append("description:<|\"|>")
        append(desc)
        append("<|\"|>")
        addComma = true
      }

      val rawType = value?.entries?.get("type")
      val typeUpper = extractPrimaryTypeUpper(rawType)
      val unionNullable = isUnionNullable(rawType)

      if (typeUpper == "STRING") {
        val enumVal = value?.entries?.get("enum") as? MiniJsonValue.Arr
        if (enumVal != null && enumVal.items.isNotEmpty()) {
          if (addComma) append(',') else addComma = true
          append("enum:")
          appendArgument(enumVal, escapeKeys = true)
        }
      } else if (typeUpper == "ARRAY") {
        val items = value?.entries?.get("items") as? MiniJsonValue.Obj
        if (items != null && items.entries.isNotEmpty()) {
          if (addComma) append(',') else addComma = true
          append("items:{")
          var itemsFirst = false
          for ((itemKey, itemVal) in dictSort(items)) {
            if (itemVal is MiniJsonValue.Null) continue
            if (itemsFirst) append(',')
            itemsFirst = true
            when (itemKey) {
              "properties" -> {
                append("properties:{")
                if (itemVal is MiniJsonValue.Obj) {
                  appendParameters(itemVal, filterKeys = false)
                }
                append('}')
              }
              "required" -> {
                append("required:[")
                if (itemVal is MiniJsonValue.Arr) appendStringArray(itemVal)
                append(']')
              }
              "type" -> {
                append("type:")
                when (itemVal) {
                  is MiniJsonValue.Str ->
                    appendArgument(MiniJsonValue.Str(itemVal.value.uppercase(Locale.ROOT)), escapeKeys = true)
                  is MiniJsonValue.Arr -> {
                    val mapped = MiniJsonValue.Arr(
                      itemVal.items.map { elem ->
                        if (elem is MiniJsonValue.Str) {
                          MiniJsonValue.Str(elem.value.uppercase(Locale.ROOT))
                        } else {
                          elem
                        }
                      },
                    )
                    appendArgument(mapped, escapeKeys = true)
                  }
                  else -> appendArgument(itemVal, escapeKeys = true)
                }
              }
              else -> {
                append(itemKey)
                append(':')
                appendArgument(itemVal, escapeKeys = true)
              }
            }
          }
          append('}')
        }
      }

      val nullableFlag = (value?.entries?.get("nullable") as? MiniJsonValue.Bool)?.value == true
      if (nullableFlag || unionNullable) {
        if (addComma) append(',') else addComma = true
        append("nullable:true")
      }

      if (typeUpper == "OBJECT" && value != null) {
        val nestedProps = value.entries["properties"]
        if (nestedProps is MiniJsonValue.Obj) {
          if (addComma) append(',') else addComma = true
          append("properties:{")
          appendParameters(nestedProps, filterKeys = false)
          append('}')
        } else {
          if (addComma) append(',') else addComma = true
          append("properties:{")
          appendParameters(value, filterKeys = true)
          append('}')
        }
        val nestedReq = value.entries["required"] as? MiniJsonValue.Arr
        if (nestedReq != null && nestedReq.items.isNotEmpty()) {
          if (addComma) append(',') else addComma = true
          append("required:[")
          appendStringArray(nestedReq)
          append(']')
        }
      }

      if (addComma) append(',')
      append("type:<|\"|>")
      append(typeUpper)
      append("<|\"|>}")
    }
  }

  private fun extractPrimaryTypeUpper(rawType: MiniJsonValue?): String = when (rawType) {
    is MiniJsonValue.Str -> rawType.value.uppercase(Locale.ROOT)
    is MiniJsonValue.Arr -> {
      val nonNull = rawType.items.filterIsInstance<MiniJsonValue.Str>()
        .firstOrNull { !it.value.equals("null", ignoreCase = true) }
      (nonNull?.value ?: rawType.items.filterIsInstance<MiniJsonValue.Str>().firstOrNull()?.value.orEmpty())
        .uppercase(Locale.ROOT)
    }
    else -> ""
  }

  private fun isUnionNullable(rawType: MiniJsonValue?): Boolean {
    if (rawType !is MiniJsonValue.Arr) return false
    return rawType.items.any { it is MiniJsonValue.Str && it.value.equals("null", ignoreCase = true) }
  }

  private fun StringBuilder.appendStringArray(arr: MiniJsonValue.Arr) {
    for (i in arr.items.indices) {
      if (i > 0) append(',')
      val item = arr.items[i]
      append("<|\"|>")
      append(if (item is MiniJsonValue.Str) item.value else toJson(item))
      append("<|\"|>")
    }
  }

  private fun StringBuilder.appendArgument(value: MiniJsonValue, escapeKeys: Boolean) {
    when (value) {
      MiniJsonValue.Null -> append("null")
      is MiniJsonValue.Str -> {
        append("<|\"|>")
        append(value.value)
        append("<|\"|>")
      }
      is MiniJsonValue.Bool -> append(if (value.value) "true" else "false")
      is MiniJsonValue.Num -> append(value.raw)
      is MiniJsonValue.Obj -> {
        append('{')
        var first = true
        for ((k, v) in dictSort(value)) {
          if (!first) append(',')
          first = false
          if (escapeKeys) {
            append("<|\"|>")
            append(k)
            append("<|\"|>")
          } else {
            append(k)
          }
          append(':')
          appendArgument(v, escapeKeys = escapeKeys)
        }
        append('}')
      }
      is MiniJsonValue.Arr -> {
        append('[')
        for (i in value.items.indices) {
          if (i > 0) append(',')
          appendArgument(value.items[i], escapeKeys = escapeKeys)
        }
        append(']')
      }
    }
  }

  /** Matches Jinja2 `dictsort` default (`case_sensitive=False`, stable sort by lowercased key). */
  private fun dictSort(obj: MiniJsonValue.Obj): List<Map.Entry<String, MiniJsonValue>> =
    obj.entries.entries.sortedBy { it.key.lowercase(Locale.ROOT) }
}
