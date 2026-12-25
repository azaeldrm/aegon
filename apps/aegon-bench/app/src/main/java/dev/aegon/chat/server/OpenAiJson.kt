package dev.aegon.chat.server

import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonException
import dev.aegon.chat.models.MiniJsonValue

internal class SurrogateBuffer {
  private var pendingHigh: Char? = null

  fun push(text: String): String {
    if (text.isEmpty()) return ""
    val sb = StringBuilder(text.length + 1)
    var i = 0
    val pending = pendingHigh
    if (pending != null) {
      pendingHigh = null
      val first = text[0]
      if (Character.isLowSurrogate(first)) {
        sb.append(pending).append(first)
        i = 1
      } else {
        sb.append('\uFFFD')
      }
    }
    while (i < text.length) {
      val ch = text[i]
      if (Character.isHighSurrogate(ch)) {
        if (i + 1 < text.length) {
          val next = text[i + 1]
          if (Character.isLowSurrogate(next)) {
            sb.append(ch).append(next)
            i += 2
          } else {
            sb.append('\uFFFD')
            i++
          }
        } else {
          pendingHigh = ch
          i++
        }
      } else if (Character.isLowSurrogate(ch)) {
        sb.append('\uFFFD')
        i++
      } else {
        sb.append(ch)
        i++
      }
    }
    return sb.toString()
  }

  fun flush(): String {
    if (pendingHigh == null) return ""
    pendingHigh = null
    return "\uFFFD"
  }
}

internal object OpenAiJson {
  fun decodeChatRequest(json: String): ApiChatRequest {
    val parsed = try {
      MiniJson.parse(json)
    } catch (e: MiniJsonException) {
      throw invalidRequest("Invalid JSON body: ${e.message}")
    }
    val root = parsed as? MiniJsonValue.Obj
      ?: throw invalidRequest("Request body must be a JSON object.")
    val entries = root.entries

    val model = optString(entries, "model")
    val messages = parseMessages(entries["messages"])
    val tools = parseTools(entries["tools"])
    val toolChoice = parseToolChoice(entries["tool_choice"], tools)

    val maxCompletionTokens = optPositiveInt(entries, "max_completion_tokens")
    val maxTokensLegacy = optPositiveInt(entries, "max_tokens")
    val maxTokens = maxCompletionTokens ?: maxTokensLegacy

    val temperature = optBoundedFloat(entries, "temperature", min = 0.0, minInclusive = true, max = 2.0)
    val topP = optBoundedFloat(entries, "top_p", min = 0.0, minInclusive = false, max = 1.0)
    val seed = optLong(entries, "seed")
    val stop = parseStop(entries["stop"])
    val stream = optBoolean(entries, "stream") ?: false
    val includeUsage = parseIncludeUsage(entries["stream_options"])
    val enableThinking = parseEnableThinking(entries["chat_template_kwargs"])

    val n = entries["n"]
    if (n != null && n !is MiniJsonValue.Null) {
      val nVal = (n as? MiniJsonValue.Num)?.toExactLongOrNull()
        ?: throw invalidRequest("'n' must be an integer.", param = "n")
      if (nVal != 1L) {
        throw invalidRequest("Only 'n = 1' is supported.", param = "n")
      }
    }

    return ApiChatRequest(
      model = model,
      messages = messages,
      tools = tools,
      toolChoice = toolChoice,
      maxTokens = maxTokens,
      temperature = temperature,
      topP = topP,
      seed = seed,
      stop = stop,
      stream = stream,
      includeUsage = includeUsage,
      enableThinking = enableThinking,
    )
  }

  fun decodeModelActionRequest(json: String): String {
    val parsed = try {
      MiniJson.parse(json)
    } catch (e: MiniJsonException) {
      throw invalidRequest("Invalid JSON body: ${e.message}")
    }
    val root = parsed as? MiniJsonValue.Obj
      ?: throw invalidRequest("Request body must be a JSON object.")
    val model = optString(root.entries, "model")?.trim()
    if (model.isNullOrEmpty()) {
      throw invalidRequest("'model' must be a non-empty string.", param = "model")
    }
    return model
  }

  fun encodeError(
    message: String,
    type: String,
    param: String? = null,
    code: String? = null,
  ): String {
    val err = linkedMapOf<String, MiniJsonValue>(
      "message" to MiniJsonValue.Str(message),
      "type" to MiniJsonValue.Str(type),
      "param" to strOrNull(param),
      "code" to strOrNull(code),
    )
    return stringify(MiniJsonValue.Obj(linkedMapOf("error" to MiniJsonValue.Obj(err))))
  }

  fun encodeError(e: ApiException): String = encodeError(
    message = e.message ?: "Request failed.",
    type = e.type,
    param = e.param,
    code = e.code,
  )

  fun encodeHealth(health: ApiHealth): String {
    val obj = linkedMapOf<String, MiniJsonValue>(
      "status" to MiniJsonValue.Str("ok"),
      "model" to strOrNull(health.model),
      "backend" to strOrNull(health.backend),
      "generating" to MiniJsonValue.Bool(health.generating),
    )
    return stringify(MiniJsonValue.Obj(obj))
  }

  fun encodeModel(model: ApiModel): String = stringify(modelToJson(model))

  fun encodeModelList(models: List<ApiModel>): String {
    val obj = linkedMapOf<String, MiniJsonValue>(
      "object" to MiniJsonValue.Str("list"),
      "data" to MiniJsonValue.Arr(models.map { modelToJson(it) }),
    )
    return stringify(MiniJsonValue.Obj(obj))
  }

  fun encodeProps(props: ApiModelProps): String {
    val obj = linkedMapOf<String, MiniJsonValue>(
      "models_autoload" to MiniJsonValue.Bool(props.modelsAutoload),
      "total_slots" to num(props.totalSlots),
      "model_alias" to strOrNull(props.modelAlias),
      "chat_template" to MiniJsonValue.Str(props.chatTemplate),
      "modalities" to MiniJsonValue.Obj(
        linkedMapOf(
          "vision" to MiniJsonValue.Bool(props.hasVision),
          "audio" to MiniJsonValue.Bool(false),
        ),
      ),
      "default_generation_settings" to MiniJsonValue.Obj(
        linkedMapOf(
          "n_ctx" to num(props.contextLen),
        ),
      ),
    )
    return stringify(MiniJsonValue.Obj(obj))
  }

  fun encodeModelActionSuccess(): String =
    stringify(MiniJsonValue.Obj(linkedMapOf("success" to MiniJsonValue.Bool(true))))

  fun encodeModelStatusEvent(event: ApiModelStatusEvent): String {
    val dataObj = linkedMapOf<String, MiniJsonValue>(
      "status" to MiniJsonValue.Str(event.status.wire),
    )
    if (event.progress != null) {
      val clamped = if (event.progress.value.isFinite()) {
        event.progress.value.coerceIn(0.0, 1.0)
      } else {
        0.0
      }
      dataObj["progress"] = MiniJsonValue.Obj(
        linkedMapOf(
          "stage" to MiniJsonValue.Str(event.progress.stage),
          "value" to MiniJsonValue.Num(clamped.toString()),
        ),
      )
    }
    val root = linkedMapOf<String, MiniJsonValue>(
      "model" to MiniJsonValue.Str(event.model),
      "event" to MiniJsonValue.Str("model_status"),
      "data" to MiniJsonValue.Obj(dataObj),
    )
    return stringify(MiniJsonValue.Obj(root))
  }

  fun encodeChatCompletion(
    id: String,
    createdSec: Long,
    modelId: String,
    content: String,
    reasoning: String,
    toolCalls: List<ApiToolCall>,
    finishReason: ApiFinishReason,
    usage: ApiUsage,
  ): String {
    val message = LinkedHashMap<String, MiniJsonValue>()
    message["role"] = MiniJsonValue.Str("assistant")
    message["content"] = if (content.isEmpty() && toolCalls.isNotEmpty()) {
      MiniJsonValue.Null
    } else {
      MiniJsonValue.Str(content)
    }
    if (reasoning.isNotEmpty()) {
      message["reasoning_content"] = MiniJsonValue.Str(reasoning)
    }
    if (toolCalls.isNotEmpty()) {
      message["tool_calls"] = MiniJsonValue.Arr(toolCalls.map { encodeToolCallObj(it) })
    }

    val choice = linkedMapOf<String, MiniJsonValue>(
      "index" to num(0),
      "message" to MiniJsonValue.Obj(message),
      "finish_reason" to MiniJsonValue.Str(finishReason.wire),
    )

    val root = linkedMapOf<String, MiniJsonValue>(
      "id" to MiniJsonValue.Str(id),
      "object" to MiniJsonValue.Str("chat.completion"),
      "created" to num(createdSec),
      "model" to MiniJsonValue.Str(modelId),
      "choices" to MiniJsonValue.Arr(listOf(MiniJsonValue.Obj(choice))),
      "usage" to usageToJson(usage),
    )
    return stringify(MiniJsonValue.Obj(root))
  }

  fun encodeStreamRoleChunk(
    id: String,
    createdSec: Long,
    modelId: String,
    includeUsage: Boolean,
  ): String {
    val delta = linkedMapOf<String, MiniJsonValue>(
      "role" to MiniJsonValue.Str("assistant"),
      "content" to MiniJsonValue.Str(""),
    )
    return encodeStreamChunk(id, createdSec, modelId, delta, finishReason = null, includeUsage = includeUsage)
  }

  fun encodeStreamContentChunk(
    id: String,
    createdSec: Long,
    modelId: String,
    content: String,
    includeUsage: Boolean,
  ): String {
    val delta = linkedMapOf<String, MiniJsonValue>("content" to MiniJsonValue.Str(content))
    return encodeStreamChunk(id, createdSec, modelId, delta, finishReason = null, includeUsage = includeUsage)
  }

  fun encodeStreamReasoningChunk(
    id: String,
    createdSec: Long,
    modelId: String,
    reasoning: String,
    includeUsage: Boolean,
  ): String {
    val delta = linkedMapOf<String, MiniJsonValue>("reasoning_content" to MiniJsonValue.Str(reasoning))
    return encodeStreamChunk(id, createdSec, modelId, delta, finishReason = null, includeUsage = includeUsage)
  }

  fun encodeStreamToolCallChunk(
    id: String,
    createdSec: Long,
    modelId: String,
    index: Int,
    call: ApiToolCall,
    includeUsage: Boolean,
  ): String {
    val callObj = linkedMapOf<String, MiniJsonValue>(
      "index" to num(index),
      "id" to MiniJsonValue.Str(call.id),
      "type" to MiniJsonValue.Str("function"),
      "function" to MiniJsonValue.Obj(
        linkedMapOf(
          "name" to MiniJsonValue.Str(call.name),
          "arguments" to MiniJsonValue.Str(stringify(call.arguments)),
        ),
      ),
    )
    val delta = linkedMapOf<String, MiniJsonValue>(
      "tool_calls" to MiniJsonValue.Arr(listOf(MiniJsonValue.Obj(callObj))),
    )
    return encodeStreamChunk(id, createdSec, modelId, delta, finishReason = null, includeUsage = includeUsage)
  }

  fun encodeStreamFinishChunk(
    id: String,
    createdSec: Long,
    modelId: String,
    finishReason: ApiFinishReason,
    includeUsage: Boolean,
  ): String = encodeStreamChunk(
    id = id,
    createdSec = createdSec,
    modelId = modelId,
    delta = linkedMapOf(),
    finishReason = finishReason.wire,
    includeUsage = includeUsage,
  )

  fun encodeStreamUsageChunk(
    id: String,
    createdSec: Long,
    modelId: String,
    usage: ApiUsage,
  ): String {
    val root = linkedMapOf<String, MiniJsonValue>(
      "id" to MiniJsonValue.Str(id),
      "object" to MiniJsonValue.Str("chat.completion.chunk"),
      "created" to num(createdSec),
      "model" to MiniJsonValue.Str(modelId),
      "choices" to MiniJsonValue.Arr(emptyList()),
      "usage" to usageToJson(usage),
    )
    return stringify(MiniJsonValue.Obj(root))
  }

  fun stringify(value: MiniJsonValue): String {
    val sb = StringBuilder(128)
    writeValue(value, sb)
    return sb.toString()
  }

  private fun writeValue(value: MiniJsonValue, sb: StringBuilder) {
    when (value) {
      is MiniJsonValue.Obj -> {
        sb.append('{')
        var first = true
        for ((k, v) in value.entries) {
          if (!first) sb.append(',')
          first = false
          sb.append(MiniJson.quoteString(k))
          sb.append(':')
          writeValue(v, sb)
        }
        sb.append('}')
      }
      is MiniJsonValue.Arr -> {
        sb.append('[')
        for (i in value.items.indices) {
          if (i > 0) sb.append(',')
          writeValue(value.items[i], sb)
        }
        sb.append(']')
      }
      is MiniJsonValue.Str -> sb.append(MiniJson.quoteString(value.value))
      is MiniJsonValue.Num -> sb.append(value.raw)
      is MiniJsonValue.Bool -> sb.append(if (value.value) "true" else "false")
      MiniJsonValue.Null -> sb.append("null")
    }
  }

  private fun encodeStreamChunk(
    id: String,
    createdSec: Long,
    modelId: String,
    delta: Map<String, MiniJsonValue>,
    finishReason: String?,
    includeUsage: Boolean,
  ): String {
    val choice = linkedMapOf<String, MiniJsonValue>(
      "index" to num(0),
      "delta" to MiniJsonValue.Obj(delta),
      "finish_reason" to strOrNull(finishReason),
    )
    val root = linkedMapOf<String, MiniJsonValue>(
      "id" to MiniJsonValue.Str(id),
      "object" to MiniJsonValue.Str("chat.completion.chunk"),
      "created" to num(createdSec),
      "model" to MiniJsonValue.Str(modelId),
      "choices" to MiniJsonValue.Arr(listOf(MiniJsonValue.Obj(choice))),
    )
    if (includeUsage) {
      root["usage"] = MiniJsonValue.Null
    }
    return stringify(MiniJsonValue.Obj(root))
  }

  private fun modelToJson(model: ApiModel): MiniJsonValue.Obj {
    val statusObj = linkedMapOf<String, MiniJsonValue>(
      "value" to MiniJsonValue.Str(model.status.wire),
      "failed" to MiniJsonValue.Bool(model.failed),
      "args" to MiniJsonValue.Arr(
        listOf(
          MiniJsonValue.Str("--ctx-size"),
          MiniJsonValue.Str(model.contextLen.toString()),
        ),
      ),
    )
    if (!model.error.isNullOrBlank()) {
      statusObj["error"] = MiniJsonValue.Str(model.error)
    }
    val metaObj = linkedMapOf<String, MiniJsonValue>(
      "n_ctx" to num(model.contextLen),
    )
    if (!model.backend.isNullOrBlank()) {
      metaObj["backend"] = MiniJsonValue.Str(model.backend)
    }
    val inputModalities = if (model.hasVision) {
      listOf(MiniJsonValue.Str("text"), MiniJsonValue.Str("image"))
    } else {
      listOf(MiniJsonValue.Str("text"))
    }
    val archObj = linkedMapOf<String, MiniJsonValue>(
      "input_modalities" to MiniJsonValue.Arr(inputModalities),
      "output_modalities" to MiniJsonValue.Arr(listOf(MiniJsonValue.Str("text"))),
    )
    return MiniJsonValue.Obj(
      linkedMapOf(
        "id" to MiniJsonValue.Str(model.id),
        "object" to MiniJsonValue.Str("model"),
        "created" to num(model.createdSec),
        "owned_by" to MiniJsonValue.Str("aegon"),
        "loaded" to MiniJsonValue.Bool(model.loaded),
        "source" to MiniJsonValue.Str("preset"),
        "status" to MiniJsonValue.Obj(statusObj),
        "meta" to MiniJsonValue.Obj(metaObj),
        "architecture" to MiniJsonValue.Obj(archObj),
      ),
    )
  }

  private fun encodeToolCallObj(call: ApiToolCall): MiniJsonValue.Obj = MiniJsonValue.Obj(
    linkedMapOf(
      "id" to MiniJsonValue.Str(call.id),
      "type" to MiniJsonValue.Str("function"),
      "function" to MiniJsonValue.Obj(
        linkedMapOf(
          "name" to MiniJsonValue.Str(call.name),
          "arguments" to MiniJsonValue.Str(stringify(call.arguments)),
        ),
      ),
    ),
  )

  private fun usageToJson(usage: ApiUsage): MiniJsonValue.Obj = MiniJsonValue.Obj(
    linkedMapOf(
      "prompt_tokens" to num(usage.promptTokens),
      "completion_tokens" to num(usage.completionTokens),
      "total_tokens" to num(usage.promptTokens + usage.completionTokens),
      "prompt_tokens_details" to MiniJsonValue.Obj(
        linkedMapOf("cached_tokens" to num(usage.cachedTokens)),
      ),
    ),
  )

  private fun parseMessages(raw: MiniJsonValue?): List<ApiMessage> {
    if (raw == null || raw is MiniJsonValue.Null) {
      throw invalidRequest("'messages' is required.", param = "messages")
    }
    val arr = raw as? MiniJsonValue.Arr
      ?: throw invalidRequest("'messages' must be an array.", param = "messages")
    if (arr.items.isEmpty()) {
      throw invalidRequest("'messages' must not be empty.", param = "messages")
    }
    return arr.items.map { item ->
      val obj = item as? MiniJsonValue.Obj
        ?: throw invalidRequest("Each message must be an object.", param = "messages")
      val e = obj.entries
      val roleStr = (e["role"] as? MiniJsonValue.Str)?.value
        ?: throw invalidRequest("Each message must have a string 'role'.", param = "messages")
      val role = when (roleStr) {
        "system", "developer" -> ApiRole.SYSTEM
        "user" -> ApiRole.USER
        "assistant" -> ApiRole.ASSISTANT
        "tool" -> ApiRole.TOOL
        else -> throw invalidRequest("Unsupported message role '$roleStr'.", param = "messages")
      }

      val content = parseMessageContent(e["content"])
      val toolCalls = if (role == ApiRole.ASSISTANT) {
        parseAssistantToolCalls(e["tool_calls"])
      } else {
        emptyList()
      }

      val toolCallId: String?
      val name: String?
      if (role == ApiRole.TOOL) {
        val rawId = e["tool_call_id"]
        val idStr = (rawId as? MiniJsonValue.Str)?.value
        if (idStr.isNullOrEmpty()) {
          throw invalidRequest("Tool messages require a non-empty 'tool_call_id'.", param = "messages")
        }
        toolCallId = idStr
        val rawName = e["name"]
        name = when (rawName) {
          null, MiniJsonValue.Null -> null
          is MiniJsonValue.Str -> rawName.value
          else -> throw invalidRequest("Message 'name' must be a string.", param = "messages")
        }
      } else {
        toolCallId = null
        name = null
      }

      ApiMessage(
        role = role,
        content = content,
        toolCalls = toolCalls,
        toolCallId = toolCallId,
        name = name,
      )
    }
  }

  private fun parseMessageContent(raw: MiniJsonValue?): String = when (raw) {
    null, MiniJsonValue.Null -> ""
    is MiniJsonValue.Str -> raw.value
    is MiniJsonValue.Arr -> {
      val sb = StringBuilder()
      for (part in raw.items) {
        val partObj = part as? MiniJsonValue.Obj
          ?: throw invalidRequest("Each content part must be an object.", param = "messages")
        val type = (partObj.entries["type"] as? MiniJsonValue.Str)?.value
          ?: throw invalidRequest("Content part must have a string 'type'.", param = "messages")
        if (type == "text") {
          val text = (partObj.entries["text"] as? MiniJsonValue.Str)?.value
            ?: throw invalidRequest("Text content part must have a string 'text'.", param = "messages")
          sb.append(text)
        } else {
          throw invalidRequest("This server only takes text.", param = "messages")
        }
      }
      sb.toString()
    }
    else -> throw invalidRequest("Message 'content' must be a string, array, or null.", param = "messages")
  }

  private fun parseAssistantToolCalls(raw: MiniJsonValue?): List<ApiToolCall> {
    if (raw == null || raw is MiniJsonValue.Null) return emptyList()
    val arr = raw as? MiniJsonValue.Arr
      ?: throw invalidRequest("'tool_calls' must be an array.", param = "messages")
    return arr.items.map { item ->
      val obj = item as? MiniJsonValue.Obj
        ?: throw invalidRequest("Each tool call must be an object.", param = "messages")
      val e = obj.entries
      val id = (e["id"] as? MiniJsonValue.Str)?.value
      if (id.isNullOrEmpty()) {
        throw invalidRequest("Each tool call requires a non-empty string 'id'.", param = "messages")
      }
      val typeVal = e["type"]
      if (typeVal != null && typeVal !is MiniJsonValue.Null) {
        val typeStr = (typeVal as? MiniJsonValue.Str)?.value
        if (typeStr != "function") {
          throw invalidRequest("Tool call 'type' must be 'function'.", param = "messages")
        }
      }
      val fn = e["function"] as? MiniJsonValue.Obj
        ?: throw invalidRequest("Tool call requires a 'function' object.", param = "messages")
      val fnName = (fn.entries["name"] as? MiniJsonValue.Str)?.value
      if (fnName.isNullOrEmpty()) {
        throw invalidRequest("Tool call 'function.name' must be a non-empty string.", param = "messages")
      }
      val args = parseToolCallArguments(fn.entries["arguments"])
      ApiToolCall(id = id, name = fnName, arguments = args)
    }
  }

  private fun parseToolCallArguments(raw: MiniJsonValue?): MiniJsonValue.Obj = when (raw) {
    null, MiniJsonValue.Null -> MiniJsonValue.Obj(emptyMap())
    is MiniJsonValue.Obj -> raw
    is MiniJsonValue.Str -> {
      if (raw.value.isEmpty()) {
        MiniJsonValue.Obj(emptyMap())
      } else {
        val parsed = try {
          MiniJson.parse(raw.value)
        } catch (_: MiniJsonException) {
          throw invalidRequest("Tool call 'function.arguments' must be valid JSON.", param = "messages")
        }
        parsed as? MiniJsonValue.Obj
          ?: throw invalidRequest("Tool call 'function.arguments' must decode to a JSON object.", param = "messages")
      }
    }
    else -> throw invalidRequest("Tool call 'function.arguments' must be a JSON string or object.", param = "messages")
  }

  private fun parseTools(raw: MiniJsonValue?): List<ApiTool> {
    if (raw == null || raw is MiniJsonValue.Null) return emptyList()
    val arr = raw as? MiniJsonValue.Arr
      ?: throw invalidRequest("'tools' must be an array.", param = "tools")
    return arr.items.map { item ->
      val entryObj = item as? MiniJsonValue.Obj
        ?: throw invalidRequest("Each tool must be an object.", param = "tools")
      val e = entryObj.entries
      val typeStr = (e["type"] as? MiniJsonValue.Str)?.value
      if (typeStr != "function") {
        throw invalidRequest("Only tool type 'function' is supported.", param = "tools")
      }
      val fn = e["function"] as? MiniJsonValue.Obj
        ?: throw invalidRequest("Tool requires a 'function' object.", param = "tools")
      val fnName = (fn.entries["name"] as? MiniJsonValue.Str)?.value
      if (fnName.isNullOrEmpty()) {
        throw invalidRequest("Tool 'function.name' must be a non-empty string.", param = "tools")
      }
      val descVal = fn.entries["description"]
      val description = when (descVal) {
        null, MiniJsonValue.Null -> null
        is MiniJsonValue.Str -> descVal.value
        else -> throw invalidRequest("Tool 'function.description' must be a string.", param = "tools")
      }
      val paramsVal = fn.entries["parameters"]
      val parameters = when (paramsVal) {
        null, MiniJsonValue.Null -> null
        is MiniJsonValue.Obj -> paramsVal
        else -> throw invalidRequest("Tool 'function.parameters' must be an object.", param = "tools")
      }
      ApiTool(
        name = fnName,
        description = description,
        parameters = parameters,
        raw = entryObj,
      )
    }
  }

  private fun parseToolChoice(raw: MiniJsonValue?, tools: List<ApiTool>): ApiToolChoice {
    val choice = when (raw) {
      null, MiniJsonValue.Null -> ApiToolChoice.Auto
      is MiniJsonValue.Str -> when (raw.value) {
        "auto" -> ApiToolChoice.Auto
        "none" -> ApiToolChoice.None
        "required" -> ApiToolChoice.Required
        else -> throw invalidRequest("Invalid 'tool_choice' value '${raw.value}'.", param = "tool_choice")
      }
      is MiniJsonValue.Obj -> {
        val typeStr = (raw.entries["type"] as? MiniJsonValue.Str)?.value
        if (typeStr != "function") {
          throw invalidRequest("'tool_choice.type' must be 'function'.", param = "tool_choice")
        }
        val fn = raw.entries["function"] as? MiniJsonValue.Obj
          ?: throw invalidRequest("'tool_choice.function' must be an object.", param = "tool_choice")
        val fnName = (fn.entries["name"] as? MiniJsonValue.Str)?.value
        if (fnName.isNullOrEmpty()) {
          throw invalidRequest("'tool_choice.function.name' must be a non-empty string.", param = "tool_choice")
        }
        ApiToolChoice.Named(fnName)
      }
      else -> throw invalidRequest("'tool_choice' must be a string or object.", param = "tool_choice")
    }

    when (choice) {
      ApiToolChoice.Required -> {
        if (tools.isEmpty()) {
          throw invalidRequest("'tool_choice: required' requires at least one tool.", param = "tool_choice")
        }
      }
      is ApiToolChoice.Named -> {
        if (tools.none { it.name == choice.name }) {
          throw invalidRequest("Tool '${choice.name}' is not defined in 'tools'.", param = "tool_choice")
        }
      }
      ApiToolChoice.Auto, ApiToolChoice.None -> Unit
    }
    return choice
  }

  private fun parseStop(raw: MiniJsonValue?): List<String> = when (raw) {
    null, MiniJsonValue.Null -> emptyList()
    is MiniJsonValue.Str -> {
      if (raw.value.isEmpty()) {
        throw invalidRequest("'stop' string must not be empty.", param = "stop")
      }
      listOf(raw.value)
    }
    is MiniJsonValue.Arr -> {
      if (raw.items.size > 4) {
        throw invalidRequest("'stop' array may contain at most 4 sequences.", param = "stop")
      }
      raw.items.map { item ->
        val s = (item as? MiniJsonValue.Str)?.value
          ?: throw invalidRequest("Each 'stop' entry must be a string.", param = "stop")
        if (s.isEmpty()) {
          throw invalidRequest("Each 'stop' entry must be non-empty.", param = "stop")
        }
        s
      }
    }
    else -> throw invalidRequest("'stop' must be a string, array of strings, or null.", param = "stop")
  }

  private fun parseIncludeUsage(raw: MiniJsonValue?): Boolean {
    if (raw == null || raw is MiniJsonValue.Null) return false
    val obj = raw as? MiniJsonValue.Obj
      ?: throw invalidRequest("'stream_options' must be an object.", param = "stream_options")
    val inc = obj.entries["include_usage"] ?: return false
    if (inc is MiniJsonValue.Null) return false
    val bool = inc as? MiniJsonValue.Bool
      ?: throw invalidRequest("'stream_options.include_usage' must be a boolean.", param = "stream_options")
    return bool.value
  }

  private fun parseEnableThinking(raw: MiniJsonValue?): Boolean {
    if (raw == null || raw is MiniJsonValue.Null) return false
    val obj = raw as? MiniJsonValue.Obj
      ?: throw invalidRequest("'chat_template_kwargs' must be an object.", param = "chat_template_kwargs")
    val flag = obj.entries["enable_thinking"] ?: return false
    if (flag is MiniJsonValue.Null) return false
    val bool = flag as? MiniJsonValue.Bool
      ?: throw invalidRequest("'chat_template_kwargs.enable_thinking' must be a boolean.", param = "chat_template_kwargs")
    return bool.value
  }

  private fun optString(entries: Map<String, MiniJsonValue>, key: String): String? {
    val raw = entries[key] ?: return null
    if (raw is MiniJsonValue.Null) return null
    val str = raw as? MiniJsonValue.Str
      ?: throw invalidRequest("'$key' must be a string.", param = key)
    return str.value
  }

  private fun optBoolean(entries: Map<String, MiniJsonValue>, key: String): Boolean? {
    val raw = entries[key] ?: return null
    if (raw is MiniJsonValue.Null) return null
    val bool = raw as? MiniJsonValue.Bool
      ?: throw invalidRequest("'$key' must be a boolean.", param = key)
    return bool.value
  }

  private fun optLong(entries: Map<String, MiniJsonValue>, key: String): Long? {
    val raw = entries[key] ?: return null
    if (raw is MiniJsonValue.Null) return null
    val num = raw as? MiniJsonValue.Num
      ?: throw invalidRequest("'$key' must be an integer.", param = key)
    return num.toExactLongOrNull()
      ?: throw invalidRequest("'$key' must be an integer.", param = key)
  }

  private fun optPositiveInt(entries: Map<String, MiniJsonValue>, key: String): Int? {
    val value = optLong(entries, key) ?: return null
    if (value < 1L || value > Int.MAX_VALUE.toLong()) {
      throw invalidRequest("'$key' must be >= 1.", param = key)
    }
    return value.toInt()
  }

  private fun optBoundedFloat(
    entries: Map<String, MiniJsonValue>,
    key: String,
    min: Double,
    minInclusive: Boolean,
    max: Double,
  ): Float? {
    val raw = entries[key] ?: return null
    if (raw is MiniJsonValue.Null) return null
    val num = raw as? MiniJsonValue.Num
      ?: throw invalidRequest("'$key' must be a number.", param = key)
    val d = num.raw.toDoubleOrNull()
    if (d == null || !d.isFinite()) {
      throw invalidRequest("'$key' must be a finite number.", param = key)
    }
    val minOk = if (minInclusive) d >= min else d > min
    if (!minOk || d > max) {
      val rangeStr = if (minInclusive) "[$min, $max]" else "($min, $max]"
      throw invalidRequest("'$key' must be in $rangeStr.", param = key)
    }
    return d.toFloat()
  }

  private fun strOrNull(s: String?): MiniJsonValue =
    if (s == null) MiniJsonValue.Null else MiniJsonValue.Str(s)

  private fun num(v: Int): MiniJsonValue.Num = MiniJsonValue.Num(v.toString())
  private fun num(v: Long): MiniJsonValue.Num = MiniJsonValue.Num(v.toString())

  private fun invalidRequest(message: String, param: String? = null): ApiException =
    ApiException(status = 400, type = "invalid_request_error", message = message, param = param)
}
