package dev.aegon.chat.server

import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.models.MiniJsonValue
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow

internal enum class ApiRole { SYSTEM, USER, ASSISTANT, TOOL }

internal data class ApiToolCall(
  val id: String,
  val name: String,
  val arguments: MiniJsonValue.Obj,
)

internal data class ApiMessage(
  val role: ApiRole,
  val content: String,
  val toolCalls: List<ApiToolCall> = emptyList(),
  val toolCallId: String? = null,
  val name: String? = null,
)

internal data class ApiTool(
  val name: String,
  val description: String?,
  val parameters: MiniJsonValue.Obj?,
  val raw: MiniJsonValue.Obj,
)

internal sealed interface ApiToolChoice {
  data object Auto : ApiToolChoice
  data object None : ApiToolChoice
  data object Required : ApiToolChoice
  data class Named(val name: String) : ApiToolChoice
}

internal data class ApiChatRequest(
  val model: String?,
  val messages: List<ApiMessage>,
  val tools: List<ApiTool> = emptyList(),
  val toolChoice: ApiToolChoice = ApiToolChoice.Auto,
  val maxTokens: Int? = null,
  val temperature: Float? = null,
  val topP: Float? = null,
  val seed: Long? = null,
  val stop: List<String> = emptyList(),
  val stream: Boolean = false,
  val includeUsage: Boolean = false,
  val enableThinking: Boolean = false,
)

internal enum class ApiFinishReason(val wire: String) {
  STOP("stop"),
  LENGTH("length"),
  TOOL_CALLS("tool_calls"),
}

internal data class ApiUsage(val promptTokens: Int, val completionTokens: Int, val cachedTokens: Int = 0)

internal sealed interface ApiChatEvent {
  data class Started(val modelId: String) : ApiChatEvent
  data class Content(val text: String) : ApiChatEvent
  data class Reasoning(val text: String) : ApiChatEvent
  data class ToolCall(val index: Int, val call: ApiToolCall) : ApiChatEvent
  data class Finished(val reason: ApiFinishReason, val usage: ApiUsage) : ApiChatEvent
}

internal class ApiException(
  val status: Int,
  val type: String,
  message: String,
  val code: String? = null,
  val param: String? = null,
  val retryAfterSec: Int? = null,
  val wwwAuthenticate: String? = null,
) : Exception(message)

internal data class ApiHealth(val model: String?, val backend: String?, val generating: Boolean)

internal enum class ApiModelLoadState(val wire: String) {
  UNLOADED("unloaded"),
  LOADING("loading"),
  LOADED("loaded"),
}

internal data class ApiModel(
  val id: String,
  val createdSec: Long,
  val loaded: Boolean,
  val status: ApiModelLoadState = if (loaded) ApiModelLoadState.LOADED else ApiModelLoadState.UNLOADED,
  val failed: Boolean = false,
  val error: String? = null,
  val contextLen: Int = AegonEngine.DEFAULT_CONTEXT_LEN,
  val hasVision: Boolean = false,
  val backend: String? = null,
)

internal data class ApiModelProps(
  val modelsAutoload: Boolean = true,
  val totalSlots: Int = 1,
  val modelAlias: String? = null,
  val chatTemplate: String = "",
  val hasVision: Boolean = false,
  val contextLen: Int = AegonEngine.DEFAULT_CONTEXT_LEN,
)

internal data class ApiModelLoadProgress(
  val stage: String,
  val value: Double,
)

internal data class ApiModelStatusEvent(
  val model: String,
  val status: ApiModelLoadState,
  val progress: ApiModelLoadProgress? = null,
)

internal interface ApiBackend {
  fun health(): ApiHealth

  suspend fun models(): List<ApiModel>

  suspend fun models(reload: Boolean): List<ApiModel> = models()

  suspend fun props(modelId: String? = null): ApiModelProps = ApiModelProps()

  suspend fun loadModel(modelId: String) {
    throw ApiException(
      status = 501,
      type = "invalid_request_error",
      message = "Model loading is not supported.",
      code = "not_implemented",
    )
  }

  suspend fun unloadModel(modelId: String) {
    throw ApiException(
      status = 501,
      type = "invalid_request_error",
      message = "Model unloading is not supported.",
      code = "not_implemented",
    )
  }

  fun modelEvents(): Flow<ApiModelStatusEvent> = emptyFlow()

  fun chat(request: ApiChatRequest): Flow<ApiChatEvent>
}

internal interface ToolTemplate {
  val supportsThinking: Boolean get() = false

  fun prompt(messages: List<ApiMessage>, tools: List<ApiTool>, choice: ApiToolChoice): String

  fun prompt(
    messages: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String = prompt(messages, tools, choice)

  fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String

  fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): String = continuation(answer, added, tools, choice)

  fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String

  fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser

  fun parser(
    tools: List<ApiTool>,
    choice: ApiToolChoice,
    enableThinking: Boolean,
  ): ToolOutputParser = parser(tools, choice)
}

internal interface ToolOutputParser {
  fun feed(text: String): List<ParsedPart>

  fun finish(): List<ParsedPart>
}

internal sealed interface ParsedPart {
  data class Content(val text: String) : ParsedPart
  data class Reasoning(val text: String) : ParsedPart
  data class Call(val name: String, val arguments: MiniJsonValue.Obj) : ParsedPart
}
