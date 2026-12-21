package dev.aegon.chat.server

import dev.aegon.chat.models.MiniJsonValue
import kotlinx.coroutines.flow.Flow

/** Roles an OpenAI chat request can use. `developer` is read as [SYSTEM]. */
internal enum class ApiRole { SYSTEM, USER, ASSISTANT, TOOL }

/** One function call. [arguments] keeps the key order it was written in. */
internal data class ApiToolCall(
  val id: String,
  val name: String,
  val arguments: MiniJsonValue.Obj,
)

internal data class ApiMessage(
  val role: ApiRole,
  val content: String,
  /** Only on [ApiRole.ASSISTANT]. */
  val toolCalls: List<ApiToolCall> = emptyList(),
  /** Only on [ApiRole.TOOL]: the call this answers. */
  val toolCallId: String? = null,
  /** Only on [ApiRole.TOOL]: the function name, when the client sent it. */
  val name: String? = null,
)

/** A function the model may call. [raw] is the whole `tools[]` entry, in the client's key order. */
internal data class ApiTool(
  val name: String,
  val description: String?,
  /** JSON Schema of the arguments, or null for a function without parameters. */
  val parameters: MiniJsonValue.Obj?,
  val raw: MiniJsonValue.Obj,
)

internal sealed interface ApiToolChoice {
  data object Auto : ApiToolChoice
  /** Tools are not shown to the model at all. */
  data object None : ApiToolChoice
  /** The model must call some function. */
  data object Required : ApiToolChoice
  /** The model must call this function. */
  data class Named(val name: String) : ApiToolChoice
}

/** A validated `POST /v1/chat/completions` body. Null means the client left the value out. */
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
)

internal enum class ApiFinishReason(val wire: String) {
  STOP("stop"),
  LENGTH("length"),
  TOOL_CALLS("tool_calls"),
}

internal data class ApiUsage(val promptTokens: Int, val completionTokens: Int, val cachedTokens: Int = 0)

/** What a chat request produces, in order: one [Started], any number of parts, one [Finished]. */
internal sealed interface ApiChatEvent {
  /** The request has the model to itself and the prompt is about to be read. */
  data class Started(val modelId: String) : ApiChatEvent
  data class Content(val text: String) : ApiChatEvent
  data class Reasoning(val text: String) : ApiChatEvent
  /** A complete call; [index] counts the calls in this answer from 0. */
  data class ToolCall(val index: Int, val call: ApiToolCall) : ApiChatEvent
  data class Finished(val reason: ApiFinishReason, val usage: ApiUsage) : ApiChatEvent
}

/** A request that cannot be answered. Rendered as an OpenAI `{"error": {...}}` body. */
internal class ApiException(
  val status: Int,
  /** OpenAI error type, such as `invalid_request_error`, `rate_limit_error` or `server_error`. */
  val type: String,
  message: String,
  val code: String? = null,
  val param: String? = null,
  val retryAfterSec: Int? = null,
) : Exception(message)

internal data class ApiHealth(val model: String?, val backend: String?, val generating: Boolean)

internal data class ApiModel(val id: String, val createdSec: Long, val loaded: Boolean)

/** What the HTTP layer needs from the app. */
internal interface ApiBackend {
  /** Never waits for the model. */
  fun health(): ApiHealth

  suspend fun models(): List<ApiModel>

  /**
   * Cold. Throws [ApiException] before [ApiChatEvent.Started] when the request is refused (busy, unknown
   * model, prompt too long) and after it when generation fails. Cancelling the collector stops the model.
   */
  fun chat(request: ApiChatRequest): Flow<ApiChatEvent>
}

/**
 * How one model family writes a conversation with tools. Implementations are stateless; prompts never
 * include BOS, because the engine adds it.
 */
internal interface ToolTemplate {
  /** The whole conversation, ending with the opening of the assistant's turn (see [assistantPrefix]). */
  fun prompt(messages: List<ApiMessage>, tools: List<ApiTool>, choice: ApiToolChoice): String

  /**
   * What to add to a KV cache holding `prompt(before) + raw model output`, where the output ended with the
   * model's own end-of-turn token (sampled but not in the cache). [answer] is that output as the client
   * got it, [added] are the messages after it. Closes the turn, adds them and opens the next one.
   */
  fun continuation(
    answer: ApiMessage,
    added: List<ApiMessage>,
    tools: List<ApiTool>,
    choice: ApiToolChoice,
  ): String

  /**
   * Text forced on the model at the end of [prompt] and [continuation] so that it has to call a function
   * ([ApiToolChoice.Required], [ApiToolChoice.Named]); empty otherwise. [parser] accounts for it.
   */
  fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String

  fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser
}

/** Turns streamed model text into parts. Never emits half a marker as content. Not thread-safe. */
internal interface ToolOutputParser {
  fun feed(text: String): List<ParsedPart>

  /** Call once at the end. Malformed or unfinished calls come out as content rather than being lost. */
  fun finish(): List<ParsedPart>
}

internal sealed interface ParsedPart {
  data class Content(val text: String) : ParsedPart
  data class Reasoning(val text: String) : ParsedPart
  data class Call(val name: String, val arguments: MiniJsonValue.Obj) : ParsedPart
}
