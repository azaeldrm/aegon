package dev.aegon.chat.chat

enum class ChatRole {
  SYSTEM,
  USER,
  ASSISTANT,
}

data class ChatMessage(
  val role: ChatRole,
  val content: String,
)

data class ChatUiMessage(
  val id: Long,
  val role: ChatRole,
  val content: String,
  val stats: TurnStats? = null,
  val isStreaming: Boolean = false,
  val error: String? = null,
)
