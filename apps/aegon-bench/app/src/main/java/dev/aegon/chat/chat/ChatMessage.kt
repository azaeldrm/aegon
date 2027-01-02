package dev.aegon.chat.chat

enum class ChatRole {
  SYSTEM,
  USER,
  ASSISTANT,
}

data class ChatImageAttachment(
  val id: String,
  val filePath: String,
  val width: Int,
  val height: Int,
)

data class ChatMessage(
  val role: ChatRole,
  val content: String,
  val images: List<ChatImageAttachment> = emptyList(),
)

enum class ChatErrorKind {
  LOW_MEMORY,
  CANCELLED,
}

data class ChatUiMessage(
  val id: Long,
  val role: ChatRole,
  val content: String,
  val images: List<ChatImageAttachment> = emptyList(),
  val stats: TurnStats? = null,
  val isStreaming: Boolean = false,
  val error: String? = null,
  val errorKind: ChatErrorKind? = null,
  val errorMinContextLen: Int? = null,
)
