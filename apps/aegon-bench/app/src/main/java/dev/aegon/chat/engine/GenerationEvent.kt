package dev.aegon.chat.engine

/**
 * Events emitted by [AegonEngine.generate].
 */
sealed interface GenerationEvent {
    data class Token(val text: String) : GenerationEvent
    data class Done(val stats: EngineStats) : GenerationEvent
    data class Error(
        val message: String,
        val statusCode: Int? = null,
    ) : GenerationEvent
}
