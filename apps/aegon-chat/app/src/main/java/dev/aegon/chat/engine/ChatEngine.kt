package dev.aegon.chat.engine

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow
import java.io.Closeable

/**
 * Abstraction over [AegonEngine] so chat lifecycle and state machine tests can run
 * on the JVM with a fake engine without loading native libraries.
 */
interface ChatEngine : Closeable {
    val state: StateFlow<EngineState>
    val loadedModelPath: String?
    val activeBackend: Backend?
    val requestedBackend: Backend?
    val isLoaded: Boolean
    val isGenerating: Boolean
    val hasVision: Boolean

    suspend fun load(
        path: String,
        backend: Backend = Backend.AUTO,
        contextLen: Int = AegonEngine.DEFAULT_CONTEXT_LEN,
        speculative: Boolean = true,
        numThreads: Int = 0,
    ): Backend

    fun generate(
        prompt: String,
        maxTokens: Int = AegonEngine.DEFAULT_MAX_TOKENS,
        temperature: Float = AegonEngine.DEFAULT_TEMPERATURE,
        topP: Float = AegonEngine.DEFAULT_TOP_P,
        topK: Int = AegonEngine.DEFAULT_TOP_K,
        seed: Long = 0L,
        images: List<ImagePixels> = emptyList(),
    ): Flow<GenerationEvent>

    fun cancel()
    suspend fun reset()
    suspend fun tokenize(text: String, addBos: Boolean = false): IntArray
    suspend fun release()
}
