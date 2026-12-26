package dev.aegoninfer.aegon.flutter

import android.content.Context
import dev.aegoninfer.aegon.AegonDownloadControl
import dev.aegoninfer.aegon.AegonDownloadProgressCallback
import dev.aegoninfer.aegon.AegonDownloadedModel
import dev.aegoninfer.aegon.AegonEngine
import dev.aegoninfer.aegon.AegonEngineOptions
import dev.aegoninfer.aegon.AegonImage
import dev.aegoninfer.aegon.AegonLoops
import dev.aegoninfer.aegon.AegonModel
import dev.aegoninfer.aegon.AegonModelSpec
import dev.aegoninfer.aegon.AegonModelStore
import dev.aegoninfer.aegon.AegonPackProfile
import dev.aegoninfer.aegon.AegonPackProgressCallback
import dev.aegoninfer.aegon.AegonPacker
import dev.aegoninfer.aegon.AegonSession
import dev.aegoninfer.aegon.AegonSessionOptions
import dev.aegoninfer.aegon.AegonSpecStats
import dev.aegoninfer.aegon.AegonStats
import dev.aegoninfer.aegon.AegonTokenCallback
import dev.aegoninfer.aegon.AegonTrimLevel
import dev.aegoninfer.aegon.AegonVisionStats
import java.io.File

internal interface EngineHandle {
    fun modelMaxContext(modelPath: String): Int

    fun setMoeTopK(topK: Int)

    fun loadModel(path: String): ModelHandle

    fun close()
}

internal interface ModelHandle {
    val hasVision: Boolean

    fun tokenize(text: String, addBos: Boolean): IntArray

    fun createSession(options: AegonSessionOptions): SessionHandle

    fun close()
}

internal interface SessionHandle {
    fun reset()

    fun maxContext(): Int

    fun setSampling(temperature: Float, topP: Float, topK: Int, seed: Long)

    fun setDraftModel(draftModelDir: String?)

    fun setLoops(loops: Int, shareAttentionCache: Boolean)

    fun getLoops(): AegonLoops

    fun prefill(tokens: IntArray)

    fun prefillMultimodal(prompt: String, images: List<AegonImage>)

    fun decodeStep(): Int

    fun generate(prompt: String, maxNewTokens: Int, callback: AegonTokenCallback): Boolean

    fun generateWithImages(
        prompt: String,
        images: List<AegonImage>,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ): Boolean

    fun cancel()

    fun getStats(): AegonStats

    fun getSpecStats(): AegonSpecStats

    fun getVisionStats(): AegonVisionStats

    fun close()
}

internal interface AegonSdk {
    fun createEngine(options: AegonEngineOptions): EngineHandle

    fun trimMemory(level: AegonTrimLevel): Long

    fun packFile(
        inputPath: String,
        outputPath: String,
        profile: AegonPackProfile,
        visionGgufPath: String?,
        onProgress: AegonPackProgressCallback?,
    )

    fun recommendedModel(): AegonModelSpec

    fun downloadModel(
        spec: AegonModelSpec,
        includeDrafter: Boolean,
        wifiOnly: Boolean,
        modelDir: String?,
        control: AegonDownloadControl,
        onProgress: AegonDownloadProgressCallback?,
    ): AegonDownloadedModel

    fun isModelDownloaded(
        spec: AegonModelSpec,
        includeDrafter: Boolean,
        modelDir: String?,
    ): Boolean

    fun deleteDownloadedModel(
        spec: AegonModelSpec,
        modelDir: String?,
    ): Boolean
}

internal fun interface ImageUriDecoder {
    fun decodeUri(uri: String, maxTokens: Int): AegonImage
}

internal fun interface EventDispatcher {
    fun emit(method: String, arguments: Map<String, Any?>)
}

internal class RealAegonSdk(
    private val context: Context,
) : AegonSdk {
    override fun createEngine(options: AegonEngineOptions): EngineHandle =
        RealEngineHandle(AegonEngine.create(context, options))

    override fun trimMemory(level: AegonTrimLevel): Long = AegonEngine.trimMemory(level)

    override fun packFile(
        inputPath: String,
        outputPath: String,
        profile: AegonPackProfile,
        visionGgufPath: String?,
        onProgress: AegonPackProgressCallback?,
    ) {
        AegonPacker.packFile(
            inputPath = inputPath,
            outputPath = outputPath,
            profile = profile,
            visionGgufPath = visionGgufPath,
            onProgress = onProgress,
        )
    }

    override fun recommendedModel(): AegonModelSpec = AegonEngine.recommendedModel(context)

    override fun downloadModel(
        spec: AegonModelSpec,
        includeDrafter: Boolean,
        wifiOnly: Boolean,
        modelDir: String?,
        control: AegonDownloadControl,
        onProgress: AegonDownloadProgressCallback?,
    ): AegonDownloadedModel = modelStore(modelDir).download(
        spec = spec,
        includeDrafter = includeDrafter,
        wifiOnly = wifiOnly,
        control = control,
        onProgress = onProgress,
    )

    override fun isModelDownloaded(
        spec: AegonModelSpec,
        includeDrafter: Boolean,
        modelDir: String?,
    ): Boolean = modelStore(modelDir).isDownloaded(spec = spec, includeDrafter = includeDrafter)

    override fun deleteDownloadedModel(
        spec: AegonModelSpec,
        modelDir: String?,
    ): Boolean = modelStore(modelDir).delete(spec)

    private fun modelStore(modelDir: String?): AegonModelStore =
        if (modelDir != null) AegonModelStore(context, File(modelDir)) else AegonModelStore(context)
}

private class RealEngineHandle(
    private val delegate: AegonEngine,
) : EngineHandle {
    override fun modelMaxContext(modelPath: String): Int = delegate.modelMaxContext(modelPath)

    override fun setMoeTopK(topK: Int) = delegate.setMoeTopK(topK)

    override fun loadModel(path: String): ModelHandle =
        RealModelHandle(delegate.loadModel(path))

    override fun close() = delegate.close()
}

private class RealModelHandle(
    private val delegate: AegonModel,
) : ModelHandle {
    override val hasVision: Boolean
        get() = delegate.hasVision

    override fun tokenize(text: String, addBos: Boolean): IntArray =
        delegate.tokenize(text, addBos)

    override fun createSession(options: AegonSessionOptions): SessionHandle =
        RealSessionHandle(delegate.createSession(options))

    override fun close() = delegate.close()
}

private class RealSessionHandle(
    private val delegate: AegonSession,
) : SessionHandle {
    override fun reset() = delegate.reset()

    override fun maxContext(): Int = delegate.maxContext()

    override fun setSampling(temperature: Float, topP: Float, topK: Int, seed: Long) =
        delegate.setSampling(temperature, topP, topK, seed)

    override fun setDraftModel(draftModelDir: String?) = delegate.setDraftModel(draftModelDir)

    override fun setLoops(loops: Int, shareAttentionCache: Boolean) =
        delegate.setLoops(loops, shareAttentionCache)

    override fun getLoops(): AegonLoops = delegate.getLoops()

    override fun prefill(tokens: IntArray) = delegate.prefill(tokens)

    override fun prefillMultimodal(prompt: String, images: List<AegonImage>) =
        delegate.prefillMultimodal(prompt, images)

    override fun decodeStep(): Int = delegate.decodeStep()

    override fun generate(
        prompt: String,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ): Boolean = delegate.generate(prompt, maxNewTokens, callback)

    override fun generateWithImages(
        prompt: String,
        images: List<AegonImage>,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ): Boolean = delegate.generateWithImages(prompt, images, maxNewTokens, callback)

    override fun cancel() = delegate.cancel()

    override fun getStats(): AegonStats = delegate.getStats()

    override fun getSpecStats(): AegonSpecStats = delegate.getSpecStats()

    override fun getVisionStats(): AegonVisionStats = delegate.getVisionStats()

    override fun close() = delegate.close()
}
