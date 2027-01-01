package dev.aegoninfer.aegon.flutter

import android.app.ActivityManager
import android.content.Context
import dev.aegoninfer.aegon.Aegon
import dev.aegoninfer.aegon.AegonCatalog
import dev.aegoninfer.aegon.AegonDownloadControl
import dev.aegoninfer.aegon.AegonDownloadProgressCallback
import dev.aegoninfer.aegon.AegonDownloadedModel
import dev.aegoninfer.aegon.AegonImage
import dev.aegoninfer.aegon.AegonLoops
import dev.aegoninfer.aegon.AegonModelSpec
import dev.aegoninfer.aegon.AegonModelStore
import dev.aegoninfer.aegon.AegonOptions
import dev.aegoninfer.aegon.AegonPackProfile
import dev.aegoninfer.aegon.AegonPackProgressCallback
import dev.aegoninfer.aegon.AegonPacker
import dev.aegoninfer.aegon.AegonSession
import dev.aegoninfer.aegon.AegonSessionOptions
import dev.aegoninfer.aegon.AegonSpecStats
import dev.aegoninfer.aegon.AegonStats
import dev.aegoninfer.aegon.AegonTrimLevel
import dev.aegoninfer.aegon.AegonVisionStats
import dev.aegoninfer.aegon.GenerateListener
import dev.aegoninfer.aegon.GenerateOptions
import dev.aegoninfer.aegon.GenerateResult
import dev.aegoninfer.aegon.HardwareListener
import dev.aegoninfer.aegon.LogListener
import dev.aegoninfer.aegon.ModelInfo
import dev.aegoninfer.aegon.Route
import java.io.File

internal interface EngineHandle {
    val model: ModelInfo

    val route: Route

    val isHardwareYielded: Boolean

    val hasVision: Boolean

    var hardwareListener: HardwareListener?

    fun generate(
        prompt: String,
        options: GenerateOptions,
        listener: GenerateListener?,
    ): GenerateResult

    fun cancel(job: Long)

    fun yieldHardware(timeoutMs: Int): Boolean

    fun resumeHardware()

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

    fun generate(
        prompt: String,
        options: GenerateOptions,
        listener: GenerateListener?,
    ): GenerateResult

    fun getStats(): AegonStats

    fun getSpecStats(): AegonSpecStats

    fun getVisionStats(): AegonVisionStats

    fun close()
}

internal interface AegonSdk {
    fun load(modelPath: String, options: AegonOptions): EngineHandle

    fun verifyModel(modelPath: String)

    fun isSupported(route: Route): Boolean

    fun setLogger(logger: LogListener?)

    fun modelMaxContext(route: Route, modelPath: String): Int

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
    override fun load(modelPath: String, options: AegonOptions): EngineHandle =
        RealEngineHandle(Aegon.load(context, File(modelPath), options))

    override fun verifyModel(modelPath: String) {
        Aegon.verifyModel(File(modelPath))
    }

    override fun isSupported(route: Route): Boolean = Aegon.isSupported(context, route)

    override fun setLogger(logger: LogListener?) {
        Aegon.setLogger(logger)
    }

    override fun modelMaxContext(route: Route, modelPath: String): Int =
        Aegon.modelMaxContext(route, File(modelPath))

    override fun trimMemory(level: AegonTrimLevel): Long = Aegon.trimMemory(level)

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

    override fun recommendedModel(): AegonModelSpec {
        val appContext = context.applicationContext ?: context
        val memoryInfo = ActivityManager.MemoryInfo()
        appContext.getSystemService(ActivityManager::class.java)?.getMemoryInfo(memoryInfo)
        return AegonCatalog.recommendedModel(
            totalRamBytes = memoryInfo.totalMem,
            hasHexagon = Aegon.isSupported(appContext, Route.NPU),
        )
    }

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
    private val delegate: Aegon,
) : EngineHandle {
    override val model: ModelInfo
        get() = delegate.model

    override val route: Route
        get() = delegate.route

    override val isHardwareYielded: Boolean
        get() = delegate.isHardwareYielded

    override val hasVision: Boolean
        get() = delegate.hasVision

    override var hardwareListener: HardwareListener?
        get() = delegate.hardwareListener
        set(value) {
            delegate.hardwareListener = value
        }

    override fun generate(
        prompt: String,
        options: GenerateOptions,
        listener: GenerateListener?,
    ): GenerateResult = delegate.generate(prompt, options, listener)

    override fun cancel(job: Long) = delegate.cancel(job)

    override fun yieldHardware(timeoutMs: Int): Boolean = delegate.yieldHardware(timeoutMs)

    override fun resumeHardware() = delegate.resumeHardware()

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
        options: GenerateOptions,
        listener: GenerateListener?,
    ): GenerateResult = delegate.generate(prompt, options, listener)

    override fun getStats(): AegonStats = delegate.getStats()

    override fun getSpecStats(): AegonSpecStats = delegate.getSpecStats()

    override fun getVisionStats(): AegonVisionStats = delegate.getVisionStats()

    override fun close() = delegate.close()
}
