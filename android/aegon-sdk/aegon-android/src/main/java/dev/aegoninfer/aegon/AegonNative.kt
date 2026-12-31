package dev.aegoninfer.aegon

internal data class NativeModelInfo(
    val id: String,
    val name: String,
    val family: String,
    val license: String,
    val memoryBytes: Long,
    val route: Int,
    val maxContextLen: Int,
    val vocabSize: Int,
    val hasVision: Boolean,
    val isMoE: Boolean,
    val maxLoops: Int,
    val vtcmBytes: Long,
) {
    fun toPublic(fallbackId: String, catalogMatch: AegonModelSpec?): ModelInfo {
        val resolvedId = id.ifBlank { catalogMatch?.id ?: fallbackId }
        val resolvedName = name.ifBlank { catalogMatch?.name ?: resolvedId }
        val resolvedFamily = family.ifBlank { catalogMatch?.family.orEmpty() }
        return ModelInfo(
            id = resolvedId,
            name = resolvedName,
            family = resolvedFamily,
            license = license,
            memoryBytes = memoryBytes,
            maxContextLen = if (maxContextLen > 0) maxContextLen else catalogMatch?.defaultMaxCtx ?: 0,
            vocabSize = vocabSize,
            hasVision = hasVision || (catalogMatch?.hasVision == true),
            isMoE = isMoE || (catalogMatch?.isMoE == true),
            maxLoops = if (maxLoops > 0) maxLoops else 1,
            vtcmBytes = vtcmBytes,
        )
    }
}

internal data class NativeResult(
    val job: Long,
    val route: Int,
    val fellBack: Boolean,
    val fallbackReason: Int,
    val hardwareWaitMs: Double,
    val firstOutputMs: Double,
    val totalMs: Double,
    val stopped: Boolean,
    val prefillTokens: Int,
    val prefillMs: Double,
    val decodeTokens: Int,
    val decodeMs: Double,
    val vtcmBytes: Long,
) {
    fun toPublic(forceStopped: Boolean = false): GenerateResult = GenerateResult(
        job = job,
        route = Route.fromNativeValueOrNull(route) ?: Route.CPU,
        fellBack = fellBack,
        fallbackReason = HardwareReason.fromNativeValueOrNull(fallbackReason),
        hardwareWaitMs = hardwareWaitMs,
        firstOutputMs = firstOutputMs,
        totalMs = totalMs,
        stopped = stopped || forceStopped,
        prefillTokens = prefillTokens,
        prefillMs = prefillMs,
        decodeTokens = decodeTokens,
        decodeMs = decodeMs,
        vtcmBytes = vtcmBytes,
    )
}

internal data class NativeStats(
    val route: Int,
    val prefillTokens: Int,
    val prefillMs: Double,
    val decodeTokens: Int,
    val decodeMs: Double,
    val vtcmBytes: Long,
) {
    fun toPublic(): AegonStats = AegonStats(
        route = Route.fromNativeValueOrNull(route) ?: Route.AUTO,
        prefillTokens = prefillTokens,
        prefillMs = prefillMs,
        decodeTokens = decodeTokens,
        decodeMs = decodeMs,
        vtcmBytes = vtcmBytes,
    )
}

internal data class NativeSpecStats(
    val ngramRounds: Long,
    val ngramDrafted: Long,
    val ngramAccepted: Long,
    val mtpRounds: Long,
    val mtpDrafted: Long,
    val mtpAccepted: Long,
    val plainSteps: Long,
    val draftMs: Double,
    val verifyMs: Double,
    val plainMs: Double,
) {
    fun toPublic(): AegonSpecStats = AegonSpecStats(
        ngramRounds = ngramRounds,
        ngramDrafted = ngramDrafted,
        ngramAccepted = ngramAccepted,
        mtpRounds = mtpRounds,
        mtpDrafted = mtpDrafted,
        mtpAccepted = mtpAccepted,
        plainSteps = plainSteps,
        draftMs = draftMs,
        verifyMs = verifyMs,
        plainMs = plainMs,
    )
}

internal data class NativeVisionStats(
    val images: Int,
    val imageTokens: Int,
    val encodeMs: Double,
    val loadMs: Double,
    val encoderRoute: Int,
) {
    fun toPublic(): AegonVisionStats = AegonVisionStats(
        images = images,
        imageTokens = imageTokens,
        encodeMs = encodeMs,
        loadMs = loadMs,
        encoderRoute = Route.fromNativeValueOrNull(encoderRoute) ?: Route.CPU,
    )
}

internal interface AegonNativeBridge {
    fun abiVersion(): Int
    fun statusName(status: Int): String
    fun setLogger(callback: RawLogCallback?)
    fun verifyModel(modelPath: String)
    fun load(
        modelPath: String,
        route: Int,
        threads: Int,
        lowPriority: Boolean,
        npuWaitMs: Int,
        skipRoutes: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
        moeTopK: Int,
    ): Long
    fun unload(enginePtr: Long)
    fun getModelInfo(enginePtr: Long): NativeModelInfo
    fun getRoute(enginePtr: Long): Int
    fun isYielded(enginePtr: Long): Boolean
    fun generate(
        enginePtr: Long,
        promptUtf8: ByteArray,
        job: Long,
        maxNewTokens: Int,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
        callback: RawTokenCallback?,
    ): NativeResult
    fun cancel(enginePtr: Long, job: Long)
    fun yieldHardware(enginePtr: Long, timeoutMs: Int): Boolean
    fun resumeHardware(enginePtr: Long)
    fun setHardwareListener(enginePtr: Long, callback: RawHardwareCallback?)
    fun modelHasVision(enginePtr: Long): Boolean
    fun modelMaxContext(route: Int, modelPath: String): Int
    fun tokenize(enginePtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray
    fun trimMemory(level: Int): Long
    fun sessionCreate(
        enginePtr: Long,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
    ): Long
    fun sessionDestroy(sessionPtr: Long)
    fun sessionReset(sessionPtr: Long)
    fun sessionMaxContext(sessionPtr: Long): Int
    fun sessionSetSampling(
        sessionPtr: Long,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
    )
    fun sessionPrefill(sessionPtr: Long, tokens: IntArray)
    fun sessionPrefillMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
    )
    fun sessionDecodeStep(sessionPtr: Long): Int
    fun sessionGenerate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        job: Long,
        maxNewTokens: Int,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
        callback: RawTokenCallback?,
    ): NativeResult
    fun sessionGetStats(sessionPtr: Long): NativeStats
    fun sessionSetDraftModel(sessionPtr: Long, draftDir: String?)
    fun sessionGetSpecStats(sessionPtr: Long): NativeSpecStats
    fun sessionGetVisionStats(sessionPtr: Long): NativeVisionStats
    fun sessionSetLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean)
    fun sessionGetLoops(sessionPtr: Long): IntArray
    fun packFile(
        inputPath: String,
        outputPath: String,
        profile: Int,
        callback: AegonPackProgressCallback?,
    )
    fun packFileWithVision(
        inputPath: String,
        visionPath: String?,
        outputPath: String,
        profile: Int,
        callback: AegonPackProgressCallback?,
    )
}

internal object AegonNative {
    init {
        System.loadLibrary("aegon")
        System.loadLibrary("aegon_jni")
    }

    @JvmStatic
    external fun nativeAbiVersion(): Int

    @JvmStatic
    external fun nativeStatusName(status: Int): String

    @JvmStatic
    external fun nativeLogSet(callback: RawLogCallback?)

    @JvmStatic
    external fun nativeVerifyModel(modelPath: String)

    @JvmStatic
    external fun nativeLoad(
        modelPath: String,
        route: Int,
        threads: Int,
        lowPriority: Boolean,
        npuWaitMs: Int,
        skipRoutes: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
        moeTopK: Int,
    ): Long

    @JvmStatic
    external fun nativeUnload(enginePtr: Long)

    @JvmStatic
    external fun nativeGetModelInfo(enginePtr: Long): NativeModelInfo

    @JvmStatic
    external fun nativeGetRoute(enginePtr: Long): Int

    @JvmStatic
    external fun nativeIsYielded(enginePtr: Long): Boolean

    @JvmStatic
    external fun nativeGenerate(
        enginePtr: Long,
        promptUtf8: ByteArray,
        job: Long,
        maxNewTokens: Int,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
        callback: RawTokenCallback?,
    ): NativeResult

    @JvmStatic
    external fun nativeCancel(enginePtr: Long, job: Long)

    @JvmStatic
    external fun nativeYield(enginePtr: Long, timeoutMs: Int): Boolean

    @JvmStatic
    external fun nativeResume(enginePtr: Long)

    @JvmStatic
    external fun nativeSetHardwareListener(enginePtr: Long, callback: RawHardwareCallback?)

    @JvmStatic
    external fun nativeModelHasVision(enginePtr: Long): Boolean

    @JvmStatic
    external fun nativeModelMaxContext(route: Int, modelPath: String): Int

    @JvmStatic
    external fun nativeTokenize(enginePtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray

    @JvmStatic
    external fun nativeTrimMemory(level: Int): Long

    @JvmStatic
    external fun nativeSessionCreate(
        enginePtr: Long,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
    ): Long

    @JvmStatic
    external fun nativeSessionDestroy(sessionPtr: Long)

    @JvmStatic
    external fun nativeSessionReset(sessionPtr: Long)

    @JvmStatic
    external fun nativeSessionMaxContext(sessionPtr: Long): Int

    @JvmStatic
    external fun nativeSessionSetSampling(
        sessionPtr: Long,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
    )

    @JvmStatic
    external fun nativeSessionPrefill(sessionPtr: Long, tokens: IntArray)

    @JvmStatic
    external fun nativeSessionPrefillMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
    )

    @JvmStatic
    external fun nativeSessionDecodeStep(sessionPtr: Long): Int

    @JvmStatic
    external fun nativeSessionGenerate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        job: Long,
        maxNewTokens: Int,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
        callback: RawTokenCallback?,
    ): NativeResult

    @JvmStatic
    external fun nativeSessionGetStats(sessionPtr: Long): NativeStats

    @JvmStatic
    external fun nativeSessionSetDraftModel(sessionPtr: Long, draftDir: String?)

    @JvmStatic
    external fun nativeSessionGetSpecStats(sessionPtr: Long): NativeSpecStats

    @JvmStatic
    external fun nativeSessionGetVisionStats(sessionPtr: Long): NativeVisionStats

    @JvmStatic
    external fun nativeSessionSetLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean)

    @JvmStatic
    external fun nativeSessionGetLoops(sessionPtr: Long): IntArray

    @JvmStatic
    external fun nativePackFile(
        inputPath: String,
        outputPath: String,
        profile: Int,
        callback: AegonPackProgressCallback?,
    )

    @JvmStatic
    external fun nativePackFileWithVision(
        inputPath: String,
        visionPath: String?,
        outputPath: String,
        profile: Int,
        callback: AegonPackProgressCallback?,
    )
}

internal object JniAegonNativeBridge : AegonNativeBridge {
    override fun abiVersion(): Int = AegonNative.nativeAbiVersion()

    override fun statusName(status: Int): String = AegonNative.nativeStatusName(status)

    override fun setLogger(callback: RawLogCallback?) = AegonNative.nativeLogSet(callback)

    override fun verifyModel(modelPath: String) = AegonNative.nativeVerifyModel(modelPath)

    override fun load(
        modelPath: String,
        route: Int,
        threads: Int,
        lowPriority: Boolean,
        npuWaitMs: Int,
        skipRoutes: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
        moeTopK: Int,
    ): Long = AegonNative.nativeLoad(
        modelPath,
        route,
        threads,
        lowPriority,
        npuWaitMs,
        skipRoutes,
        dspLibDir,
        vkCachePath,
        maxContextLen,
        speculativeMode,
        moeTopK,
    )

    override fun unload(enginePtr: Long) = AegonNative.nativeUnload(enginePtr)

    override fun getModelInfo(enginePtr: Long): NativeModelInfo =
        AegonNative.nativeGetModelInfo(enginePtr)

    override fun getRoute(enginePtr: Long): Int = AegonNative.nativeGetRoute(enginePtr)

    override fun isYielded(enginePtr: Long): Boolean = AegonNative.nativeIsYielded(enginePtr)

    override fun generate(
        enginePtr: Long,
        promptUtf8: ByteArray,
        job: Long,
        maxNewTokens: Int,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
        callback: RawTokenCallback?,
    ): NativeResult = AegonNative.nativeGenerate(
        enginePtr,
        promptUtf8,
        job,
        maxNewTokens,
        maxContextLen,
        temperature,
        topP,
        topK,
        seed,
        speculativeMode,
        imagesRgb,
        widths,
        heights,
        strides,
        maxTokensPerImage,
        callback,
    )

    override fun cancel(enginePtr: Long, job: Long) = AegonNative.nativeCancel(enginePtr, job)

    override fun yieldHardware(enginePtr: Long, timeoutMs: Int): Boolean =
        AegonNative.nativeYield(enginePtr, timeoutMs)

    override fun resumeHardware(enginePtr: Long) = AegonNative.nativeResume(enginePtr)

    override fun setHardwareListener(enginePtr: Long, callback: RawHardwareCallback?) =
        AegonNative.nativeSetHardwareListener(enginePtr, callback)

    override fun modelHasVision(enginePtr: Long): Boolean = AegonNative.nativeModelHasVision(enginePtr)

    override fun modelMaxContext(route: Int, modelPath: String): Int =
        AegonNative.nativeModelMaxContext(route, modelPath)

    override fun tokenize(enginePtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray =
        AegonNative.nativeTokenize(enginePtr, textUtf8, addBos)

    override fun trimMemory(level: Int): Long = AegonNative.nativeTrimMemory(level)

    override fun sessionCreate(
        enginePtr: Long,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
    ): Long = AegonNative.nativeSessionCreate(
        enginePtr,
        maxContextLen,
        temperature,
        topP,
        topK,
        seed,
        speculativeMode,
    )

    override fun sessionDestroy(sessionPtr: Long) = AegonNative.nativeSessionDestroy(sessionPtr)

    override fun sessionReset(sessionPtr: Long) = AegonNative.nativeSessionReset(sessionPtr)

    override fun sessionMaxContext(sessionPtr: Long): Int =
        AegonNative.nativeSessionMaxContext(sessionPtr)

    override fun sessionSetSampling(
        sessionPtr: Long,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
    ) = AegonNative.nativeSessionSetSampling(sessionPtr, temperature, topP, topK, seed)

    override fun sessionPrefill(sessionPtr: Long, tokens: IntArray) =
        AegonNative.nativeSessionPrefill(sessionPtr, tokens)

    override fun sessionPrefillMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
    ) = AegonNative.nativeSessionPrefillMultimodal(
        sessionPtr,
        promptUtf8,
        imagesRgb,
        widths,
        heights,
        strides,
        maxTokensPerImage,
    )

    override fun sessionDecodeStep(sessionPtr: Long): Int = AegonNative.nativeSessionDecodeStep(sessionPtr)

    override fun sessionGenerate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        job: Long,
        maxNewTokens: Int,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
        callback: RawTokenCallback?,
    ): NativeResult = AegonNative.nativeSessionGenerate(
        sessionPtr,
        promptUtf8,
        job,
        maxNewTokens,
        maxContextLen,
        temperature,
        topP,
        topK,
        seed,
        speculativeMode,
        imagesRgb,
        widths,
        heights,
        strides,
        maxTokensPerImage,
        callback,
    )

    override fun sessionGetStats(sessionPtr: Long): NativeStats =
        AegonNative.nativeSessionGetStats(sessionPtr)

    override fun sessionSetDraftModel(sessionPtr: Long, draftDir: String?) =
        AegonNative.nativeSessionSetDraftModel(sessionPtr, draftDir)

    override fun sessionGetSpecStats(sessionPtr: Long): NativeSpecStats =
        AegonNative.nativeSessionGetSpecStats(sessionPtr)

    override fun sessionGetVisionStats(sessionPtr: Long): NativeVisionStats =
        AegonNative.nativeSessionGetVisionStats(sessionPtr)

    override fun sessionSetLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean) =
        AegonNative.nativeSessionSetLoops(sessionPtr, loops, shareAttentionCache)

    override fun sessionGetLoops(sessionPtr: Long): IntArray =
        AegonNative.nativeSessionGetLoops(sessionPtr)

    override fun packFile(
        inputPath: String,
        outputPath: String,
        profile: Int,
        callback: AegonPackProgressCallback?,
    ) = AegonNative.nativePackFile(inputPath, outputPath, profile, callback)

    override fun packFileWithVision(
        inputPath: String,
        visionPath: String?,
        outputPath: String,
        profile: Int,
        callback: AegonPackProgressCallback?,
    ) = AegonNative.nativePackFileWithVision(inputPath, visionPath, outputPath, profile, callback)
}
