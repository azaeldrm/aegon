package dev.aegoninfer.aegon

internal data class NativeStats(
    val activeBackend: Int,
    val prefillTokens: Int,
    val prefillMs: Double,
    val decodeTokens: Int,
    val decodeMs: Double,
    val vtcmBytes: Long,
) {
    fun toPublic(): AegonStats = AegonStats(
        activeBackend = Backend.fromNativeCodeOrNull(activeBackend) ?: Backend.AUTO,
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
    val encoderBackend: Int,
) {
    fun toPublic(): AegonVisionStats = AegonVisionStats(
        images = images,
        imageTokens = imageTokens,
        encodeMs = encodeMs,
        loadMs = loadMs,
        encoderBackend = Backend.fromNativeCodeOrNull(encoderBackend) ?: Backend.CPU,
    )
}

internal interface AegonNativeBridge {
    fun getLastError(): String
    fun trimMemory(level: Int): Long
    fun createEngine(
        backend: Int,
        numThreads: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
    ): Long
    fun destroyEngine(enginePtr: Long)
    fun modelMaxContext(enginePtr: Long, modelPath: String): Int
    fun setMoeTopK(enginePtr: Long, topK: Int)
    fun loadModel(enginePtr: Long, modelPath: String): Long
    fun freeModel(modelPtr: Long)
    fun modelHasVision(modelPtr: Long): Boolean
    fun createSession(
        modelPtr: Long,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
    ): Long
    fun resetSession(sessionPtr: Long)
    fun destroySession(sessionPtr: Long)
    fun sessionMaxContext(sessionPtr: Long): Int
    fun setSampling(
        sessionPtr: Long,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
    )
    fun setDraftModel(sessionPtr: Long, draftDir: String?)
    fun setLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean)
    fun getLoops(sessionPtr: Long): IntArray
    fun tokenize(modelPtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray
    fun prefill(sessionPtr: Long, tokens: IntArray)
    fun prefillMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
    )
    fun decodeStep(sessionPtr: Long): Int
    fun generate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        maxNewTokens: Int,
        callback: RawTokenCallback?,
    ): Boolean
    fun generateMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
        maxNewTokens: Int,
        callback: RawTokenCallback?,
    ): Boolean
    fun cancelGeneration(sessionPtr: Long)
    fun getStats(sessionPtr: Long): NativeStats
    fun getSpecStats(sessionPtr: Long): NativeSpecStats
    fun getVisionStats(sessionPtr: Long): NativeVisionStats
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
    external fun nativeGetLastError(): String

    @JvmStatic
    external fun nativeTrimMemory(level: Int): Long

    @JvmStatic
    external fun nativeCreateEngine(
        backend: Int,
        numThreads: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
    ): Long

    @JvmStatic
    external fun nativeDestroyEngine(enginePtr: Long)

    @JvmStatic
    external fun nativeModelMaxContext(enginePtr: Long, modelPath: String): Int

    @JvmStatic
    external fun nativeSetMoeTopK(enginePtr: Long, topK: Int)

    @JvmStatic
    external fun nativeLoadModel(enginePtr: Long, modelPath: String): Long

    @JvmStatic
    external fun nativeFreeModel(modelPtr: Long)

    @JvmStatic
    external fun nativeModelHasVision(modelPtr: Long): Boolean

    @JvmStatic
    external fun nativeCreateSession(
        modelPtr: Long,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
    ): Long

    @JvmStatic
    external fun nativeResetSession(sessionPtr: Long)

    @JvmStatic
    external fun nativeDestroySession(sessionPtr: Long)

    @JvmStatic
    external fun nativeSessionMaxContext(sessionPtr: Long): Int

    @JvmStatic
    external fun nativeSetSampling(
        sessionPtr: Long,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
    )

    @JvmStatic
    external fun nativeSetDraftModel(sessionPtr: Long, draftDir: String?)

    @JvmStatic
    external fun nativeSetLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean)

    @JvmStatic
    external fun nativeGetLoops(sessionPtr: Long): IntArray

    @JvmStatic
    external fun nativeTokenize(modelPtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray

    @JvmStatic
    external fun nativePrefill(sessionPtr: Long, tokens: IntArray)

    @JvmStatic
    external fun nativePrefillMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
    )

    @JvmStatic
    external fun nativeDecodeStep(sessionPtr: Long): Int

    @JvmStatic
    external fun nativeGenerate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        maxNewTokens: Int,
        callback: RawTokenCallback?,
    ): Boolean

    @JvmStatic
    external fun nativeGenerateMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
        maxNewTokens: Int,
        callback: RawTokenCallback?,
    ): Boolean

    @JvmStatic
    external fun nativeCancelGeneration(sessionPtr: Long)

    @JvmStatic
    external fun nativeGetStats(sessionPtr: Long): NativeStats

    @JvmStatic
    external fun nativeGetSpecStats(sessionPtr: Long): NativeSpecStats

    @JvmStatic
    external fun nativeGetVisionStats(sessionPtr: Long): NativeVisionStats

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
    override fun getLastError(): String = AegonNative.nativeGetLastError()

    override fun trimMemory(level: Int): Long = AegonNative.nativeTrimMemory(level)

    override fun createEngine(
        backend: Int,
        numThreads: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
    ): Long = AegonNative.nativeCreateEngine(
        backend,
        numThreads,
        dspLibDir,
        vkCachePath,
        maxContextLen,
        speculativeMode,
    )

    override fun destroyEngine(enginePtr: Long) = AegonNative.nativeDestroyEngine(enginePtr)

    override fun modelMaxContext(enginePtr: Long, modelPath: String): Int =
        AegonNative.nativeModelMaxContext(enginePtr, modelPath)

    override fun setMoeTopK(enginePtr: Long, topK: Int) =
        AegonNative.nativeSetMoeTopK(enginePtr, topK)

    override fun loadModel(enginePtr: Long, modelPath: String): Long =
        AegonNative.nativeLoadModel(enginePtr, modelPath)

    override fun freeModel(modelPtr: Long) = AegonNative.nativeFreeModel(modelPtr)

    override fun modelHasVision(modelPtr: Long): Boolean = AegonNative.nativeModelHasVision(modelPtr)

    override fun createSession(
        modelPtr: Long,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
    ): Long = AegonNative.nativeCreateSession(
        modelPtr,
        maxContextLen,
        temperature,
        topP,
        topK,
        seed,
        speculativeMode,
    )

    override fun resetSession(sessionPtr: Long) = AegonNative.nativeResetSession(sessionPtr)

    override fun destroySession(sessionPtr: Long) = AegonNative.nativeDestroySession(sessionPtr)

    override fun sessionMaxContext(sessionPtr: Long): Int =
        AegonNative.nativeSessionMaxContext(sessionPtr)

    override fun setSampling(
        sessionPtr: Long,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
    ) = AegonNative.nativeSetSampling(sessionPtr, temperature, topP, topK, seed)

    override fun setDraftModel(sessionPtr: Long, draftDir: String?) =
        AegonNative.nativeSetDraftModel(sessionPtr, draftDir)

    override fun setLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean) =
        AegonNative.nativeSetLoops(sessionPtr, loops, shareAttentionCache)

    override fun getLoops(sessionPtr: Long): IntArray =
        AegonNative.nativeGetLoops(sessionPtr)

    override fun tokenize(modelPtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray =
        AegonNative.nativeTokenize(modelPtr, textUtf8, addBos)

    override fun prefill(sessionPtr: Long, tokens: IntArray) =
        AegonNative.nativePrefill(sessionPtr, tokens)

    override fun prefillMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
    ) = AegonNative.nativePrefillMultimodal(
        sessionPtr,
        promptUtf8,
        imagesRgb,
        widths,
        heights,
        strides,
        maxTokensPerImage,
    )

    override fun decodeStep(sessionPtr: Long): Int = AegonNative.nativeDecodeStep(sessionPtr)

    override fun generate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        maxNewTokens: Int,
        callback: RawTokenCallback?,
    ): Boolean = AegonNative.nativeGenerate(sessionPtr, promptUtf8, maxNewTokens, callback)

    override fun generateMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        strides: IntArray,
        maxTokensPerImage: IntArray,
        maxNewTokens: Int,
        callback: RawTokenCallback?,
    ): Boolean = AegonNative.nativeGenerateMultimodal(
        sessionPtr,
        promptUtf8,
        imagesRgb,
        widths,
        heights,
        strides,
        maxTokensPerImage,
        maxNewTokens,
        callback,
    )

    override fun cancelGeneration(sessionPtr: Long) = AegonNative.nativeCancelGeneration(sessionPtr)

    override fun getStats(sessionPtr: Long): NativeStats = AegonNative.nativeGetStats(sessionPtr)

    override fun getSpecStats(sessionPtr: Long): NativeSpecStats =
        AegonNative.nativeGetSpecStats(sessionPtr)

    override fun getVisionStats(sessionPtr: Long): NativeVisionStats =
        AegonNative.nativeGetVisionStats(sessionPtr)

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
