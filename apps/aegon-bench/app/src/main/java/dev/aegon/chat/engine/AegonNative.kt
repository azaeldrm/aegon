package dev.aegon.chat.engine

class AegonNativeException(
    val statusCode: Int,
    message: String,
) : RuntimeException(message)

data class NativeStats(
    val activeBackend: Int,
    val prefillTokens: Int,
    val prefillMs: Double,
    val decodeTokens: Int,
    val decodeMs: Double,
    val vtcmBytes: Long,
)

data class NativeVisionStats(
    val images: Int,
    val imageTokens: Int,
    val encodeMs: Double,
    val encoderBackend: Int,
)

fun interface TokenCallback {
    fun onToken(tokenId: Int, piece: String): Boolean
}

fun interface PackProgressListener {
    fun onProgress(fraction: Float, stage: String): Boolean
}

object AegonNativeLoadState {
    @Volatile
    var isLoaded: Boolean = false
        internal set

    fun trimMemoryIfLoaded(level: Int): Long {
        if (!isLoaded) return 0L
        return AegonNative.nativeTrimMemory(level)
    }
}

object AegonNative {
    const val BACKEND_AUTO = 0
    const val BACKEND_CPU = 1
    const val BACKEND_HEXAGON = 2
    const val BACKEND_VULKAN = 3
    const val BACKEND_HYBRID = 4

    const val STATUS_OK = 0
    const val STATUS_ERR_INVALID_ARG = -1
    const val STATUS_ERR_IO = -2
    const val STATUS_ERR_FORMAT = -3
    const val STATUS_ERR_BACKEND = -4
    const val STATUS_ERR_OOM = -5
    const val STATUS_ERR_CONTEXT_FULL = -6
    const val STATUS_ERR_CANCELLED = -7

    const val PACK_PROFILE_Q4 = 0
    const val PACK_PROFILE_Q3_M = 1
    const val PACK_PROFILE_Q3_S = 2

    const val SPECULATIVE_DEFAULT = 0
    const val SPECULATIVE_ON = 1
    const val SPECULATIVE_OFF = 2

    const val IMAGE_MARKER = "<__aegon_image__>"

    const val TRIM_LEVEL_MODERATE = 10
    const val TRIM_LEVEL_UI_HIDDEN = 20
    const val TRIM_LEVEL_BACKGROUND = 40
    const val TRIM_LEVEL_COMPLETE = 80

    init {
        System.loadLibrary("aegon")
        System.loadLibrary("aegon_jni")
        AegonNativeLoadState.isLoaded = true
    }

    @JvmStatic
    external fun nativeTrimMemory(level: Int): Long

    @JvmStatic
    external fun nativeGetLastError(): String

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
    external fun nativeLoadModel(
        enginePtr: Long,
        modelPath: String,
    ): Long

    @JvmStatic
    external fun nativeFreeModel(modelPtr: Long)

    @JvmStatic
    external fun nativeModelHasVision(modelPtr: Long): Boolean

    @JvmStatic
    external fun nativeModelMaxContext(
        enginePtr: Long,
        modelPath: String,
    ): Int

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
    external fun nativeSetSampling(
        sessionPtr: Long,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
    )

    @JvmStatic
    external fun nativeResetSession(sessionPtr: Long)

    @JvmStatic
    external fun nativeDestroySession(sessionPtr: Long)

    @JvmStatic
    external fun nativeSessionMaxContext(sessionPtr: Long): Int

    @JvmStatic
    external fun nativeSetDraftModel(
        sessionPtr: Long,
        draftDir: String,
    ): Int

    @JvmStatic
    external fun nativeTokenize(
        modelPtr: Long,
        textUtf8: ByteArray,
        addBos: Boolean,
    ): IntArray

    @JvmStatic
    external fun nativePrefill(
        sessionPtr: Long,
        tokens: IntArray,
    )

    @JvmStatic
    external fun nativeDecodeStep(sessionPtr: Long): Int

    @JvmStatic
    external fun nativeGenerate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        maxNewTokens: Int,
        callback: TokenCallback?,
    ): Boolean

    @JvmStatic
    external fun nativeGenerateMultimodal(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        imagesRgb: Array<ByteArray>,
        widths: IntArray,
        heights: IntArray,
        maxTokensPerImage: IntArray,
        maxNewTokens: Int,
        callback: TokenCallback?,
    ): Boolean

    @JvmStatic
    external fun nativeCancelGeneration(sessionPtr: Long)

    @JvmStatic
    external fun nativeGetStats(sessionPtr: Long): NativeStats

    @JvmStatic
    external fun nativeGetVisionStats(sessionPtr: Long): NativeVisionStats

    @JvmStatic
    external fun nativePackFile(
        inputPath: String,
        outputPath: String,
        profile: Int,
        listener: PackProgressListener?,
    ): Int

    @JvmStatic
    external fun nativePackFileWithVision(
        inputPath: String,
        visionPath: String?,
        outputPath: String,
        profile: Int,
        listener: PackProgressListener?,
    ): Int

    fun packFile(
        input: String,
        output: String,
        profile: PackProfile,
        listener: PackProgressListener? = null,
        visionInput: String? = null,
    ): Boolean {
        val status = if (visionInput == null) {
            nativePackFile(
                inputPath = input,
                outputPath = output,
                profile = profile.nativeCode,
                listener = listener,
            )
        } else {
            nativePackFileWithVision(
                inputPath = input,
                visionPath = visionInput,
                outputPath = output,
                profile = profile.nativeCode,
                listener = listener,
            )
        }
        return status == STATUS_OK
    }
}
