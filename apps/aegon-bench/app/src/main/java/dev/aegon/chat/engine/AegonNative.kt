package dev.aegon.chat.engine

/**
 * Exception thrown from `aegon_jni.cpp` carrying the native `aegon_status_t` code
 * and the diagnostic message returned by `aegon_last_error()`.
 */
class AegonNativeException(
    val statusCode: Int,
    message: String,
) : RuntimeException(message)

/**
 * Snapshot of `aegon_stats_t` constructed directly by `nativeGetStats` in JNI.
 * Constructor signature MUST stay `(IIDIDJ)V` to match `aegon_jni.cpp`.
 */
data class NativeStats(
    val activeBackend: Int,
    val prefillTokens: Int,
    val prefillMs: Double,
    val decodeTokens: Int,
    val decodeMs: Double,
    val vtcmBytes: Long,
)

/**
 * Snapshot of `aegon_vision_stats_t` constructed directly by `nativeGetVisionStats` in JNI.
 * Constructor signature MUST stay `(IIDI)V` to match `aegon_jni.cpp`.
 */
data class NativeVisionStats(
    val images: Int,
    val imageTokens: Int,
    val encodeMs: Double,
    val encoderBackend: Int,
)

/**
 * Streaming token callback invoked from `aegon_generate` via `aegon_jni.cpp`.
 * Method signature MUST stay `onToken(ILjava/lang/String;)Z` to match `aegon_jni.cpp`.
 * Return `true` to stop generation early, `false` to continue.
 */
fun interface TokenCallback {
    fun onToken(tokenId: Int, piece: String): Boolean
}

/**
 * Progress callback invoked from `aegon_pack_file` via `aegon_jni.cpp`.
 * Method signature MUST stay `onProgress(FLjava/lang/String;)Z` to match `aegon_jni.cpp`.
 * Return `true` to cancel packing early, `false` to continue.
 */
fun interface PackProgressListener {
    fun onProgress(fraction: Float, stage: String): Boolean
}

/**
 * Tracks whether [AegonNative] has loaded `libaegon.so` so lifecycle callbacks like
 * `Application.onTrimMemory` can skip triggering `dlopen` when no model has been loaded yet.
 */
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
        // Load libaegon.so first so its C ABI symbols are resolved before libaegon_jni.so loads.
        System.loadLibrary("aegon")
        System.loadLibrary("aegon_jni")
        AegonNativeLoadState.isLoaded = true
    }

    /**
     * Releases reclaimable T2 MoE expert RAM chunks across active native sessions.
     * Levels >= [TRIM_LEVEL_BACKGROUND] (40) drop all T2 chunks immediately.
     * Returns total bytes freed.
     */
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

    /**
     * Attaches a draft model directory to [sessionPtr] via `aegon_session_set_draft_model`.
     * Must be called before prefill or after [nativeResetSession].
     * Returns the native `aegon_status_t` code (e.g. [STATUS_OK]) without throwing.
     */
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

    /**
     * Runs `aegon_generate` synchronously on the calling thread.
     * Returns `true` if generation stopped early due to cancellation, `false` otherwise.
     */
    @JvmStatic
    external fun nativeGenerate(
        sessionPtr: Long,
        promptUtf8: ByteArray,
        maxNewTokens: Int,
        callback: TokenCallback?,
    ): Boolean

    /**
     * Runs `aegon_generate_multimodal` synchronously on the calling thread.
     * Each entry in [imagesRgb] must be `widths[i] * heights[i] * 3` RGB bytes.
     * Returns `true` if generation stopped early due to cancellation, `false` otherwise.
     */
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

    /**
     * Thread-safe cooperative cancellation signal checked atomically inside the native token callback.
     */
    @JvmStatic
    external fun nativeCancelGeneration(sessionPtr: Long)

    @JvmStatic
    external fun nativeGetStats(sessionPtr: Long): NativeStats

    @JvmStatic
    external fun nativeGetVisionStats(sessionPtr: Long): NativeVisionStats

    /**
     * Runs `aegon_pack_file` synchronously on the calling thread.
     * Returns [STATUS_OK] on completion or [STATUS_ERR_CANCELLED] if cancelled by [listener].
     * Throws [AegonNativeException] on any other error.
     */
    @JvmStatic
    external fun nativePackFile(
        inputPath: String,
        outputPath: String,
        profile: Int,
        listener: PackProgressListener?,
    ): Int

    /**
     * Runs `aegon_pack_file_with_vision` synchronously on the calling thread.
     * [visionPath] may be null for a text-only archive.
     * Returns [STATUS_OK] on completion or [STATUS_ERR_CANCELLED] if cancelled by [listener].
     * Throws [AegonNativeException] on any other error.
     */
    @JvmStatic
    external fun nativePackFileWithVision(
        inputPath: String,
        visionPath: String?,
        outputPath: String,
        profile: Int,
        listener: PackProgressListener?,
    ): Int

    /**
     * Convenience Kotlin wrapper around [nativePackFile] and [nativePackFileWithVision].
     * Returns `true` if packing completed, `false` if cancelled via [listener].
     */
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
