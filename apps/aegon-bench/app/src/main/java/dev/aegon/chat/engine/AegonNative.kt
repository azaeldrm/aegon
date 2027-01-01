package dev.aegon.chat.engine

class AegonNativeException(
  val statusCode: Int,
  message: String,
) : RuntimeException(message)

data class NativeModelInfo(
  val id: String,
  val name: String,
  val family: String,
  val license: String,
  val memoryBytes: Long,
  val route: Int,
  val maxContextLen: Int,
  val vocabSize: Int,
  val hasVision: Boolean,
  val isMoe: Boolean,
  val maxLoops: Int,
  val vtcmBytes: Long,
)

data class NativeStats(
  val activeBackend: Int,
  val prefillTokens: Int,
  val prefillMs: Double,
  val decodeTokens: Int,
  val decodeMs: Double,
  val vtcmBytes: Long,
)

data class NativeSpecStats(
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
  const val ROUTE_AUTO = 0
  const val ROUTE_NPU = 1
  const val ROUTE_GPU = 2
  const val ROUTE_CPU = 3

  const val STATUS_OK = 0
  const val STATUS_ERR_INVALID_USE = 1
  const val STATUS_ERR_OUT_OF_MEMORY = 2
  const val STATUS_ERR_MODEL_INVALID = 3
  const val STATUS_ERR_HARDWARE_FAILED = 4
  const val STATUS_ERR_NPU_BUSY = 5
  const val STATUS_ERR_ENGINE_BUSY = 6
  const val STATUS_ERR_CANCELLED = 7
  const val STATUS_ERR_TIMEOUT = 8
  const val STATUS_ERR_INPUT = 9
  const val STATUS_ERR_INPUT_TOO_LONG = 10
  const val STATUS_ERR_PERMISSION = 11
  const val STATUS_ERR_INTERNAL = 12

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
  external fun nativeAbiVersion(): Int

  @JvmStatic
  external fun nativeStatusName(status: Int): String

  @JvmStatic
  external fun nativeTrimMemory(level: Int): Long

  @JvmStatic
  external fun nativeGetLastError(): String

  @JvmStatic
  external fun nativeVerifyModel(modelPath: String): Int

  @JvmStatic
  external fun nativeLoad(
    modelPath: String,
    route: Int,
    numThreads: Int,
    dspLibDir: String?,
    vkCachePath: String?,
    maxContextLen: Int,
    speculativeMode: Int,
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
  external fun nativeYield(
    enginePtr: Long,
    timeoutMs: Int,
  ): Int

  @JvmStatic
  external fun nativeResume(enginePtr: Long): Int

  @JvmStatic
  external fun nativeCancel(
    enginePtr: Long,
    job: Long,
  )

  @JvmStatic
  external fun nativeModelHasVision(enginePtr: Long): Boolean

  @JvmStatic
  external fun nativeModelMaxContext(
    route: Int,
    modelPath: String,
  ): Int

  @JvmStatic
  external fun nativeCreateSession(
    enginePtr: Long,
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
  external fun nativeSetLoops(
    sessionPtr: Long,
    loops: Int,
    shareAttentionCache: Boolean,
  )

  @JvmStatic
  external fun nativeGetLoops(sessionPtr: Long): IntArray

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
    enginePtr: Long,
    textUtf8: ByteArray,
    addBos: Boolean,
  ): IntArray

  @JvmStatic
  external fun nativePrefill(
    sessionPtr: Long,
    tokens: IntArray,
  )

  @JvmStatic
  external fun nativePrefillMultimodal(
    sessionPtr: Long,
    promptUtf8: ByteArray,
    imagesRgb: Array<ByteArray>,
    widths: IntArray,
    heights: IntArray,
    maxTokensPerImage: IntArray,
  )

  @JvmStatic
  external fun nativeDecodeStep(sessionPtr: Long): Int

  @JvmStatic
  external fun nativeGenerate(
    enginePtr: Long,
    sessionPtr: Long,
    promptUtf8: ByteArray,
    maxNewTokens: Int,
    callback: TokenCallback?,
  ): Boolean

  @JvmStatic
  external fun nativeGenerateMultimodal(
    enginePtr: Long,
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
