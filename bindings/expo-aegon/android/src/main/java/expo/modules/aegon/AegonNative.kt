package expo.modules.aegon

internal class AegonNativeException(
  val statusCode: Int,
  message: String,
) : RuntimeException(message)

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
)

internal data class NativeGenerateResult(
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
)

internal data class NativeStats(
  val route: Int,
  val prefillTokens: Int,
  val prefillMs: Double,
  val decodeTokens: Int,
  val decodeMs: Double,
  val vtcmBytes: Long,
)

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
)

internal data class NativeVisionStats(
  val images: Int,
  val imageTokens: Int,
  val encodeMs: Double,
  val loadMs: Double,
  val encoderRoute: Int,
)

internal fun interface TokenCallback {
  fun onToken(tokenId: Int, text: String): Boolean
}

internal fun interface PackProgressListener {
  fun onProgress(fraction: Float, stage: String): Boolean
}

internal fun interface HardwareCallback {
  fun onHardwareEvent(type: Int, route: Int, reason: Int, waitedMs: Double, job: Long)
}

internal fun interface LogCallback {
  fun onLog(level: Int, message: String)
}

internal object AegonNative {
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

  const val LOG_LEVEL_INFO = 0
  const val LOG_LEVEL_WARN = 1

  const val EVENT_YIELDED = 0
  const val EVENT_RESUMED = 1
  const val EVENT_WAITING = 2
  const val EVENT_FELL_BACK = 3
  const val EVENT_RETURNED = 4
  const val EVENT_NPU_DROPPED = 5

  const val REASON_NONE = 0
  const val REASON_NPU_BUSY = 1
  const val REASON_NPU_FAILED = 2
  const val REASON_NOT_SUPPORTED = 3
  const val REASON_APP_REQUEST = 4

  const val PACK_PROFILE_Q4 = 0
  const val PACK_PROFILE_Q3_M = 1
  const val PACK_PROFILE_Q3_S = 2

  const val SPECULATIVE_DEFAULT = 0
  const val SPECULATIVE_ON = 1
  const val SPECULATIVE_OFF = 2

  const val TRIM_LEVEL_MODERATE = 10
  const val TRIM_LEVEL_UI_HIDDEN = 20
  const val TRIM_LEVEL_BACKGROUND = 40
  const val TRIM_LEVEL_COMPLETE = 80

  const val IMAGE_MARKER = "<__aegon_image__>"
  const val CURRENT_JOB = 0L

  init {
    System.loadLibrary("aegon")
    System.loadLibrary("aegon_jni")
  }

  @JvmStatic
  external fun nativeAbiVersion(): Int

  @JvmStatic
  external fun nativeStatusName(status: Int): String

  @JvmStatic
  external fun nativeLogSet(callback: LogCallback?)

  @JvmStatic
  external fun nativeGetLastError(): String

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
  external fun nativeCancel(enginePtr: Long, job: Long)

  @JvmStatic
  external fun nativeYield(enginePtr: Long, timeoutMs: Int): Boolean

  @JvmStatic
  external fun nativeResume(enginePtr: Long)

  @JvmStatic
  external fun nativeSetHardwareListener(enginePtr: Long, callback: HardwareCallback?)

  @JvmStatic
  external fun nativeModelHasVision(enginePtr: Long): Boolean

  @JvmStatic
  external fun nativeModelMaxContext(route: Int, modelPath: String): Int

  @JvmStatic
  external fun nativeTokenize(
    enginePtr: Long,
    textUtf8: ByteArray,
    addBos: Boolean,
  ): IntArray

  @JvmStatic
  external fun nativeGenerate(
    enginePtr: Long,
    promptUtf8: ByteArray,
    imagesRgb: Array<ByteArray>?,
    widths: IntArray?,
    heights: IntArray?,
    maxTokensPerImage: IntArray?,
    job: Long,
    maxNewTokens: Int,
    maxContextLen: Int,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long,
    speculativeMode: Int,
    callback: TokenCallback?,
  ): NativeGenerateResult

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
  external fun nativeSessionSetDraftModel(sessionPtr: Long, draftModelDir: String?)

  @JvmStatic
  external fun nativeSessionSetLoops(
    sessionPtr: Long,
    loops: Int,
    shareAttentionCache: Boolean,
  )

  @JvmStatic
  external fun nativeSessionGetLoops(sessionPtr: Long): IntArray

  @JvmStatic
  external fun nativeSessionPrefill(sessionPtr: Long, tokens: IntArray)

  @JvmStatic
  external fun nativeSessionPrefillMultimodal(
    sessionPtr: Long,
    promptUtf8: ByteArray,
    imagesRgb: Array<ByteArray>,
    widths: IntArray,
    heights: IntArray,
    maxTokensPerImage: IntArray,
  )

  @JvmStatic
  external fun nativeSessionDecodeStep(sessionPtr: Long): Int

  @JvmStatic
  external fun nativeSessionGenerate(
    sessionPtr: Long,
    promptUtf8: ByteArray,
    imagesRgb: Array<ByteArray>?,
    widths: IntArray?,
    heights: IntArray?,
    maxTokensPerImage: IntArray?,
    job: Long,
    maxNewTokens: Int,
    maxContextLen: Int,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long,
    speculativeMode: Int,
    callback: TokenCallback?,
  ): NativeGenerateResult

  @JvmStatic
  external fun nativeSessionGetStats(sessionPtr: Long): NativeStats

  @JvmStatic
  external fun nativeSessionGetSpecStats(sessionPtr: Long): NativeSpecStats

  @JvmStatic
  external fun nativeSessionGetVisionStats(sessionPtr: Long): NativeVisionStats

  @JvmStatic
  external fun nativePackFileWithVision(
    inputPath: String,
    visionPath: String?,
    outputPath: String,
    profile: Int,
    listener: PackProgressListener?,
  )

  @JvmStatic
  external fun nativeTrimMemory(level: Int): Long
}
