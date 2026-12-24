package expo.modules.aegon

internal class AegonNativeException(
  val statusCode: Int,
  message: String
) : RuntimeException(message)

internal data class NativeStats(
  val activeBackend: Int,
  val prefillTokens: Int,
  val prefillMs: Double,
  val decodeTokens: Int,
  val decodeMs: Double,
  val vtcmBytes: Long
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
  val plainMs: Double
)

internal data class NativeVisionStats(
  val images: Int,
  val imageTokens: Int,
  val encodeMs: Double,
  val loadMs: Double,
  val encoderBackend: Int
)

internal fun interface TokenCallback {
  fun onToken(tokenId: Int, piece: String): Boolean
}

internal fun interface PackProgressListener {
  fun onProgress(fraction: Float, stage: String): Boolean
}

internal object AegonNative {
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

  init {
    System.loadLibrary("aegon")
    System.loadLibrary("aegon_jni")
  }

  @JvmStatic
  external fun nativeGetLastError(): String

  @JvmStatic
  external fun nativeCreateEngine(
    backend: Int,
    numThreads: Int,
    dspLibDir: String?,
    vkCachePath: String?,
    maxContextLen: Int,
    speculativeMode: Int
  ): Long

  @JvmStatic
  external fun nativeDestroyEngine(enginePtr: Long)

  @JvmStatic
  external fun nativeLoadModel(
    enginePtr: Long,
    modelPath: String
  ): Long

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
    speculativeMode: Int
  ): Long

  @JvmStatic
  external fun nativeResetSession(sessionPtr: Long)

  @JvmStatic
  external fun nativeDestroySession(sessionPtr: Long)

  @JvmStatic
  external fun nativeSetDraftModel(
    sessionPtr: Long,
    draftModelDir: String?
  )

  @JvmStatic
  external fun nativeSetLoops(
    sessionPtr: Long,
    loops: Int,
    shareAttentionCache: Boolean
  )

  @JvmStatic
  external fun nativeGetLoops(sessionPtr: Long): IntArray

  @JvmStatic
  external fun nativeTokenize(
    modelPtr: Long,
    textUtf8: ByteArray,
    addBos: Boolean
  ): IntArray

  @JvmStatic
  external fun nativeGenerate(
    sessionPtr: Long,
    promptUtf8: ByteArray,
    maxNewTokens: Int,
    callback: TokenCallback?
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
    callback: TokenCallback?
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
  external fun nativePackFileWithVision(
    inputPath: String,
    visionPath: String?,
    outputPath: String,
    profile: Int,
    listener: PackProgressListener?
  )
}
