package expo.modules.aegon

/**
 * Exception thrown from `aegon_jni.cpp` carrying the native `aegon_status_t` code
 * and the diagnostic message returned by `aegon_last_error()`.
 */
internal class AegonNativeException(
  val statusCode: Int,
  message: String
) : RuntimeException(message)

/**
 * Snapshot of `aegon_stats_t` constructed directly by `nativeGetStats` in JNI.
 * Constructor signature MUST stay `(IIDIDJ)V` to match `aegon_jni.cpp`.
 */
internal data class NativeStats(
  val activeBackend: Int,
  val prefillTokens: Int,
  val prefillMs: Double,
  val decodeTokens: Int,
  val decodeMs: Double,
  val vtcmBytes: Long
)

/**
 * Snapshot of `aegon_spec_stats_t` constructed directly by `nativeGetSpecStats` in JNI.
 * Constructor signature MUST stay `(JJJJJJJDDD)V` to match `aegon_jni.cpp`.
 */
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

/**
 * Snapshot of `aegon_vision_stats_t` constructed directly by `nativeGetVisionStats` in JNI.
 * Constructor signature MUST stay `(IIDDI)V` to match `aegon_jni.cpp`.
 */
internal data class NativeVisionStats(
  val images: Int,
  val imageTokens: Int,
  val encodeMs: Double,
  val loadMs: Double,
  val encoderBackend: Int
)

/**
 * Streaming token callback invoked from `aegon_generate` / `aegon_generate_multimodal`
 * via `aegon_jni.cpp`.
 * Method signature MUST stay `onToken(ILjava/lang/String;)Z` to match `aegon_jni.cpp`.
 * Return `true` to stop generation early, `false` to continue.
 */
internal fun interface TokenCallback {
  fun onToken(tokenId: Int, piece: String): Boolean
}

/**
 * Progress callback invoked from `aegon_pack_file` / `aegon_pack_file_with_vision`
 * via `aegon_jni.cpp`.
 * Method signature MUST stay `onProgress(FLjava/lang/String;)Z` to match `aegon_jni.cpp`.
 * Return `true` to cancel packing early, `false` to continue.
 */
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
    // Load the core C ABI first so its symbols are available in the linker namespace,
    // followed by our JNI bridge library.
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
