package expo.modules.aegon

/**
 * Exception thrown from `aegon_jni.cpp` carrying the native `aegon_status_t` code
 * and the message returned by `aegon_last_error()`.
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
 * Streaming token callback invoked from `aegon_generate` via `aegon_jni.cpp`.
 * Method signature MUST stay `onToken(I[B)Z` to match `aegon_jni.cpp`.
 * Return `true` to stop generation early, `false` to continue.
 */
internal fun interface TokenCallback {
  fun onToken(tokenId: Int, pieceUtf8: ByteArray): Boolean
}

internal object AegonNative {
  const val BACKEND_AUTO = 0
  const val BACKEND_CPU = 1
  const val BACKEND_HEXAGON = 2
  const val BACKEND_VULKAN = 3
  const val BACKEND_HYBRID = 4

  init {
    // Load the core C ABI first so its symbols are available in the linker namespace,
    // followed by our JNI bridge library.
    System.loadLibrary("aegon")
    System.loadLibrary("aegon_jni")
  }

  @JvmStatic
  external fun nativeCreateEngine(
    backend: Int,
    numThreads: Int,
    dspLibDir: String?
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
  external fun nativeCreateSession(
    modelPtr: Long,
    maxContextLen: Int,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long
  ): Long

  @JvmStatic
  external fun nativeResetSession(sessionPtr: Long)

  @JvmStatic
  external fun nativeDestroySession(sessionPtr: Long)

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
  )

  @JvmStatic
  external fun nativeGetStats(sessionPtr: Long): NativeStats
}
