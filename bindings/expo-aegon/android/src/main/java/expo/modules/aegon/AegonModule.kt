package expo.modules.aegon

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.util.Log
import expo.modules.kotlin.Promise
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.io.File
import java.io.FileNotFoundException
import java.io.FileOutputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class AegonModule : Module() {
  companion object {
    private const val TAG = "ExpoAegon"
    private const val DSP_ASSET_PATH = "dsp/libaegon_dsp_skel.so"
    private const val DSP_EXTRACT_DIR_NAME = "aegon_dsp"
    private const val DSP_SKEL_FILENAME = "libaegon_dsp_skel.so"
    private const val DSP_META_FILENAME = ".dsp_skel.meta"
    private const val INFERENCE_STACK_SIZE_BYTES = 8L * 1024L * 1024L

    private fun parseBackend(name: String?): Int = when (name?.lowercase()) {
      null, "", "auto" -> AegonNative.BACKEND_AUTO
      "cpu" -> AegonNative.BACKEND_CPU
      "hexagon" -> AegonNative.BACKEND_HEXAGON
      "vulkan" -> AegonNative.BACKEND_VULKAN
      "hybrid" -> AegonNative.BACKEND_HYBRID
      else -> throw IllegalArgumentException("Unsupported Aegon backend: '$name'")
    }

    private fun backendToString(code: Int): String = when (code) {
      AegonNative.BACKEND_CPU -> "cpu"
      AegonNative.BACKEND_HEXAGON -> "hexagon"
      AegonNative.BACKEND_VULKAN -> "vulkan"
      AegonNative.BACKEND_HYBRID -> "hybrid"
      else -> "auto"
    }

    private fun statusErrorCode(status: Int): String = when (status) {
      -1 -> "ERR_AEGON_INVALID_ARG"
      -2 -> "ERR_AEGON_IO"
      -3 -> "ERR_AEGON_FORMAT"
      -4 -> "ERR_AEGON_BACKEND"
      -5 -> "ERR_AEGON_OOM"
      -6 -> "ERR_AEGON_CONTEXT_FULL"
      else -> "ERR_AEGON_NATIVE_$status"
    }

    private fun statsToMap(stats: NativeStats): Map<String, Any> = mapOf(
      "activeBackend" to backendToString(stats.activeBackend),
      "prefillTokens" to stats.prefillTokens,
      "prefillMs" to stats.prefillMs,
      "decodeTokens" to stats.decodeTokens,
      "decodeMs" to stats.decodeMs,
      "vtcmBytes" to stats.vtcmBytes.toDouble()
    )
  }

  private val idCounter = AtomicLong(0L)
  private val engines = ConcurrentHashMap<String, Long>()
  private val models = ConcurrentHashMap<String, Long>()
  private val sessions = ConcurrentHashMap<String, Long>()
  private val activeCancellations = ConcurrentHashMap<String, AtomicBoolean>()

  // Dedicated background executor so inference and model loading never block the UI or JS thread,
  // and lifecycle operations (reset/destroy) serialize cleanly behind active generation.
  private val inferenceExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
    Thread(null, runnable, "aegon-inference", INFERENCE_STACK_SIZE_BYTES).apply {
      isDaemon = true
    }
  }

  private fun nextHandle(prefix: String): String = "${prefix}_${idCounter.incrementAndGet()}"

  private fun requireContext(): Context {
    return appContext.reactContext
      ?: throw IllegalStateException("Android ReactContext is unavailable")
  }

  private fun rejectWithError(promise: Promise, err: Throwable) {
    when (err) {
      is AegonNativeException -> {
        promise.reject(statusErrorCode(err.statusCode), err.message ?: "Native Aegon error", err)
      }
      is IllegalArgumentException -> {
        promise.reject("ERR_AEGON_INVALID_ARG", err.message ?: "Invalid argument", err)
      }
      else -> {
        promise.reject("ERR_AEGON_INTERNAL", err.message ?: err.javaClass.simpleName, err)
      }
    }
  }

  private fun runOnInferenceThread(promise: Promise, block: () -> Any?) {
    try {
      inferenceExecutor.execute {
        try {
          val result = block()
          promise.resolve(result)
        } catch (t: Throwable) {
          rejectWithError(promise, t)
        }
      }
    } catch (t: Throwable) {
      rejectWithError(promise, t)
    }
  }

  /**
   * Extracts `assets/dsp/libaegon_dsp_skel.so` (Hexagon ELF32) into `context.filesDir/aegon_dsp/`.
   *
   * Android PackageManager rejects ELF32 binaries placed inside `jniLibs/arm64-v8a/`, so the
   * Hexagon skeleton is bundled as an APK asset and extracted to private app storage with a
   * version + install-timestamp + file-size freshness check.
   */
  private fun ensureDspSkeletonExtracted(context: Context): String? {
    val dspDir = File(context.filesDir, DSP_EXTRACT_DIR_NAME)
    val skelFile = File(dspDir, DSP_SKEL_FILENAME)
    val metaFile = File(dspDir, DSP_META_FILENAME)

    val appVersionStamp = getAppVersionStamp(context)
    val expectedAssetSize = probeAssetLength(context, DSP_ASSET_PATH)

    if (skelFile.isFile && skelFile.length() > 0L && metaFile.isFile) {
      val recordedMeta = runCatching { metaFile.readText().trim() }.getOrNull()
      val actualSize = skelFile.length()
      val expectedMeta = "$appVersionStamp:$actualSize"
      val sizeMatchesAsset = expectedAssetSize < 0L || expectedAssetSize == actualSize

      if (recordedMeta == expectedMeta && sizeMatchesAsset) {
        return dspDir.absolutePath
      }
    }

    val assetStream = try {
      context.assets.open(DSP_ASSET_PATH)
    } catch (_: FileNotFoundException) {
      Log.w(
        TAG,
        "Bundled Hexagon DSP skeleton '$DSP_ASSET_PATH' not found in assets; " +
          "continuing without extracted dsp_lib_dir (CPU fallback remains available)."
      )
      return null
    }

    if (!dspDir.exists() && !dspDir.mkdirs()) {
      assetStream.close()
      throw IllegalStateException("Failed to create DSP extraction directory: ${dspDir.absolutePath}")
    }

    val tempFile = File(dspDir, "$DSP_SKEL_FILENAME.tmp")
    var bytesWritten = 0L

    assetStream.use { input ->
      FileOutputStream(tempFile).use { output ->
        val buffer = ByteArray(16 * 1024)
        while (true) {
          val read = input.read(buffer)
          if (read <= 0) break
          output.write(buffer, 0, read)
          bytesWritten += read
        }
        output.fd.sync()
      }
    }

    if (bytesWritten <= 0L) {
      tempFile.delete()
      throw IllegalStateException("Extracted DSP skeleton '$DSP_ASSET_PATH' was empty")
    }

    if (skelFile.exists() && !skelFile.delete()) {
      Log.w(TAG, "Failed to remove stale DSP skeleton before replace: ${skelFile.absolutePath}")
    }
    if (!tempFile.renameTo(skelFile)) {
      tempFile.delete()
      throw IllegalStateException("Failed to move DSP skeleton into place: ${skelFile.absolutePath}")
    }

    // Readable so FastRPC / Hexagon loader can open the skeleton from filesDir.
    skelFile.setReadable(true, false)
    metaFile.writeText("$appVersionStamp:$bytesWritten")

    Log.i(
      TAG,
      "Extracted $DSP_SKEL_FILENAME ($bytesWritten bytes) to ${dspDir.absolutePath}"
    )
    return dspDir.absolutePath
  }

  private fun probeAssetLength(context: Context, assetPath: String): Long {
    return try {
      context.assets.openFd(assetPath).use { afd -> afd.length }
    } catch (_: Throwable) {
      // Compressed APK assets do not support openFd(); fall back to version+timestamp+size stamp.
      -1L
    }
  }

  private fun getAppVersionStamp(context: Context): String {
    return try {
      val pm = context.packageManager
      val pkgInfo = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        pm.getPackageInfo(context.packageName, PackageManager.PackageInfoFlags.of(0))
      } else {
        @Suppress("DEPRECATION")
        pm.getPackageInfo(context.packageName, 0)
      }
      val versionCode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
        pkgInfo.longVersionCode
      } else {
        @Suppress("DEPRECATION")
        pkgInfo.versionCode.toLong()
      }
      "$versionCode:${pkgInfo.lastUpdateTime}"
    } catch (_: Throwable) {
      "unknown:0"
    }
  }

  override fun definition() = ModuleDefinition {
    Name("ExpoAegon")

    Events("onToken")

    AsyncFunction("createEngine") { options: Map<String, Any?>?, promise: Promise ->
      val context = try {
        requireContext()
      } catch (t: Throwable) {
        rejectWithError(promise, t)
        return@AsyncFunction
      }

      runOnInferenceThread(promise) {
        val backend = parseBackend(options?.get("backend") as? String)
        val numThreads = (options?.get("numThreads") as? Number)?.toInt() ?: 0
        val explicitDspDir = (options?.get("dspLibDir") as? String)?.takeIf { it.isNotBlank() }

        val dspLibDir = explicitDspDir ?: ensureDspSkeletonExtracted(context)

        val enginePtr = AegonNative.nativeCreateEngine(backend, numThreads, dspLibDir)
        val handle = nextHandle("eng")
        engines[handle] = enginePtr
        handle
      }
    }

    AsyncFunction("destroyEngine") { engineId: String, promise: Promise ->
      runOnInferenceThread(promise) {
        val ptr = engines.remove(engineId)
        if (ptr != null) {
          AegonNative.nativeDestroyEngine(ptr)
        }
        null
      }
    }

    AsyncFunction("loadModel") { engineId: String, modelPath: String, promise: Promise ->
      runOnInferenceThread(promise) {
        val enginePtr = engines[engineId]
          ?: throw IllegalArgumentException("Unknown or destroyed engine handle: $engineId")
        val modelPtr = AegonNative.nativeLoadModel(enginePtr, modelPath)
        val handle = nextHandle("mdl")
        models[handle] = modelPtr
        handle
      }
    }

    AsyncFunction("freeModel") { modelId: String, promise: Promise ->
      runOnInferenceThread(promise) {
        val ptr = models.remove(modelId)
        if (ptr != null) {
          AegonNative.nativeFreeModel(ptr)
        }
        null
      }
    }

    AsyncFunction("createSession") { modelId: String, options: Map<String, Any?>?, promise: Promise ->
      runOnInferenceThread(promise) {
        val modelPtr = models[modelId]
          ?: throw IllegalArgumentException("Unknown or freed model handle: $modelId")
        val maxContextLen = (options?.get("maxContextLen") as? Number)?.toInt() ?: 0
        val temperature = (options?.get("temperature") as? Number)?.toFloat() ?: 0.0f
        val topP = (options?.get("topP") as? Number)?.toFloat() ?: 0.95f
        val topK = (options?.get("topK") as? Number)?.toInt() ?: 64
        val seed = (options?.get("seed") as? Number)?.toLong() ?: 0L

        val sessionPtr = AegonNative.nativeCreateSession(
          modelPtr,
          maxContextLen,
          temperature,
          topP,
          topK,
          seed
        )
        val handle = nextHandle("ses")
        sessions[handle] = sessionPtr
        handle
      }
    }

    AsyncFunction("resetSession") { sessionId: String, promise: Promise ->
      runOnInferenceThread(promise) {
        val sessionPtr = sessions[sessionId]
          ?: throw IllegalArgumentException("Unknown or destroyed session handle: $sessionId")
        AegonNative.nativeResetSession(sessionPtr)
        null
      }
    }

    AsyncFunction("destroySession") { sessionId: String, promise: Promise ->
      // Signal cancellation immediately if a generation is currently in flight on this session.
      activeCancellations[sessionId]?.set(true)
      runOnInferenceThread(promise) {
        val ptr = sessions.remove(sessionId)
        if (ptr != null) {
          AegonNative.nativeDestroySession(ptr)
        }
        null
      }
    }

    AsyncFunction("tokenize") { modelId: String, text: String, addBos: Boolean, promise: Promise ->
      runOnInferenceThread(promise) {
        val modelPtr = models[modelId]
          ?: throw IllegalArgumentException("Unknown or freed model handle: $modelId")
        val tokens = AegonNative.nativeTokenize(
          modelPtr,
          text.toByteArray(Charsets.UTF_8),
          addBos
        )
        tokens.toList()
      }
    }

    AsyncFunction("generate") {
      sessionId: String,
      prompt: String,
      maxNewTokens: Int,
      requestId: String,
      promise: Promise ->

      val cancelFlag = AtomicBoolean(false)
      val previousFlag = activeCancellations.put(sessionId, cancelFlag)
      previousFlag?.set(true)

      runOnInferenceThread(promise) {
        try {
          val sessionPtr = sessions[sessionId]
            ?: throw IllegalArgumentException("Unknown or destroyed session handle: $sessionId")

          val promptBytes = prompt.toByteArray(Charsets.UTF_8)
          val outputBuilder = StringBuilder()
          var tokenIndex = 0

          if (!cancelFlag.get()) {
            val callback = TokenCallback { tokenId, pieceBytes ->
              if (cancelFlag.get()) {
                return@TokenCallback true
              }

              val piece = String(pieceBytes, Charsets.UTF_8)
              outputBuilder.append(piece)

              val currentIndex = tokenIndex
              tokenIndex += 1

              sendEvent(
                "onToken",
                mapOf(
                  "requestId" to requestId,
                  "sessionId" to sessionId,
                  "tokenId" to tokenId,
                  "piece" to piece,
                  "index" to currentIndex
                )
              )

              cancelFlag.get()
            }

            AegonNative.nativeGenerate(
              sessionPtr,
              promptBytes,
              maxNewTokens,
              callback
            )
          }

          val stats = AegonNative.nativeGetStats(sessionPtr)
          mapOf(
            "text" to outputBuilder.toString(),
            "tokenCount" to tokenIndex,
            "cancelled" to cancelFlag.get(),
            "stats" to statsToMap(stats)
          )
        } finally {
          activeCancellations.remove(sessionId, cancelFlag)
        }
      }
    }

    // Runs immediately on the caller thread so in-flight generation stops on the very next token.
    AsyncFunction("cancelGeneration") { sessionId: String ->
      val flag = activeCancellations[sessionId]
      if (flag != null) {
        flag.set(true)
        true
      } else {
        false
      }
    }

    AsyncFunction("getStats") { sessionId: String, promise: Promise ->
      runOnInferenceThread(promise) {
        val sessionPtr = sessions[sessionId]
          ?: throw IllegalArgumentException("Unknown or destroyed session handle: $sessionId")
        val stats = AegonNative.nativeGetStats(sessionPtr)
        statsToMap(stats)
      }
    }

    OnDestroy {
      // Stop any running generation right away, then tear down native objects in dependency order.
      activeCancellations.values.forEach { it.set(true) }
      activeCancellations.clear()

      runCatching {
        inferenceExecutor.execute {
          sessions.keys.toList().forEach { id ->
            sessions.remove(id)?.let { ptr ->
              runCatching { AegonNative.nativeDestroySession(ptr) }
            }
          }
          models.keys.toList().forEach { id ->
            models.remove(id)?.let { ptr ->
              runCatching { AegonNative.nativeFreeModel(ptr) }
            }
          }
          engines.keys.toList().forEach { id ->
            engines.remove(id)?.let { ptr ->
              runCatching { AegonNative.nativeDestroyEngine(ptr) }
            }
          }
        }
      }
      inferenceExecutor.shutdown()
    }
  }
}
