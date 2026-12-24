package expo.modules.aegon

import android.content.Context
import android.net.Uri
import expo.modules.kotlin.Promise
import expo.modules.kotlin.exception.CodedException
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.io.File
import java.io.IOException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

internal class AegonCodedException(
  code: String,
  message: String,
  cause: Throwable? = null
) : CodedException(code, message, cause)

class AegonModule : Module() {
  companion object {
    private const val INFERENCE_STACK_SIZE_BYTES = 8L * 1024L * 1024L
    private const val PACKER_STACK_SIZE_BYTES = 8L * 1024L * 1024L
    private const val VK_CACHE_FILENAME = "aegon_vk_pipeline_cache.bin"

    private fun parseSpeculativeMode(value: Any?): Int = when (value) {
      null -> AegonNative.SPECULATIVE_DEFAULT
      is Boolean -> if (value) AegonNative.SPECULATIVE_ON else AegonNative.SPECULATIVE_OFF
      is String -> when (value.lowercase()) {
        "", "default" -> AegonNative.SPECULATIVE_DEFAULT
        "on", "true", "1" -> AegonNative.SPECULATIVE_ON
        "off", "false", "0" -> AegonNative.SPECULATIVE_OFF
        else -> throw IllegalArgumentException("Unsupported Aegon speculativeMode: '$value'")
      }
      is Number -> when (value.toInt()) {
        AegonNative.SPECULATIVE_DEFAULT -> AegonNative.SPECULATIVE_DEFAULT
        AegonNative.SPECULATIVE_ON -> AegonNative.SPECULATIVE_ON
        AegonNative.SPECULATIVE_OFF -> AegonNative.SPECULATIVE_OFF
        else -> throw IllegalArgumentException("Unsupported Aegon speculativeMode: $value")
      }
      else -> throw IllegalArgumentException("Unsupported Aegon speculativeMode: '$value'")
    }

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

    private fun parsePackProfile(name: String?): Int = when (name?.lowercase()) {
      null, "", "q3_m" -> AegonNative.PACK_PROFILE_Q3_M
      "q4" -> AegonNative.PACK_PROFILE_Q4
      "q3_s" -> AegonNative.PACK_PROFILE_Q3_S
      else -> throw IllegalArgumentException("Unsupported Aegon pack profile: '$name'")
    }

    private fun statusErrorCode(status: Int): String = when (status) {
      AegonNative.STATUS_ERR_INVALID_ARG -> "ERR_INVALID_ARG"
      AegonNative.STATUS_ERR_IO -> "ERR_IO"
      AegonNative.STATUS_ERR_FORMAT -> "ERR_FORMAT"
      AegonNative.STATUS_ERR_BACKEND -> "ERR_BACKEND"
      AegonNative.STATUS_ERR_OOM -> "ERR_OOM"
      AegonNative.STATUS_ERR_CONTEXT_FULL -> "ERR_CONTEXT_FULL"
      AegonNative.STATUS_ERR_CANCELLED -> "ERR_CANCELLED"
      else -> "ERR_UNKNOWN"
    }

    private fun normalizeLocalPath(path: String): String {
      return if (path.startsWith("file://", ignoreCase = true)) {
        Uri.parse(path).path ?: path.removePrefix("file://")
      } else {
        path
      }
    }

    private fun statsToMap(stats: NativeStats): Map<String, Any> = mapOf(
      "activeBackend" to backendToString(stats.activeBackend),
      "prefillTokens" to stats.prefillTokens,
      "prefillMs" to stats.prefillMs,
      "decodeTokens" to stats.decodeTokens,
      "decodeMs" to stats.decodeMs,
      "vtcmBytes" to stats.vtcmBytes.toDouble()
    )

    private fun specStatsToMap(stats: NativeSpecStats): Map<String, Any> = mapOf(
      "ngramRounds" to stats.ngramRounds.toDouble(),
      "ngramDrafted" to stats.ngramDrafted.toDouble(),
      "ngramAccepted" to stats.ngramAccepted.toDouble(),
      "mtpRounds" to stats.mtpRounds.toDouble(),
      "mtpDrafted" to stats.mtpDrafted.toDouble(),
      "mtpAccepted" to stats.mtpAccepted.toDouble(),
      "plainSteps" to stats.plainSteps.toDouble(),
      "draftMs" to stats.draftMs,
      "verifyMs" to stats.verifyMs,
      "plainMs" to stats.plainMs
    )

    private fun visionStatsToMap(stats: NativeVisionStats): Map<String, Any> = mapOf(
      "images" to stats.images,
      "imageTokens" to stats.imageTokens,
      "encodeMs" to stats.encodeMs,
      "loadMs" to stats.loadMs,
      "encoderBackend" to backendToString(stats.encoderBackend)
    )
  }

  private val idCounter = AtomicLong(0L)
  private val engines = ConcurrentHashMap<String, Long>()
  private val models = ConcurrentHashMap<String, Long>()
  private val sessions = ConcurrentHashMap<String, Long>()
  private val activeCancellations = ConcurrentHashMap<String, AtomicBoolean>()
  private val activePackCancellations = ConcurrentHashMap<String, AtomicBoolean>()

  private val inferenceExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
    Thread(null, runnable, "aegon-inference", INFERENCE_STACK_SIZE_BYTES).apply {
      isDaemon = true
    }
  }

  private val packExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
    Thread(null, runnable, "aegon-packer", PACKER_STACK_SIZE_BYTES).apply {
      isDaemon = true
    }
  }

  private fun nextHandle(prefix: String): String = "${prefix}_${idCounter.incrementAndGet()}"

  private fun requireContext(): Context {
    return appContext.reactContext
      ?: throw IllegalStateException("Android ReactContext is unavailable")
  }

  private fun toCodedException(err: Throwable): CodedException = when (err) {
    is CodedException -> err
    is AegonNativeException -> {
      val msg = err.message?.takeIf { it.isNotBlank() }
        ?: runCatching { AegonNative.nativeGetLastError() }.getOrNull()?.takeIf { it.isNotBlank() }
        ?: "Native Aegon error (${err.statusCode})"
      AegonCodedException(statusErrorCode(err.statusCode), msg, err)
    }
    is ImageDecodeException -> {
      AegonCodedException(err.errorCode, err.message ?: "Image decode failed", err)
    }
    is IllegalArgumentException -> {
      AegonCodedException("ERR_INVALID_ARG", err.message ?: "Invalid argument", err)
    }
    is IOException -> {
      AegonCodedException("ERR_IO", err.message ?: "I/O error", err)
    }
    is OutOfMemoryError -> {
      AegonCodedException("ERR_OOM", err.message ?: "Out of memory", err)
    }
    else -> {
      AegonCodedException("ERR_INTERNAL", err.message ?: err.javaClass.simpleName, err)
    }
  }

  private fun rejectWithError(promise: Promise, err: Throwable) {
    promise.reject(toCodedException(err))
  }

  private fun runOnExecutor(executor: ExecutorService, promise: Promise, block: () -> Any?) {
    try {
      executor.execute {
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

  private fun runOnInferenceThread(promise: Promise, block: () -> Any?) {
    runOnExecutor(inferenceExecutor, promise, block)
  }

  private fun executeGenerate(
    sessionId: String,
    prompt: String,
    decodedImages: List<DecodedImageRgb>,
    maxNewTokens: Int,
    requestId: String,
    cancelFlag: AtomicBoolean
  ): Map<String, Any> {
    val sessionPtr = sessions[sessionId]
      ?: throw IllegalArgumentException("Unknown or destroyed session handle: $sessionId")

    val promptBytes = prompt.toByteArray(Charsets.UTF_8)
    val outputBuilder = StringBuilder()
    var tokenIndex = 0
    var nativeCancelled = false

    if (!cancelFlag.get()) {
      val callback = TokenCallback { tokenId, piece ->
        if (cancelFlag.get()) {
          return@TokenCallback true
        }

        if (piece.isNotEmpty()) {
          outputBuilder.append(piece)
        }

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

      nativeCancelled = if (decodedImages.isEmpty()) {
        AegonNative.nativeGenerate(
          sessionPtr,
          promptBytes,
          maxNewTokens,
          callback
        )
      } else {
        AegonNative.nativeGenerateMultimodal(
          sessionPtr,
          promptBytes,
          Array(decodedImages.size) { decodedImages[it].rgb },
          IntArray(decodedImages.size) { decodedImages[it].width },
          IntArray(decodedImages.size) { decodedImages[it].height },
          IntArray(decodedImages.size) { decodedImages[it].maxTokens },
          maxNewTokens,
          callback
        )
      }
    }

    val stats = AegonNative.nativeGetStats(sessionPtr)
    return mapOf(
      "text" to outputBuilder.toString(),
      "tokenCount" to tokenIndex,
      "cancelled" to (nativeCancelled || cancelFlag.get()),
      "stats" to statsToMap(stats)
    )
  }

  override fun definition() = ModuleDefinition {
    Name("ExpoAegon")

    Constants(
      "IMAGE_MARKER" to AegonNative.IMAGE_MARKER
    )

    Events("onToken", "onPackProgress")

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
        val explicitDspDir = (options?.get("dspLibDir") as? String)
          ?.takeIf { it.isNotBlank() }
          ?.let(::normalizeLocalPath)
        val explicitVkCache = (options?.get("vkCachePath") as? String)
          ?.takeIf { it.isNotBlank() }
          ?.let(::normalizeLocalPath)
        val maxContextLen = (options?.get("maxContextLen") as? Number)?.toInt() ?: 0
        val speculativeMode = parseSpeculativeMode(options?.get("speculativeMode"))

        val dspLibDir = explicitDspDir ?: DspAssets.ensureExtracted(context)
        val vkCachePath = explicitVkCache ?: File(context.cacheDir, VK_CACHE_FILENAME).absolutePath

        val enginePtr = AegonNative.nativeCreateEngine(
          backend,
          numThreads,
          dspLibDir,
          vkCachePath,
          maxContextLen,
          speculativeMode
        )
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
        val modelPtr = AegonNative.nativeLoadModel(enginePtr, normalizeLocalPath(modelPath))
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

    AsyncFunction("modelHasVision") { modelId: String, promise: Promise ->
      runOnInferenceThread(promise) {
        val modelPtr = models[modelId]
          ?: throw IllegalArgumentException("Unknown or freed model handle: $modelId")
        AegonNative.nativeModelHasVision(modelPtr)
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
        val speculativeMode = parseSpeculativeMode(options?.get("speculativeMode"))

        val sessionPtr = AegonNative.nativeCreateSession(
          modelPtr,
          maxContextLen,
          temperature,
          topP,
          topK,
          seed,
          speculativeMode
        )
        val handle = nextHandle("ses")
        sessions[handle] = sessionPtr
        handle
      }
    }

    AsyncFunction("setDraftModel") { sessionId: String, draftModelDir: String?, promise: Promise ->
      runOnInferenceThread(promise) {
        val sessionPtr = sessions[sessionId]
          ?: throw IllegalArgumentException("Unknown or destroyed session handle: $sessionId")
        val normalizedDir = draftModelDir
          ?.takeIf { it.isNotBlank() }
          ?.let(::normalizeLocalPath)
        AegonNative.nativeSetDraftModel(sessionPtr, normalizedDir)
        null
      }
    }

    AsyncFunction("setLoops") { sessionId: String, loops: Int, shareAttentionCache: Boolean, promise: Promise ->
      runOnInferenceThread(promise) {
        val sessionPtr = sessions[sessionId]
          ?: throw IllegalArgumentException("Unknown or destroyed session handle: $sessionId")
        AegonNative.nativeSetLoops(sessionPtr, loops, shareAttentionCache)
        null
      }
    }

    AsyncFunction("getLoops") { sessionId: String, promise: Promise ->
      runOnInferenceThread(promise) {
        val sessionPtr = sessions[sessionId]
          ?: throw IllegalArgumentException("Unknown or destroyed session handle: $sessionId")
        val pair = AegonNative.nativeGetLoops(sessionPtr)
        mapOf(
          "loops" to pair[0],
          "maxLoops" to pair[1]
        )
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
      activeCancellations[sessionId]?.set(true)
      sessions[sessionId]?.let { AegonNative.nativeCancelGeneration(it) }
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
      sessions[sessionId]?.let { AegonNative.nativeCancelGeneration(it) }

      runOnInferenceThread(promise) {
        try {
          executeGenerate(
            sessionId = sessionId,
            prompt = prompt,
            decodedImages = emptyList(),
            maxNewTokens = maxNewTokens,
            requestId = requestId,
            cancelFlag = cancelFlag
          )
        } finally {
          activeCancellations.remove(sessionId, cancelFlag)
        }
      }
    }

    AsyncFunction("generateMultimodal") {
        sessionId: String,
        prompt: String,
        images: List<Map<String, Any?>>,
        maxNewTokens: Int,
        requestId: String,
        promise: Promise ->

      val context = try {
        requireContext()
      } catch (t: Throwable) {
        rejectWithError(promise, t)
        return@AsyncFunction
      }

      val cancelFlag = AtomicBoolean(false)
      val previousFlag = activeCancellations.put(sessionId, cancelFlag)
      previousFlag?.set(true)
      sessions[sessionId]?.let { AegonNative.nativeCancelGeneration(it) }

      runOnInferenceThread(promise) {
        try {
          val decoded = images.map { entry ->
            val uri = (entry["uri"] as? String)
              ?: throw IllegalArgumentException("Each image entry must contain a string 'uri'")
            val maxTokens = (entry["maxTokens"] as? Number)?.toInt() ?: 0
            ImageDecoder.decodeToRgb(context, uri, maxTokens)
          }
          executeGenerate(
            sessionId = sessionId,
            prompt = prompt,
            decodedImages = decoded,
            maxNewTokens = maxNewTokens,
            requestId = requestId,
            cancelFlag = cancelFlag
          )
        } finally {
          activeCancellations.remove(sessionId, cancelFlag)
        }
      }
    }

    AsyncFunction("cancelGeneration") { sessionId: String ->
      val flag = activeCancellations[sessionId]
      sessions[sessionId]?.let { AegonNative.nativeCancelGeneration(it) }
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
        statsToMap(AegonNative.nativeGetStats(sessionPtr))
      }
    }

    AsyncFunction("getSpecStats") { sessionId: String, promise: Promise ->
      runOnInferenceThread(promise) {
        val sessionPtr = sessions[sessionId]
          ?: throw IllegalArgumentException("Unknown or destroyed session handle: $sessionId")
        specStatsToMap(AegonNative.nativeGetSpecStats(sessionPtr))
      }
    }

    AsyncFunction("getVisionStats") { sessionId: String, promise: Promise ->
      runOnInferenceThread(promise) {
        val sessionPtr = sessions[sessionId]
          ?: throw IllegalArgumentException("Unknown or destroyed session handle: $sessionId")
        visionStatsToMap(AegonNative.nativeGetVisionStats(sessionPtr))
      }
    }

    AsyncFunction("packFile") {
        inputPath: String,
        outputPath: String,
        options: Map<String, Any?>?,
        requestId: String,
        promise: Promise ->

      val cancelFlag = AtomicBoolean(false)
      activePackCancellations[requestId] = cancelFlag

      runOnExecutor(packExecutor, promise) {
        try {
          if (cancelFlag.get()) {
            throw AegonCodedException("ERR_CANCELLED", "Packing cancelled before start")
          }

          val normalizedInput = normalizeLocalPath(inputPath)
          val normalizedOutput = normalizeLocalPath(outputPath)
          val profile = parsePackProfile(options?.get("profile") as? String)
          val visionPath = (options?.get("visionGgufPath") as? String)
            ?.takeIf { it.isNotBlank() }
            ?.let(::normalizeLocalPath)

          File(normalizedOutput).parentFile?.mkdirs()

          val listener = PackProgressListener { fraction, stage ->
            if (cancelFlag.get()) {
              return@PackProgressListener true
            }
            sendEvent(
              "onPackProgress",
              mapOf(
                "requestId" to requestId,
                "fraction" to fraction.coerceIn(0f, 1f).toDouble(),
                "stage" to stage
              )
            )
            cancelFlag.get()
          }

          AegonNative.nativePackFileWithVision(
            normalizedInput,
            visionPath,
            normalizedOutput,
            profile,
            listener
          )
          null
        } finally {
          activePackCancellations.remove(requestId, cancelFlag)
        }
      }
    }

    AsyncFunction("cancelPack") { requestId: String? ->
      if (!requestId.isNullOrBlank()) {
        val flag = activePackCancellations[requestId]
        if (flag != null) {
          flag.set(true)
          true
        } else {
          false
        }
      } else {
        var signalled = false
        activePackCancellations.values.forEach { flag ->
          flag.set(true)
          signalled = true
        }
        signalled
      }
    }

    OnDestroy {
      activeCancellations.values.forEach { it.set(true) }
      activeCancellations.clear()
      sessions.values.forEach { ptr ->
        runCatching { AegonNative.nativeCancelGeneration(ptr) }
      }
      activePackCancellations.values.forEach { it.set(true) }
      activePackCancellations.clear()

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
      packExecutor.shutdown()
    }
  }
}
