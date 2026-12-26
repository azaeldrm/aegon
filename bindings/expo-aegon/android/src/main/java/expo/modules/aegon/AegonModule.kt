package expo.modules.aegon

import android.app.ActivityManager
import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import expo.modules.kotlin.Promise
import expo.modules.kotlin.exception.CodedException
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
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
    private const val DEFAULT_MODELS_DIR_NAME = "aegon-models"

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
      else -> throw IllegalArgumentException("Unsupported Aegon backend: '$name'")
    }

    private fun backendToString(code: Int): String = when (code) {
      AegonNative.BACKEND_CPU -> "cpu"
      AegonNative.BACKEND_HEXAGON -> "hexagon"
      AegonNative.BACKEND_VULKAN -> "vulkan"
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

    private fun resolveModelsDir(context: Context, modelDir: String?): File {
      val normalized = modelDir?.takeIf { it.isNotBlank() }?.let(::normalizeLocalPath)
      return if (normalized != null) {
        File(normalized)
      } else {
        File((context.applicationContext ?: context).filesDir, DEFAULT_MODELS_DIR_NAME)
      }
    }

    private fun drafterDirName(specId: String): String = "$specId-drafter"

    private fun asStringKeyMap(raw: Any?, label: String): Map<String, Any?> {
      if (raw !is Map<*, *>) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.INVALID,
          "Invalid $label."
        )
      }
      val result = HashMap<String, Any?>(raw.size)
      for ((k, v) in raw) {
        if (k !is String) {
          throw ModelFileDownloadException(
            ModelFileDownloadException.Kind.INVALID,
            "Invalid $label key."
          )
        }
        result[k] = v
      }
      return result
    }

    private fun parseRequiredString(map: Map<String, Any?>, key: String, label: String): String {
      val value = map[key]
      if (value !is String || value.isBlank()) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.INVALID,
          "Missing or invalid $label."
        )
      }
      return value
    }

    private fun parseRequiredPositiveLong(map: Map<String, Any?>, key: String, label: String): Long {
      val value = map[key]
      if (value !is Number) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.INVALID,
          "Missing or invalid $label."
        )
      }
      val d = value.toDouble()
      if (!d.isFinite() || d % 1.0 != 0.0 || d <= 0.0 || d > Long.MAX_VALUE.toDouble()) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.INVALID,
          "Invalid $label."
        )
      }
      val parsed = value.toLong()
      if (parsed <= 0L) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.INVALID,
          "Invalid $label."
        )
      }
      return parsed
    }

    private data class ParsedDownloadPlan(
      val modelFile: File,
      val drafterDir: File?,
      val requests: List<ModelFileRequest>
    )

    private fun parseDownloadPlan(
      dir: File,
      spec: Map<String, Any?>,
      includeDrafter: Boolean
    ): ParsedDownloadPlan {
      val specId = parseRequiredString(spec, "id", "model id")
      val fileName = parseRequiredString(spec, "fileName", "model fileName")
      val url = parseRequiredString(spec, "url", "model url")
      val sizeBytes = parseRequiredPositiveLong(spec, "sizeBytes", "model sizeBytes")
      val sha256 = parseRequiredString(spec, "sha256", "model sha256")
      val requests = mutableListOf(
        ModelFileRequest(
          targetDir = dir,
          fileName = fileName,
          url = url,
          sizeBytes = sizeBytes,
          sha256 = sha256
        )
      )
      var drafterDir: File? = null
      val rawDrafter = spec["drafter"]
      if (includeDrafter && rawDrafter != null) {
        val drafterMap = asStringKeyMap(rawDrafter, "drafter specification")
        val rawFiles = drafterMap["files"]
        if (rawFiles !is List<*>) {
          throw ModelFileDownloadException(
            ModelFileDownloadException.Kind.INVALID,
            "Missing or invalid drafter files."
          )
        }
        if (rawFiles.isNotEmpty()) {
          val dName = drafterDirName(specId)
          ModelFileDownloader.validatePlainName(dName, "drafter directory name")
          val targetDrafterDir = File(dir, dName)
          for (entry in rawFiles) {
            val fileMap = asStringKeyMap(entry, "drafter file entry")
            requests += ModelFileRequest(
              targetDir = targetDrafterDir,
              fileName = parseRequiredString(fileMap, "name", "drafter file name"),
              url = parseRequiredString(fileMap, "url", "drafter file url"),
              sizeBytes = parseRequiredPositiveLong(fileMap, "sizeBytes", "drafter file sizeBytes"),
              sha256 = parseRequiredString(fileMap, "sha256", "drafter file sha256")
            )
          }
          drafterDir = targetDrafterDir
        }
      }
      return ParsedDownloadPlan(
        modelFile = File(dir, fileName),
        drafterDir = drafterDir,
        requests = requests
      )
    }

    private fun resolveConnectionFactory(context: Context, wifiOnly: Boolean): (URL) -> HttpURLConnection {
      if (!wifiOnly) {
        return { it.openConnection() as HttpURLConnection }
      }
      val ctx = context.applicationContext ?: context
      val cm = try {
        ctx.getSystemService(ConnectivityManager::class.java)
      } catch (e: SecurityException) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.IO,
          "wifiOnly requires android.permission.ACCESS_NETWORK_STATE permission.",
          e
        )
      } ?: throw ModelFileDownloadException(
        ModelFileDownloadException.Kind.IO,
        "ConnectivityManager is unavailable."
      )
      val network = try {
        cm.activeNetwork
      } catch (e: SecurityException) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.IO,
          "wifiOnly requires android.permission.ACCESS_NETWORK_STATE permission.",
          e
        )
      } ?: throw ModelFileDownloadException(
        ModelFileDownloadException.Kind.IO,
        "No active Wi-Fi or Ethernet connection."
      )
      val capabilities = try {
        cm.getNetworkCapabilities(network)
      } catch (e: SecurityException) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.IO,
          "wifiOnly requires android.permission.ACCESS_NETWORK_STATE permission.",
          e
        )
      }
      val isWifiOrEthernet = capabilities != null &&
        capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
        (
          capabilities.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ||
            capabilities.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)
          )
      if (!isWifiOrEthernet) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.IO,
          "wifiOnly is set, but the active network is not Wi-Fi or Ethernet."
        )
      }
      return { url -> network.openConnection(url) as HttpURLConnection }
    }
  }

  private val idCounter = AtomicLong(0L)
  private val downloadThreadCounter = AtomicLong(0L)
  private val engines = ConcurrentHashMap<String, Long>()
  private val models = ConcurrentHashMap<String, Long>()
  private val sessions = ConcurrentHashMap<String, Long>()
  private val activeCancellations = ConcurrentHashMap<String, AtomicBoolean>()
  private val activePackCancellations = ConcurrentHashMap<String, AtomicBoolean>()
  private val activeDownloadCancellations = ConcurrentHashMap<String, ModelFileDownloadControl>()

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

  private val downloadExecutor: ExecutorService = Executors.newCachedThreadPool { runnable ->
    val threadNum = downloadThreadCounter.incrementAndGet()
    Thread(runnable, "aegon-downloader-$threadNum").apply {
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
    is ModelFileDownloadException -> {
      val code = when (err.kind) {
        ModelFileDownloadException.Kind.CANCELLED -> "ERR_CANCELLED"
        ModelFileDownloadException.Kind.INVALID -> "ERR_INVALID_ARG"
        ModelFileDownloadException.Kind.IO -> "ERR_IO"
      }
      AegonCodedException(code, err.message ?: "Download failed", err)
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

    Events("onToken", "onPackProgress", "onDownloadProgress")

    Function("getDeviceTotalRamBytes") {
      val context = requireContext()
      val ctx = context.applicationContext ?: context
      val am = ctx.getSystemService(ActivityManager::class.java)
        ?: throw IllegalStateException("ActivityManager is unavailable")
      val info = ActivityManager.MemoryInfo()
      am.getMemoryInfo(info)
      info.totalMem.toDouble()
    }

    Function("isHexagonAvailable") {
      HexagonSupport.isHexagonAvailable()
    }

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

    AsyncFunction("downloadModel") {
        spec: Map<String, Any?>,
        options: Map<String, Any?>?,
        requestId: String,
        promise: Promise ->

      val context = try {
        requireContext()
      } catch (t: Throwable) {
        rejectWithError(promise, t)
        return@AsyncFunction
      }

      val control = ModelFileDownloadControl()
      activeDownloadCancellations[requestId] = control

      runOnExecutor(downloadExecutor, promise) {
        try {
          if (control.isCancelled) {
            throw ModelFileDownloadException(
              ModelFileDownloadException.Kind.CANCELLED,
              "Download cancelled before start."
            )
          }
          val includeDrafter = (options?.get("includeDrafter") as? Boolean) ?: true
          val wifiOnly = (options?.get("wifiOnly") as? Boolean) ?: false
          val dir = resolveModelsDir(context, options?.get("modelDir") as? String)
          val plan = parseDownloadPlan(dir, spec, includeDrafter)
          val connectionFactory = resolveConnectionFactory(context, wifiOnly)
          val downloader = ModelFileDownloader(connectionFactory = connectionFactory)
          downloader.downloadBatch(
            requests = plan.requests,
            control = control,
            onProgress = { progress ->
              sendEvent(
                "onDownloadProgress",
                mapOf(
                  "requestId" to requestId,
                  "phase" to when (progress.phase) {
                    ModelFileDownloadPhase.DOWNLOADING -> "downloading"
                    ModelFileDownloadPhase.VERIFYING -> "verifying"
                  },
                  "fileName" to progress.fileName,
                  "bytesDone" to progress.bytesDone.toDouble(),
                  "totalBytes" to progress.totalBytes.toDouble(),
                  "fraction" to progress.fraction.toDouble()
                )
              )
            }
          )
          mapOf(
            "modelPath" to plan.modelFile.absolutePath,
            "drafterDir" to plan.drafterDir?.absolutePath
          )
        } finally {
          activeDownloadCancellations.remove(requestId, control)
        }
      }
    }

    AsyncFunction("cancelDownload") { requestId: String? ->
      if (!requestId.isNullOrBlank()) {
        val control = activeDownloadCancellations[requestId]
        if (control != null) {
          control.cancel()
          true
        } else {
          false
        }
      } else {
        var signalled = false
        activeDownloadCancellations.values.forEach { control ->
          control.cancel()
          signalled = true
        }
        signalled
      }
    }

    AsyncFunction("isModelDownloaded") {
        spec: Map<String, Any?>,
        options: Map<String, Any?>?,
        promise: Promise ->

      val context = try {
        requireContext()
      } catch (t: Throwable) {
        rejectWithError(promise, t)
        return@AsyncFunction
      }

      runOnExecutor(downloadExecutor, promise) {
        val includeDrafter = (options?.get("includeDrafter") as? Boolean) ?: true
        val dir = resolveModelsDir(context, options?.get("modelDir") as? String)
        val plan = parseDownloadPlan(dir, spec, includeDrafter)
        val downloader = ModelFileDownloader()
        plan.requests.all { downloader.isVerified(it) }
      }
    }

    AsyncFunction("deleteDownloadedModel") {
        spec: Map<String, Any?>,
        options: Map<String, Any?>?,
        promise: Promise ->

      val context = try {
        requireContext()
      } catch (t: Throwable) {
        rejectWithError(promise, t)
        return@AsyncFunction
      }

      runOnExecutor(downloadExecutor, promise) {
        val specId = parseRequiredString(spec, "id", "model id")
        val fileName = parseRequiredString(spec, "fileName", "model fileName")
        val dName = drafterDirName(specId)
        ModelFileDownloader.validatePlainName(fileName, "file name")
        ModelFileDownloader.validatePlainName(dName, "drafter directory name")
        val dir = resolveModelsDir(context, options?.get("modelDir") as? String)
        val downloader = ModelFileDownloader()
        var deleted = downloader.deleteFiles(dir, fileName)
        val drafterDir = File(dir, dName)
        if (drafterDir.exists() && drafterDir.deleteRecursively()) {
          deleted = true
        }
        deleted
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
      activeDownloadCancellations.values.forEach { it.cancel() }
      activeDownloadCancellations.clear()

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
      downloadExecutor.shutdown()
    }
  }
}
