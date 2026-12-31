package expo.modules.aegon

import android.app.ActivityManager
import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.Build
import android.util.Log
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
  cause: Throwable? = null,
) : CodedException(code, message, cause)

class AegonModule : Module() {
  companion object {
    private const val LOG_TAG = "Aegon"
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

    private fun parseRoute(name: String?): Int = when (name?.lowercase()) {
      null, "", "auto" -> AegonNative.ROUTE_AUTO
      "npu" -> AegonNative.ROUTE_NPU
      "gpu" -> AegonNative.ROUTE_GPU
      "cpu" -> AegonNative.ROUTE_CPU
      else -> throw IllegalArgumentException("Unsupported Aegon route: '$name'")
    }

    private fun parseSkipRoutes(raw: Any?): Int {
      if (raw == null) return 0
      val list = raw as? List<*>
        ?: throw IllegalArgumentException("skipRoutes must be a list of route names")
      var mask = 0
      for (item in list) {
        val name = item as? String
          ?: throw IllegalArgumentException("skipRoutes entries must be route strings")
        val code = parseRoute(name)
        if (code == AegonNative.ROUTE_AUTO) {
          throw IllegalArgumentException("skipRoutes must not contain 'auto'")
        }
        mask = mask or (1 shl code)
      }
      val allMask =
        (1 shl AegonNative.ROUTE_NPU) or
          (1 shl AegonNative.ROUTE_GPU) or
          (1 shl AegonNative.ROUTE_CPU)
      if ((mask and allMask.inv()) != 0 || mask == allMask) {
        throw IllegalArgumentException("skipRoutes cannot exclude all routes (npu, gpu, cpu)")
      }
      return mask
    }

    private fun routeToString(code: Int): String = when (code) {
      AegonNative.ROUTE_NPU -> "npu"
      AegonNative.ROUTE_GPU -> "gpu"
      AegonNative.ROUTE_CPU -> "cpu"
      else -> "auto"
    }

    private fun eventTypeToString(code: Int): String = when (code) {
      AegonNative.EVENT_YIELDED -> "yielded"
      AegonNative.EVENT_RESUMED -> "resumed"
      AegonNative.EVENT_WAITING -> "waiting"
      AegonNative.EVENT_FELL_BACK -> "fellBack"
      AegonNative.EVENT_RETURNED -> "returned"
      AegonNative.EVENT_NPU_DROPPED -> "npuDropped"
      else -> "yielded"
    }

    private fun reasonToStringOrNull(code: Int): String? = when (code) {
      AegonNative.REASON_NPU_BUSY -> "npuBusy"
      AegonNative.REASON_NPU_FAILED -> "npuFailed"
      AegonNative.REASON_NOT_SUPPORTED -> "notSupported"
      AegonNative.REASON_APP_REQUEST -> "appRequest"
      else -> null
    }

    private fun logLevelToString(code: Int): String = when (code) {
      AegonNative.LOG_LEVEL_WARN -> "warn"
      else -> "info"
    }

    private fun parsePackProfile(name: String?): Int = when (name?.lowercase()) {
      null, "", "q3_m" -> AegonNative.PACK_PROFILE_Q3_M
      "q4" -> AegonNative.PACK_PROFILE_Q4
      "q3_s" -> AegonNative.PACK_PROFILE_Q3_S
      else -> throw IllegalArgumentException("Unsupported Aegon pack profile: '$name'")
    }

    private fun statusErrorKind(status: Int): String = when (status) {
      AegonNative.STATUS_ERR_INVALID_USE -> "invalidUse"
      AegonNative.STATUS_ERR_OUT_OF_MEMORY -> "outOfMemory"
      AegonNative.STATUS_ERR_MODEL_INVALID -> "modelInvalid"
      AegonNative.STATUS_ERR_HARDWARE_FAILED -> "hardwareFailed"
      AegonNative.STATUS_ERR_NPU_BUSY -> "npuBusy"
      AegonNative.STATUS_ERR_ENGINE_BUSY -> "engineBusy"
      AegonNative.STATUS_ERR_CANCELLED -> "cancelled"
      AegonNative.STATUS_ERR_TIMEOUT -> "timeout"
      AegonNative.STATUS_ERR_INPUT -> "input"
      AegonNative.STATUS_ERR_INPUT_TOO_LONG -> "inputTooLong"
      AegonNative.STATUS_ERR_PERMISSION -> "permission"
      else -> "internal"
    }

    private fun imageErrorKind(code: String): String = when (code) {
      "ERR_INVALID_ARG" -> "invalidUse"
      "ERR_OOM" -> "outOfMemory"
      "ERR_IO", "ERR_FORMAT" -> "input"
      else -> "internal"
    }

    private fun normalizeLocalPath(path: String): String {
      return if (path.startsWith("file://", ignoreCase = true)) {
        Uri.parse(path).path ?: path.removePrefix("file://")
      } else {
        path
      }
    }

    private fun modelInfoToMap(info: NativeModelInfo): Map<String, Any> = mapOf(
      "id" to info.id,
      "name" to info.name,
      "family" to info.family,
      "license" to info.license,
      "memoryBytes" to info.memoryBytes.toDouble(),
      "maxContextLen" to info.maxContextLen,
      "vocabSize" to info.vocabSize,
      "hasVision" to info.hasVision,
      "isMoE" to info.isMoE,
      "maxLoops" to info.maxLoops,
      "vtcmBytes" to info.vtcmBytes.toDouble(),
    )

    private fun generateResultToMap(result: NativeGenerateResult): Map<String, Any?> = mapOf(
      "job" to result.job.toDouble(),
      "route" to routeToString(result.route),
      "fellBack" to result.fellBack,
      "fallbackReason" to reasonToStringOrNull(result.fallbackReason),
      "hardwareWaitMs" to result.hardwareWaitMs,
      "firstOutputMs" to result.firstOutputMs,
      "totalMs" to result.totalMs,
      "stopped" to result.stopped,
      "prefillTokens" to result.prefillTokens,
      "prefillMs" to result.prefillMs,
      "decodeTokens" to result.decodeTokens,
      "decodeMs" to result.decodeMs,
      "vtcmBytes" to result.vtcmBytes.toDouble(),
    )

    private fun statsToMap(stats: NativeStats): Map<String, Any> = mapOf(
      "route" to routeToString(stats.route),
      "prefillTokens" to stats.prefillTokens,
      "prefillMs" to stats.prefillMs,
      "decodeTokens" to stats.decodeTokens,
      "decodeMs" to stats.decodeMs,
      "vtcmBytes" to stats.vtcmBytes.toDouble(),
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
      "plainMs" to stats.plainMs,
    )

    private fun visionStatsToMap(stats: NativeVisionStats): Map<String, Any> = mapOf(
      "images" to stats.images,
      "imageTokens" to stats.imageTokens,
      "encodeMs" to stats.encodeMs,
      "loadMs" to stats.loadMs,
      "encoderRoute" to routeToString(stats.encoderRoute),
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
          "Invalid $label.",
        )
      }
      val result = HashMap<String, Any?>(raw.size)
      for ((k, v) in raw) {
        if (k !is String) {
          throw ModelFileDownloadException(
            ModelFileDownloadException.Kind.INVALID,
            "Invalid $label key.",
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
          "Missing or invalid $label.",
        )
      }
      return value
    }

    private fun parseRequiredPositiveLong(map: Map<String, Any?>, key: String, label: String): Long {
      val value = map[key]
      if (value !is Number) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.INVALID,
          "Missing or invalid $label.",
        )
      }
      val d = value.toDouble()
      if (!d.isFinite() || d % 1.0 != 0.0 || d <= 0.0 || d > Long.MAX_VALUE.toDouble()) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.INVALID,
          "Invalid $label.",
        )
      }
      val parsed = value.toLong()
      if (parsed <= 0L) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.INVALID,
          "Invalid $label.",
        )
      }
      return parsed
    }

    private data class ParsedDownloadPlan(
      val modelFile: File,
      val drafterDir: File?,
      val requests: List<ModelFileRequest>,
    )

    private fun parseDownloadPlan(
      dir: File,
      spec: Map<String, Any?>,
      includeDrafter: Boolean,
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
          sha256 = sha256,
        ),
      )
      var drafterDir: File? = null
      val rawDrafter = spec["drafter"]
      if (includeDrafter && rawDrafter != null) {
        val drafterMap = asStringKeyMap(rawDrafter, "drafter specification")
        val rawFiles = drafterMap["files"]
        if (rawFiles !is List<*>) {
          throw ModelFileDownloadException(
            ModelFileDownloadException.Kind.INVALID,
            "Missing or invalid drafter files.",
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
              sha256 = parseRequiredString(fileMap, "sha256", "drafter file sha256"),
            )
          }
          drafterDir = targetDrafterDir
        }
      }
      return ParsedDownloadPlan(
        modelFile = File(dir, fileName),
        drafterDir = drafterDir,
        requests = requests,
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
          e,
        )
      } ?: throw ModelFileDownloadException(
        ModelFileDownloadException.Kind.IO,
        "ConnectivityManager is unavailable.",
      )
      val network = try {
        cm.activeNetwork
      } catch (e: SecurityException) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.IO,
          "wifiOnly requires android.permission.ACCESS_NETWORK_STATE permission.",
          e,
        )
      } ?: throw ModelFileDownloadException(
        ModelFileDownloadException.Kind.IO,
        "No active Wi-Fi or Ethernet connection.",
      )
      val capabilities = try {
        cm.getNetworkCapabilities(network)
      } catch (e: SecurityException) {
        throw ModelFileDownloadException(
          ModelFileDownloadException.Kind.IO,
          "wifiOnly requires android.permission.ACCESS_NETWORK_STATE permission.",
          e,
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
          "wifiOnly is set, but the active network is not Wi-Fi or Ethernet.",
        )
      }
      return { url -> network.openConnection(url) as HttpURLConnection }
    }

    private fun defaultLogcat(level: Int, message: String) {
      if (level == AegonNative.LOG_LEVEL_WARN) {
        Log.w(LOG_TAG, message)
      } else {
        Log.i(LOG_TAG, message)
      }
    }
  }

  private val idCounter = AtomicLong(0L)
  private val inferenceThreadCounter = AtomicLong(0L)
  private val downloadThreadCounter = AtomicLong(0L)
  private val engines = ConcurrentHashMap<String, Long>()
  private val sessions = ConcurrentHashMap<String, Long>()
  private val activeStopFlags = ConcurrentHashMap<String, AtomicBoolean>()
  private val activePackCancellations = ConcurrentHashMap<String, AtomicBoolean>()
  private val activeDownloadCancellations = ConcurrentHashMap<String, ModelFileDownloadControl>()

  private val inferenceExecutor: ExecutorService = Executors.newCachedThreadPool { runnable ->
    val threadNum = inferenceThreadCounter.incrementAndGet()
    Thread(null, runnable, "aegon-worker-$threadNum", INFERENCE_STACK_SIZE_BYTES).apply {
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
      AegonCodedException(statusErrorKind(err.statusCode), msg, err)
    }
    is ImageDecodeException -> {
      AegonCodedException(imageErrorKind(err.errorCode), err.message ?: "Image decode failed", err)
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
      AegonCodedException("invalidUse", err.message ?: "Invalid argument", err)
    }
    is IOException -> {
      AegonCodedException("input", err.message ?: "I/O error", err)
    }
    is OutOfMemoryError -> {
      AegonCodedException("outOfMemory", err.message ?: "Out of memory", err)
    }
    else -> {
      AegonCodedException("internal", err.message ?: err.javaClass.simpleName, err)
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

  private fun decodeImages(
    context: Context,
    rawImages: Any?,
  ): List<DecodedImageRgb> {
    if (rawImages == null) return emptyList()
    val list = rawImages as? List<*>
      ?: throw IllegalArgumentException("images must be a list")
    return list.map { raw ->
      val entry = raw as? Map<*, *>
        ?: throw IllegalArgumentException("Each image entry must be a map")
      val uri = (entry["uri"] as? String)
        ?: throw IllegalArgumentException("Each image entry must contain a string 'uri'")
      val maxTokens = (entry["maxTokens"] as? Number)?.toInt() ?: 0
      ImageDecoder.decodeToRgb(context, uri, maxTokens)
    }
  }

  private fun buildTokenCallback(
    requestId: String,
    stopFlag: AtomicBoolean,
  ): TokenCallback = TokenCallback { tokenId, text ->
    if (stopFlag.get()) {
      return@TokenCallback false
    }
    sendEvent(
      "onToken",
      mapOf(
        "requestId" to requestId,
        "tokenId" to tokenId,
        "text" to text,
      ),
    )
    !stopFlag.get()
  }

  override fun definition() = ModuleDefinition {
    Name("ExpoAegon")

    Property("IMAGE_MARKER") {
      AegonNative.IMAGE_MARKER
    }

    Property("CURRENT_JOB") {
      AegonNative.CURRENT_JOB.toDouble()
    }

    Events("onToken", "onHardwareEvent", "onLog", "onPackProgress", "onDownloadProgress")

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

    Function("isSupported") { route: String ->
      when (parseRoute(route)) {
        AegonNative.ROUTE_AUTO, AegonNative.ROUTE_CPU -> true
        AegonNative.ROUTE_NPU -> HexagonSupport.isHexagonAvailable()
        AegonNative.ROUTE_GPU -> Build.SUPPORTED_ABIS?.contains("arm64-v8a") == true
        else -> false
      }
    }

    Function("abiVersion") {
      AegonNative.nativeAbiVersion()
    }

    Function("statusName") { status: Int ->
      AegonNative.nativeStatusName(status)
    }

    Function("setLogger") { enabled: Boolean ->
      if (enabled) {
        AegonNative.nativeLogSet { level, message ->
          runCatching {
            sendEvent(
              "onLog",
              mapOf(
                "level" to logLevelToString(level),
                "message" to message,
              ),
            )
          }
        }
      } else {
        AegonNative.nativeLogSet(::defaultLogcat)
      }
    }

    AsyncFunction("verifyModel") { modelPath: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        AegonNative.nativeVerifyModel(normalizeLocalPath(modelPath))
        null
      }
    }

    AsyncFunction("load") { modelPath: String, options: Map<String, Any?>?, promise: Promise ->
      val context = try {
        requireContext()
      } catch (t: Throwable) {
        rejectWithError(promise, t)
        return@AsyncFunction
      }

      runOnExecutor(inferenceExecutor, promise) {
        val route = parseRoute(options?.get("route") as? String)
        val threads = (options?.get("threads") as? Number)?.toInt() ?: 0
        val lowPriority = (options?.get("lowPriority") as? Boolean) ?: true
        val npuWaitMs = (options?.get("npuWaitMs") as? Number)?.toInt() ?: 2000
        val skipRoutes = parseSkipRoutes(options?.get("skipRoutes"))
        val explicitDspDir = (options?.get("dspLibDir") as? String)
          ?.takeIf { it.isNotBlank() }
          ?.let(::normalizeLocalPath)
        val explicitVkCache = (options?.get("vkCachePath") as? String)
          ?.takeIf { it.isNotBlank() }
          ?.let(::normalizeLocalPath)
        val maxContextLen = (options?.get("maxContextLen") as? Number)?.toInt() ?: 0
        val speculativeMode = parseSpeculativeMode(options?.get("speculativeMode"))
        val moeTopK = (options?.get("moeTopK") as? Number)?.toInt() ?: 0

        val needsDsp = route == AegonNative.ROUTE_NPU ||
          (route == AegonNative.ROUTE_AUTO && (skipRoutes and (1 shl AegonNative.ROUTE_NPU)) == 0)
        val dspLibDir = if (needsDsp) {
          explicitDspDir ?: DspAssets.ensureExtracted(context)
        } else {
          explicitDspDir
        }
        val vkCachePath = explicitVkCache ?: File(context.cacheDir, VK_CACHE_FILENAME).absolutePath

        val enginePtr = AegonNative.nativeLoad(
          modelPath = normalizeLocalPath(modelPath),
          route = route,
          threads = threads,
          lowPriority = lowPriority,
          npuWaitMs = npuWaitMs,
          skipRoutes = skipRoutes,
          dspLibDir = dspLibDir,
          vkCachePath = vkCachePath,
          maxContextLen = maxContextLen,
          speculativeMode = speculativeMode,
          moeTopK = moeTopK,
        )
        val engineId = nextHandle("eng")
        engines[engineId] = enginePtr
        AegonNative.nativeSetHardwareListener(enginePtr) { type, eventRoute, reason, waitedMs, job ->
          runCatching {
            sendEvent(
              "onHardwareEvent",
              mapOf(
                "engineId" to engineId,
                "type" to eventTypeToString(type),
                "route" to routeToString(eventRoute),
                "reason" to reasonToStringOrNull(reason),
                "waitedMs" to waitedMs,
                "job" to job.toDouble(),
              ),
            )
          }
        }
        val info = AegonNative.nativeGetModelInfo(enginePtr)
        val resolvedRoute = AegonNative.nativeGetRoute(enginePtr)
        mapOf(
          "engineId" to engineId,
          "route" to routeToString(resolvedRoute),
          "model" to modelInfoToMap(info),
        )
      }
    }

    AsyncFunction("unload") { engineId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = engines.remove(engineId)
        if (ptr != null) {
          AegonNative.nativeUnload(ptr)
        }
        null
      }
    }

    AsyncFunction("getModelInfo") { engineId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = engines[engineId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed engine handle: $engineId")
        modelInfoToMap(AegonNative.nativeGetModelInfo(ptr))
      }
    }

    AsyncFunction("getRoute") { engineId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = engines[engineId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed engine handle: $engineId")
        routeToString(AegonNative.nativeGetRoute(ptr))
      }
    }

    AsyncFunction("isHardwareYielded") { engineId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = engines[engineId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed engine handle: $engineId")
        AegonNative.nativeIsYielded(ptr)
      }
    }

    AsyncFunction("yieldHardware") { engineId: String, timeoutMs: Int, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = engines[engineId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed engine handle: $engineId")
        AegonNative.nativeYield(ptr, timeoutMs)
      }
    }

    AsyncFunction("resumeHardware") { engineId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = engines[engineId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed engine handle: $engineId")
        AegonNative.nativeResume(ptr)
        null
      }
    }

    AsyncFunction("cancel") { engineId: String, job: Double ->
      val ptr = engines[engineId] ?: return@AsyncFunction
      AegonNative.nativeCancel(ptr, job.toLong())
    }

    AsyncFunction("stopGeneration") { requestId: String ->
      val flag = activeStopFlags[requestId] ?: return@AsyncFunction false
      flag.set(true)
      true
    }

    AsyncFunction("modelHasVision") { engineId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = engines[engineId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed engine handle: $engineId")
        AegonNative.nativeModelHasVision(ptr)
      }
    }

    AsyncFunction("modelMaxContext") { route: String, modelPath: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        AegonNative.nativeModelMaxContext(parseRoute(route), normalizeLocalPath(modelPath))
      }
    }

    AsyncFunction("tokenize") { engineId: String, text: String, addBos: Boolean, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = engines[engineId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed engine handle: $engineId")
        AegonNative.nativeTokenize(ptr, text.toByteArray(Charsets.UTF_8), addBos).toList()
      }
    }

    AsyncFunction("generate") {
        engineId: String,
        prompt: String,
        options: Map<String, Any?>?,
        requestId: String,
        promise: Promise ->
      val context = try {
        requireContext()
      } catch (t: Throwable) {
        rejectWithError(promise, t)
        return@AsyncFunction
      }

      val stopFlag = AtomicBoolean(false)
      activeStopFlags[requestId] = stopFlag

      runOnExecutor(inferenceExecutor, promise) {
        try {
          val enginePtr = engines[engineId]
            ?: throw AegonCodedException("invalidUse", "Unknown or closed engine handle: $engineId")
          val decoded = decodeImages(context, options?.get("images"))
          val job = (options?.get("job") as? Number)?.toLong() ?: AegonNative.CURRENT_JOB
          val maxNewTokens = (options?.get("maxNewTokens") as? Number)?.toInt() ?: 256
          val maxContextLen = (options?.get("maxContextLen") as? Number)?.toInt() ?: 0
          val temperature = (options?.get("temperature") as? Number)?.toFloat() ?: 0.0f
          val topP = (options?.get("topP") as? Number)?.toFloat() ?: 0.95f
          val topK = (options?.get("topK") as? Number)?.toInt() ?: 64
          val seed = (options?.get("seed") as? Number)?.toLong() ?: 0L
          val speculativeMode = parseSpeculativeMode(options?.get("speculativeMode"))

          val result = AegonNative.nativeGenerate(
            enginePtr = enginePtr,
            promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
            imagesRgb = if (decoded.isEmpty()) null else Array(decoded.size) { decoded[it].rgb },
            widths = if (decoded.isEmpty()) null else IntArray(decoded.size) { decoded[it].width },
            heights = if (decoded.isEmpty()) null else IntArray(decoded.size) { decoded[it].height },
            maxTokensPerImage = if (decoded.isEmpty()) null else IntArray(decoded.size) { decoded[it].maxTokens },
            job = job,
            maxNewTokens = maxNewTokens,
            maxContextLen = maxContextLen,
            temperature = temperature,
            topP = topP,
            topK = topK,
            seed = seed,
            speculativeMode = speculativeMode,
            callback = buildTokenCallback(requestId, stopFlag),
          )
          generateResultToMap(result)
        } finally {
          activeStopFlags.remove(requestId, stopFlag)
        }
      }
    }

    AsyncFunction("trimMemory") { level: Int, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        AegonNative.nativeTrimMemory(level).toDouble()
      }
    }

    AsyncFunction("createSession") { engineId: String, options: Map<String, Any?>?, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val enginePtr = engines[engineId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed engine handle: $engineId")
        val maxContextLen = (options?.get("maxContextLen") as? Number)?.toInt() ?: 0
        val temperature = (options?.get("temperature") as? Number)?.toFloat() ?: 0.0f
        val topP = (options?.get("topP") as? Number)?.toFloat() ?: 0.95f
        val topK = (options?.get("topK") as? Number)?.toInt() ?: 64
        val seed = (options?.get("seed") as? Number)?.toLong() ?: 0L
        val speculativeMode = parseSpeculativeMode(options?.get("speculativeMode"))

        val sessionPtr = AegonNative.nativeSessionCreate(
          enginePtr = enginePtr,
          maxContextLen = maxContextLen,
          temperature = temperature,
          topP = topP,
          topK = topK,
          seed = seed,
          speculativeMode = speculativeMode,
        )
        val handle = nextHandle("ses")
        sessions[handle] = sessionPtr
        handle
      }
    }

    AsyncFunction("destroySession") { sessionId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions.remove(sessionId)
        if (ptr != null) {
          AegonNative.nativeSessionDestroy(ptr)
        }
        null
      }
    }

    AsyncFunction("resetSession") { sessionId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        AegonNative.nativeSessionReset(ptr)
        null
      }
    }

    AsyncFunction("sessionMaxContext") { sessionId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        AegonNative.nativeSessionMaxContext(ptr)
      }
    }

    AsyncFunction("setSampling") {
        sessionId: String,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        AegonNative.nativeSessionSetSampling(ptr, temperature, topP, topK, seed)
        null
      }
    }

    AsyncFunction("setDraftModel") { sessionId: String, draftModelDir: String?, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        val normalizedDir = draftModelDir
          ?.takeIf { it.isNotBlank() }
          ?.let(::normalizeLocalPath)
        AegonNative.nativeSessionSetDraftModel(ptr, normalizedDir)
        null
      }
    }

    AsyncFunction("setLoops") { sessionId: String, loops: Int, shareAttentionCache: Boolean, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        AegonNative.nativeSessionSetLoops(ptr, loops, shareAttentionCache)
        null
      }
    }

    AsyncFunction("getLoops") { sessionId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        val pair = AegonNative.nativeSessionGetLoops(ptr)
        mapOf("loops" to pair[0], "maxLoops" to pair[1])
      }
    }

    AsyncFunction("prefill") { sessionId: String, tokens: List<Int>, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        AegonNative.nativeSessionPrefill(ptr, tokens.toIntArray())
        null
      }
    }

    AsyncFunction("prefillMultimodal") {
        sessionId: String,
        prompt: String,
        images: List<Map<String, Any?>>,
        promise: Promise ->
      val context = try {
        requireContext()
      } catch (t: Throwable) {
        rejectWithError(promise, t)
        return@AsyncFunction
      }
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        val decoded = decodeImages(context, images)
        AegonNative.nativeSessionPrefillMultimodal(
          sessionPtr = ptr,
          promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
          imagesRgb = Array(decoded.size) { decoded[it].rgb },
          widths = IntArray(decoded.size) { decoded[it].width },
          heights = IntArray(decoded.size) { decoded[it].height },
          maxTokensPerImage = IntArray(decoded.size) { decoded[it].maxTokens },
        )
        null
      }
    }

    AsyncFunction("decodeStep") { sessionId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        AegonNative.nativeSessionDecodeStep(ptr)
      }
    }

    AsyncFunction("sessionGenerate") {
        sessionId: String,
        prompt: String,
        options: Map<String, Any?>?,
        requestId: String,
        promise: Promise ->
      val context = try {
        requireContext()
      } catch (t: Throwable) {
        rejectWithError(promise, t)
        return@AsyncFunction
      }

      val stopFlag = AtomicBoolean(false)
      activeStopFlags[requestId] = stopFlag

      runOnExecutor(inferenceExecutor, promise) {
        try {
          val sessionPtr = sessions[sessionId]
            ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
          val decoded = decodeImages(context, options?.get("images"))
          val job = (options?.get("job") as? Number)?.toLong() ?: AegonNative.CURRENT_JOB
          val maxNewTokens = (options?.get("maxNewTokens") as? Number)?.toInt() ?: 256
          val maxContextLen = (options?.get("maxContextLen") as? Number)?.toInt() ?: 0
          val temperature = (options?.get("temperature") as? Number)?.toFloat() ?: 0.0f
          val topP = (options?.get("topP") as? Number)?.toFloat() ?: 0.95f
          val topK = (options?.get("topK") as? Number)?.toInt() ?: 64
          val seed = (options?.get("seed") as? Number)?.toLong() ?: 0L
          val speculativeMode = parseSpeculativeMode(options?.get("speculativeMode"))

          val result = AegonNative.nativeSessionGenerate(
            sessionPtr = sessionPtr,
            promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
            imagesRgb = if (decoded.isEmpty()) null else Array(decoded.size) { decoded[it].rgb },
            widths = if (decoded.isEmpty()) null else IntArray(decoded.size) { decoded[it].width },
            heights = if (decoded.isEmpty()) null else IntArray(decoded.size) { decoded[it].height },
            maxTokensPerImage = if (decoded.isEmpty()) null else IntArray(decoded.size) { decoded[it].maxTokens },
            job = job,
            maxNewTokens = maxNewTokens,
            maxContextLen = maxContextLen,
            temperature = temperature,
            topP = topP,
            topK = topK,
            seed = seed,
            speculativeMode = speculativeMode,
            callback = buildTokenCallback(requestId, stopFlag),
          )
          generateResultToMap(result)
        } finally {
          activeStopFlags.remove(requestId, stopFlag)
        }
      }
    }

    AsyncFunction("getStats") { sessionId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        statsToMap(AegonNative.nativeSessionGetStats(ptr))
      }
    }

    AsyncFunction("getSpecStats") { sessionId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        specStatsToMap(AegonNative.nativeSessionGetSpecStats(ptr))
      }
    }

    AsyncFunction("getVisionStats") { sessionId: String, promise: Promise ->
      runOnExecutor(inferenceExecutor, promise) {
        val ptr = sessions[sessionId]
          ?: throw AegonCodedException("invalidUse", "Unknown or closed session handle: $sessionId")
        visionStatsToMap(AegonNative.nativeSessionGetVisionStats(ptr))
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
            throw AegonCodedException("cancelled", "Packing cancelled before start")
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
              return@PackProgressListener false
            }
            sendEvent(
              "onPackProgress",
              mapOf(
                "requestId" to requestId,
                "fraction" to fraction.coerceIn(0f, 1f).toDouble(),
                "stage" to stage,
              ),
            )
            !cancelFlag.get()
          }

          AegonNative.nativePackFileWithVision(
            normalizedInput,
            visionPath,
            normalizedOutput,
            profile,
            listener,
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
              "Download cancelled before start.",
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
                  "fraction" to progress.fraction.toDouble(),
                ),
              )
            },
          )
          mapOf(
            "modelPath" to plan.modelFile.absolutePath,
            "drafterDir" to plan.drafterDir?.absolutePath,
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
      activeStopFlags.values.forEach { it.set(true) }
      activeStopFlags.clear()
      activePackCancellations.values.forEach { it.set(true) }
      activePackCancellations.clear()
      activeDownloadCancellations.values.forEach { it.cancel() }
      activeDownloadCancellations.clear()

      runCatching { AegonNative.nativeLogSet(null) }

      sessions.keys.toList().forEach { id ->
        sessions.remove(id)?.let { ptr ->
          runCatching { AegonNative.nativeSessionDestroy(ptr) }
        }
      }
      engines.keys.toList().forEach { id ->
        engines.remove(id)?.let { ptr ->
          runCatching { AegonNative.nativeUnload(ptr) }
        }
      }

      inferenceExecutor.shutdown()
      packExecutor.shutdown()
      downloadExecutor.shutdown()
    }
  }
}
