package dev.aegoninfer.aegon.flutter

import dev.aegoninfer.aegon.Aegon
import dev.aegoninfer.aegon.AegonDownloadControl
import dev.aegoninfer.aegon.AegonDownloadPhase
import dev.aegoninfer.aegon.AegonDownloadProgressCallback
import dev.aegoninfer.aegon.AegonDownloadedModel
import dev.aegoninfer.aegon.AegonDrafterFile
import dev.aegoninfer.aegon.AegonDrafterSpec
import dev.aegoninfer.aegon.AegonException
import dev.aegoninfer.aegon.AegonImage
import dev.aegoninfer.aegon.AegonModelSpec
import dev.aegoninfer.aegon.AegonOptions
import dev.aegoninfer.aegon.AegonPackProfile
import dev.aegoninfer.aegon.AegonPackProgressCallback
import dev.aegoninfer.aegon.AegonSessionOptions
import dev.aegoninfer.aegon.AegonSpecStats
import dev.aegoninfer.aegon.AegonStats
import dev.aegoninfer.aegon.AegonTrimLevel
import dev.aegoninfer.aegon.AegonVisionStats
import dev.aegoninfer.aegon.ErrorKind
import dev.aegoninfer.aegon.GenerateListener
import dev.aegoninfer.aegon.GenerateOptions
import dev.aegoninfer.aegon.GenerateResult
import dev.aegoninfer.aegon.HardwareEvent
import dev.aegoninfer.aegon.HardwareEventType
import dev.aegoninfer.aegon.HardwareListener
import dev.aegoninfer.aegon.HardwareReason
import dev.aegoninfer.aegon.LogLevel
import dev.aegoninfer.aegon.LogListener
import dev.aegoninfer.aegon.ModelInfo
import dev.aegoninfer.aegon.Route
import dev.aegoninfer.aegon.SpeculativeMode
import dev.aegoninfer.aegon.nextJob
import java.io.File
import java.io.IOException
import java.net.URI
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

internal data class MappedError(
    val code: String,
    val message: String,
    val retryable: Boolean = false,
)

internal sealed class ImageSpec {
    data class UriSpec(val uri: String, val maxTokens: Int) : ImageSpec()

    data class RgbSpec(val image: AegonImage) : ImageSpec()
}

internal fun normalizeLocalPath(path: String): String {
    if (!path.startsWith("file://", ignoreCase = true)) {
        return path
    }
    return runCatching { URI(path).path }
        .getOrNull()
        ?.takeIf { it.isNotEmpty() }
        ?: path.substring("file://".length)
}

internal fun mapAegonError(error: Throwable): MappedError = when (error) {
    is AegonException -> {
        val code = when (error.kind) {
            ErrorKind.INVALID_USE -> AegonContract.ERROR_INVALID_USE
            ErrorKind.OUT_OF_MEMORY -> AegonContract.ERROR_OUT_OF_MEMORY
            ErrorKind.MODEL_INVALID -> AegonContract.ERROR_MODEL_INVALID
            ErrorKind.HARDWARE_FAILED -> AegonContract.ERROR_HARDWARE_FAILED
            ErrorKind.NPU_BUSY -> AegonContract.ERROR_NPU_BUSY
            ErrorKind.ENGINE_BUSY -> AegonContract.ERROR_ENGINE_BUSY
            ErrorKind.CANCELLED -> AegonContract.ERROR_CANCELLED
            ErrorKind.TIMEOUT -> AegonContract.ERROR_TIMEOUT
            ErrorKind.INPUT -> AegonContract.ERROR_INPUT
            ErrorKind.INPUT_TOO_LONG -> AegonContract.ERROR_INPUT_TOO_LONG
            ErrorKind.PERMISSION -> AegonContract.ERROR_PERMISSION
            ErrorKind.INTERNAL -> AegonContract.ERROR_INTERNAL
        }
        val msg = error.detail.takeIf { it.isNotBlank() }
            ?: error.message?.takeIf { it.isNotBlank() }
            ?: code
        MappedError(code, msg, error.retryable)
    }
    is ImageDecodeException -> MappedError(
        error.errorCode,
        error.message?.takeIf { it.isNotBlank() } ?: "Image decode failed",
        false,
    )
    is IllegalArgumentException -> MappedError(
        AegonContract.ERROR_INVALID_USE,
        error.message?.takeIf { it.isNotBlank() } ?: "Invalid argument",
        false,
    )
    is IOException -> MappedError(
        AegonContract.ERROR_INPUT,
        error.message?.takeIf { it.isNotBlank() } ?: "I/O error",
        false,
    )
    is OutOfMemoryError -> MappedError(
        AegonContract.ERROR_OUT_OF_MEMORY,
        error.message?.takeIf { it.isNotBlank() } ?: "Out of memory",
        false,
    )
    else -> MappedError(
        AegonContract.ERROR_INTERNAL,
        error.message?.takeIf { it.isNotBlank() } ?: error.javaClass.simpleName,
        false,
    )
}

internal object AegonWireCodec {
    fun parseRoute(raw: Any?): Route {
        if (raw == null) return Route.AUTO
        val name = (raw as? String)?.lowercase(Locale.ROOT)
            ?: throw IllegalArgumentException("route must be a string")
        return when (name) {
            "auto" -> Route.AUTO
            "npu" -> Route.NPU
            "gpu" -> Route.GPU
            "cpu" -> Route.CPU
            else -> throw IllegalArgumentException("Unsupported route: '$raw'")
        }
    }

    fun routeToWire(route: Route): String = when (route) {
        Route.AUTO -> "auto"
        Route.NPU -> "npu"
        Route.GPU -> "gpu"
        Route.CPU -> "cpu"
    }

    fun eventTypeToWire(type: HardwareEventType): String = when (type) {
        HardwareEventType.YIELDED -> "yielded"
        HardwareEventType.RESUMED -> "resumed"
        HardwareEventType.WAITING -> "waiting"
        HardwareEventType.FELL_BACK -> "fellBack"
        HardwareEventType.RETURNED -> "returned"
        HardwareEventType.NPU_DROPPED -> "npuDropped"
    }

    fun reasonToWireOrNull(reason: HardwareReason?): String? = when (reason) {
        null -> null
        HardwareReason.NPU_BUSY -> "npuBusy"
        HardwareReason.NPU_FAILED -> "npuFailed"
        HardwareReason.NOT_SUPPORTED -> "notSupported"
        HardwareReason.APP_REQUEST -> "appRequest"
    }

    fun logLevelToWire(level: LogLevel): String = when (level) {
        LogLevel.INFO -> "info"
        LogLevel.WARN -> "warn"
    }

    fun parseSpeculativeMode(raw: Any?): SpeculativeMode {
        if (raw == null) return SpeculativeMode.DEFAULT
        val name = (raw as? String)?.lowercase(Locale.ROOT)
            ?: throw IllegalArgumentException("speculativeMode must be a string")
        return when (name) {
            "default" -> SpeculativeMode.DEFAULT
            "on" -> SpeculativeMode.ON
            "off" -> SpeculativeMode.OFF
            else -> throw IllegalArgumentException("Unsupported speculativeMode: '$raw'")
        }
    }

    fun parsePackProfile(raw: Any?): AegonPackProfile {
        if (raw == null) return AegonPackProfile.Q3_M
        val name = (raw as? String)?.lowercase(Locale.ROOT)
            ?: throw IllegalArgumentException("profile must be a string")
        return when (name) {
            "q4" -> AegonPackProfile.Q4
            "q3_m" -> AegonPackProfile.Q3_M
            "q3_s" -> AegonPackProfile.Q3_S
            else -> throw IllegalArgumentException("Unsupported pack profile: '$raw'")
        }
    }

    fun parseTrimLevel(raw: Any?): AegonTrimLevel {
        val value = toExactInt(
            raw ?: throw IllegalArgumentException("Missing integer argument 'level'"),
            "level",
        )
        return AegonTrimLevel.fromNativeCodeOrNull(value)
            ?: throw IllegalArgumentException("Unsupported trim level: $value")
    }

    fun requireArgs(arguments: Any?): Map<*, *> =
        arguments as? Map<*, *> ?: throw IllegalArgumentException("Arguments must be a map")

    fun requireString(args: Map<*, *>, key: String, allowEmpty: Boolean = false): String {
        val value = args[key] as? String
            ?: throw IllegalArgumentException("Missing or invalid string argument '$key'")
        if (!allowEmpty && value.isBlank()) {
            throw IllegalArgumentException("Argument '$key' must not be blank")
        }
        return value
    }

    fun optionalString(args: Map<*, *>, key: String): String? {
        val raw = args[key] ?: return null
        return raw as? String
            ?: throw IllegalArgumentException("Argument '$key' must be a string")
    }

    fun requireInt(args: Map<*, *>, key: String): Int {
        val raw = args[key]
            ?: throw IllegalArgumentException("Missing integer argument '$key'")
        return toExactInt(raw, key)
    }

    fun optionalInt(args: Map<*, *>, key: String, default: Int): Int {
        val raw = args[key] ?: return default
        return toExactInt(raw, key)
    }

    fun optionalLong(args: Map<*, *>, key: String, default: Long): Long {
        val raw = args[key] ?: return default
        return toExactLong(raw, key)
    }

    fun requireFloat(args: Map<*, *>, key: String): Float {
        val raw = args[key]
            ?: throw IllegalArgumentException("Missing number argument '$key'")
        if (raw !is Number) {
            throw IllegalArgumentException("Argument '$key' must be a number")
        }
        val value = raw.toFloat()
        if (!value.isFinite()) {
            throw IllegalArgumentException("Argument '$key' must be finite")
        }
        return value
    }

    fun optionalFloat(args: Map<*, *>, key: String, default: Float): Float {
        val raw = args[key] ?: return default
        if (raw !is Number) {
            throw IllegalArgumentException("Argument '$key' must be a number")
        }
        val value = raw.toFloat()
        if (!value.isFinite()) {
            throw IllegalArgumentException("Argument '$key' must be finite")
        }
        return value
    }

    fun optionalBoolean(args: Map<*, *>, key: String, default: Boolean): Boolean {
        val raw = args[key] ?: return default
        return raw as? Boolean
            ?: throw IllegalArgumentException("Argument '$key' must be a boolean")
    }

    fun requireBoolean(args: Map<*, *>, key: String): Boolean {
        val raw = args[key]
            ?: throw IllegalArgumentException("Missing boolean argument '$key'")
        return raw as? Boolean
            ?: throw IllegalArgumentException("Argument '$key' must be a boolean")
    }

    fun requireLong(args: Map<*, *>, key: String): Long {
        val raw = args[key]
            ?: throw IllegalArgumentException("Missing integer argument '$key'")
        return toExactLong(raw, key)
    }

    fun parseOptionalModelDir(args: Map<*, *>): String? {
        val raw = optionalString(args, "modelDir") ?: return null
        if (raw.isBlank()) {
            throw IllegalArgumentException("Argument 'modelDir' must not be blank")
        }
        return normalizeLocalPath(raw)
    }

    fun parseSkipRoutes(raw: Any?): Set<Route> {
        if (raw == null) return emptySet()
        val list = raw as? List<*>
            ?: throw IllegalArgumentException("Argument 'skipRoutes' must be a list of route strings")
        val out = LinkedHashSet<Route>(list.size)
        for ((index, item) in list.withIndex()) {
            val name = item as? String
                ?: throw IllegalArgumentException("Argument 'skipRoutes[$index]' must be a string")
            val route = parseRoute(name)
            if (route == Route.AUTO) {
                throw IllegalArgumentException("Argument 'skipRoutes' must not contain 'auto'")
            }
            out.add(route)
        }
        if (out.contains(Route.NPU) && out.contains(Route.GPU) && out.contains(Route.CPU)) {
            throw IllegalArgumentException("Argument 'skipRoutes' cannot exclude all routes (npu, gpu, cpu)")
        }
        return out
    }

    fun parseAegonOptions(args: Map<*, *>): AegonOptions = AegonOptions(
        route = parseRoute(args["route"]),
        threads = optionalInt(args, "threads", 0),
        lowPriority = optionalBoolean(args, "lowPriority", true),
        npuWaitMs = optionalInt(args, "npuWaitMs", 2000),
        skipRoutes = parseSkipRoutes(args["skipRoutes"]),
        dspLibDir = optionalString(args, "dspLibDir")
            ?.takeIf { it.isNotBlank() }
            ?.let(::normalizeLocalPath),
        vkCachePath = optionalString(args, "vkCachePath")
            ?.takeIf { it.isNotBlank() }
            ?.let(::normalizeLocalPath),
        maxContextLen = optionalInt(args, "maxContextLen", 0),
        speculativeMode = parseSpeculativeMode(args["speculativeMode"]),
        moeTopK = optionalInt(args, "moeTopK", 0),
    )

    fun parseGenerateOptions(args: Map<*, *>, images: List<AegonImage>): GenerateOptions =
        GenerateOptions(
            job = optionalLong(args, "job", 0L).let { if (it > 0L) it else nextJob() },
            maxNewTokens = optionalInt(args, "maxNewTokens", 256),
            maxContextLen = optionalInt(args, "maxContextLen", 0),
            temperature = optionalFloat(args, "temperature", 0.0f),
            topP = optionalFloat(args, "topP", 0.95f),
            topK = optionalInt(args, "topK", 64),
            seed = optionalLong(args, "seed", 0L),
            speculativeMode = parseSpeculativeMode(args["speculativeMode"]),
            images = images,
        )

    fun parseSessionOptions(args: Map<*, *>): AegonSessionOptions = AegonSessionOptions(
        maxContextLen = optionalInt(args, "maxContextLen", 0),
        temperature = optionalFloat(args, "temperature", 0.0f),
        topP = optionalFloat(args, "topP", 0.95f),
        topK = optionalInt(args, "topK", 64),
        seed = optionalLong(args, "seed", 0L),
        speculativeMode = parseSpeculativeMode(args["speculativeMode"]),
    )

    fun parseImageSpecs(args: Map<*, *>, key: String = "images"): List<ImageSpec> {
        val raw = args[key] ?: return emptyList()
        val list = raw as? List<*>
            ?: throw IllegalArgumentException("Argument '$key' must be a list")
        return list.mapIndexed { index, entry ->
            val map = entry as? Map<*, *>
                ?: throw IllegalArgumentException("Image at index $index must be a map")
            val hasUri = map["uri"] != null
            val hasRgb = map["rgb"] != null
            if (hasUri == hasRgb) {
                throw IllegalArgumentException(
                    "Image at index $index must provide either 'uri' or 'rgb'",
                )
            }
            val maxTokens = optionalInt(map, "maxTokens", 0)
            require(maxTokens >= 0) { "maxTokens must be >= 0, got $maxTokens" }
            if (hasUri) {
                val uri = requireString(map, "uri")
                ImageSpec.UriSpec(uri = uri, maxTokens = maxTokens)
            } else {
                val rgb = map["rgb"] as? ByteArray
                    ?: throw IllegalArgumentException("Image at index $index 'rgb' must be bytes")
                val width = requireInt(map, "width")
                val height = requireInt(map, "height")
                val stride = optionalInt(map, "stride", 0)
                ImageSpec.RgbSpec(
                    AegonImage(
                        rgb = rgb,
                        width = width,
                        height = height,
                        stride = stride,
                        maxTokens = maxTokens,
                    ),
                )
            }
        }
    }

    fun parseModelSpec(raw: Any?): AegonModelSpec {
        val map = raw as? Map<*, *>
            ?: throw IllegalArgumentException("Argument 'spec' must be a map")
        val sizeBytes = requireLong(map, "sizeBytes")
        if (sizeBytes < 0L) {
            throw IllegalArgumentException("Argument 'sizeBytes' must be >= 0")
        }
        val drafter = when (val rawDrafter = map["drafter"]) {
            null -> null
            is Map<*, *> -> {
                val rawFiles = rawDrafter["files"] as? List<*>
                    ?: throw IllegalArgumentException("Argument 'drafter.files' must be a list")
                val files = rawFiles.mapIndexed { index, entry ->
                    val fileMap = entry as? Map<*, *>
                        ?: throw IllegalArgumentException("Drafter file at index $index must be a map")
                    val fileSize = requireLong(fileMap, "sizeBytes")
                    if (fileSize < 0L) {
                        throw IllegalArgumentException("Drafter file sizeBytes at index $index must be >= 0")
                    }
                    AegonDrafterFile(
                        name = requireString(fileMap, "name"),
                        url = requireString(fileMap, "url"),
                        sizeBytes = fileSize,
                        sha256 = requireString(fileMap, "sha256"),
                    )
                }
                AegonDrafterSpec(
                    kind = requireString(rawDrafter, "kind"),
                    dirName = requireString(rawDrafter, "dirName"),
                    files = files,
                )
            }
            else -> throw IllegalArgumentException("Argument 'drafter' must be a map or null")
        }
        return AegonModelSpec(
            id = requireString(map, "id"),
            name = requireString(map, "name"),
            family = requireString(map, "family"),
            repo = requireString(map, "repo", allowEmpty = true),
            fileName = requireString(map, "fileName"),
            url = requireString(map, "url"),
            sizeBytes = sizeBytes,
            sha256 = requireString(map, "sha256"),
            quant = requireString(map, "quant", allowEmpty = true),
            archId = requireInt(map, "archId"),
            minRamGb = requireInt(map, "minRamGb"),
            defaultMaxCtx = requireInt(map, "defaultMaxCtx"),
            hasVision = requireBoolean(map, "hasVision"),
            isMoE = requireBoolean(map, "isMoE"),
            vulkanOnly = requireBoolean(map, "vulkanOnly"),
            supportsLoops = requireBoolean(map, "supportsLoops"),
            tier = requireString(map, "tier", allowEmpty = true),
            published = requireBoolean(map, "published"),
            drafter = drafter,
        )
    }

    fun modelSpecToMap(spec: AegonModelSpec): Map<String, Any?> = mapOf(
        "id" to spec.id,
        "name" to spec.name,
        "family" to spec.family,
        "repo" to spec.repo,
        "fileName" to spec.fileName,
        "url" to spec.url,
        "sizeBytes" to spec.sizeBytes,
        "sha256" to spec.sha256,
        "quant" to spec.quant,
        "archId" to spec.archId,
        "minRamGb" to spec.minRamGb,
        "defaultMaxCtx" to spec.defaultMaxCtx,
        "hasVision" to spec.hasVision,
        "isMoE" to spec.isMoE,
        "vulkanOnly" to spec.vulkanOnly,
        "supportsLoops" to spec.supportsLoops,
        "tier" to spec.tier,
        "published" to spec.published,
        "drafter" to spec.drafter?.let { drafter ->
            mapOf(
                "kind" to drafter.kind,
                "dirName" to drafter.dirName,
                "files" to drafter.files.map { file ->
                    mapOf(
                        "name" to file.name,
                        "url" to file.url,
                        "sizeBytes" to file.sizeBytes,
                        "sha256" to file.sha256,
                    )
                },
            )
        },
    )

    fun modelInfoToMap(info: ModelInfo): Map<String, Any> = mapOf(
        "id" to info.id,
        "name" to info.name,
        "family" to info.family,
        "license" to info.license,
        "memoryBytes" to info.memoryBytes,
        "maxContextLen" to info.maxContextLen,
        "vocabSize" to info.vocabSize,
        "hasVision" to info.hasVision,
        "isMoE" to info.isMoE,
        "maxLoops" to info.maxLoops,
        "vtcmBytes" to info.vtcmBytes,
    )

    fun generateResultToMap(result: GenerateResult): Map<String, Any?> = mapOf(
        "job" to result.job,
        "route" to routeToWire(result.route),
        "fellBack" to result.fellBack,
        "fallbackReason" to reasonToWireOrNull(result.fallbackReason),
        "hardwareWaitMs" to result.hardwareWaitMs,
        "firstOutputMs" to result.firstOutputMs,
        "totalMs" to result.totalMs,
        "stopped" to result.stopped,
        "prefillTokens" to result.prefillTokens,
        "prefillMs" to result.prefillMs,
        "decodeTokens" to result.decodeTokens,
        "decodeMs" to result.decodeMs,
        "vtcmBytes" to result.vtcmBytes,
    )

    fun hardwareEventToMap(engineId: String, event: HardwareEvent): Map<String, Any?> = mapOf(
        "engineId" to engineId,
        "type" to eventTypeToWire(event.type),
        "route" to routeToWire(event.route),
        "reason" to reasonToWireOrNull(event.reason),
        "waitedMs" to event.waitedMs,
        "job" to event.job,
    )

    fun statsToMap(stats: AegonStats): Map<String, Any> = mapOf(
        "route" to routeToWire(stats.route),
        "prefillTokens" to stats.prefillTokens,
        "prefillMs" to stats.prefillMs,
        "decodeTokens" to stats.decodeTokens,
        "decodeMs" to stats.decodeMs,
        "vtcmBytes" to stats.vtcmBytes,
    )

    fun specStatsToMap(stats: AegonSpecStats): Map<String, Any> = mapOf(
        "ngramRounds" to stats.ngramRounds,
        "ngramDrafted" to stats.ngramDrafted,
        "ngramAccepted" to stats.ngramAccepted,
        "mtpRounds" to stats.mtpRounds,
        "mtpDrafted" to stats.mtpDrafted,
        "mtpAccepted" to stats.mtpAccepted,
        "plainSteps" to stats.plainSteps,
        "draftMs" to stats.draftMs,
        "verifyMs" to stats.verifyMs,
        "plainMs" to stats.plainMs,
    )

    fun visionStatsToMap(stats: AegonVisionStats): Map<String, Any> = mapOf(
        "images" to stats.images,
        "imageTokens" to stats.imageTokens,
        "encodeMs" to stats.encodeMs,
        "loadMs" to stats.loadMs,
        "encoderRoute" to routeToWire(stats.encoderRoute),
    )

    fun downloadPhaseToWire(phase: AegonDownloadPhase): String = when (phase) {
        AegonDownloadPhase.DOWNLOADING -> "downloading"
        AegonDownloadPhase.VERIFYING -> "verifying"
    }

    fun downloadedModelToMap(result: AegonDownloadedModel): Map<String, Any?> = mapOf(
        "modelPath" to result.modelFile.path,
        "drafterDir" to result.drafterDir?.path,
    )

    fun requireIntArray(args: Map<*, *>, key: String): IntArray {
        val raw = args[key]
            ?: throw IllegalArgumentException("Missing integer list argument '$key'")
        return when (raw) {
            is IntArray -> raw
            is List<*> -> IntArray(raw.size) { idx ->
                val elem = raw[idx]
                    ?: throw IllegalArgumentException("Null token at index $idx in '$key'")
                toExactInt(elem, "$key[$idx]")
            }
            else -> throw IllegalArgumentException("Argument '$key' must be an Int32List")
        }
    }

    private fun toExactInt(raw: Any, key: String): Int = when (raw) {
        is Int -> raw
        is Short -> raw.toInt()
        is Byte -> raw.toInt()
        is Long -> {
            if (raw < Int.MIN_VALUE || raw > Int.MAX_VALUE) {
                throw IllegalArgumentException("Argument '$key' is out of 32-bit integer range")
            }
            raw.toInt()
        }
        else -> throw IllegalArgumentException("Argument '$key' must be an integer")
    }

    private fun toExactLong(raw: Any, key: String): Long = when (raw) {
        is Long -> raw
        is Int -> raw.toLong()
        is Short -> raw.toLong()
        is Byte -> raw.toLong()
        else -> throw IllegalArgumentException("Argument '$key' must be an integer")
    }
}

internal class AegonRuntime(
    private val sdk: AegonSdk,
    private val imageUriDecoder: ImageUriDecoder,
    private val postMain: (() -> Unit) -> Unit,
    private val eventDispatcher: EventDispatcher,
) {
    private class EngineRecord(
        val id: String,
        val handle: EngineHandle,
    )

    private class SessionRecord(
        val id: String,
        val engineId: String,
        val handle: SessionHandle,
    )

    private class DownloadRequest(
        val control: AegonDownloadControl = AegonDownloadControl(),
        val cancelRequested: AtomicBoolean = AtomicBoolean(false),
    )

    private val idCounter = AtomicLong(0L)
    private val workerSeq = AtomicLong(0L)
    private val downloadThreadSeq = AtomicLong(0L)
    private val detached = AtomicBoolean(false)
    private val pendingResults = PendingResultTracker(postMain)

    private val stateLock = Any()
    private val engines = LinkedHashMap<String, EngineRecord>()
    private val sessions = LinkedHashMap<String, SessionRecord>()
    private val activeStopFlags = ConcurrentHashMap<String, AtomicBoolean>()

    private val packLock = Any()
    private val activePacks = HashMap<String, AtomicBoolean>()

    private val downloadLock = Any()
    private val activeDownloads = HashMap<String, DownloadRequest>()

    private val workerExecutor: ExecutorService = Executors.newCachedThreadPool { runnable ->
        Thread(null, runnable, "aegon-worker-${workerSeq.incrementAndGet()}", EXECUTOR_STACK_SIZE_BYTES).apply {
            isDaemon = true
        }
    }

    private val packExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(null, runnable, "aegon-packer", EXECUTOR_STACK_SIZE_BYTES).apply {
            isDaemon = true
        }
    }

    private val downloadExecutor: ExecutorService = Executors.newCachedThreadPool { runnable ->
        Thread(runnable, "aegon-downloader-${downloadThreadSeq.incrementAndGet()}").apply {
            isDaemon = true
        }
    }

    val isDetached: Boolean
        get() = detached.get()

    fun handleCall(method: String, arguments: Any?, sink: ResultSink) {
        val once = pendingResults.track(sink)
        if (once.isAnswered) return
        if (detached.get()) {
            once.error(AegonContract.ERROR_CANCELLED, "Plugin detached", mapOf("retryable" to false))
            return
        }

        try {
            when (method) {
                AegonContract.METHOD_LOAD -> handleLoad(arguments, once)
                AegonContract.METHOD_CLOSE -> handleClose(arguments, once)
                AegonContract.METHOD_VERIFY_MODEL -> handleVerifyModel(arguments, once)
                AegonContract.METHOD_IS_SUPPORTED -> handleIsSupported(arguments, once)
                AegonContract.METHOD_SET_LOGGER -> handleSetLogger(arguments, once)
                AegonContract.METHOD_GENERATE -> handleGenerate(arguments, once)
                AegonContract.METHOD_CANCEL -> handleCancel(arguments, once)
                AegonContract.METHOD_STOP_GENERATION -> handleStopGeneration(arguments, once)
                AegonContract.METHOD_YIELD_HARDWARE -> handleYieldHardware(arguments, once)
                AegonContract.METHOD_RESUME_HARDWARE -> handleResumeHardware(arguments, once)
                AegonContract.METHOD_IS_HARDWARE_YIELDED -> handleIsHardwareYielded(arguments, once)
                AegonContract.METHOD_GET_ROUTE -> handleGetRoute(arguments, once)
                AegonContract.METHOD_MODEL_HAS_VISION -> handleModelHasVision(arguments, once)
                AegonContract.METHOD_MODEL_MAX_CONTEXT -> handleModelMaxContext(arguments, once)
                AegonContract.METHOD_TRIM_MEMORY -> handleTrimMemory(arguments, once)
                AegonContract.METHOD_TOKENIZE -> handleTokenize(arguments, once)
                AegonContract.METHOD_CREATE_SESSION -> handleCreateSession(arguments, once)
                AegonContract.METHOD_RESET_SESSION -> handleResetSession(arguments, once)
                AegonContract.METHOD_CLOSE_SESSION -> handleCloseSession(arguments, once)
                AegonContract.METHOD_SESSION_MAX_CONTEXT -> handleSessionMaxContext(arguments, once)
                AegonContract.METHOD_SET_SAMPLING -> handleSetSampling(arguments, once)
                AegonContract.METHOD_SET_DRAFT_MODEL -> handleSetDraftModel(arguments, once)
                AegonContract.METHOD_SET_LOOPS -> handleSetLoops(arguments, once)
                AegonContract.METHOD_GET_LOOPS -> handleGetLoops(arguments, once)
                AegonContract.METHOD_PREFILL -> handlePrefill(arguments, once)
                AegonContract.METHOD_PREFILL_MULTIMODAL -> handlePrefillMultimodal(arguments, once)
                AegonContract.METHOD_DECODE_STEP -> handleDecodeStep(arguments, once)
                AegonContract.METHOD_SESSION_GENERATE -> handleSessionGenerate(arguments, once)
                AegonContract.METHOD_GET_STATS -> handleGetStats(arguments, once)
                AegonContract.METHOD_GET_SPEC_STATS -> handleGetSpecStats(arguments, once)
                AegonContract.METHOD_GET_VISION_STATS -> handleGetVisionStats(arguments, once)
                AegonContract.METHOD_PACK_FILE -> handlePackFile(arguments, once)
                AegonContract.METHOD_CANCEL_PACK -> handleCancelPack(arguments, once)
                AegonContract.METHOD_RECOMMENDED_MODEL -> handleRecommendedModel(once)
                AegonContract.METHOD_DOWNLOAD_MODEL -> handleDownloadModel(arguments, once)
                AegonContract.METHOD_CANCEL_DOWNLOAD -> handleCancelDownload(arguments, once)
                AegonContract.METHOD_IS_MODEL_DOWNLOADED -> handleIsModelDownloaded(arguments, once)
                AegonContract.METHOD_DELETE_DOWNLOADED_MODEL -> handleDeleteDownloadedModel(arguments, once)
                else -> once.notImplemented()
            }
        } catch (t: Throwable) {
            fail(once, t)
        }
    }

    fun detach() {
        if (!detached.compareAndSet(false, true)) return

        activeStopFlags.values.forEach { it.set(true) }
        activeStopFlags.clear()

        runCatching { sdk.setLogger(null) }

        val engineSnapshot = synchronized(stateLock) { engines.values.toList() }
        for (engine in engineSnapshot) {
            runCatching { engine.handle.hardwareListener = null }
            runCatching { engine.handle.cancel(Aegon.CURRENT_JOB) }
        }

        val packFlags = synchronized(packLock) {
            val list = activePacks.values.toList()
            activePacks.clear()
            list
        }
        for (flag in packFlags) {
            flag.set(true)
        }

        val downloadReqs = synchronized(downloadLock) {
            val list = activeDownloads.values.toList()
            activeDownloads.clear()
            list
        }
        for (req in downloadReqs) {
            req.cancelRequested.set(true)
            runCatching { req.control.cancel() }
        }

        pendingResults.detachAll(AegonContract.ERROR_CANCELLED, "Plugin detached")

        runCatching {
            workerExecutor.execute {
                closeAllResources()
            }
        }
        workerExecutor.shutdown()
        packExecutor.shutdown()
        downloadExecutor.shutdown()
    }

    internal fun awaitExecutorsTerminated(timeoutMs: Long): Boolean {
        val deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs)
        val rem1 = (deadline - System.nanoTime()).coerceAtLeast(1L)
        val wDone = workerExecutor.awaitTermination(rem1, TimeUnit.NANOSECONDS)
        val rem2 = (deadline - System.nanoTime()).coerceAtLeast(1L)
        val pDone = packExecutor.awaitTermination(rem2, TimeUnit.NANOSECONDS)
        val rem3 = (deadline - System.nanoTime()).coerceAtLeast(1L)
        val dDone = downloadExecutor.awaitTermination(rem3, TimeUnit.NANOSECONDS)
        return wDone && pDone && dDone
    }

    private fun handleLoad(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val modelPath = normalizeLocalPath(AegonWireCodec.requireString(args, "modelPath"))
        val options = AegonWireCodec.parseAegonOptions(args)
        submitWorker(once) {
            val handle = sdk.load(modelPath, options)
            val id = registerEngine(handle)
            if (id == null) {
                runCatching { handle.close() }
                return@submitWorker
            }
            handle.hardwareListener = HardwareListener { event ->
                emitEvent(
                    AegonContract.EVENT_HARDWARE,
                    AegonWireCodec.hardwareEventToMap(id, event),
                )
            }
            once.success(
                mapOf(
                    "engineId" to id,
                    "route" to AegonWireCodec.routeToWire(handle.route),
                    "model" to AegonWireCodec.modelInfoToMap(handle.model),
                ),
            )
        }
    }

    private fun handleClose(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        submitWorker(once) {
            closeEngineOnWorker(engineId)
            once.success(null)
        }
    }

    private fun handleVerifyModel(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val modelPath = normalizeLocalPath(AegonWireCodec.requireString(args, "modelPath"))
        submitWorker(once) {
            sdk.verifyModel(modelPath)
            once.success(null)
        }
    }

    private fun handleIsSupported(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val route = AegonWireCodec.parseRoute(args["route"])
        once.success(sdk.isSupported(route))
    }

    private fun handleSetLogger(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val enabled = AegonWireCodec.requireBoolean(args, "enabled")
        if (enabled) {
            sdk.setLogger(
                LogListener { level, message ->
                    emitEvent(
                        AegonContract.EVENT_LOG,
                        mapOf(
                            "level" to AegonWireCodec.logLevelToWire(level),
                            "message" to message,
                        ),
                    )
                },
            )
        } else {
            sdk.setLogger(null)
        }
        once.success(null)
    }

    private fun handleGenerate(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val requestId = AegonWireCodec.requireString(args, "requestId")
        val prompt = AegonWireCodec.requireString(args, "prompt", allowEmpty = true)
        val imageSpecs = AegonWireCodec.parseImageSpecs(args)
        val stopFlag = AtomicBoolean(false)
        activeStopFlags[requestId] = stopFlag

        submitWorker(once) {
            try {
                if (detached.get()) return@submitWorker
                val engine = getEngine(engineId)
                    ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed engine handle: $engineId")
                val decoded = resolveImages(imageSpecs) { stopFlag.get() || detached.get() }
                val options = AegonWireCodec.parseGenerateOptions(args, decoded)
                val listener = GenerateListener { tokenId, text ->
                    if (stopFlag.get() || detached.get()) {
                        return@GenerateListener false
                    }
                    emitEvent(
                        AegonContract.EVENT_TOKEN,
                        mapOf(
                            "requestId" to requestId,
                            "tokenId" to tokenId,
                            "text" to text,
                        ),
                    )
                    !stopFlag.get() && !detached.get()
                }
                val result = engine.handle.generate(prompt, options, listener)
                if (!detached.get()) {
                    once.success(AegonWireCodec.generateResultToMap(result))
                }
            } finally {
                activeStopFlags.remove(requestId, stopFlag)
            }
        }
    }

    private fun handleCancel(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val job = AegonWireCodec.optionalLong(args, "job", Aegon.CURRENT_JOB)
        getEngine(engineId)?.handle?.let { handle ->
            runCatching { handle.cancel(job) }
        }
        once.success(null)
    }

    private fun handleStopGeneration(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val requestId = AegonWireCodec.requireString(args, "requestId")
        val flag = activeStopFlags[requestId]
        val stopped = flag != null && flag.compareAndSet(false, true)
        once.success(stopped)
    }

    private fun handleYieldHardware(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val timeoutMs = AegonWireCodec.optionalInt(args, "timeoutMs", 1000)
        submitWorker(once) {
            val engine = getEngine(engineId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed engine handle: $engineId")
            once.success(engine.handle.yieldHardware(timeoutMs))
        }
    }

    private fun handleResumeHardware(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val engine = getEngine(engineId)
            ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed engine handle: $engineId")
        engine.handle.resumeHardware()
        once.success(null)
    }

    private fun handleIsHardwareYielded(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val engine = getEngine(engineId)
            ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed engine handle: $engineId")
        once.success(engine.handle.isHardwareYielded)
    }

    private fun handleGetRoute(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val engine = getEngine(engineId)
            ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed engine handle: $engineId")
        once.success(AegonWireCodec.routeToWire(engine.handle.route))
    }

    private fun handleModelHasVision(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val engine = getEngine(engineId)
            ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed engine handle: $engineId")
        once.success(engine.handle.hasVision)
    }

    private fun handleModelMaxContext(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val route = AegonWireCodec.parseRoute(args["route"])
        val modelPath = normalizeLocalPath(AegonWireCodec.requireString(args, "modelPath"))
        submitWorker(once) {
            once.success(sdk.modelMaxContext(route, modelPath))
        }
    }

    private fun handleTrimMemory(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val level = AegonWireCodec.parseTrimLevel(args["level"])
        once.success(sdk.trimMemory(level))
    }

    private fun handleTokenize(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val text = AegonWireCodec.requireString(args, "text", allowEmpty = true)
        val addBos = AegonWireCodec.optionalBoolean(args, "addBos", true)
        submitWorker(once) {
            val engine = getEngine(engineId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed engine handle: $engineId")
            once.success(engine.handle.tokenize(text, addBos))
        }
    }

    private fun handleCreateSession(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val options = AegonWireCodec.parseSessionOptions(args)
        submitWorker(once) {
            val engine = getEngine(engineId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed engine handle: $engineId")
            val handle = engine.handle.createSession(options)
            val id = registerSession(engineId, handle)
            if (id == null) {
                runCatching { handle.close() }
                return@submitWorker
            }
            once.success(id)
        }
    }

    private fun handleResetSession(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            session.handle.reset()
            once.success(null)
        }
    }

    private fun handleCloseSession(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitWorker(once) {
            closeSessionOnWorker(sessionId)
            once.success(null)
        }
    }

    private fun handleSessionMaxContext(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            once.success(session.handle.maxContext())
        }
    }

    private fun handleSetSampling(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val temperature = AegonWireCodec.requireFloat(args, "temperature")
        val topP = AegonWireCodec.optionalFloat(args, "topP", 0.95f)
        val topK = AegonWireCodec.optionalInt(args, "topK", 64)
        val seed = AegonWireCodec.optionalLong(args, "seed", 0L)
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            session.handle.setSampling(temperature, topP, topK, seed)
            once.success(null)
        }
    }

    private fun handleSetDraftModel(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val path = AegonWireCodec.optionalString(args, "path")
            ?.takeIf { it.isNotBlank() }
            ?.let(::normalizeLocalPath)
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            session.handle.setDraftModel(path)
            once.success(null)
        }
    }

    private fun handleSetLoops(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val loops = AegonWireCodec.requireInt(args, "loops")
        val shareAttentionCache = AegonWireCodec.optionalBoolean(args, "shareAttentionCache", false)
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            session.handle.setLoops(loops, shareAttentionCache)
            once.success(null)
        }
    }

    private fun handleGetLoops(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            val loops = session.handle.getLoops()
            once.success(mapOf("loops" to loops.loops, "maxLoops" to loops.maxLoops))
        }
    }

    private fun handlePrefill(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val tokens = AegonWireCodec.requireIntArray(args, "tokens")
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            session.handle.prefill(tokens)
            once.success(null)
        }
    }

    private fun handlePrefillMultimodal(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val prompt = AegonWireCodec.requireString(args, "prompt", allowEmpty = true)
        val imageSpecs = AegonWireCodec.parseImageSpecs(args)
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            val decoded = resolveImages(imageSpecs) { detached.get() }
            if (detached.get()) return@submitWorker
            session.handle.prefillMultimodal(prompt, decoded)
            once.success(null)
        }
    }

    private fun handleDecodeStep(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            once.success(session.handle.decodeStep())
        }
    }

    private fun handleSessionGenerate(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val requestId = AegonWireCodec.requireString(args, "requestId")
        val prompt = AegonWireCodec.requireString(args, "prompt", allowEmpty = true)
        val imageSpecs = AegonWireCodec.parseImageSpecs(args)
        val stopFlag = AtomicBoolean(false)
        activeStopFlags[requestId] = stopFlag

        submitWorker(once) {
            try {
                if (detached.get()) return@submitWorker
                val session = getSession(sessionId)
                    ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
                val decoded = resolveImages(imageSpecs) { stopFlag.get() || detached.get() }
                val options = AegonWireCodec.parseGenerateOptions(args, decoded)
                val listener = GenerateListener { tokenId, text ->
                    if (stopFlag.get() || detached.get()) {
                        return@GenerateListener false
                    }
                    emitEvent(
                        AegonContract.EVENT_TOKEN,
                        mapOf(
                            "requestId" to requestId,
                            "tokenId" to tokenId,
                            "text" to text,
                        ),
                    )
                    !stopFlag.get() && !detached.get()
                }
                val result = session.handle.generate(prompt, options, listener)
                if (!detached.get()) {
                    once.success(AegonWireCodec.generateResultToMap(result))
                }
            } finally {
                activeStopFlags.remove(requestId, stopFlag)
            }
        }
    }

    private fun handleGetStats(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            once.success(AegonWireCodec.statsToMap(session.handle.getStats()))
        }
    }

    private fun handleGetSpecStats(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            once.success(AegonWireCodec.specStatsToMap(session.handle.getSpecStats()))
        }
    }

    private fun handleGetVisionStats(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitWorker(once) {
            val session = getSession(sessionId)
                ?: throw AegonException(ErrorKind.INVALID_USE, false, "Unknown or closed session handle: $sessionId")
            once.success(AegonWireCodec.visionStatsToMap(session.handle.getVisionStats()))
        }
    }

    private fun handlePackFile(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val requestId = AegonWireCodec.requireString(args, "requestId")
        val inputPath = normalizeLocalPath(AegonWireCodec.requireString(args, "inputPath"))
        val outputPath = normalizeLocalPath(AegonWireCodec.requireString(args, "outputPath"))
        val profile = AegonWireCodec.parsePackProfile(args["profile"])
        val visionGgufPath = AegonWireCodec.optionalString(args, "visionGgufPath")
            ?.takeIf { it.isNotBlank() }
            ?.let(::normalizeLocalPath)

        val cancelFlag = AtomicBoolean(false)
        synchronized(packLock) {
            if (detached.get()) {
                once.error(AegonContract.ERROR_CANCELLED, "Plugin detached", mapOf("retryable" to false))
                return
            }
            if (activePacks.containsKey(requestId)) {
                throw IllegalArgumentException("Pack requestId already active: $requestId")
            }
            activePacks[requestId] = cancelFlag
        }

        val submitted = submitToExecutor(packExecutor, once) {
            try {
                if (detached.get()) return@submitToExecutor
                if (cancelFlag.get()) {
                    throw AegonException(ErrorKind.CANCELLED, false, "Packing cancelled")
                }

                File(outputPath).parentFile?.mkdirs()

                val progressCb = AegonPackProgressCallback { fraction, stage ->
                    if (cancelFlag.get() || detached.get()) {
                        return@AegonPackProgressCallback false
                    }
                    emitEvent(
                        AegonContract.EVENT_PACK_PROGRESS,
                        mapOf(
                            "requestId" to requestId,
                            "fraction" to fraction.coerceIn(0f, 1f).toDouble(),
                            "stage" to stage,
                        ),
                    )
                    !cancelFlag.get() && !detached.get()
                }

                sdk.packFile(
                    inputPath = inputPath,
                    outputPath = outputPath,
                    profile = profile,
                    visionGgufPath = visionGgufPath,
                    onProgress = progressCb,
                )

                if (cancelFlag.get()) {
                    throw AegonException(ErrorKind.CANCELLED, false, "Packing cancelled")
                }
                if (!detached.get()) {
                    once.success(null)
                }
            } finally {
                synchronized(packLock) {
                    activePacks.remove(requestId, cancelFlag)
                }
            }
        }
        if (!submitted) {
            synchronized(packLock) {
                activePacks.remove(requestId, cancelFlag)
            }
        }
    }

    private fun handleCancelPack(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val requestId = AegonWireCodec.requireString(args, "requestId")
        val cancelled = synchronized(packLock) {
            val flag = activePacks[requestId]
            flag != null && flag.compareAndSet(false, true)
        }
        once.success(cancelled)
    }

    private fun handleRecommendedModel(once: OnceResult) {
        once.success(AegonWireCodec.modelSpecToMap(sdk.recommendedModel()))
    }

    private fun handleDownloadModel(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val requestId = AegonWireCodec.requireString(args, "requestId")
        val spec = AegonWireCodec.parseModelSpec(args["spec"])
        val includeDrafter = AegonWireCodec.optionalBoolean(args, "includeDrafter", true)
        val wifiOnly = AegonWireCodec.optionalBoolean(args, "wifiOnly", false)
        val modelDir = AegonWireCodec.parseOptionalModelDir(args)

        val req = DownloadRequest()
        synchronized(downloadLock) {
            if (detached.get()) {
                once.error(AegonContract.ERROR_CANCELLED, "Plugin detached", mapOf("retryable" to false))
                return
            }
            if (activeDownloads.containsKey(requestId)) {
                throw IllegalArgumentException("Download requestId already active: $requestId")
            }
            activeDownloads[requestId] = req
        }

        val submitted = submitToExecutor(downloadExecutor, once) {
            try {
                if (detached.get()) return@submitToExecutor
                if (req.cancelRequested.get() || req.control.isCancelled) {
                    throw AegonException(ErrorKind.CANCELLED, false, "Download cancelled")
                }

                val progressCb = AegonDownloadProgressCallback { progress ->
                    if (req.cancelRequested.get() || req.control.isCancelled || detached.get()) {
                        return@AegonDownloadProgressCallback
                    }
                    emitEvent(
                        AegonContract.EVENT_DOWNLOAD_PROGRESS,
                        mapOf(
                            "requestId" to requestId,
                            "phase" to AegonWireCodec.downloadPhaseToWire(progress.phase),
                            "fileName" to progress.fileName,
                            "bytesDone" to progress.bytesDone,
                            "totalBytes" to progress.totalBytes,
                            "fraction" to progress.fraction.coerceIn(0f, 1f).toDouble(),
                        ),
                    )
                }

                val result = sdk.downloadModel(
                    spec = spec,
                    includeDrafter = includeDrafter,
                    wifiOnly = wifiOnly,
                    modelDir = modelDir,
                    control = req.control,
                    onProgress = progressCb,
                )

                if (req.cancelRequested.get() || req.control.isCancelled) {
                    throw AegonException(ErrorKind.CANCELLED, false, "Download cancelled")
                }
                if (!detached.get()) {
                    once.success(AegonWireCodec.downloadedModelToMap(result))
                }
            } finally {
                synchronized(downloadLock) {
                    activeDownloads.remove(requestId, req)
                }
            }
        }
        if (!submitted) {
            synchronized(downloadLock) {
                activeDownloads.remove(requestId, req)
            }
        }
    }

    private fun handleCancelDownload(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val requestId = AegonWireCodec.requireString(args, "requestId")
        val req = synchronized(downloadLock) {
            val current = activeDownloads[requestId]
            if (current != null && current.cancelRequested.compareAndSet(false, true)) {
                current
            } else {
                null
            }
        }
        if (req != null) {
            runCatching { req.control.cancel() }
        }
        once.success(req != null)
    }

    private fun handleIsModelDownloaded(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val spec = AegonWireCodec.parseModelSpec(args["spec"])
        val includeDrafter = AegonWireCodec.optionalBoolean(args, "includeDrafter", true)
        val modelDir = AegonWireCodec.parseOptionalModelDir(args)
        once.success(
            sdk.isModelDownloaded(
                spec = spec,
                includeDrafter = includeDrafter,
                modelDir = modelDir,
            ),
        )
    }

    private fun handleDeleteDownloadedModel(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val spec = AegonWireCodec.parseModelSpec(args["spec"])
        val modelDir = AegonWireCodec.parseOptionalModelDir(args)
        once.success(
            sdk.deleteDownloadedModel(
                spec = spec,
                modelDir = modelDir,
            ),
        )
    }

    private fun resolveImages(
        specs: List<ImageSpec>,
        cancelCheck: () -> Boolean,
    ): List<AegonImage> {
        if (specs.isEmpty()) return emptyList()
        val decoded = ArrayList<AegonImage>(specs.size)
        for (spec in specs) {
            if (cancelCheck()) return emptyList()
            when (spec) {
                is ImageSpec.RgbSpec -> decoded.add(spec.image)
                is ImageSpec.UriSpec -> decoded.add(imageUriDecoder.decodeUri(spec.uri, spec.maxTokens))
            }
        }
        return decoded
    }

    private fun nextId(prefix: String): String = "${prefix}_${idCounter.incrementAndGet()}"

    private fun registerEngine(handle: EngineHandle): String? = synchronized(stateLock) {
        if (detached.get()) return null
        val id = nextId("eng")
        engines[id] = EngineRecord(id, handle)
        id
    }

    private fun registerSession(engineId: String, handle: SessionHandle): String? = synchronized(stateLock) {
        if (detached.get() || !engines.containsKey(engineId)) return null
        val id = nextId("ses")
        sessions[id] = SessionRecord(id, engineId, handle)
        id
    }

    private fun getEngine(engineId: String): EngineRecord? = synchronized(stateLock) {
        engines[engineId]
    }

    private fun getSession(sessionId: String): SessionRecord? = synchronized(stateLock) {
        sessions[sessionId]
    }

    private fun closeSessionOnWorker(sessionId: String) {
        val session = synchronized(stateLock) { sessions.remove(sessionId) } ?: return
        runCatching { session.handle.close() }
    }

    private fun closeEngineOnWorker(engineId: String) {
        val childSessions = synchronized(stateLock) {
            val matched = sessions.values.filter { it.engineId == engineId }
            for (session in matched) {
                sessions.remove(session.id)
            }
            matched
        }
        for (session in childSessions) {
            runCatching { session.handle.close() }
        }
        val engine = synchronized(stateLock) { engines.remove(engineId) } ?: return
        runCatching { engine.handle.hardwareListener = null }
        runCatching { engine.handle.cancel(Aegon.CURRENT_JOB) }
        runCatching { engine.handle.close() }
    }

    private fun closeAllResources() {
        val allSessions: List<SessionRecord>
        val allEngines: List<EngineRecord>
        synchronized(stateLock) {
            allSessions = sessions.values.toList()
            sessions.clear()
            allEngines = engines.values.toList()
            engines.clear()
        }
        for (session in allSessions) {
            runCatching { session.handle.close() }
        }
        for (engine in allEngines) {
            runCatching { engine.handle.hardwareListener = null }
            runCatching { engine.handle.cancel(Aegon.CURRENT_JOB) }
            runCatching { engine.handle.close() }
        }
    }

    private fun submitWorker(once: OnceResult, work: () -> Unit) {
        submitToExecutor(workerExecutor, once, work)
    }

    private fun submitToExecutor(
        executor: ExecutorService,
        once: OnceResult,
        work: () -> Unit,
    ): Boolean {
        if (detached.get()) {
            once.error(AegonContract.ERROR_CANCELLED, "Plugin detached", mapOf("retryable" to false))
            return false
        }
        return try {
            executor.execute {
                if (detached.get()) return@execute
                try {
                    work()
                } catch (t: Throwable) {
                    if (!detached.get()) {
                        fail(once, t)
                    }
                }
            }
            true
        } catch (_: RejectedExecutionException) {
            once.error(AegonContract.ERROR_CANCELLED, "Plugin detached", mapOf("retryable" to false))
            false
        }
    }

    private fun emitEvent(method: String, arguments: Map<String, Any?>) {
        if (detached.get()) return
        postMain {
            if (!detached.get()) {
                runCatching { eventDispatcher.emit(method, arguments) }
            }
        }
    }

    private fun fail(once: OnceResult, error: Throwable) {
        val mapped = mapAegonError(error)
        once.error(mapped.code, mapped.message, mapOf("retryable" to mapped.retryable))
    }

    private companion object {
        const val EXECUTOR_STACK_SIZE_BYTES = 8L * 1024L * 1024L
    }
}
