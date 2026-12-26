package dev.aegoninfer.aegon.flutter

import dev.aegoninfer.aegon.AegonCancelledException
import dev.aegoninfer.aegon.AegonDownloadControl
import dev.aegoninfer.aegon.AegonDownloadPhase
import dev.aegoninfer.aegon.AegonDownloadProgressCallback
import dev.aegoninfer.aegon.AegonDownloadedModel
import dev.aegoninfer.aegon.AegonDrafterFile
import dev.aegoninfer.aegon.AegonDrafterSpec
import dev.aegoninfer.aegon.AegonEngineOptions
import dev.aegoninfer.aegon.AegonException
import dev.aegoninfer.aegon.AegonImage
import dev.aegoninfer.aegon.AegonModelSpec
import dev.aegoninfer.aegon.AegonPackProfile
import dev.aegoninfer.aegon.AegonPackProgressCallback
import dev.aegoninfer.aegon.AegonSessionOptions
import dev.aegoninfer.aegon.AegonSpecStats
import dev.aegoninfer.aegon.AegonStats
import dev.aegoninfer.aegon.AegonStatus
import dev.aegoninfer.aegon.AegonTokenCallback
import dev.aegoninfer.aegon.AegonTrimLevel
import dev.aegoninfer.aegon.AegonVisionStats
import dev.aegoninfer.aegon.Backend
import dev.aegoninfer.aegon.SpeculativeMode
import java.io.File
import java.io.IOException
import java.net.URI
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

internal data class MappedError(
    val code: String,
    val message: String,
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
        val code = when (error.status) {
            AegonStatus.ERR_INVALID_ARG -> AegonContract.ERROR_INVALID_ARG
            AegonStatus.ERR_IO -> AegonContract.ERROR_IO
            AegonStatus.ERR_FORMAT -> AegonContract.ERROR_FORMAT
            AegonStatus.ERR_BACKEND -> AegonContract.ERROR_BACKEND
            AegonStatus.ERR_OOM -> AegonContract.ERROR_OOM
            AegonStatus.ERR_CONTEXT_FULL -> AegonContract.ERROR_CONTEXT_FULL
            AegonStatus.ERR_CANCELLED -> AegonContract.ERROR_CANCELLED
            AegonStatus.OK -> AegonContract.ERROR_UNKNOWN
        }
        MappedError(code, error.message?.takeIf { it.isNotBlank() } ?: code)
    }
    is ImageDecodeException -> MappedError(
        error.errorCode,
        error.message?.takeIf { it.isNotBlank() } ?: "Image decode failed",
    )
    is IllegalArgumentException -> MappedError(
        AegonContract.ERROR_INVALID_ARG,
        error.message?.takeIf { it.isNotBlank() } ?: "Invalid argument",
    )
    is IOException -> MappedError(
        AegonContract.ERROR_IO,
        error.message?.takeIf { it.isNotBlank() } ?: "I/O error",
    )
    is OutOfMemoryError -> MappedError(
        AegonContract.ERROR_OOM,
        error.message?.takeIf { it.isNotBlank() } ?: "Out of memory",
    )
    else -> MappedError(
        AegonContract.ERROR_INTERNAL,
        error.message?.takeIf { it.isNotBlank() } ?: error.javaClass.simpleName,
    )
}

internal object AegonWireCodec {
    fun parseBackend(raw: Any?): Backend {
        if (raw == null) return Backend.AUTO
        val name = (raw as? String)?.lowercase(Locale.ROOT)
            ?: throw IllegalArgumentException("backend must be a string")
        return when (name) {
            "auto" -> Backend.AUTO
            "cpu" -> Backend.CPU
            "hexagon" -> Backend.HEXAGON
            "vulkan" -> Backend.VULKAN
            else -> throw IllegalArgumentException("Unsupported backend: '$raw'")
        }
    }

    fun backendToWire(backend: Backend): String = when (backend) {
        Backend.AUTO -> "auto"
        Backend.CPU -> "cpu"
        Backend.HEXAGON -> "hexagon"
        Backend.VULKAN -> "vulkan"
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

    fun parseEngineOptions(args: Map<*, *>): AegonEngineOptions {
        val backend = parseBackend(args["backend"])
        val numThreads = optionalInt(args, "numThreads", 0)
        val maxContextLen = optionalInt(args, "maxContextLen", 0)
        val speculativeMode = parseSpeculativeMode(args["speculativeMode"])
        val vkCachePath = optionalString(args, "vkCachePath")
            ?.takeIf { it.isNotBlank() }
            ?.let(::normalizeLocalPath)
        return AegonEngineOptions(
            backend = backend,
            numThreads = numThreads,
            maxContextLen = maxContextLen,
            speculativeMode = speculativeMode,
            vkCachePath = vkCachePath,
        )
    }

    fun parseSessionOptions(args: Map<*, *>): AegonSessionOptions {
        val maxContextLen = optionalInt(args, "maxContextLen", 0)
        val temperature = optionalFloat(args, "temperature", 0.0f)
        val topP = optionalFloat(args, "topP", 0.95f)
        val topK = optionalInt(args, "topK", 64)
        val seed = optionalLong(args, "seed", 0L)
        val speculativeMode = parseSpeculativeMode(args["speculativeMode"])
        return AegonSessionOptions(
            maxContextLen = maxContextLen,
            temperature = temperature,
            topP = topP,
            topK = topK,
            seed = seed,
            speculativeMode = speculativeMode,
        )
    }

    fun parseImageSpecs(args: Map<*, *>, key: String = "images"): List<ImageSpec> {
        val raw = args[key]
            ?: throw IllegalArgumentException("Missing list argument '$key'")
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

    fun statsToMap(stats: AegonStats): Map<String, Any> = mapOf(
        "activeBackend" to backendToWire(stats.activeBackend),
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
        "encoderBackend" to backendToWire(stats.encoderBackend),
    )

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

    private class ModelRecord(
        val id: String,
        val engineId: String,
        val handle: ModelHandle,
    )

    private class SessionRecord(
        val id: String,
        val modelId: String,
        val engineId: String,
        val handle: SessionHandle,
    )

    private class GenerationRequest(
        val sessionId: String,
        val requestId: String,
        val cancelled: AtomicBoolean = AtomicBoolean(false),
    )

    private val idCounter = AtomicLong(0L)
    private val detached = AtomicBoolean(false)
    private val pendingResults = PendingResultTracker(postMain)

    private val stateLock = Any()
    private val engines = LinkedHashMap<String, EngineRecord>()
    private val models = LinkedHashMap<String, ModelRecord>()
    private val sessions = LinkedHashMap<String, SessionRecord>()

    private val generationLock = Any()
    private val activeGenerations = HashMap<String, GenerationRequest>()

    private class DownloadRequest(
        val control: AegonDownloadControl = AegonDownloadControl(),
        val cancelRequested: AtomicBoolean = AtomicBoolean(false),
    )

    private val packLock = Any()
    private val activePacks = HashMap<String, AtomicBoolean>()

    private val downloadLock = Any()
    private val activeDownloads = HashMap<String, DownloadRequest>()
    private val downloadThreadSeq = AtomicLong(0L)

    private val inferenceExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(null, runnable, "aegon-inference", EXECUTOR_STACK_SIZE_BYTES).apply {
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
            once.error(AegonContract.ERROR_CANCELLED, "Plugin detached")
            return
        }

        try {
            when (method) {
                AegonContract.METHOD_CREATE_ENGINE -> handleCreateEngine(arguments, once)
                AegonContract.METHOD_CLOSE_ENGINE -> handleCloseEngine(arguments, once)
                AegonContract.METHOD_MODEL_MAX_CONTEXT -> handleModelMaxContext(arguments, once)
                AegonContract.METHOD_SET_MOE_TOP_K -> handleSetMoeTopK(arguments, once)
                AegonContract.METHOD_TRIM_MEMORY -> handleTrimMemory(arguments, once)
                AegonContract.METHOD_LOAD_MODEL -> handleLoadModel(arguments, once)
                AegonContract.METHOD_CLOSE_MODEL -> handleCloseModel(arguments, once)
                AegonContract.METHOD_MODEL_HAS_VISION -> handleModelHasVision(arguments, once)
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
                AegonContract.METHOD_GENERATE -> handleGenerate(arguments, multimodal = false, once)
                AegonContract.METHOD_GENERATE_MULTIMODAL ->
                    handleGenerate(arguments, multimodal = true, once)
                AegonContract.METHOD_CANCEL_GENERATION -> handleCancelGeneration(arguments, once)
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

        val genRequests = synchronized(generationLock) {
            val list = activeGenerations.values.toList()
            activeGenerations.clear()
            list
        }
        for (req in genRequests) {
            req.cancelled.set(true)
        }

        val sessionSnapshot = synchronized(stateLock) { sessions.values.toList() }
        for (session in sessionSnapshot) {
            runCatching { session.handle.cancel() }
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
            inferenceExecutor.execute {
                closeAllResources()
            }
        }
        inferenceExecutor.shutdown()
        packExecutor.shutdown()
        downloadExecutor.shutdown()
    }

    internal fun awaitExecutorsTerminated(timeoutMs: Long): Boolean {
        val deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs)
        val remaining1 = (deadline - System.nanoTime()).coerceAtLeast(1L)
        val infDone = inferenceExecutor.awaitTermination(remaining1, TimeUnit.NANOSECONDS)
        val remaining2 = (deadline - System.nanoTime()).coerceAtLeast(1L)
        val packDone = packExecutor.awaitTermination(remaining2, TimeUnit.NANOSECONDS)
        val remaining3 = (deadline - System.nanoTime()).coerceAtLeast(1L)
        val dlDone = downloadExecutor.awaitTermination(remaining3, TimeUnit.NANOSECONDS)
        return infDone && packDone && dlDone
    }

    private fun handleCreateEngine(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val options = AegonWireCodec.parseEngineOptions(args)
        submitInference(once) {
            val handle = sdk.createEngine(options)
            val id = registerEngine(handle)
            if (id == null) {
                runCatching { handle.close() }
                return@submitInference
            }
            once.success(id)
        }
    }

    private fun handleCloseEngine(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        cancelSessionsMatching { it.engineId == engineId }
        submitInference(once) {
            closeEngineOnInference(engineId)
            once.success(null)
        }
    }

    private fun handleModelMaxContext(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val modelPath = normalizeLocalPath(AegonWireCodec.requireString(args, "modelPath"))
        require(modelPath.isNotBlank()) { "Model path must not be blank" }
        submitInference(once) {
            val engine = getEngine(engineId)
                ?: throw IllegalArgumentException("Unknown or closed engine handle: $engineId")
            once.success(engine.handle.modelMaxContext(modelPath))
        }
    }

    private fun handleSetMoeTopK(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val topK = AegonWireCodec.requireInt(args, "topK")
        require(topK >= 0) { "topK must be >= 0, got $topK" }
        submitInference(once) {
            val engine = getEngine(engineId)
                ?: throw IllegalArgumentException("Unknown or closed engine handle: $engineId")
            engine.handle.setMoeTopK(topK)
            once.success(null)
        }
    }

    private fun handleTrimMemory(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val level = AegonWireCodec.parseTrimLevel(args["level"])
        once.success(sdk.trimMemory(level))
    }

    private fun handleLoadModel(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val engineId = AegonWireCodec.requireString(args, "engineId")
        val path = normalizeLocalPath(AegonWireCodec.requireString(args, "path"))
        require(path.isNotBlank()) { "Model path must not be blank" }
        submitInference(once) {
            val engine = getEngine(engineId)
                ?: throw IllegalArgumentException("Unknown or closed engine handle: $engineId")
            val handle = engine.handle.loadModel(path)
            val id = registerModel(engineId, handle)
            if (id == null) {
                runCatching { handle.close() }
                return@submitInference
            }
            once.success(id)
        }
    }

    private fun handleCloseModel(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val modelId = AegonWireCodec.requireString(args, "modelId")
        cancelSessionsMatching { it.modelId == modelId }
        submitInference(once) {
            closeModelOnInference(modelId)
            once.success(null)
        }
    }

    private fun handleModelHasVision(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val modelId = AegonWireCodec.requireString(args, "modelId")
        submitInference(once) {
            val model = getModel(modelId)
                ?: throw IllegalArgumentException("Unknown or closed model handle: $modelId")
            once.success(model.handle.hasVision)
        }
    }

    private fun handleTokenize(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val modelId = AegonWireCodec.requireString(args, "modelId")
        val text = AegonWireCodec.requireString(args, "text", allowEmpty = true)
        val addBos = AegonWireCodec.optionalBoolean(args, "addBos", true)
        submitInference(once) {
            val model = getModel(modelId)
                ?: throw IllegalArgumentException("Unknown or closed model handle: $modelId")
            once.success(model.handle.tokenize(text, addBos))
        }
    }

    private fun handleCreateSession(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val modelId = AegonWireCodec.requireString(args, "modelId")
        val options = AegonWireCodec.parseSessionOptions(args)
        submitInference(once) {
            val model = getModel(modelId)
                ?: throw IllegalArgumentException("Unknown or closed model handle: $modelId")
            val handle = model.handle.createSession(options)
            val id = registerSession(model.engineId, modelId, handle)
            if (id == null) {
                runCatching { handle.close() }
                return@submitInference
            }
            once.success(id)
        }
    }

    private fun handleResetSession(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            session.handle.reset()
            once.success(null)
        }
    }

    private fun handleCloseSession(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        cancelSessionById(sessionId)
        submitInference(once) {
            closeSessionOnInference(sessionId)
            once.success(null)
        }
    }

    private fun handleSessionMaxContext(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            once.success(session.handle.maxContext())
        }
    }

    private fun handleSetSampling(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val temperature = AegonWireCodec.requireFloat(args, "temperature")
        val topP = AegonWireCodec.optionalFloat(args, "topP", 0.95f)
        val topK = AegonWireCodec.optionalInt(args, "topK", 40)
        val seed = AegonWireCodec.optionalLong(args, "seed", 0L)
        require(temperature >= 0.0f) { "temperature must be >= 0.0, got $temperature" }
        require(topP in 0.0f..1.0f) { "topP must be in [0.0, 1.0], got $topP" }
        require(topK >= 0) { "topK must be >= 0, got $topK" }
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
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
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            session.handle.setDraftModel(path)
            once.success(null)
        }
    }

    private fun handleSetLoops(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val loops = AegonWireCodec.requireInt(args, "loops")
        val shareAttentionCache = AegonWireCodec.optionalBoolean(args, "shareAttentionCache", false)
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            session.handle.setLoops(loops, shareAttentionCache)
            once.success(null)
        }
    }

    private fun handleGetLoops(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            val loops = session.handle.getLoops()
            once.success(
                mapOf(
                    "loops" to loops.loops,
                    "maxLoops" to loops.maxLoops,
                ),
            )
        }
    }

    private fun handlePrefill(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val tokens = AegonWireCodec.requireIntArray(args, "tokens")
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            session.handle.prefill(tokens)
            once.success(null)
        }
    }

    private fun handlePrefillMultimodal(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val prompt = AegonWireCodec.requireString(args, "prompt", allowEmpty = true)
        val imageSpecs = AegonWireCodec.parseImageSpecs(args)
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            val decoded = resolveImages(imageSpecs, cancelCheck = { detached.get() })
            if (detached.get()) return@submitInference
            session.handle.prefillMultimodal(prompt, decoded)
            once.success(null)
        }
    }

    private fun handleDecodeStep(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            once.success(session.handle.decodeStep())
        }
    }

    private fun handleGenerate(arguments: Any?, multimodal: Boolean, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val requestId = AegonWireCodec.requireString(args, "requestId")
        val prompt = AegonWireCodec.requireString(args, "prompt", allowEmpty = true)
        val maxNewTokens = AegonWireCodec.requireInt(args, "maxNewTokens")
        require(maxNewTokens >= 0) { "maxNewTokens must be >= 0, got $maxNewTokens" }
        val imageSpecs = if (multimodal) AegonWireCodec.parseImageSpecs(args) else emptyList()

        val req = GenerationRequest(sessionId = sessionId, requestId = requestId)
        val previous = synchronized(generationLock) {
            if (detached.get()) {
                req.cancelled.set(true)
                once.error(AegonContract.ERROR_CANCELLED, "Plugin detached")
                return
            }
            activeGenerations.put(sessionId, req)
        }
        if (previous != null) {
            previous.cancelled.set(true)
            getSession(sessionId)?.handle?.let { handle ->
                runCatching { handle.cancel() }
            }
        }

        val submitted = submitToExecutor(inferenceExecutor, once) {
            try {
                if (detached.get()) return@submitToExecutor
                val session = getSession(sessionId)
                    ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
                if (req.cancelled.get()) {
                    once.success(mapOf("tokenCount" to 0, "cancelled" to true))
                    return@submitToExecutor
                }

                val decodedImages = if (multimodal) {
                    val images = resolveImages(imageSpecs) { req.cancelled.get() || detached.get() }
                    if (detached.get()) return@submitToExecutor
                    if (req.cancelled.get()) {
                        once.success(mapOf("tokenCount" to 0, "cancelled" to true))
                        return@submitToExecutor
                    }
                    images
                } else {
                    emptyList()
                }

                var tokenCount = 0
                val callback = AegonTokenCallback { tokenId, piece ->
                    if (req.cancelled.get() || detached.get()) {
                        return@AegonTokenCallback true
                    }
                    val currentIndex = tokenCount
                    tokenCount += 1
                    emitEvent(
                        AegonContract.EVENT_TOKEN,
                        mapOf(
                            "requestId" to requestId,
                            "sessionId" to sessionId,
                            "tokenId" to tokenId,
                            "piece" to piece,
                            "index" to currentIndex,
                        ),
                    )
                    req.cancelled.get() || detached.get()
                }

                val nativeCancelled = try {
                    if (multimodal) {
                        session.handle.generateWithImages(prompt, decodedImages, maxNewTokens, callback)
                    } else {
                        session.handle.generate(prompt, maxNewTokens, callback)
                    }
                } catch (_: AegonCancelledException) {
                    true
                }

                if (!detached.get()) {
                    once.success(
                        mapOf(
                            "tokenCount" to tokenCount,
                            "cancelled" to (nativeCancelled || req.cancelled.get()),
                        ),
                    )
                }
            } finally {
                synchronized(generationLock) {
                    if (activeGenerations[sessionId] === req) {
                        activeGenerations.remove(sessionId)
                    }
                }
            }
        }
        if (!submitted) {
            synchronized(generationLock) {
                if (activeGenerations[sessionId] === req) {
                    activeGenerations.remove(sessionId)
                }
            }
        }
    }

    private fun handleCancelGeneration(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        val requestId = AegonWireCodec.optionalString(args, "requestId")
        if (requestId != null && requestId.isBlank()) {
            throw IllegalArgumentException("Argument 'requestId' must not be blank")
        }

        val cancelled = synchronized(generationLock) {
            val current = activeGenerations[sessionId]
            if (current != null && (requestId == null || current.requestId == requestId)) {
                current.cancelled.compareAndSet(false, true)
            } else {
                false
            }
        }
        if (cancelled) {
            getSession(sessionId)?.handle?.let { handle ->
                runCatching { handle.cancel() }
            }
        }
        once.success(cancelled)
    }

    private fun handleGetStats(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            once.success(AegonWireCodec.statsToMap(session.handle.getStats()))
        }
    }

    private fun handleGetSpecStats(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            once.success(AegonWireCodec.specStatsToMap(session.handle.getSpecStats()))
        }
    }

    private fun handleGetVisionStats(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val sessionId = AegonWireCodec.requireString(args, "sessionId")
        submitInference(once) {
            val session = getSession(sessionId)
                ?: throw IllegalArgumentException("Unknown or closed session handle: $sessionId")
            once.success(AegonWireCodec.visionStatsToMap(session.handle.getVisionStats()))
        }
    }

    private fun handlePackFile(arguments: Any?, once: OnceResult) {
        val args = AegonWireCodec.requireArgs(arguments)
        val requestId = AegonWireCodec.requireString(args, "requestId")
        val inputPath = normalizeLocalPath(AegonWireCodec.requireString(args, "inputPath"))
        val outputPath = normalizeLocalPath(AegonWireCodec.requireString(args, "outputPath"))
        require(inputPath.isNotBlank()) { "inputPath must not be blank" }
        require(outputPath.isNotBlank()) { "outputPath must not be blank" }
        val profile = AegonWireCodec.parsePackProfile(args["profile"])
        val visionGgufPath = AegonWireCodec.optionalString(args, "visionGgufPath")
            ?.takeIf { it.isNotBlank() }
            ?.let(::normalizeLocalPath)

        val cancelFlag = AtomicBoolean(false)
        synchronized(packLock) {
            if (detached.get()) {
                once.error(AegonContract.ERROR_CANCELLED, "Plugin detached")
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
                    throw AegonCancelledException("Packing cancelled")
                }

                File(outputPath).parentFile?.mkdirs()

                val progressCb = AegonPackProgressCallback { fraction, stage ->
                    if (cancelFlag.get() || detached.get()) {
                        return@AegonPackProgressCallback true
                    }
                    emitEvent(
                        AegonContract.EVENT_PACK_PROGRESS,
                        mapOf(
                            "requestId" to requestId,
                            "fraction" to fraction.coerceIn(0f, 1f).toDouble(),
                            "stage" to stage,
                        ),
                    )
                    cancelFlag.get() || detached.get()
                }

                sdk.packFile(
                    inputPath = inputPath,
                    outputPath = outputPath,
                    profile = profile,
                    visionGgufPath = visionGgufPath,
                    onProgress = progressCb,
                )

                if (cancelFlag.get()) {
                    throw AegonCancelledException("Packing cancelled")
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
                once.error(AegonContract.ERROR_CANCELLED, "Plugin detached")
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
                    throw AegonCancelledException("Download cancelled")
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
                    throw AegonCancelledException("Download cancelled")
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

    private fun registerModel(engineId: String, handle: ModelHandle): String? = synchronized(stateLock) {
        if (detached.get() || !engines.containsKey(engineId)) return null
        val id = nextId("mdl")
        models[id] = ModelRecord(id, engineId, handle)
        id
    }

    private fun registerSession(
        engineId: String,
        modelId: String,
        handle: SessionHandle,
    ): String? = synchronized(stateLock) {
        if (detached.get() || !models.containsKey(modelId)) return null
        val id = nextId("ses")
        sessions[id] = SessionRecord(id, modelId, engineId, handle)
        id
    }

    private fun getEngine(engineId: String): EngineRecord? = synchronized(stateLock) {
        engines[engineId]
    }

    private fun getModel(modelId: String): ModelRecord? = synchronized(stateLock) {
        models[modelId]
    }

    private fun getSession(sessionId: String): SessionRecord? = synchronized(stateLock) {
        sessions[sessionId]
    }

    private fun cancelSessionById(sessionId: String) {
        synchronized(generationLock) {
            activeGenerations[sessionId]?.cancelled?.set(true)
        }
        getSession(sessionId)?.handle?.let { handle ->
            runCatching { handle.cancel() }
        }
    }

    private fun cancelSessionsMatching(predicate: (SessionRecord) -> Boolean) {
        val matching = synchronized(stateLock) { sessions.values.filter(predicate) }
        synchronized(generationLock) {
            for (session in matching) {
                activeGenerations[session.id]?.cancelled?.set(true)
            }
        }
        for (session in matching) {
            runCatching { session.handle.cancel() }
        }
    }

    private fun closeSessionOnInference(sessionId: String) {
        synchronized(generationLock) {
            activeGenerations[sessionId]?.cancelled?.set(true)
        }
        val session = synchronized(stateLock) { sessions.remove(sessionId) } ?: return
        runCatching { session.handle.cancel() }
        runCatching { session.handle.close() }
    }

    private fun closeModelOnInference(modelId: String) {
        val childSessions = synchronized(stateLock) {
            val matched = sessions.values.filter { it.modelId == modelId }
            for (session in matched) {
                sessions.remove(session.id)
            }
            matched
        }
        synchronized(generationLock) {
            for (session in childSessions) {
                activeGenerations[session.id]?.cancelled?.set(true)
            }
        }
        for (session in childSessions) {
            runCatching { session.handle.cancel() }
            runCatching { session.handle.close() }
        }
        val model = synchronized(stateLock) { models.remove(modelId) } ?: return
        runCatching { model.handle.close() }
    }

    private fun closeEngineOnInference(engineId: String) {
        val childSessions = synchronized(stateLock) {
            val matched = sessions.values.filter { it.engineId == engineId }
            for (session in matched) {
                sessions.remove(session.id)
            }
            matched
        }
        synchronized(generationLock) {
            for (session in childSessions) {
                activeGenerations[session.id]?.cancelled?.set(true)
            }
        }
        for (session in childSessions) {
            runCatching { session.handle.cancel() }
            runCatching { session.handle.close() }
        }

        val childModels = synchronized(stateLock) {
            val matched = models.values.filter { it.engineId == engineId }
            for (model in matched) {
                models.remove(model.id)
            }
            matched
        }
        for (model in childModels) {
            runCatching { model.handle.close() }
        }

        val engine = synchronized(stateLock) { engines.remove(engineId) } ?: return
        runCatching { engine.handle.close() }
    }

    private fun closeAllResources() {
        val allSessions: List<SessionRecord>
        val allModels: List<ModelRecord>
        val allEngines: List<EngineRecord>
        synchronized(stateLock) {
            allSessions = sessions.values.toList()
            sessions.clear()
            allModels = models.values.toList()
            models.clear()
            allEngines = engines.values.toList()
            engines.clear()
        }
        for (session in allSessions) {
            runCatching { session.handle.cancel() }
            runCatching { session.handle.close() }
        }
        for (model in allModels) {
            runCatching { model.handle.close() }
        }
        for (engine in allEngines) {
            runCatching { engine.handle.close() }
        }
    }

    private fun submitInference(once: OnceResult, work: () -> Unit) {
        submitToExecutor(inferenceExecutor, once, work)
    }

    private fun submitToExecutor(
        executor: ExecutorService,
        once: OnceResult,
        work: () -> Unit,
    ): Boolean {
        if (detached.get()) {
            once.error(AegonContract.ERROR_CANCELLED, "Plugin detached")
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
            once.error(AegonContract.ERROR_CANCELLED, "Plugin detached")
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
        once.error(mapped.code, mapped.message)
    }

    private companion object {
        const val EXECUTOR_STACK_SIZE_BYTES = 8L * 1024L * 1024L
    }
}
