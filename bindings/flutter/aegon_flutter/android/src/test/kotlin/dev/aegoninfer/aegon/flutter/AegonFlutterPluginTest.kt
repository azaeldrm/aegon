package dev.aegoninfer.aegon.flutter

import dev.aegoninfer.aegon.AegonDownloadControl
import dev.aegoninfer.aegon.AegonDownloadPhase
import dev.aegoninfer.aegon.AegonDownloadProgress
import dev.aegoninfer.aegon.AegonDownloadProgressCallback
import dev.aegoninfer.aegon.AegonDownloadedModel
import dev.aegoninfer.aegon.AegonDrafterFile
import dev.aegoninfer.aegon.AegonDrafterSpec
import dev.aegoninfer.aegon.AegonException
import dev.aegoninfer.aegon.AegonImage
import dev.aegoninfer.aegon.AegonLoops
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
import java.io.File
import java.io.IOException
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

private fun checkEq(expected: Any?, actual: Any?, label: String = "") {
    if (expected != actual) {
        val suffix = if (label.isNotEmpty()) " ($label)" else ""
        throw AssertionError("Assertion failed$suffix: expected=<$expected> actual=<$actual>")
    }
}

private fun checkTrue(condition: Boolean, label: String = "") {
    if (!condition) {
        throw AssertionError("Expected true${if (label.isNotEmpty()) ": $label" else ""}")
    }
}

private fun checkFalse(condition: Boolean, label: String = "") {
    if (condition) {
        throw AssertionError("Expected false${if (label.isNotEmpty()) ": $label" else ""}")
    }
}

private class RecordingSink : ResultSink {
    private val latch = CountDownLatch(1)
    val successValues = ArrayList<Any?>()
    val errors = ArrayList<Triple<String, String?, Any?>>()
    var notImplementedCount = 0

    val totalReplies: Int
        get() = synchronized(this) { successValues.size + errors.size + notImplementedCount }

    override fun success(value: Any?) {
        synchronized(this) { successValues.add(value) }
        latch.countDown()
    }

    override fun error(code: String, message: String?, details: Any?) {
        synchronized(this) { errors.add(Triple(code, message, details)) }
        latch.countDown()
    }

    override fun notImplemented() {
        synchronized(this) { notImplementedCount++ }
        latch.countDown()
    }

    fun await(timeoutMs: Long = 5000L): Boolean = latch.await(timeoutMs, TimeUnit.MILLISECONDS)

    fun awaitSuccess(timeoutMs: Long = 5000L): Any? {
        checkTrue(await(timeoutMs), "result timed out")
        synchronized(this) {
            checkEq(0, errors.size, "expected success, got errors=$errors")
            checkEq(1, successValues.size, "expected single success")
            return successValues[0]
        }
    }

    fun awaitErrorCode(timeoutMs: Long = 5000L): String {
        checkTrue(await(timeoutMs), "error result timed out")
        synchronized(this) {
            checkEq(0, successValues.size, "expected error, got success=$successValues")
            checkEq(1, errors.size, "expected single error")
            return errors[0].first
        }
    }
}

private class FakeSession(
    val name: String,
    private val lifecycleLog: MutableList<String>,
) : SessionHandle {
    val closed = AtomicBoolean(false)
    var lastDraftPath: String? = "unset"
    var currentLoops = AegonLoops(1, 4)
    var lastPrefillTokens: IntArray? = null
    var lastPrefillMultimodalImages: List<AegonImage>? = null
    var resetCount = 0
    var decodeStepValue = 42
    var maxContextValue = 4096

    override fun reset() {
        resetCount += 1
    }

    override fun maxContext(): Int = maxContextValue

    override fun setSampling(temperature: Float, topP: Float, topK: Int, seed: Long) {}

    override fun setDraftModel(draftModelDir: String?) {
        lastDraftPath = draftModelDir
    }

    override fun setLoops(loops: Int, shareAttentionCache: Boolean) {
        currentLoops = AegonLoops(loops, 4)
    }

    override fun getLoops(): AegonLoops = currentLoops

    override fun prefill(tokens: IntArray) {
        lastPrefillTokens = tokens.copyOf()
    }

    override fun prefillMultimodal(prompt: String, images: List<AegonImage>) {
        lastPrefillMultimodalImages = images
    }

    override fun decodeStep(): Int = decodeStepValue

    override fun generate(
        prompt: String,
        options: GenerateOptions,
        listener: GenerateListener?,
    ): GenerateResult {
        val stopped = listener?.onToken(1, "ses-$prompt") == false
        return GenerateResult(
            job = options.job,
            route = Route.NPU,
            fellBack = false,
            fallbackReason = null,
            hardwareWaitMs = 0.0,
            firstOutputMs = 2.0,
            totalMs = 5.0,
            stopped = stopped,
            prefillTokens = 2,
            prefillMs = 1.0,
            decodeTokens = 1,
            decodeMs = 4.0,
            vtcmBytes = 0L,
        )
    }

    override fun getStats(): AegonStats = AegonStats(
        route = Route.NPU,
        prefillTokens = 16,
        prefillMs = 12.5,
        decodeTokens = 32,
        decodeMs = 100.0,
        vtcmBytes = 8388608L,
    )

    override fun getSpecStats(): AegonSpecStats = AegonSpecStats(
        ngramRounds = 2L,
        ngramDrafted = 6L,
        ngramAccepted = 4L,
        mtpRounds = 3L,
        mtpDrafted = 9L,
        mtpAccepted = 7L,
        plainSteps = 5L,
        draftMs = 1.5,
        verifyMs = 2.5,
        plainMs = 3.5,
    )

    override fun getVisionStats(): AegonVisionStats = AegonVisionStats(
        images = 2,
        imageTokens = 256,
        encodeMs = 45.0,
        loadMs = 120.0,
        encoderRoute = Route.GPU,
    )

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            lifecycleLog.add("close:session:$name")
        }
    }
}

private class FakeEngine(
    val name: String,
    val options: AegonOptions,
    private val lifecycleLog: MutableList<String>,
) : EngineHandle {
    private val sessionCounter = AtomicInteger(0)
    val closed = AtomicBoolean(false)
    val cancelledJobs = Collections.synchronizedList(ArrayList<Long>())

    override val model: ModelInfo = ModelInfo(
        id = "test-model",
        name = "Test Model",
        family = "qwen35",
        license = "Apache-2.0",
        memoryBytes = 1024L,
        maxContextLen = 4096,
        vocabSize = 32000,
        hasVision = true,
        isMoE = false,
        maxLoops = 1,
        vtcmBytes = 8388608L,
    )

    override var route: Route = options.route
    override var isHardwareYielded: Boolean = false
    override val hasVision: Boolean = true
    override var hardwareListener: HardwareListener? = null

    var generateBehavior: (String, GenerateOptions, GenerateListener?) -> GenerateResult =
        { prompt, opts, listener ->
            val cont1 = listener?.onToken(10, "$prompt-0") ?: true
            val stopped = if (cont1) {
                listener?.onToken(11, "$prompt-1") == false
            } else {
                true
            }
            GenerateResult(
                job = opts.job,
                route = route,
                fellBack = false,
                fallbackReason = null,
                hardwareWaitMs = 0.0,
                firstOutputMs = 3.0,
                totalMs = 10.0,
                stopped = stopped,
                prefillTokens = 4,
                prefillMs = 2.0,
                decodeTokens = 2,
                decodeMs = 8.0,
                vtcmBytes = 8388608L,
            )
        }

    override fun generate(
        prompt: String,
        options: GenerateOptions,
        listener: GenerateListener?,
    ): GenerateResult = generateBehavior(prompt, options, listener)

    override fun cancel(job: Long) {
        cancelledJobs.add(job)
    }

    override fun yieldHardware(timeoutMs: Int): Boolean {
        isHardwareYielded = true
        hardwareListener?.onHardwareEvent(
            HardwareEvent(
                type = HardwareEventType.YIELDED,
                route = route,
                reason = HardwareReason.APP_REQUEST,
                waitedMs = 1.0,
                job = 0L,
            ),
        )
        return true
    }

    override fun resumeHardware() {
        isHardwareYielded = false
        hardwareListener?.onHardwareEvent(
            HardwareEvent(
                type = HardwareEventType.RESUMED,
                route = route,
                reason = HardwareReason.APP_REQUEST,
                waitedMs = 0.0,
                job = 0L,
            ),
        )
    }

    override fun tokenize(text: String, addBos: Boolean): IntArray {
        val base = text.map { it.code }.toIntArray()
        return if (addBos) intArrayOf(1) + base else base
    }

    override fun createSession(options: AegonSessionOptions): SessionHandle =
        FakeSession("${name}_s${sessionCounter.incrementAndGet()}", lifecycleLog)

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            lifecycleLog.add("close:engine:$name")
        }
    }
}

private class FakeSdk(
    val lifecycleLog: MutableList<String> = Collections.synchronizedList(ArrayList()),
) : AegonSdk {
    private val engineCounter = AtomicInteger(0)
    val createdEngines = Collections.synchronizedList(ArrayList<FakeEngine>())
    val trimCalls = Collections.synchronizedList(ArrayList<AegonTrimLevel>())
    var currentLogger: LogListener? = null
    var verifiedPaths = Collections.synchronizedList(ArrayList<String>())
    var trimMemoryResult = 2097152L

    var packBehavior: (
        String,
        String,
        AegonPackProfile,
        String?,
        AegonPackProgressCallback?,
    ) -> Unit = { _, _, _, _, cb ->
        if (cb?.onProgress(0.5f, "quantizing") == false) {
            throw AegonException(ErrorKind.CANCELLED, false, "cancelled")
        }
        if (cb?.onProgress(1.0f, "done") == false) {
            throw AegonException(ErrorKind.CANCELLED, false, "cancelled")
        }
    }

    var recommendedSpec: AegonModelSpec = AegonModelSpec(
        id = "test-model",
        name = "Test Model",
        family = "qwen35",
        repo = "example/test-model",
        fileName = "test-model.aegon",
        url = "https://example.com/test-model.aegon",
        sizeBytes = 1024L,
        sha256 = "abc",
        quant = "q4",
        archId = 2,
        minRamGb = 6,
        defaultMaxCtx = 4096,
        hasVision = true,
        isMoE = false,
        vulkanOnly = false,
        supportsLoops = false,
        tier = "S",
        published = true,
        drafter = AegonDrafterSpec(
            kind = "qwen_mtp",
            dirName = "drafter",
            files = listOf(
                AegonDrafterFile(
                    name = "mtp.safetensors",
                    url = "https://example.com/mtp.safetensors",
                    sizeBytes = 256L,
                    sha256 = "def",
                ),
            ),
        ),
    )

    override fun load(modelPath: String, options: AegonOptions): EngineHandle {
        val engine = FakeEngine("e${engineCounter.incrementAndGet()}", options, lifecycleLog)
        createdEngines.add(engine)
        return engine
    }

    override fun verifyModel(modelPath: String) {
        verifiedPaths.add(modelPath)
    }

    override fun isSupported(route: Route): Boolean = route != Route.NPU

    override fun setLogger(logger: LogListener?) {
        currentLogger = logger
    }

    override fun modelMaxContext(route: Route, modelPath: String): Int = 8192

    override fun trimMemory(level: AegonTrimLevel): Long {
        trimCalls.add(level)
        return trimMemoryResult
    }

    override fun packFile(
        inputPath: String,
        outputPath: String,
        profile: AegonPackProfile,
        visionGgufPath: String?,
        onProgress: AegonPackProgressCallback?,
    ) {
        packBehavior(inputPath, outputPath, profile, visionGgufPath, onProgress)
    }

    override fun recommendedModel(): AegonModelSpec = recommendedSpec

    override fun downloadModel(
        spec: AegonModelSpec,
        includeDrafter: Boolean,
        wifiOnly: Boolean,
        modelDir: String?,
        control: AegonDownloadControl,
        onProgress: AegonDownloadProgressCallback?,
    ): AegonDownloadedModel {
        onProgress?.onProgress(
            AegonDownloadProgress(
                phase = AegonDownloadPhase.DOWNLOADING,
                fileName = spec.fileName,
                bytesDone = spec.sizeBytes / 2,
                totalBytes = spec.sizeBytes,
            ),
        )
        if (control.isCancelled) {
            throw AegonException(ErrorKind.CANCELLED, false, "cancelled")
        }
        val baseDir = modelDir ?: "/files/aegon-models"
        return AegonDownloadedModel(
            modelFile = File("$baseDir/${spec.fileName}"),
            drafterDir = if (includeDrafter && spec.drafter != null) {
                File("$baseDir/${spec.id}-drafter")
            } else {
                null
            },
        )
    }

    override fun isModelDownloaded(
        spec: AegonModelSpec,
        includeDrafter: Boolean,
        modelDir: String?,
    ): Boolean = true

    override fun deleteDownloadedModel(spec: AegonModelSpec, modelDir: String?): Boolean = true
}

private fun callSync(
    runtime: AegonRuntime,
    method: String,
    args: Map<String, Any?> = emptyMap(),
): Any? {
    val sink = RecordingSink()
    runtime.handleCall(method, args, sink)
    return sink.awaitSuccess()
}

private fun createTestRuntime(
    sdk: FakeSdk = FakeSdk(),
    events: MutableList<Pair<String, Map<String, Any?>>> = Collections.synchronizedList(ArrayList()),
): AegonRuntime = AegonRuntime(
    sdk = sdk,
    imageUriDecoder = ImageUriDecoder { _, maxTokens ->
        AegonImage(rgb = ByteArray(12), width = 2, height = 2, stride = 0, maxTokens = maxTokens)
    },
    postMain = { it() },
    eventDispatcher = EventDispatcher { method, payload -> events.add(method to payload) },
)

private fun testOnceResultConcurrentAndTrackerDetach() {
    val sink = RecordingSink()
    val posted = AtomicInteger(0)
    val once = OnceResult(sink, postMain = { block ->
        posted.incrementAndGet()
        block()
    })

    val threads = 8
    val start = CountDownLatch(1)
    val done = CountDownLatch(threads)
    val pool = Executors.newFixedThreadPool(threads)
    try {
        repeat(threads) { idx ->
            pool.execute {
                start.await()
                if (idx % 2 == 0) {
                    once.success("ok-$idx")
                } else {
                    once.error(AegonContract.ERROR_INTERNAL, "err-$idx")
                }
                done.countDown()
            }
        }
        start.countDown()
        checkTrue(done.await(5, TimeUnit.SECONDS), "concurrent workers finished")
    } finally {
        pool.shutdownNow()
    }
    checkEq(1, posted.get(), "posted once")
    checkEq(1, sink.totalReplies, "single reply")
}

private fun testErrorMappingAllKinds() {
    val cases = listOf(
        Triple(ErrorKind.INVALID_USE, false, AegonContract.ERROR_INVALID_USE),
        Triple(ErrorKind.OUT_OF_MEMORY, false, AegonContract.ERROR_OUT_OF_MEMORY),
        Triple(ErrorKind.MODEL_INVALID, false, AegonContract.ERROR_MODEL_INVALID),
        Triple(ErrorKind.HARDWARE_FAILED, false, AegonContract.ERROR_HARDWARE_FAILED),
        Triple(ErrorKind.NPU_BUSY, true, AegonContract.ERROR_NPU_BUSY),
        Triple(ErrorKind.ENGINE_BUSY, true, AegonContract.ERROR_ENGINE_BUSY),
        Triple(ErrorKind.CANCELLED, false, AegonContract.ERROR_CANCELLED),
        Triple(ErrorKind.TIMEOUT, false, AegonContract.ERROR_TIMEOUT),
        Triple(ErrorKind.INPUT, false, AegonContract.ERROR_INPUT),
        Triple(ErrorKind.INPUT_TOO_LONG, false, AegonContract.ERROR_INPUT_TOO_LONG),
        Triple(ErrorKind.PERMISSION, false, AegonContract.ERROR_PERMISSION),
        Triple(ErrorKind.INTERNAL, false, AegonContract.ERROR_INTERNAL),
    )
    for ((kind, retryable, expectedCode) in cases) {
        val mapped = mapAegonError(AegonException(kind, retryable, "detail-$kind"))
        checkEq(expectedCode, mapped.code, "code for $kind")
        checkEq(retryable, mapped.retryable, "retryable for $kind")
        checkEq("detail-$kind", mapped.message, "detail for $kind")
    }
    checkEq(AegonContract.ERROR_INPUT, mapAegonError(IOException("io")).code)
    checkEq(AegonContract.ERROR_OUT_OF_MEMORY, mapAegonError(OutOfMemoryError("oom")).code)
    checkEq(AegonContract.ERROR_INVALID_USE, mapAegonError(IllegalArgumentException("arg")).code)
    checkEq(AegonContract.ERROR_INTERNAL, mapAegonError(IllegalStateException("ise")).code)
}

private fun testDraft6LifecycleEventsLoggingAndSessions() {
    val sdk = FakeSdk()
    val events = Collections.synchronizedList(ArrayList<Pair<String, Map<String, Any?>>>())
    val runtime = createTestRuntime(sdk = sdk, events = events)
    try {
        checkEq(null, callSync(runtime, AegonContract.METHOD_VERIFY_MODEL, mapOf("modelPath" to "file:///m.aegon")))
        checkEq(listOf("/m.aegon"), sdk.verifiedPaths.toList())
        checkEq(false, callSync(runtime, AegonContract.METHOD_IS_SUPPORTED, mapOf("route" to "npu")))
        checkEq(true, callSync(runtime, AegonContract.METHOD_IS_SUPPORTED, mapOf("route" to "cpu")))

        checkEq(null, callSync(runtime, AegonContract.METHOD_SET_LOGGER, mapOf("enabled" to true)))
        sdk.currentLogger?.onLog(LogLevel.WARN, "diag")
        val logEv = events.first { it.first == AegonContract.EVENT_LOG }
        checkEq("warn", logEv.second["level"])
        checkEq("diag", logEv.second["message"])
        checkEq(null, callSync(runtime, AegonContract.METHOD_SET_LOGGER, mapOf("enabled" to false)))
        checkEq(null, sdk.currentLogger)

        val loaded = callSync(
            runtime,
            AegonContract.METHOD_LOAD,
            mapOf("modelPath" to "/m.aegon", "route" to "gpu", "npuWaitMs" to 2000),
        ) as Map<*, *>
        val engineId = loaded["engineId"] as String
        checkEq("gpu", loaded["route"])
        val info = loaded["model"] as Map<*, *>
        checkEq("test-model", info["id"])
        checkEq("Apache-2.0", info["license"])

        checkEq(true, callSync(runtime, AegonContract.METHOD_YIELD_HARDWARE, mapOf("engineId" to engineId, "timeoutMs" to 1000)))
        checkEq(true, callSync(runtime, AegonContract.METHOD_IS_HARDWARE_YIELDED, mapOf("engineId" to engineId)))
        checkEq(null, callSync(runtime, AegonContract.METHOD_RESUME_HARDWARE, mapOf("engineId" to engineId)))
        checkEq(false, callSync(runtime, AegonContract.METHOD_IS_HARDWARE_YIELDED, mapOf("engineId" to engineId)))

        val hwEvents = events.filter { it.first == AegonContract.EVENT_HARDWARE }
        checkEq(2, hwEvents.size)
        checkEq("yielded", hwEvents[0].second["type"])
        checkEq("resumed", hwEvents[1].second["type"])

        val genRes = callSync(
            runtime,
            AegonContract.METHOD_GENERATE,
            mapOf("engineId" to engineId, "requestId" to "r1", "prompt" to "hi", "job" to 7L, "maxNewTokens" to 8),
        ) as Map<*, *>
        checkEq(7L, genRes["job"])
        checkEq("gpu", genRes["route"])
        checkEq(false, genRes["stopped"])

        val tokenEvents = events.filter { it.first == AegonContract.EVENT_TOKEN && it.second["requestId"] == "r1" }
        checkEq(2, tokenEvents.size)

        checkEq(null, callSync(runtime, AegonContract.METHOD_CANCEL, mapOf("engineId" to engineId, "job" to 7L)))
        checkEq(listOf(7L), sdk.createdEngines[0].cancelledJobs.toList())

        val sesId = callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("engineId" to engineId)) as String
        checkEq(4096, callSync(runtime, AegonContract.METHOD_SESSION_MAX_CONTEXT, mapOf("sessionId" to sesId)))
        val stats = callSync(runtime, AegonContract.METHOD_GET_STATS, mapOf("sessionId" to sesId)) as Map<*, *>
        checkEq("npu", stats["route"])
        val vStats = callSync(runtime, AegonContract.METHOD_GET_VISION_STATS, mapOf("sessionId" to sesId)) as Map<*, *>
        checkEq("gpu", vStats["encoderRoute"])
        val sesGen = callSync(
            runtime,
            AegonContract.METHOD_SESSION_GENERATE,
            mapOf("sessionId" to sesId, "requestId" to "sr1", "prompt" to "turn1"),
        ) as Map<*, *>
        checkEq(false, sesGen["stopped"])
        checkEq(null, callSync(runtime, AegonContract.METHOD_CLOSE_SESSION, mapOf("sessionId" to sesId)))

        checkEq(8192, callSync(runtime, AegonContract.METHOD_MODEL_MAX_CONTEXT, mapOf("route" to "cpu", "modelPath" to "/m.aegon")))
        checkEq(2097152L, callSync(runtime, AegonContract.METHOD_TRIM_MEMORY, mapOf("level" to 40)))

        checkEq(null, callSync(runtime, AegonContract.METHOD_CLOSE, mapOf("engineId" to engineId)))
        checkFalse(sdk.createdEngines[0].closed.get().not())
        checkEq(listOf("close:session:e1_s1", "close:engine:e1"), sdk.lifecycleLog.toList())
    } finally {
        runtime.detach()
        checkTrue(runtime.awaitExecutorsTerminated(5000))
    }
}

private fun testWireCodecParsing() {
    checkEq(Route.AUTO, AegonWireCodec.parseRoute(null))
    checkEq(Route.NPU, AegonWireCodec.parseRoute("npu"))
    checkEq(Route.GPU, AegonWireCodec.parseRoute("gpu"))
    checkEq(Route.CPU, AegonWireCodec.parseRoute("cpu"))
    checkEq(SpeculativeMode.DEFAULT, AegonWireCodec.parseSpeculativeMode(null))
    checkEq(AegonPackProfile.Q3_M, AegonWireCodec.parsePackProfile(null))
    checkEq(AegonTrimLevel.BACKGROUND, AegonWireCodec.parseTrimLevel(40))
    val opts = AegonWireCodec.parseAegonOptions(
        mapOf(
            "route" to "npu",
            "lowPriority" to false,
            "npuWaitMs" to 500,
            "skipRoutes" to listOf("gpu"),
        ),
    )
    checkEq(Route.NPU, opts.route)
    checkEq(false, opts.lowPriority)
    checkEq(500, opts.npuWaitMs)
    checkEq(setOf(Route.GPU), opts.skipRoutes)
    val defaultOpts = AegonWireCodec.parseAegonOptions(emptyMap<String, Any?>())
    checkEq(emptySet<Route>(), defaultOpts.skipRoutes)
    for (badSkip in listOf<Any>(listOf("auto"), listOf("npu", "gpu", "cpu"), listOf("bogus"), "gpu")) {
        var caught: Throwable? = null
        try {
            AegonWireCodec.parseAegonOptions(mapOf("skipRoutes" to badSkip))
        } catch (t: Throwable) {
            caught = t
        }
        checkTrue(caught is IllegalArgumentException, "expected IllegalArgumentException for $badSkip")
        checkEq(AegonContract.ERROR_INVALID_USE, mapAegonError(caught!!).code)
    }
}

fun main() {
    val tests = listOf(
        "onceResultConcurrentAndTrackerDetach" to ::testOnceResultConcurrentAndTrackerDetach,
        "errorMappingAllKinds" to ::testErrorMappingAllKinds,
        "draft6LifecycleEventsLoggingAndSessions" to ::testDraft6LifecycleEventsLoggingAndSessions,
        "wireCodecParsing" to ::testWireCodecParsing,
    )
    for ((name, fn) in tests) {
        fn()
        println("PASS: $name")
    }
    println("Kotlin unit tests: ${tests.size} passed, 0 failed")
}
