package dev.aegoninfer.aegon.flutter

import dev.aegoninfer.aegon.AegonCancelledException
import dev.aegoninfer.aegon.AegonContextFullException
import dev.aegoninfer.aegon.AegonDownloadControl
import dev.aegoninfer.aegon.AegonDownloadPhase
import dev.aegoninfer.aegon.AegonDownloadProgress
import dev.aegoninfer.aegon.AegonDownloadProgressCallback
import dev.aegoninfer.aegon.AegonDownloadedModel
import dev.aegoninfer.aegon.AegonDrafterFile
import dev.aegoninfer.aegon.AegonDrafterSpec
import dev.aegoninfer.aegon.AegonEngineOptions
import dev.aegoninfer.aegon.AegonException
import dev.aegoninfer.aegon.AegonImage
import dev.aegoninfer.aegon.AegonLoops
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
    private val generateBehavior: (
        session: FakeSession,
        prompt: String,
        images: List<AegonImage>,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ) -> Boolean,
) : SessionHandle {
    val cancelled = AtomicBoolean(false)
    val cancelCount = AtomicInteger(0)
    val closed = AtomicBoolean(false)
    var lastDraftPath: String? = "unset"
    var currentLoops = AegonLoops(1, 4)
    var lastPrefillTokens: IntArray? = null
    var lastPrefillMultimodalPrompt: String? = null
    var lastPrefillMultimodalImages: List<AegonImage>? = null
    var resetCount = 0
    var decodeStepValue = 42
    var maxContextValue = 4096
    var lastSamplingTemperature: Float? = null
    var lastSamplingTopP: Float? = null
    var lastSamplingTopK: Int? = null
    var lastSamplingSeed: Long? = null

    override fun reset() {
        resetCount += 1
    }

    override fun maxContext(): Int = maxContextValue

    override fun setSampling(temperature: Float, topP: Float, topK: Int, seed: Long) {
        lastSamplingTemperature = temperature
        lastSamplingTopP = topP
        lastSamplingTopK = topK
        lastSamplingSeed = seed
    }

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
        lastPrefillMultimodalPrompt = prompt
        lastPrefillMultimodalImages = images
    }

    override fun decodeStep(): Int = decodeStepValue

    override fun generate(
        prompt: String,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ): Boolean {
        cancelled.set(false)
        return generateBehavior(this, prompt, emptyList(), maxNewTokens, callback)
    }

    override fun generateWithImages(
        prompt: String,
        images: List<AegonImage>,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ): Boolean {
        cancelled.set(false)
        return generateBehavior(this, prompt, images, maxNewTokens, callback)
    }

    override fun cancel() {
        cancelCount.incrementAndGet()
        cancelled.set(true)
    }

    override fun getStats(): AegonStats = AegonStats(
        activeBackend = Backend.HEXAGON,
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
        encoderBackend = Backend.VULKAN,
    )

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            lifecycleLog.add("close:session:$name")
        }
    }
}

private class FakeModel(
    val name: String,
    private val lifecycleLog: MutableList<String>,
    private val sessionFactory: (String, AegonSessionOptions) -> FakeSession,
) : ModelHandle {
    private val sessionCounter = AtomicInteger(0)
    val closed = AtomicBoolean(false)
    val createdSessions = Collections.synchronizedList(ArrayList<FakeSession>())
    var onCreateSessionHook: (() -> Unit)? = null

    override var hasVision: Boolean = true

    override fun tokenize(text: String, addBos: Boolean): IntArray {
        val base = text.map { it.code }.toIntArray()
        return if (addBos) intArrayOf(1) + base else base
    }

    override fun createSession(options: AegonSessionOptions): SessionHandle {
        onCreateSessionHook?.invoke()
        val sessionName = "${name}_s${sessionCounter.incrementAndGet()}"
        val session = sessionFactory(sessionName, options)
        createdSessions.add(session)
        return session
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            lifecycleLog.add("close:model:$name")
        }
    }
}

private class FakeEngine(
    val name: String,
    val options: AegonEngineOptions,
    private val lifecycleLog: MutableList<String>,
    private val modelFactory: (String, String) -> FakeModel,
) : EngineHandle {
    private val modelCounter = AtomicInteger(0)
    val closed = AtomicBoolean(false)
    val createdModels = Collections.synchronizedList(ArrayList<FakeModel>())
    var onLoadModelHook: (() -> Unit)? = null
    var lastModelMaxContextPath: String? = null
    var modelMaxContextValue = 8192
    var lastMoeTopK: Int? = null

    override fun modelMaxContext(modelPath: String): Int {
        lastModelMaxContextPath = modelPath
        return modelMaxContextValue
    }

    override fun setMoeTopK(topK: Int) {
        lastMoeTopK = topK
    }

    override fun loadModel(path: String): ModelHandle {
        onLoadModelHook?.invoke()
        val modelName = "${name}_m${modelCounter.incrementAndGet()}"
        val model = modelFactory(modelName, path)
        createdModels.add(model)
        return model
    }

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
    var trimMemoryResult = 2097152L
    var onCreateEngineHook: ((AegonEngineOptions) -> Unit)? = null
    var onLoadModelHook: (() -> Unit)? = null
    var onCreateSessionHook: (() -> Unit)? = null
    var generateBehavior: (
        session: FakeSession,
        prompt: String,
        images: List<AegonImage>,
        maxNewTokens: Int,
        callback: AegonTokenCallback,
    ) -> Boolean = { _, prompt, _, maxNewTokens, cb ->
        val limit = maxNewTokens.coerceAtMost(2)
        var stopped = false
        for (i in 0 until limit) {
            if (cb.onToken(100 + i, "$prompt-$i")) {
                stopped = true
                break
            }
        }
        stopped
    }
    var packBehavior: (
        inputPath: String,
        outputPath: String,
        profile: AegonPackProfile,
        visionGgufPath: String?,
        onProgress: AegonPackProgressCallback?,
    ) -> Unit = { _, _, _, _, cb ->
        if (cb?.onProgress(0.5f, "quantizing") == true) {
            throw AegonCancelledException("cancelled")
        }
        if (cb?.onProgress(1.0f, "done") == true) {
            throw AegonCancelledException("cancelled")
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
    var isDownloadedResult = false
    var deleteResult = false
    var lastIsDownloadedArgs: Triple<AegonModelSpec, Boolean, String?>? = null
    var lastDeleteArgs: Pair<AegonModelSpec, String?>? = null
    var downloadBehavior: (
        spec: AegonModelSpec,
        includeDrafter: Boolean,
        wifiOnly: Boolean,
        modelDir: String?,
        control: AegonDownloadControl,
        onProgress: AegonDownloadProgressCallback?,
    ) -> AegonDownloadedModel = { spec, includeDrafter, _, modelDir, control, onProgress ->
        onProgress?.onProgress(
            AegonDownloadProgress(
                phase = AegonDownloadPhase.DOWNLOADING,
                fileName = spec.fileName,
                bytesDone = spec.sizeBytes / 2,
                totalBytes = spec.sizeBytes,
            ),
        )
        if (control.isCancelled) {
            throw AegonCancelledException("cancelled")
        }
        onProgress?.onProgress(
            AegonDownloadProgress(
                phase = AegonDownloadPhase.VERIFYING,
                fileName = spec.fileName,
                bytesDone = spec.sizeBytes,
                totalBytes = spec.sizeBytes,
            ),
        )
        if (control.isCancelled) {
            throw AegonCancelledException("cancelled")
        }
        val baseDir = modelDir ?: "/files/aegon-models"
        AegonDownloadedModel(
            modelFile = File("$baseDir/${spec.fileName}"),
            drafterDir = if (includeDrafter && spec.drafter != null) {
                File("$baseDir/${spec.id}-drafter")
            } else {
                null
            },
        )
    }

    override fun createEngine(options: AegonEngineOptions): EngineHandle {
        onCreateEngineHook?.invoke(options)
        val engineName = "e${engineCounter.incrementAndGet()}"
        val engine = FakeEngine(engineName, options, lifecycleLog) { modelName, _ ->
            FakeModel(modelName, lifecycleLog) { sessionName, _ ->
                FakeSession(sessionName, lifecycleLog) { s, p, imgs, max, cb ->
                    generateBehavior(s, p, imgs, max, cb)
                }
            }.also { it.onCreateSessionHook = onCreateSessionHook }
        }.also { it.onLoadModelHook = onLoadModelHook }
        createdEngines.add(engine)
        return engine
    }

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
    ): AegonDownloadedModel = downloadBehavior(
        spec,
        includeDrafter,
        wifiOnly,
        modelDir,
        control,
        onProgress,
    )

    override fun isModelDownloaded(
        spec: AegonModelSpec,
        includeDrafter: Boolean,
        modelDir: String?,
    ): Boolean {
        lastIsDownloadedArgs = Triple(spec, includeDrafter, modelDir)
        return isDownloadedResult
    }

    override fun deleteDownloadedModel(
        spec: AegonModelSpec,
        modelDir: String?,
    ): Boolean {
        lastDeleteArgs = spec to modelDir
        return deleteResult
    }
}

private fun callSync(
    runtime: AegonRuntime,
    method: String,
    args: Map<String, Any?>,
): Any? {
    val sink = RecordingSink()
    runtime.handleCall(method, args, sink)
    return sink.awaitSuccess()
}

private fun createTestRuntime(
    sdk: FakeSdk = FakeSdk(),
    events: MutableList<Pair<String, Map<String, Any?>>> = Collections.synchronizedList(ArrayList()),
    uriDecoder: ImageUriDecoder = ImageUriDecoder { _, maxTokens ->
        AegonImage(rgb = ByteArray(12), width = 2, height = 2, stride = 0, maxTokens = maxTokens)
    },
): AegonRuntime = AegonRuntime(
    sdk = sdk,
    imageUriDecoder = uriDecoder,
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
    checkTrue(once.isAnswered, "isAnswered")

    val tracker = PendingResultTracker(postMain = { it() })
    val s1 = RecordingSink()
    val s2 = RecordingSink()
    val s3 = RecordingSink()
    val r1 = tracker.track(s1)
    val r2 = tracker.track(s2)
    checkEq(2, tracker.pendingCount)
    checkTrue(r1.success("ok"))
    checkEq(1, tracker.pendingCount)

    tracker.detachAll(AegonContract.ERROR_CANCELLED, "detached")
    checkEq(0, tracker.pendingCount)
    checkEq(1, s1.successValues.size)
    checkEq(0, s1.errors.size)
    checkEq(1, s2.errors.size)
    checkEq(AegonContract.ERROR_CANCELLED, s2.errors[0].first)
    checkFalse(r2.success("late"))
    checkEq(1, s2.totalReplies)

    val r3 = tracker.track(s3)
    checkTrue(r3.isAnswered)
    checkEq(1, s3.errors.size)
    checkEq(AegonContract.ERROR_CANCELLED, s3.errors[0].first)
}

private fun testErrorMapping() {
    val cases = listOf(
        AegonException(AegonStatus.ERR_INVALID_ARG, "bad") to AegonContract.ERROR_INVALID_ARG,
        AegonException(AegonStatus.ERR_IO, "io") to AegonContract.ERROR_IO,
        AegonException(AegonStatus.ERR_FORMAT, "fmt") to AegonContract.ERROR_FORMAT,
        AegonException(AegonStatus.ERR_BACKEND, "bk") to AegonContract.ERROR_BACKEND,
        AegonException(AegonStatus.ERR_OOM, "oom") to AegonContract.ERROR_OOM,
        AegonContextFullException("full") to AegonContract.ERROR_CONTEXT_FULL,
        AegonCancelledException("stop") to AegonContract.ERROR_CANCELLED,
        AegonException(AegonStatus.OK, "weird") to AegonContract.ERROR_UNKNOWN,
        ImageDecodeException(AegonContract.ERROR_FORMAT, "corrupt") to AegonContract.ERROR_FORMAT,
        IllegalArgumentException("bad arg") to AegonContract.ERROR_INVALID_ARG,
        IOException("disk full") to AegonContract.ERROR_IO,
        OutOfMemoryError("no mem") to AegonContract.ERROR_OOM,
        IllegalStateException("boom") to AegonContract.ERROR_INTERNAL,
    )
    for ((err, expectedCode) in cases) {
        val mapped = mapAegonError(err)
        checkEq(expectedCode, mapped.code, "mapping ${err.javaClass.simpleName}")
    }

    val runtime = createTestRuntime()
    try {
        val sink = RecordingSink()
        runtime.handleCall(AegonContract.METHOD_GET_STATS, mapOf("sessionId" to "missing"), sink)
        checkEq(AegonContract.ERROR_INVALID_ARG, sink.awaitErrorCode(), "unknown handle -> ERR_INVALID_ARG")

        val unknownMethodSink = RecordingSink()
        runtime.handleCall("noSuchMethod", emptyMap<String, Any?>(), unknownMethodSink)
        checkTrue(unknownMethodSink.await())
        checkEq(1, unknownMethodSink.notImplementedCount)
    } finally {
        runtime.detach()
        checkTrue(runtime.awaitExecutorsTerminated(5000))
    }
}

private fun testArgumentParsingAndImageHelpers() {
    checkEq(Backend.AUTO, AegonWireCodec.parseBackend(null))
    checkEq(Backend.AUTO, AegonWireCodec.parseBackend("auto"))
    checkEq(Backend.CPU, AegonWireCodec.parseBackend("cpu"))
    checkEq(Backend.HEXAGON, AegonWireCodec.parseBackend("hexagon"))
    checkEq(Backend.VULKAN, AegonWireCodec.parseBackend("vulkan"))

    checkEq(SpeculativeMode.DEFAULT, AegonWireCodec.parseSpeculativeMode(null))
    checkEq(SpeculativeMode.DEFAULT, AegonWireCodec.parseSpeculativeMode("default"))
    checkEq(SpeculativeMode.ON, AegonWireCodec.parseSpeculativeMode("on"))
    checkEq(SpeculativeMode.OFF, AegonWireCodec.parseSpeculativeMode("off"))

    checkEq(AegonPackProfile.Q3_M, AegonWireCodec.parsePackProfile(null))
    checkEq(AegonPackProfile.Q4, AegonWireCodec.parsePackProfile("q4"))
    checkEq(AegonPackProfile.Q3_M, AegonWireCodec.parsePackProfile("q3_m"))
    checkEq(AegonPackProfile.Q3_S, AegonWireCodec.parsePackProfile("q3_s"))

    checkEq(AegonTrimLevel.MODERATE, AegonWireCodec.parseTrimLevel(10))
    checkEq(AegonTrimLevel.UI_HIDDEN, AegonWireCodec.parseTrimLevel(20))
    checkEq(AegonTrimLevel.BACKGROUND, AegonWireCodec.parseTrimLevel(40))
    checkEq(AegonTrimLevel.COMPLETE, AegonWireCodec.parseTrimLevel(80))
    checkEq(AegonTrimLevel.BACKGROUND, AegonWireCodec.parseTrimLevel(40L))

    fun assertInvalidArg(block: () -> Unit, label: String) {
        var threw = false
        try {
            block()
        } catch (_: IllegalArgumentException) {
            threw = true
        }
        checkTrue(threw, label)
    }

    assertInvalidArg({ AegonWireCodec.parseBackend("hybrid") }, "reject hybrid backend")
    assertInvalidArg({ AegonWireCodec.parseBackend("") }, "reject empty backend")
    assertInvalidArg({ AegonWireCodec.parseSpeculativeMode("maybe") }, "reject bad spec mode")
    assertInvalidArg({ AegonWireCodec.parsePackProfile("q8") }, "reject bad profile")
    assertInvalidArg({ AegonWireCodec.parseTrimLevel(null) }, "reject null trim level")
    assertInvalidArg({ AegonWireCodec.parseTrimLevel(15) }, "reject unknown trim level")
    assertInvalidArg({ AegonWireCodec.parseTrimLevel("background") }, "reject string trim level")
    assertInvalidArg({ AegonWireCodec.parseEngineOptions(mapOf("numThreads" to -1)) }, "negative numThreads")
    assertInvalidArg({ AegonWireCodec.parseSessionOptions(mapOf("topP" to 1.5)) }, "topP > 1")
    assertInvalidArg({ AegonWireCodec.parseSessionOptions(mapOf("temperature" to -0.1)) }, "negative temp")
    assertInvalidArg({ AegonWireCodec.parseImageSpecs(mapOf("images" to listOf(mapOf("uri" to "/a.jpg", "rgb" to ByteArray(3))))) }, "both uri and rgb")
    assertInvalidArg({ AegonWireCodec.parseImageSpecs(mapOf("images" to listOf(mapOf("maxTokens" to 10)))) }, "neither uri nor rgb")
    assertInvalidArg({ AegonWireCodec.parseImageSpecs(mapOf("images" to listOf(mapOf("rgb" to ByteArray(2), "width" to 2, "height" to 2)))) }, "short rgb buffer")

    val parsedEngine = AegonWireCodec.parseEngineOptions(
        mapOf(
            "backend" to "vulkan",
            "numThreads" to 4,
            "maxContextLen" to 4096,
            "speculativeMode" to "on",
            "vkCachePath" to "file:///data/local/tmp/cache.bin",
        ),
    )
    checkEq(Backend.VULKAN, parsedEngine.backend)
    checkEq(4, parsedEngine.numThreads)
    checkEq(4096, parsedEngine.maxContextLen)
    checkEq(SpeculativeMode.ON, parsedEngine.speculativeMode)
    checkEq("/data/local/tmp/cache.bin", parsedEngine.vkCachePath)

    val specs = AegonWireCodec.parseImageSpecs(
        mapOf(
            "images" to listOf(
                mapOf("uri" to "content://media/1", "maxTokens" to 128),
                mapOf("rgb" to ByteArray(12), "width" to 2, "height" to 2, "stride" to 6, "maxTokens" to 64),
            ),
        ),
    )
    checkEq(2, specs.size)
    checkTrue(specs[0] is ImageSpec.UriSpec)
    checkTrue(specs[1] is ImageSpec.RgbSpec)

    checkEq(2, ImageDecoder.calculateInSampleSize(4000, 3000, ImageDecoder.MAX_LONG_SIDE))
    checkEq(1536 to 1152, ImageDecoder.scaledDimensions(4000, 3000, ImageDecoder.MAX_LONG_SIDE))
    val alphaPixels = intArrayOf(
        0xFF102030.toInt(),
        0x00000000,
        0x80000000.toInt(),
    )
    val rgb = ImageDecoder.argbPixelsToRgb(alphaPixels)
    checkEq(0x10, rgb[0].toInt() and 0xFF)
    checkEq(0x20, rgb[1].toInt() and 0xFF)
    checkEq(0x30, rgb[2].toInt() and 0xFF)
    checkEq(255, rgb[3].toInt() and 0xFF)
    checkEq(255, rgb[4].toInt() and 0xFF)
    checkEq(255, rgb[5].toInt() and 0xFF)
    checkEq(127, rgb[6].toInt() and 0xFF)
}

private fun testCancelRunningAndQueuedGeneration() {
    val sdk = FakeSdk()
    val genStarted = CountDownLatch(1)
    val releaseWait = CountDownLatch(1)
    sdk.generateBehavior = { session, _, _, _, cb ->
        genStarted.countDown()
        cb.onToken(10, "first")
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        while (!session.cancelled.get() && System.nanoTime() < deadline) {
            Thread.sleep(5)
        }
        releaseWait.countDown()
        session.cancelled.get()
    }

    val events = Collections.synchronizedList(ArrayList<Pair<String, Map<String, Any?>>>())
    val runtime = createTestRuntime(sdk = sdk, events = events)
    try {
        val engineId = callSync(runtime, AegonContract.METHOD_CREATE_ENGINE, emptyMap()) as String
        val modelId = callSync(runtime, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to engineId, "path" to "/m.aegon")) as String
        val sessionId = callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to modelId)) as String

        val genSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to sessionId, "requestId" to "req-1", "prompt" to "hi", "maxNewTokens" to 10),
            genSink,
        )
        checkTrue(genStarted.await(5, TimeUnit.SECONDS), "generation started")

        val wrongSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_CANCEL_GENERATION,
            mapOf("sessionId" to sessionId, "requestId" to "wrong-id"),
            wrongSink,
        )
        checkEq(false, wrongSink.awaitSuccess(), "wrong requestId returns false")
        checkEq(0, genSink.totalReplies, "still running after wrong requestId")

        val cancelSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_CANCEL_GENERATION,
            mapOf("sessionId" to sessionId, "requestId" to "req-1"),
            cancelSink,
        )
        checkEq(true, cancelSink.awaitSuccess(), "matching requestId returns true")

        val secondCancel = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_CANCEL_GENERATION,
            mapOf("sessionId" to sessionId, "requestId" to "req-1"),
            secondCancel,
        )
        checkEq(false, secondCancel.awaitSuccess(), "second cancel returns false")

        val genResult = genSink.awaitSuccess() as Map<*, *>
        checkEq(true, genResult["cancelled"], "running generate returns cancelled=true")
        checkEq(1, genResult["tokenCount"], "one token delivered before cancel")

        val blockerEntered = CountDownLatch(1)
        val releaseBlocker = CountDownLatch(1)
        val secondSessionId = callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to modelId)) as String
        sdk.generateBehavior = { _, prompt, _, _, cb ->
            if (prompt == "blocker") {
                blockerEntered.countDown()
                checkTrue(releaseBlocker.await(5, TimeUnit.SECONDS))
                false
            } else {
                cb.onToken(99, "should-not-run")
                false
            }
        }

        val blockerSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to secondSessionId, "requestId" to "block-req", "prompt" to "blocker", "maxNewTokens" to 1),
            blockerSink,
        )
        checkTrue(blockerEntered.await(5, TimeUnit.SECONDS), "blocker entered inference thread")

        val queuedSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to sessionId, "requestId" to "queued-req", "prompt" to "queued", "maxNewTokens" to 5),
            queuedSink,
        )

        val cancelQueuedSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_CANCEL_GENERATION,
            mapOf("sessionId" to sessionId, "requestId" to "queued-req"),
            cancelQueuedSink,
        )
        checkEq(true, cancelQueuedSink.awaitSuccess(), "cancel queued generation returns true")

        releaseBlocker.countDown()
        blockerSink.awaitSuccess()
        val queuedResult = queuedSink.awaitSuccess() as Map<*, *>
        checkEq(true, queuedResult["cancelled"], "queued generation returned cancelled=true")
        checkEq(0, queuedResult["tokenCount"], "queued generation emitted zero tokens")
    } finally {
        runtime.detach()
        checkTrue(runtime.awaitExecutorsTerminated(5000))
    }
}

private fun testNewGenerateReplacesPreviousAndNullCancel() {
    val sdk = FakeSdk()
    val firstStarted = CountDownLatch(1)
    sdk.generateBehavior = { session, prompt, _, _, cb ->
        if (prompt == "first") {
            firstStarted.countDown()
            cb.onToken(1, "a")
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
            while (!session.cancelled.get() && System.nanoTime() < deadline) {
                Thread.sleep(5)
            }
            session.cancelled.get()
        } else {
            cb.onToken(2, "b")
            cb.onToken(3, "c")
            false
        }
    }

    val events = Collections.synchronizedList(ArrayList<Pair<String, Map<String, Any?>>>())
    val runtime = createTestRuntime(sdk = sdk, events = events)
    try {
        val engineId = callSync(runtime, AegonContract.METHOD_CREATE_ENGINE, emptyMap()) as String
        val modelId = callSync(runtime, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to engineId, "path" to "/m.aegon")) as String
        val sessionId = callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to modelId)) as String

        val sink1 = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to sessionId, "requestId" to "r1", "prompt" to "first", "maxNewTokens" to 10),
            sink1,
        )
        checkTrue(firstStarted.await(5, TimeUnit.SECONDS))

        val sink2 = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to sessionId, "requestId" to "r2", "prompt" to "second", "maxNewTokens" to 10),
            sink2,
        )

        val res1 = sink1.awaitSuccess() as Map<*, *>
        val res2 = sink2.awaitSuccess() as Map<*, *>
        checkEq(true, res1["cancelled"], "first generate cancelled by replacement")
        checkEq(false, res2["cancelled"], "second generate completed normally")
        checkEq(2, res2["tokenCount"])

        val r2Events = events.filter { it.second["requestId"] == "r2" }
        checkEq(2, r2Events.size)
        checkEq("b", r2Events[0].second["piece"])
        checkEq(0, r2Events[0].second["index"])
        checkEq("c", r2Events[1].second["piece"])
        checkEq(1, r2Events[1].second["index"])

        val thirdStarted = CountDownLatch(1)
        sdk.generateBehavior = { session, _, _, _, _ ->
            thirdStarted.countDown()
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
            while (!session.cancelled.get() && System.nanoTime() < deadline) {
                Thread.sleep(5)
            }
            session.cancelled.get()
        }
        val sink3 = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to sessionId, "requestId" to "r3", "prompt" to "third", "maxNewTokens" to 10),
            sink3,
        )
        checkTrue(thirdStarted.await(5, TimeUnit.SECONDS))
        val wildcardCancel = callSync(
            runtime,
            AegonContract.METHOD_CANCEL_GENERATION,
            mapOf("sessionId" to sessionId),
        )
        checkEq(true, wildcardCancel, "null requestId cancels active generation")
        val res3 = sink3.awaitSuccess() as Map<*, *>
        checkEq(true, res3["cancelled"])
    } finally {
        runtime.detach()
        checkTrue(runtime.awaitExecutorsTerminated(5000))
    }
}

private fun testCloseCascadeOrderAndUnknownHandles() {
    val sdk = FakeSdk()
    val genRunning = CountDownLatch(1)
    sdk.generateBehavior = { session, _, _, _, _ ->
        genRunning.countDown()
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        while (!session.cancelled.get() && System.nanoTime() < deadline) {
            Thread.sleep(5)
        }
        session.cancelled.get()
    }

    val runtime = createTestRuntime(sdk = sdk)
    try {
        checkEq(null, callSync(runtime, AegonContract.METHOD_CLOSE_SESSION, mapOf("sessionId" to "unknown")))
        checkEq(null, callSync(runtime, AegonContract.METHOD_CLOSE_MODEL, mapOf("modelId" to "unknown")))
        checkEq(null, callSync(runtime, AegonContract.METHOD_CLOSE_ENGINE, mapOf("engineId" to "unknown")))

        val e1 = callSync(runtime, AegonContract.METHOD_CREATE_ENGINE, emptyMap()) as String
        val m1 = callSync(runtime, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to e1, "path" to "/m1.aegon")) as String
        val s1 = callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to m1)) as String
        val s2 = callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to m1)) as String

        val genSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to s1, "requestId" to "gen-close", "prompt" to "hi", "maxNewTokens" to 5),
            genSink,
        )
        checkTrue(genRunning.await(5, TimeUnit.SECONDS))

        checkEq(null, callSync(runtime, AegonContract.METHOD_CLOSE_MODEL, mapOf("modelId" to m1)))
        val genRes = genSink.awaitSuccess() as Map<*, *>
        checkEq(true, genRes["cancelled"], "closing model cancelled running generation first")

        checkEq(
            listOf("close:session:e1_m1_s1", "close:session:e1_m1_s2", "close:model:e1_m1"),
            sdk.lifecycleLog.toList(),
            "closeModel closes sessions before model",
        )

        val statsAfterClose = RecordingSink()
        runtime.handleCall(AegonContract.METHOD_GET_STATS, mapOf("sessionId" to s2), statsAfterClose)
        checkEq(AegonContract.ERROR_INVALID_ARG, statsAfterClose.awaitErrorCode())

        sdk.lifecycleLog.clear()
        val m2 = callSync(runtime, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to e1, "path" to "/m2.aegon")) as String
        val m3 = callSync(runtime, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to e1, "path" to "/m3.aegon")) as String
        callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to m2))
        callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to m3))

        checkEq(null, callSync(runtime, AegonContract.METHOD_CLOSE_ENGINE, mapOf("engineId" to e1)))
        checkEq(
            listOf(
                "close:session:e1_m2_s1",
                "close:session:e1_m3_s1",
                "close:model:e1_m2",
                "close:model:e1_m3",
                "close:engine:e1",
            ),
            sdk.lifecycleLog.toList(),
            "closeEngine closes sessions, then models, then engine",
        )
    } finally {
        runtime.detach()
        checkTrue(runtime.awaitExecutorsTerminated(5000))
    }
}

private fun testDetachWithInFlightWorkNoLeaksAndNoEventsAfterDetach() {
    val sdk = FakeSdk()
    val inCreateSession = CountDownLatch(1)
    val releaseCreateSession = CountDownLatch(1)
    val packStarted = CountDownLatch(1)
    val releasePack = CountDownLatch(1)
    val packCancelledObserved = AtomicBoolean(false)

    sdk.packBehavior = { _, _, _, _, cb ->
        packStarted.countDown()
        checkTrue(releasePack.await(5, TimeUnit.SECONDS))
        if (cb?.onProgress(0.5f, "packing") == true) {
            packCancelledObserved.set(true)
            throw AegonCancelledException("cancelled on detach")
        }
    }

    val events = Collections.synchronizedList(ArrayList<Pair<String, Map<String, Any?>>>())
    val runtime = createTestRuntime(sdk = sdk, events = events)

    val e1 = callSync(runtime, AegonContract.METHOD_CREATE_ENGINE, emptyMap()) as String
    val m1 = callSync(runtime, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to e1, "path" to "/m1.aegon")) as String
    callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to m1))

    val modelHandle = sdk.createdEngines[0].createdModels[0]
    modelHandle.onCreateSessionHook = {
        inCreateSession.countDown()
        checkTrue(releaseCreateSession.await(5, TimeUnit.SECONDS))
    }

    val inFlightSessionSink = RecordingSink()
    runtime.handleCall(
        AegonContract.METHOD_CREATE_SESSION,
        mapOf("modelId" to m1),
        inFlightSessionSink,
    )
    checkTrue(inCreateSession.await(5, TimeUnit.SECONDS), "in-flight createSession entered")

    val queuedEngineSink = RecordingSink()
    runtime.handleCall(AegonContract.METHOD_CREATE_ENGINE, emptyMap<String, Any?>(), queuedEngineSink)

    val packSink = RecordingSink()
    runtime.handleCall(
        AegonContract.METHOD_PACK_FILE,
        mapOf(
            "requestId" to "pack-detach",
            "inputPath" to "/tmp/in.gguf",
            "outputPath" to "/tmp/aegon-test-detach/out.aegon",
            "profile" to "q4",
        ),
        packSink,
    )
    checkTrue(packStarted.await(5, TimeUnit.SECONDS), "pack started")

    val eventsBeforeDetach = events.size
    val detachStartNs = System.nanoTime()
    runtime.detach()
    val detachMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - detachStartNs)
    checkTrue(detachMs < 500, "detach must not block main thread, took ${detachMs}ms")

    checkEq(1, inFlightSessionSink.totalReplies, "in-flight session answered once on detach")
    checkEq(1, queuedEngineSink.totalReplies, "queued engine answered once on detach")
    checkEq(1, packSink.totalReplies, "in-flight pack answered once on detach")

    releaseCreateSession.countDown()
    releasePack.countDown()
    checkTrue(runtime.awaitExecutorsTerminated(5000), "executors terminated cleanly")

    checkTrue(packCancelledObserved.get(), "pack observed cancellation on detach")
    checkEq(eventsBeforeDetach, events.size, "no events delivered after detach")
    checkEq(1, inFlightSessionSink.totalReplies, "in-flight session still answered only once")
    checkEq(1, queuedEngineSink.totalReplies, "queued engine still answered only once")
    checkEq(1, packSink.totalReplies, "pack still answered only once")

    checkEq(1, sdk.createdEngines.size, "queued createEngine never ran after detach")
    checkEq(2, modelHandle.createdSessions.size, "in-flight createSession handle was created")
    checkTrue(modelHandle.createdSessions[1].closed.get(), "in-flight session did not leak")

    checkEq(
        listOf(
            "close:session:e1_m1_s2",
            "close:session:e1_m1_s1",
            "close:model:e1_m1",
            "close:engine:e1",
        ),
        sdk.lifecycleLog.toList(),
        "detach closes in-flight session, existing sessions, models, then engines",
    )
}

private fun testReattachCreatesIndependentRuntime() {
    val sdk1 = FakeSdk()
    val rt1 = createTestRuntime(sdk = sdk1)
    val e1 = callSync(rt1, AegonContract.METHOD_CREATE_ENGINE, emptyMap()) as String
    callSync(rt1, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to e1, "path" to "/m1.aegon"))
    rt1.detach()
    checkTrue(rt1.awaitExecutorsTerminated(5000))

    val sdk2 = FakeSdk()
    val rt2 = createTestRuntime(sdk = sdk2)
    try {
        val e2 = callSync(rt2, AegonContract.METHOD_CREATE_ENGINE, emptyMap()) as String
        val m2 = callSync(rt2, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to e2, "path" to "/m2.aegon")) as String
        val s2 = callSync(rt2, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to m2)) as String
        val gen = callSync(
            rt2,
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to s2, "requestId" to "reattach-1", "prompt" to "hello", "maxNewTokens" to 2),
        ) as Map<*, *>
        checkEq(2, gen["tokenCount"])
        checkEq(false, gen["cancelled"])
    } finally {
        rt2.detach()
        checkTrue(rt2.awaitExecutorsTerminated(5000))
    }
}

private fun testPackingNotBlockedByInferenceAndCancelQueuedPack() {
    val sdk = FakeSdk()
    val inferenceBlocked = CountDownLatch(1)
    val releaseInference = CountDownLatch(1)
    sdk.generateBehavior = { _, _, _, _, _ ->
        inferenceBlocked.countDown()
        checkTrue(releaseInference.await(5, TimeUnit.SECONDS))
        false
    }

    val events = Collections.synchronizedList(ArrayList<Pair<String, Map<String, Any?>>>())
    val runtime = createTestRuntime(sdk = sdk, events = events)
    try {
        val e1 = callSync(runtime, AegonContract.METHOD_CREATE_ENGINE, emptyMap()) as String
        val m1 = callSync(runtime, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to e1, "path" to "/m.aegon")) as String
        val s1 = callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to m1)) as String

        val infSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to s1, "requestId" to "slow-inf", "prompt" to "slow", "maxNewTokens" to 1),
            infSink,
        )
        checkTrue(inferenceBlocked.await(5, TimeUnit.SECONDS), "inference thread blocked")

        val packSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_PACK_FILE,
            mapOf(
                "requestId" to "pack-1",
                "inputPath" to "/in.gguf",
                "outputPath" to "/tmp/aegon-pack-test/out.aegon",
                "profile" to "q3_m",
            ),
            packSink,
        )
        checkEq(null, packSink.awaitSuccess(3000), "pack finished while inference is still blocked")
        checkEq(0, infSink.totalReplies, "inference is still blocked")

        val packEvents = events.filter { it.first == AegonContract.EVENT_PACK_PROGRESS }
        checkEq(2, packEvents.size)
        checkEq("pack-1", packEvents[0].second["requestId"])
        checkEq(0.5, packEvents[0].second["fraction"])
        checkEq("quantizing", packEvents[0].second["stage"])

        val trimDuringInference = callSync(
            runtime,
            AegonContract.METHOD_TRIM_MEMORY,
            mapOf("level" to 80),
        )
        checkEq(2097152L, trimDuringInference, "trimMemory succeeds while inference is blocked")
        checkEq(listOf(AegonTrimLevel.COMPLETE), sdk.trimCalls.toList())
        checkEq(0, infSink.totalReplies, "inference is still blocked after trimMemory")

        releaseInference.countDown()
        infSink.awaitSuccess()

        val firstPackStarted = CountDownLatch(1)
        val releaseFirstPack = CountDownLatch(1)
        sdk.packBehavior = { _, _, _, _, cb ->
            firstPackStarted.countDown()
            checkTrue(releaseFirstPack.await(5, TimeUnit.SECONDS))
            if (cb?.onProgress(0.5f, "mid") == true) {
                throw AegonCancelledException("cancelled")
            }
        }
        val runningPackSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_PACK_FILE,
            mapOf(
                "requestId" to "pack-running",
                "inputPath" to "/in1.gguf",
                "outputPath" to "/tmp/aegon-pack-test/out1.aegon",
                "profile" to "q4",
            ),
            runningPackSink,
        )
        checkTrue(firstPackStarted.await(5, TimeUnit.SECONDS))

        val queuedPackSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_PACK_FILE,
            mapOf(
                "requestId" to "pack-queued",
                "inputPath" to "/in2.gguf",
                "outputPath" to "/tmp/aegon-pack-test/out2.aegon",
                "profile" to "q3_s",
            ),
            queuedPackSink,
        )

        checkEq(true, callSync(runtime, AegonContract.METHOD_CANCEL_PACK, mapOf("requestId" to "pack-queued")))
        checkEq(false, callSync(runtime, AegonContract.METHOD_CANCEL_PACK, mapOf("requestId" to "pack-queued")))
        checkEq(true, callSync(runtime, AegonContract.METHOD_CANCEL_PACK, mapOf("requestId" to "pack-running")))

        releaseFirstPack.countDown()
        checkEq(AegonContract.ERROR_CANCELLED, runningPackSink.awaitErrorCode(), "running pack fails with ERR_CANCELLED")
        checkEq(AegonContract.ERROR_CANCELLED, queuedPackSink.awaitErrorCode(), "queued pack fails with ERR_CANCELLED")
    } finally {
        runtime.detach()
        checkTrue(runtime.awaitExecutorsTerminated(5000))
    }
}

private fun testAllSessionModelMethodsAndWireStats() {
    val sdk = FakeSdk()
    val decodedUris = Collections.synchronizedList(ArrayList<String>())
    val runtime = createTestRuntime(
        sdk = sdk,
        uriDecoder = ImageUriDecoder { uri, maxTokens ->
            decodedUris.add(uri)
            AegonImage(rgb = ByteArray(12), width = 2, height = 2, stride = 0, maxTokens = maxTokens)
        },
    )
    try {
        val e1 = callSync(runtime, AegonContract.METHOD_CREATE_ENGINE, mapOf("backend" to "hexagon")) as String
        val fakeEngine = sdk.createdEngines[0]
        checkEq(
            8192,
            callSync(
                runtime,
                AegonContract.METHOD_MODEL_MAX_CONTEXT,
                mapOf("engineId" to e1, "modelPath" to "file:///models/m.aegon"),
            ),
        )
        checkEq("/models/m.aegon", fakeEngine.lastModelMaxContextPath)
        checkEq(null, callSync(runtime, AegonContract.METHOD_SET_MOE_TOP_K, mapOf("engineId" to e1, "topK" to 6)))
        checkEq(6, fakeEngine.lastMoeTopK)
        checkEq(2097152L, callSync(runtime, AegonContract.METHOD_TRIM_MEMORY, mapOf("level" to 40)))
        checkEq(listOf(AegonTrimLevel.BACKGROUND), sdk.trimCalls.toList())

        val badMoeTopKSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_SET_MOE_TOP_K,
            mapOf("engineId" to e1, "topK" to -1),
            badMoeTopKSink,
        )
        checkEq(AegonContract.ERROR_INVALID_ARG, badMoeTopKSink.awaitErrorCode())

        val badTrimSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_TRIM_MEMORY,
            mapOf("level" to 99),
            badTrimSink,
        )
        checkEq(AegonContract.ERROR_INVALID_ARG, badTrimSink.awaitErrorCode())

        val m1 = callSync(runtime, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to e1, "path" to "file:///models/m.aegon")) as String
        checkEq(true, callSync(runtime, AegonContract.METHOD_MODEL_HAS_VISION, mapOf("modelId" to m1)))

        val tokens = callSync(
            runtime,
            AegonContract.METHOD_TOKENIZE,
            mapOf("modelId" to m1, "text" to "AB", "addBos" to true),
        ) as IntArray
        checkEq(listOf(1, 65, 66), tokens.toList())

        val s1 = callSync(
            runtime,
            AegonContract.METHOD_CREATE_SESSION,
            mapOf("modelId" to m1, "temperature" to 0.7, "topP" to 0.9, "topK" to 40, "seed" to 99L, "speculativeMode" to "off"),
        ) as String

        checkEq(null, callSync(runtime, AegonContract.METHOD_RESET_SESSION, mapOf("sessionId" to s1)))
        checkEq(4096, callSync(runtime, AegonContract.METHOD_SESSION_MAX_CONTEXT, mapOf("sessionId" to s1)))
        val fakeSession = sdk.createdEngines[0].createdModels[0].createdSessions[0]

        checkEq(
            null,
            callSync(
                runtime,
                AegonContract.METHOD_SET_SAMPLING,
                mapOf("sessionId" to s1, "temperature" to 0.5),
            ),
        )
        checkEq(0.5f, fakeSession.lastSamplingTemperature)
        checkEq(0.95f, fakeSession.lastSamplingTopP)
        checkEq(40, fakeSession.lastSamplingTopK)
        checkEq(0L, fakeSession.lastSamplingSeed)

        checkEq(
            null,
            callSync(
                runtime,
                AegonContract.METHOD_SET_SAMPLING,
                mapOf(
                    "sessionId" to s1,
                    "temperature" to 0.8,
                    "topP" to 0.9,
                    "topK" to 25,
                    "seed" to 1234L,
                ),
            ),
        )
        checkEq(0.8f, fakeSession.lastSamplingTemperature)
        checkEq(0.9f, fakeSession.lastSamplingTopP)
        checkEq(25, fakeSession.lastSamplingTopK)
        checkEq(1234L, fakeSession.lastSamplingSeed)

        val badTempSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_SET_SAMPLING,
            mapOf("sessionId" to s1, "temperature" to -0.1),
            badTempSink,
        )
        checkEq(AegonContract.ERROR_INVALID_ARG, badTempSink.awaitErrorCode())

        val badTopPSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_SET_SAMPLING,
            mapOf("sessionId" to s1, "temperature" to 0.5, "topP" to 1.5),
            badTopPSink,
        )
        checkEq(AegonContract.ERROR_INVALID_ARG, badTopPSink.awaitErrorCode())

        val badTopKSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_SET_SAMPLING,
            mapOf("sessionId" to s1, "temperature" to 0.5, "topK" to -1),
            badTopKSink,
        )
        checkEq(AegonContract.ERROR_INVALID_ARG, badTopKSink.awaitErrorCode())

        checkEq(null, callSync(runtime, AegonContract.METHOD_SET_DRAFT_MODEL, mapOf("sessionId" to s1, "path" to "file:///draft")))
        checkEq("/draft", fakeSession.lastDraftPath)
        checkEq(null, callSync(runtime, AegonContract.METHOD_SET_DRAFT_MODEL, mapOf("sessionId" to s1, "path" to null)))
        checkEq(null, fakeSession.lastDraftPath)

        checkEq(null, callSync(runtime, AegonContract.METHOD_SET_LOOPS, mapOf("sessionId" to s1, "loops" to 2, "shareAttentionCache" to true)))
        val loopsMap = callSync(runtime, AegonContract.METHOD_GET_LOOPS, mapOf("sessionId" to s1)) as Map<*, *>
        checkEq(2, loopsMap["loops"])
        checkEq(4, loopsMap["maxLoops"])

        checkEq(null, callSync(runtime, AegonContract.METHOD_PREFILL, mapOf("sessionId" to s1, "tokens" to intArrayOf(1, 2, 3))))
        checkEq(listOf(1, 2, 3), fakeSession.lastPrefillTokens?.toList())

        val imagesArg = listOf(
            mapOf("uri" to "content://img/1", "maxTokens" to 128),
            mapOf("rgb" to ByteArray(12), "width" to 2, "height" to 2, "stride" to 0, "maxTokens" to 64),
        )
        checkEq(
            null,
            callSync(
                runtime,
                AegonContract.METHOD_PREFILL_MULTIMODAL,
                mapOf("sessionId" to s1, "prompt" to "describe", "images" to imagesArg),
            ),
        )
        checkEq(listOf("content://img/1"), decodedUris.toList())
        checkEq(2, fakeSession.lastPrefillMultimodalImages?.size)

        checkEq(42, callSync(runtime, AegonContract.METHOD_DECODE_STEP, mapOf("sessionId" to s1)))

        val mmGen = callSync(
            runtime,
            AegonContract.METHOD_GENERATE_MULTIMODAL,
            mapOf(
                "sessionId" to s1,
                "requestId" to "mm-1",
                "prompt" to "see",
                "images" to imagesArg,
                "maxNewTokens" to 2,
            ),
        ) as Map<*, *>
        checkEq(2, mmGen["tokenCount"])
        checkEq(false, mmGen["cancelled"])

        val stats = callSync(runtime, AegonContract.METHOD_GET_STATS, mapOf("sessionId" to s1)) as Map<*, *>
        checkEq("hexagon", stats["activeBackend"])
        checkEq(16, stats["prefillTokens"])
        checkEq(12.5, stats["prefillMs"])
        checkEq(32, stats["decodeTokens"])
        checkEq(100.0, stats["decodeMs"])
        checkEq(8388608L, stats["vtcmBytes"])

        val specStats = callSync(runtime, AegonContract.METHOD_GET_SPEC_STATS, mapOf("sessionId" to s1)) as Map<*, *>
        checkEq(2L, specStats["ngramRounds"])
        checkEq(6L, specStats["ngramDrafted"])
        checkEq(4L, specStats["ngramAccepted"])
        checkEq(3L, specStats["mtpRounds"])
        checkEq(9L, specStats["mtpDrafted"])
        checkEq(7L, specStats["mtpAccepted"])
        checkEq(5L, specStats["plainSteps"])
        checkEq(1.5, specStats["draftMs"])
        checkEq(2.5, specStats["verifyMs"])
        checkEq(3.5, specStats["plainMs"])

        val visionStats = callSync(runtime, AegonContract.METHOD_GET_VISION_STATS, mapOf("sessionId" to s1)) as Map<*, *>
        checkEq(2, visionStats["images"])
        checkEq(256, visionStats["imageTokens"])
        checkEq(45.0, visionStats["encodeMs"])
        checkEq(120.0, visionStats["loadMs"])
        checkEq("vulkan", visionStats["encoderBackend"])
    } finally {
        runtime.detach()
        checkTrue(runtime.awaitExecutorsTerminated(5000))
    }
}

private fun sampleSpecMap(drafter: Any? = null): Map<String, Any?> = mapOf(
    "id" to "custom-1",
    "name" to "Custom 1B",
    "family" to "qwen35",
    "repo" to "example/custom",
    "fileName" to "custom-1b.aegon",
    "url" to "https://example.com/custom-1b.aegon",
    "sizeBytes" to 2048L,
    "sha256" to "abc123",
    "quant" to "q4",
    "archId" to 2,
    "minRamGb" to 6,
    "defaultMaxCtx" to 4096,
    "hasVision" to true,
    "isMoE" to false,
    "vulkanOnly" to false,
    "supportsLoops" to true,
    "tier" to "S",
    "published" to false,
    "drafter" to drafter,
)

private fun testDownloadLifecycleAndCancelAndDetach() {
    val sdk = FakeSdk()
    val events = Collections.synchronizedList(ArrayList<Pair<String, Map<String, Any?>>>())
    val runtime = createTestRuntime(sdk = sdk, events = events)

    val rec = callSync(runtime, AegonContract.METHOD_RECOMMENDED_MODEL, emptyMap()) as Map<*, *>
    checkEq("test-model", rec["id"])
    checkEq("qwen35", rec["family"])
    checkEq(1024L, rec["sizeBytes"])
    checkEq(true, rec["hasVision"])
    val recDrafter = rec["drafter"] as Map<*, *>
    checkEq("qwen_mtp", recDrafter["kind"])
    val recFiles = recDrafter["files"] as List<*>
    checkEq(1, recFiles.size)

    val drafterMap = mapOf(
        "kind" to "qwen_mtp",
        "dirName" to "drafter",
        "files" to listOf(
            mapOf(
                "name" to "mtp.safetensors",
                "url" to "https://example.com/mtp.safetensors",
                "sizeBytes" to 512L,
                "sha256" to "def456",
            ),
        ),
    )

    val withDrafter = callSync(
        runtime,
        AegonContract.METHOD_DOWNLOAD_MODEL,
        mapOf(
            "requestId" to "dl-1",
            "spec" to sampleSpecMap(drafterMap),
            "includeDrafter" to true,
            "wifiOnly" to false,
            "modelDir" to "/custom/models",
        ),
    ) as Map<*, *>
    checkEq("/custom/models/custom-1b.aegon", withDrafter["modelPath"])
    checkEq("/custom/models/custom-1-drafter", withDrafter["drafterDir"])

    val dlEvents = events.filter { it.first == AegonContract.EVENT_DOWNLOAD_PROGRESS }
    checkEq(2, dlEvents.size)
    checkEq("downloading", dlEvents[0].second["phase"])
    checkEq("verifying", dlEvents[1].second["phase"])
    checkEq("dl-1", dlEvents[0].second["requestId"])

    val withoutDrafter = callSync(
        runtime,
        AegonContract.METHOD_DOWNLOAD_MODEL,
        mapOf(
            "requestId" to "dl-2",
            "spec" to sampleSpecMap(null),
            "includeDrafter" to false,
        ),
    ) as Map<*, *>
    checkEq("/files/aegon-models/custom-1b.aegon", withoutDrafter["modelPath"])
    checkEq(null, withoutDrafter["drafterDir"])

    sdk.isDownloadedResult = true
    sdk.deleteResult = true
    checkEq(
        true,
        callSync(
            runtime,
            AegonContract.METHOD_IS_MODEL_DOWNLOADED,
            mapOf("spec" to sampleSpecMap(), "includeDrafter" to false, "modelDir" to "/m"),
        ),
    )
    checkEq(false, sdk.lastIsDownloadedArgs?.second)
    checkEq("/m", sdk.lastIsDownloadedArgs?.third)
    checkEq(
        true,
        callSync(
            runtime,
            AegonContract.METHOD_DELETE_DOWNLOADED_MODEL,
            mapOf("spec" to sampleSpecMap(), "modelDir" to "/m"),
        ),
    )
    checkEq("/m", sdk.lastDeleteArgs?.second)

    val badCases = listOf(
        mapOf("requestId" to "bad-1", "spec" to "not-a-map"),
        mapOf("requestId" to "bad-2", "spec" to sampleSpecMap().minus("url")),
        mapOf("requestId" to "bad-3", "spec" to sampleSpecMap() + ("sizeBytes" to -1L)),
        mapOf("requestId" to "bad-4", "spec" to sampleSpecMap() + ("hasVision" to "yes")),
        mapOf("requestId" to "bad-5", "spec" to sampleSpecMap(drafter = "bad")),
        mapOf("requestId" to "bad-6", "spec" to sampleSpecMap(), "modelDir" to "  "),
    )
    for (badArgs in badCases) {
        val sink = RecordingSink()
        runtime.handleCall(AegonContract.METHOD_DOWNLOAD_MODEL, badArgs, sink)
        checkEq(AegonContract.ERROR_INVALID_ARG, sink.awaitErrorCode(), "bad case ${badArgs["requestId"]}")
    }

    val dlStarted = CountDownLatch(1)
    val releaseDl = CountDownLatch(1)
    sdk.downloadBehavior = { spec, _, _, _, control, onProgress ->
        dlStarted.countDown()
        checkTrue(releaseDl.await(5, TimeUnit.SECONDS))
        onProgress?.onProgress(
            AegonDownloadProgress(
                phase = AegonDownloadPhase.DOWNLOADING,
                fileName = spec.fileName,
                bytesDone = 100L,
                totalBytes = spec.sizeBytes,
            ),
        )
        if (control.isCancelled) {
            throw AegonCancelledException("cancelled")
        }
        AegonDownloadedModel(File("/x/${spec.fileName}"), null)
    }

    val runningSink = RecordingSink()
    runtime.handleCall(
        AegonContract.METHOD_DOWNLOAD_MODEL,
        mapOf("requestId" to "dl-run", "spec" to sampleSpecMap()),
        runningSink,
    )
    checkTrue(dlStarted.await(5, TimeUnit.SECONDS))

    val queuedSink = RecordingSink()
    runtime.handleCall(
        AegonContract.METHOD_DOWNLOAD_MODEL,
        mapOf("requestId" to "dl-queue", "spec" to sampleSpecMap()),
        queuedSink,
    )

    checkEq(false, callSync(runtime, AegonContract.METHOD_CANCEL_DOWNLOAD, mapOf("requestId" to "wrong")))
    checkEq(true, callSync(runtime, AegonContract.METHOD_CANCEL_DOWNLOAD, mapOf("requestId" to "dl-queue")))
    checkEq(false, callSync(runtime, AegonContract.METHOD_CANCEL_DOWNLOAD, mapOf("requestId" to "dl-queue")))
    checkEq(true, callSync(runtime, AegonContract.METHOD_CANCEL_DOWNLOAD, mapOf("requestId" to "dl-run")))

    releaseDl.countDown()
    checkEq(AegonContract.ERROR_CANCELLED, runningSink.awaitErrorCode())
    checkEq(AegonContract.ERROR_CANCELLED, queuedSink.awaitErrorCode())

    val detachStarted = CountDownLatch(1)
    val releaseDetach = CountDownLatch(1)
    val sawCancelOnDetach = AtomicBoolean(false)
    sdk.downloadBehavior = { spec, _, _, _, control, onProgress ->
        detachStarted.countDown()
        checkTrue(releaseDetach.await(5, TimeUnit.SECONDS))
        sawCancelOnDetach.set(control.isCancelled)
        onProgress?.onProgress(
            AegonDownloadProgress(
                phase = AegonDownloadPhase.DOWNLOADING,
                fileName = spec.fileName,
                bytesDone = 100L,
                totalBytes = spec.sizeBytes,
            ),
        )
        if (control.isCancelled) {
            throw AegonCancelledException("detached")
        }
        AegonDownloadedModel(File("/x/${spec.fileName}"), null)
    }

    val detachSink = RecordingSink()
    runtime.handleCall(
        AegonContract.METHOD_DOWNLOAD_MODEL,
        mapOf("requestId" to "dl-detach", "spec" to sampleSpecMap()),
        detachSink,
    )
    checkTrue(detachStarted.await(5, TimeUnit.SECONDS))

    val eventsBeforeDetach = events.size
    runtime.detach()
    checkEq(1, detachSink.totalReplies)
    checkEq(AegonContract.ERROR_CANCELLED, detachSink.awaitErrorCode())
    releaseDetach.countDown()
    checkTrue(runtime.awaitExecutorsTerminated(5000))
    checkTrue(sawCancelOnDetach.get(), "download control cancelled on detach")
    checkEq(eventsBeforeDetach, events.size, "no events after detach")
    checkEq(1, detachSink.totalReplies, "still answered once")
}

private fun testDownloadNotBlockedByInferenceOrPacking() {
    val sdk = FakeSdk()
    val infBlocked = CountDownLatch(1)
    val releaseInf = CountDownLatch(1)
    val packBlocked = CountDownLatch(1)
    val releasePack = CountDownLatch(1)
    sdk.generateBehavior = { _, _, _, _, _ ->
        infBlocked.countDown()
        checkTrue(releaseInf.await(5, TimeUnit.SECONDS))
        false
    }
    sdk.packBehavior = { _, _, _, _, _ ->
        packBlocked.countDown()
        checkTrue(releasePack.await(5, TimeUnit.SECONDS))
    }

    val runtime = createTestRuntime(sdk = sdk)
    try {
        val e1 = callSync(runtime, AegonContract.METHOD_CREATE_ENGINE, emptyMap()) as String
        val m1 = callSync(runtime, AegonContract.METHOD_LOAD_MODEL, mapOf("engineId" to e1, "path" to "/m.aegon")) as String
        val s1 = callSync(runtime, AegonContract.METHOD_CREATE_SESSION, mapOf("modelId" to m1)) as String

        val infSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_GENERATE,
            mapOf("sessionId" to s1, "requestId" to "inf-b", "prompt" to "slow", "maxNewTokens" to 1),
            infSink,
        )
        checkTrue(infBlocked.await(5, TimeUnit.SECONDS))

        val packSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_PACK_FILE,
            mapOf(
                "requestId" to "pack-b",
                "inputPath" to "/in.gguf",
                "outputPath" to "/tmp/aegon-dl-block/out.aegon",
            ),
            packSink,
        )
        checkTrue(packBlocked.await(5, TimeUnit.SECONDS))

        val dlRes = callSync(
            runtime,
            AegonContract.METHOD_DOWNLOAD_MODEL,
            mapOf("requestId" to "dl-free", "spec" to sampleSpecMap()),
        ) as Map<*, *>
        checkEq("/files/aegon-models/custom-1b.aegon", dlRes["modelPath"])
        checkEq(0, infSink.totalReplies)
        checkEq(0, packSink.totalReplies)

        releasePack.countDown()
        releaseInf.countDown()
        packSink.awaitSuccess()
        infSink.awaitSuccess()
    } finally {
        runtime.detach()
        checkTrue(runtime.awaitExecutorsTerminated(5000))
    }
}

private fun testConcurrentDownloadsAndPromptCancel() {
    val sdk = FakeSdk()
    val firstStarted = CountDownLatch(1)
    val releaseFirst = CountDownLatch(1)
    val waitStarted = CountDownLatch(1)
    val releaseWait = CountDownLatch(1)
    sdk.downloadBehavior = { spec, _, _, _, control, _ ->
        when (spec.id) {
            "dl-blocker" -> {
                firstStarted.countDown()
                checkTrue(releaseFirst.await(5, TimeUnit.SECONDS))
                if (control.isCancelled) {
                    throw AegonCancelledException("cancelled")
                }
                AegonDownloadedModel(File("/x/${spec.fileName}"), null)
            }
            "dl-waiter" -> {
                waitStarted.countDown()
                val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
                while (!control.isCancelled && System.nanoTime() < deadline) {
                    Thread.sleep(5)
                }
                releaseWait.countDown()
                if (control.isCancelled) {
                    throw AegonCancelledException("cancelled")
                }
                AegonDownloadedModel(File("/x/${spec.fileName}"), null)
            }
            else -> AegonDownloadedModel(File("/x/${spec.fileName}"), null)
        }
    }

    val runtime = createTestRuntime(sdk = sdk)
    try {
        val blockerSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_DOWNLOAD_MODEL,
            mapOf("requestId" to "dl-b", "spec" to sampleSpecMap() + ("id" to "dl-blocker")),
            blockerSink,
        )
        checkTrue(firstStarted.await(5, TimeUnit.SECONDS), "first download blocked")

        val fastRes = callSync(
            runtime,
            AegonContract.METHOD_DOWNLOAD_MODEL,
            mapOf("requestId" to "dl-fast", "spec" to sampleSpecMap() + ("id" to "dl-fast")),
        ) as Map<*, *>
        checkEq("/x/custom-1b.aegon", fastRes["modelPath"])
        checkEq(0, blockerSink.totalReplies, "first download is still blocked")

        val waiterSink = RecordingSink()
        runtime.handleCall(
            AegonContract.METHOD_DOWNLOAD_MODEL,
            mapOf("requestId" to "dl-w", "spec" to sampleSpecMap() + ("id" to "dl-waiter")),
            waiterSink,
        )
        checkTrue(waitStarted.await(5, TimeUnit.SECONDS), "waiting download started concurrently")
        checkEq(true, callSync(runtime, AegonContract.METHOD_CANCEL_DOWNLOAD, mapOf("requestId" to "dl-w")))
        checkEq(AegonContract.ERROR_CANCELLED, waiterSink.awaitErrorCode(3000), "waiting download cancelled promptly")
        checkEq(0, blockerSink.totalReplies, "first download is still blocked after cancelling second")

        releaseFirst.countDown()
        val blockerRes = blockerSink.awaitSuccess() as Map<*, *>
        checkEq("/x/custom-1b.aegon", blockerRes["modelPath"])
    } finally {
        releaseFirst.countDown()
        releaseWait.countDown()
        runtime.detach()
        checkTrue(runtime.awaitExecutorsTerminated(5000))
    }
}

fun main() {
    val tests = listOf(
        "onceResultConcurrentAndTrackerDetach" to ::testOnceResultConcurrentAndTrackerDetach,
        "errorMapping" to ::testErrorMapping,
        "argumentParsingAndImageHelpers" to ::testArgumentParsingAndImageHelpers,
        "cancelRunningAndQueuedGeneration" to ::testCancelRunningAndQueuedGeneration,
        "newGenerateReplacesPreviousAndNullCancel" to ::testNewGenerateReplacesPreviousAndNullCancel,
        "closeCascadeOrderAndUnknownHandles" to ::testCloseCascadeOrderAndUnknownHandles,
        "detachWithInFlightWorkNoLeaksAndNoEventsAfterDetach" to ::testDetachWithInFlightWorkNoLeaksAndNoEventsAfterDetach,
        "reattachCreatesIndependentRuntime" to ::testReattachCreatesIndependentRuntime,
        "packingNotBlockedByInferenceAndCancelQueuedPack" to ::testPackingNotBlockedByInferenceAndCancelQueuedPack,
        "allSessionModelMethodsAndWireStats" to ::testAllSessionModelMethodsAndWireStats,
        "downloadLifecycleAndCancelAndDetach" to ::testDownloadLifecycleAndCancelAndDetach,
        "downloadNotBlockedByInferenceOrPacking" to ::testDownloadNotBlockedByInferenceOrPacking,
        "concurrentDownloadsAndPromptCancel" to ::testConcurrentDownloadsAndPromptCancel,
    )
    for ((name, fn) in tests) {
        fn()
        println("PASS: $name")
    }
    println("Kotlin unit tests: ${tests.size} passed, 0 failed")
}
