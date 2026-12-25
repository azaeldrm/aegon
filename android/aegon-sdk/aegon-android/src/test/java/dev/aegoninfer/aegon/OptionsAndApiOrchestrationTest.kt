package dev.aegoninfer.aegon

import android.content.pm.ApplicationInfo
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class OptionsAndApiOrchestrationTest {
    @Test
    fun engineOptionsValidation() {
        val defaults = AegonEngineOptions()
        assertEquals(Backend.AUTO, defaults.backend)
        assertEquals(0, defaults.numThreads)
        assertEquals(0, defaults.maxContextLen)
        assertEquals(SpeculativeMode.DEFAULT, defaults.speculativeMode)
        assertNull(defaults.vkCachePath)

        val custom = AegonEngineOptions(
            backend = Backend.HEXAGON,
            numThreads = 4,
            maxContextLen = 4096,
            speculativeMode = SpeculativeMode.OFF,
            vkCachePath = "/tmp/custom-cache.bin",
        )
        assertEquals(Backend.HEXAGON, custom.backend)
        assertEquals(4, custom.numThreads)
        assertEquals(4096, custom.maxContextLen)
        assertEquals(SpeculativeMode.OFF, custom.speculativeMode)
        assertEquals("/tmp/custom-cache.bin", custom.vkCachePath)
    }

    @Test(expected = IllegalArgumentException::class)
    fun engineOptionsRejectsNegativeThreads() {
        AegonEngineOptions(numThreads = -1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun engineOptionsRejectsNegativeMaxContextLen() {
        AegonEngineOptions(maxContextLen = -1)
    }

    @Test
    fun sessionOptionsValidation() {
        val defaults = AegonSessionOptions()
        assertEquals(0, defaults.maxContextLen)
        assertEquals(0.0f, defaults.temperature, 0f)
        assertEquals(0.95f, defaults.topP, 0f)
        assertEquals(64, defaults.topK)
        assertEquals(0L, defaults.seed)
        assertEquals(SpeculativeMode.DEFAULT, defaults.speculativeMode)

        val custom = AegonSessionOptions(
            maxContextLen = 8192,
            temperature = 0.7f,
            topP = 1.0f,
            topK = 0,
            seed = 12345L,
            speculativeMode = SpeculativeMode.ON,
        )
        assertEquals(8192, custom.maxContextLen)
        assertEquals(SpeculativeMode.ON, custom.speculativeMode)
    }

    @Test(expected = IllegalArgumentException::class)
    fun sessionOptionsRejectsNegativeContext() {
        AegonSessionOptions(maxContextLen = -1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun sessionOptionsRejectsNaNTemperature() {
        AegonSessionOptions(temperature = Float.NaN)
    }

    @Test(expected = IllegalArgumentException::class)
    fun sessionOptionsRejectsOutOfRangeTopP() {
        AegonSessionOptions(topP = 1.05f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun sessionOptionsRejectsNegativeTopK() {
        AegonSessionOptions(topK = -2)
    }

    @Test
    fun imageValidationAndArgbConversion() {
        assertEquals("<__aegon_image__>", AEGON_IMAGE_MARKER)
        assertEquals(AEGON_IMAGE_MARKER, AegonImage.MARKER)

        val img = AegonImage.fromArgbPixels(
            argb = intArrayOf(0xFFFF0000.toInt(), 0xFF00FF00.toInt()),
            width = 2,
            height = 1,
            maxTokens = 256,
        )
        assertEquals(2, img.width)
        assertEquals(1, img.height)
        assertEquals(0, img.stride)
        assertEquals(256, img.maxTokens)
        assertArrayEquals(
            byteArrayOf(0xFF.toByte(), 0x00, 0x00, 0x00, 0xFF.toByte(), 0x00),
            img.rgb,
        )

        val strided = AegonImage(rgb = ByteArray(14), width = 2, height = 2, stride = 8)
        assertEquals(8, strided.stride)
        assertEquals(strided, AegonImage(rgb = ByteArray(14), width = 2, height = 2, stride = 8))
    }

    @Test(expected = IllegalArgumentException::class)
    fun imageRejectsUndersizedBuffer() {
        AegonImage(rgb = ByteArray(5), width = 2, height = 1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun imageRejectsStrideSmallerThanRow() {
        AegonImage(rgb = ByteArray(16), width = 2, height = 2, stride = 4)
    }

    @Test
    fun extractNativeLibsFlagCheckWarnsOnlyWhenDisabled() {
        val flag = ApplicationInfo.FLAG_EXTRACT_NATIVE_LIBS
        assertTrue(AegonEngine.isExtractNativeLibsEnabled(flag))
        assertTrue(AegonEngine.isExtractNativeLibsEnabled(flag or ApplicationInfo.FLAG_DEBUGGABLE))
        assertFalse(AegonEngine.isExtractNativeLibsEnabled(0))
        assertFalse(AegonEngine.isExtractNativeLibsEnabled(ApplicationInfo.FLAG_DEBUGGABLE))

        val warningsWhenEnabled = mutableListOf<String>()
        AegonEngine.warnIfExtractNativeLibsDisabled(flag) { warningsWhenEnabled += it }
        assertTrue(warningsWhenEnabled.isEmpty())

        val warningsWhenDisabled = mutableListOf<String>()
        AegonEngine.warnIfExtractNativeLibsDisabled(ApplicationInfo.FLAG_DEBUGGABLE) {
            warningsWhenDisabled += it
        }
        assertEquals(1, warningsWhenDisabled.size)
        assertTrue(
            warningsWhenDisabled.single().contains("packaging { jniLibs { useLegacyPackaging = true } }"),
        )
    }

    @Test
    fun fullEngineModelSessionAndPackerLifecycleWithFakeBridge() {
        val fake = FakeNativeBridge()
        val dspDir = File("/tmp/fake-aegon-dsp")
        val cacheDir = File("/tmp/fake-aegon-cache")

        val engine = AegonEngine.createInternal(
            options = AegonEngineOptions(
                backend = Backend.HEXAGON,
                numThreads = 4,
                maxContextLen = 4096,
                speculativeMode = SpeculativeMode.OFF,
            ),
            dspDir = dspDir,
            cacheDir = cacheDir,
            native = fake,
        )

        assertEquals(Backend.HEXAGON.nativeCode, fake.lastBackend)
        assertEquals(4, fake.lastNumThreads)
        assertEquals(dspDir.absolutePath, fake.lastDspLibDir)
        assertEquals(
            File(cacheDir, "aegon_vk_pipeline_cache.bin").absolutePath,
            fake.lastVkCachePath,
        )
        assertEquals(4096, fake.lastEngineMaxContextLen)
        assertEquals(SpeculativeMode.OFF.nativeCode, fake.lastEngineSpeculativeMode)

        assertEquals(8192, engine.modelMaxContext("/data/local/tmp/gemma4.aegon"))
        assertEquals("/data/local/tmp/gemma4.aegon", fake.lastModelMaxContextPath)
        assertEquals(8192, engine.modelMaxContext(File("/data/local/tmp/gemma4.aegon")))
        engine.setMoeTopK(4)
        assertEquals(4, fake.lastMoeTopK)
        engine.setMoeTopK(0)
        assertEquals(0, fake.lastMoeTopK)

        val model = engine.loadModel("/data/local/tmp/gemma4.aegon")
        assertTrue(model.hasVision)
        assertArrayEquals(intArrayOf(1, 2, 3), model.tokenize("hi", addBos = true))

        val session = model.createSession(
            AegonSessionOptions(
                maxContextLen = 4096,
                temperature = 0.2f,
                speculativeMode = SpeculativeMode.ON,
            ),
        )
        assertEquals(SpeculativeMode.ON.nativeCode, fake.lastSessionSpeculativeMode)
        assertEquals(4096, session.maxContext())
        session.setSampling(temperature = 0.6f)
        assertEquals(0.6f, fake.lastSamplingTemperature, 0f)
        assertEquals(0.95f, fake.lastSamplingTopP, 0f)
        assertEquals(40, fake.lastSamplingTopK)
        assertEquals(0L, fake.lastSamplingSeed)
        session.setSampling(temperature = 0.8f, topP = 0.9f, topK = 64, seed = 77L)
        assertEquals(0.8f, fake.lastSamplingTemperature, 0f)
        assertEquals(0.9f, fake.lastSamplingTopP, 0f)
        assertEquals(64, fake.lastSamplingTopK)
        assertEquals(77L, fake.lastSamplingSeed)

        assertEquals(1024L, AegonEngine.trimMemoryInternal(AegonTrimLevel.BACKGROUND, fake))
        assertEquals(AegonTrimLevel.BACKGROUND.nativeCode, fake.lastTrimLevel)
        session.setDraftModel("/data/local/tmp/draft")
        assertEquals("/data/local/tmp/draft", fake.lastDraftDir)
        session.setDraftModel("")
        assertNull(fake.lastDraftDir)

        assertEquals(AegonLoops(loops = 2, maxLoops = 4), session.getLoops())
        session.setLoops(3, shareAttentionCache = true)
        assertEquals(3, fake.lastLoops)
        assertEquals(true, fake.lastShareAttentionCache)
        assertEquals(AegonLoops(loops = 3, maxLoops = 4), session.getLoops())

        session.prefill(intArrayOf(1, 2))
        assertEquals(42, session.decodeStep())

        val emojiBytes = "🔥".toByteArray(Charsets.UTF_8)
        fake.scriptedTokens = listOf(
            10 to emojiBytes.copyOfRange(0, 2),
            11 to emojiBytes.copyOfRange(2, 4),
            12 to "!".toByteArray(Charsets.UTF_8),
        )
        val pieces = mutableListOf<String>()
        val stopped = session.generate("prompt", maxNewTokens = 16) { _, piece ->
            pieces += piece
            false
        }
        assertFalse(stopped)
        assertEquals(listOf("🔥", "!"), pieces)

        val earlyPieces = mutableListOf<String>()
        val earlyStopped = session.generate("prompt", maxNewTokens = 16) { _, piece ->
            earlyPieces += piece
            true
        }
        assertTrue(earlyStopped)
        assertEquals(listOf("🔥"), earlyPieces)

        val image = AegonImage(rgb = ByteArray(12), width = 2, height = 2)
        session.prefillMultimodal("Describe $AEGON_IMAGE_MARKER", listOf(image))
        assertEquals(1, fake.lastMultimodalImageCount)

        val mmPieces = mutableListOf<String>()
        session.generateWithImages("Describe $AEGON_IMAGE_MARKER", listOf(image), 8) { _, piece ->
            mmPieces += piece
            false
        }
        assertEquals(listOf("🔥", "!"), mmPieces)

        assertEquals(Backend.HEXAGON, session.getStats().activeBackend)
        assertEquals(5L, session.getSpecStats().mtpAccepted)
        assertEquals(1, session.getVisionStats().images)

        session.reset()
        assertEquals(1, fake.resetCount)

        session.close()
        session.close()
        assertTrue(session.isClosed)
        assertEquals(1, fake.destroyedSessions)

        model.close()
        model.close()
        assertTrue(model.isClosed)
        assertEquals(1, fake.freedModels)

        engine.close()
        engine.close()
        assertTrue(engine.isClosed)
        assertEquals(1, fake.destroyedEngines)

        AegonPacker.packFileInternal(fake, "/in.gguf", "/out.aegon", AegonPackProfile.Q3_M, null, null)
        assertEquals("pack", fake.lastPackKind)
        AegonPacker.packFileInternal(fake, "/in.gguf", "/out.aegon", AegonPackProfile.Q4, "/mmproj.gguf", null)
        assertEquals("packWithVision:/mmproj.gguf", fake.lastPackKind)
    }

    @Test
    fun closeDefersNativeDestroyUntilInFlightGenerateCompletes() {
        val fake = FakeNativeBridge()
        val enteredGenerate = CountDownLatch(1)
        val releaseGenerate = CountDownLatch(1)
        val destroyedDuringGenerate = AtomicBoolean(false)
        val cancelledDuringGenerate = AtomicBoolean(false)
        val workerFailure = AtomicReference<Throwable?>(null)

        fake.onGenerate = { ptr, _ ->
            enteredGenerate.countDown()
            assertTrue(releaseGenerate.await(5, TimeUnit.SECONDS))
            destroyedDuringGenerate.set(fake.destroyedSessionCount.get() > 0)
            cancelledDuringGenerate.set(fake.cancelledSessionCount.get() > 0)
            assertFalse("Native handle must stay live while generate() is in flight", fake.isSessionDestroyed(ptr))
            true
        }

        val session = AegonSession(sessionPtr = 300L, options = AegonSessionOptions(), native = fake)
        val worker = Thread {
            try {
                val stopped = session.generate("hello", maxNewTokens = 16) { _, _ -> false }
                assertTrue(stopped)
            } catch (t: Throwable) {
                workerFailure.set(t)
            }
        }
        worker.start()
        assertTrue(enteredGenerate.await(5, TimeUnit.SECONDS))

        session.close()
        session.close()
        assertTrue(session.isClosed)
        assertEquals(1, fake.cancelledSessionCount.get())
        assertEquals(0, fake.destroyedSessionCount.get())

        try {
            session.decodeStep()
            fail("Expected IllegalStateException after close()")
        } catch (_: IllegalStateException) {
        }

        releaseGenerate.countDown()
        worker.join(5_000)
        assertFalse(worker.isAlive)
        workerFailure.get()?.let { throw it }

        assertFalse(destroyedDuringGenerate.get())
        assertTrue(cancelledDuringGenerate.get())
        assertEquals(1, fake.destroyedSessionCount.get())
    }

    @Test
    fun closeDefersNativeDestroyUntilInFlightPrefillCompletes() {
        val fake = FakeNativeBridge()
        val enteredPrefill = CountDownLatch(1)
        val releasePrefill = CountDownLatch(1)
        val workerFailure = AtomicReference<Throwable?>(null)

        fake.onPrefill = { ptr ->
            enteredPrefill.countDown()
            assertTrue(releasePrefill.await(5, TimeUnit.SECONDS))
            assertFalse("Native handle must stay live while prefill() is in flight", fake.isSessionDestroyed(ptr))
        }

        val session = AegonSession(sessionPtr = 301L, options = AegonSessionOptions(), native = fake)
        val worker = Thread {
            try {
                session.prefill(intArrayOf(1, 2, 3))
            } catch (t: Throwable) {
                workerFailure.set(t)
            }
        }
        worker.start()
        assertTrue(enteredPrefill.await(5, TimeUnit.SECONDS))

        session.close()
        assertTrue(session.isClosed)
        assertEquals(0, fake.destroyedSessionCount.get())

        releasePrefill.countDown()
        worker.join(5_000)
        assertFalse(worker.isAlive)
        workerFailure.get()?.let { throw it }
        assertEquals(1, fake.destroyedSessionCount.get())
    }

    @Test
    fun sdkExposesNoEnvMutatorsAndForwardsExplicitVkCachePathOverride() {
        val nativeMethodNames = AegonNative::class.java.declaredMethods.map { it.name }
        assertTrue(nativeMethodNames.none { it.contains("SetEnv", ignoreCase = true) })
        val bridgeMethodNames = AegonNativeBridge::class.java.declaredMethods.map { it.name }
        assertTrue(bridgeMethodNames.none { it.contains("setEnv", ignoreCase = true) })

        val fake = FakeNativeBridge()
        val engine = AegonEngine.createInternal(
            options = AegonEngineOptions(
                backend = Backend.VULKAN,
                vkCachePath = "/custom/vk_cache.bin",
            ),
            dspDir = null,
            cacheDir = File("/tmp/ignored-cache"),
            native = fake,
        )
        assertEquals("/custom/vk_cache.bin", fake.lastVkCachePath)
        assertNull(fake.lastDspLibDir)
        assertEquals(0, fake.lastEngineMaxContextLen)
        assertEquals(SpeculativeMode.DEFAULT.nativeCode, fake.lastEngineSpeculativeMode)
        engine.close()
    }

    @Test
    fun newEngineAndSessionValidationAndClosedGuards() {
        val fake = FakeNativeBridge()
        val engine = AegonEngine.createInternal(
            options = AegonEngineOptions(),
            dspDir = null,
            cacheDir = null,
            native = fake,
        )

        try {
            engine.modelMaxContext("   ")
            fail("Expected IllegalArgumentException for blank modelPath")
        } catch (_: IllegalArgumentException) {
        }

        try {
            engine.setMoeTopK(-1)
            fail("Expected IllegalArgumentException for negative topK")
        } catch (_: IllegalArgumentException) {
        }

        val session = AegonSession(sessionPtr = 305L, options = AegonSessionOptions(), native = fake)

        for (badTemp in floatArrayOf(-0.1f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            try {
                session.setSampling(temperature = badTemp)
                fail("Expected IllegalArgumentException for temperature=$badTemp")
            } catch (_: IllegalArgumentException) {
            }
        }

        for (badTopP in floatArrayOf(-0.01f, 1.01f, Float.NaN, Float.POSITIVE_INFINITY)) {
            try {
                session.setSampling(temperature = 0.5f, topP = badTopP)
                fail("Expected IllegalArgumentException for topP=$badTopP")
            } catch (_: IllegalArgumentException) {
            }
        }

        try {
            session.setSampling(temperature = 0.5f, topK = -1)
            fail("Expected IllegalArgumentException for negative topK")
        } catch (_: IllegalArgumentException) {
        }

        session.close()
        try {
            session.maxContext()
            fail("Expected IllegalStateException on closed session maxContext()")
        } catch (_: IllegalStateException) {
        }
        try {
            session.setSampling(temperature = 0.5f)
            fail("Expected IllegalStateException on closed session setSampling()")
        } catch (_: IllegalStateException) {
        }

        engine.close()
        try {
            engine.modelMaxContext("/data/local/tmp/model.aegon")
            fail("Expected IllegalStateException on closed engine modelMaxContext()")
        } catch (_: IllegalStateException) {
        }
        try {
            engine.setMoeTopK(2)
            fail("Expected IllegalStateException on closed engine setMoeTopK()")
        } catch (_: IllegalStateException) {
        }

        for (level in AegonTrimLevel.entries) {
            assertEquals(1024L, AegonEngine.trimMemoryInternal(level, fake))
            assertEquals(level.nativeCode, fake.lastTrimLevel)
        }
    }

    private class FakeNativeBridge : AegonNativeBridge {
        var lastBackend: Int = -1
        var lastNumThreads: Int = -1
        var lastDspLibDir: String? = null
        var lastVkCachePath: String? = null
        var lastEngineMaxContextLen: Int = -1
        var lastEngineSpeculativeMode: Int = -1
        var lastModelMaxContextPath: String? = null
        var lastMoeTopK: Int = -1
        var lastTrimLevel: Int = -1
        var lastSessionSpeculativeMode: Int = -1
        var lastSamplingTemperature: Float = -1f
        var lastSamplingTopP: Float = -1f
        var lastSamplingTopK: Int = -1
        var lastSamplingSeed: Long = -1L
        var lastDraftDir: String? = "unset"
        var lastLoops: Int = 2
        var lastMaxLoops: Int = 4
        var lastShareAttentionCache: Boolean = false
        var lastMultimodalImageCount: Int = -1
        var lastPackKind: String = ""
        var resetCount: Int = 0
        val destroyedSessionCount = AtomicInteger(0)
        val cancelledSessionCount = AtomicInteger(0)
        val destroyedSessions: Int
            get() = destroyedSessionCount.get()
        private val destroyedSessionPtrs = java.util.concurrent.ConcurrentHashMap.newKeySet<Long>()
        var freedModels: Int = 0
        var destroyedEngines: Int = 0
        var scriptedTokens: List<Pair<Int, ByteArray>> = emptyList()
        var onGenerate: ((Long, RawTokenCallback?) -> Boolean)? = null
        var onPrefill: ((Long) -> Unit)? = null

        fun isSessionDestroyed(ptr: Long): Boolean = destroyedSessionPtrs.contains(ptr)

        override fun getLastError(): String = ""

        override fun trimMemory(level: Int): Long {
            lastTrimLevel = level
            return 1024L
        }

        override fun createEngine(
            backend: Int,
            numThreads: Int,
            dspLibDir: String?,
            vkCachePath: String?,
            maxContextLen: Int,
            speculativeMode: Int,
        ): Long {
            lastBackend = backend
            lastNumThreads = numThreads
            lastDspLibDir = dspLibDir
            lastVkCachePath = vkCachePath
            lastEngineMaxContextLen = maxContextLen
            lastEngineSpeculativeMode = speculativeMode
            return 100L
        }

        override fun destroyEngine(enginePtr: Long) {
            destroyedEngines += 1
        }

        override fun modelMaxContext(enginePtr: Long, modelPath: String): Int {
            lastModelMaxContextPath = modelPath
            return 8192
        }

        override fun setMoeTopK(enginePtr: Long, topK: Int) {
            lastMoeTopK = topK
        }

        override fun loadModel(enginePtr: Long, modelPath: String): Long = 200L

        override fun freeModel(modelPtr: Long) {
            freedModels += 1
        }

        override fun modelHasVision(modelPtr: Long): Boolean = true

        override fun createSession(
            modelPtr: Long,
            maxContextLen: Int,
            temperature: Float,
            topP: Float,
            topK: Int,
            seed: Long,
            speculativeMode: Int,
        ): Long {
            lastSessionSpeculativeMode = speculativeMode
            return 300L
        }

        override fun resetSession(sessionPtr: Long) {
            resetCount += 1
        }

        override fun destroySession(sessionPtr: Long) {
            destroyedSessionPtrs.add(sessionPtr)
            destroyedSessionCount.incrementAndGet()
        }

        override fun sessionMaxContext(sessionPtr: Long): Int = 4096

        override fun setSampling(
            sessionPtr: Long,
            temperature: Float,
            topP: Float,
            topK: Int,
            seed: Long,
        ) {
            lastSamplingTemperature = temperature
            lastSamplingTopP = topP
            lastSamplingTopK = topK
            lastSamplingSeed = seed
        }

        override fun setDraftModel(sessionPtr: Long, draftDir: String?) {
            lastDraftDir = draftDir
        }

        override fun setLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean) {
            lastLoops = loops
            lastShareAttentionCache = shareAttentionCache
        }

        override fun getLoops(sessionPtr: Long): IntArray = intArrayOf(lastLoops, lastMaxLoops)

        override fun tokenize(modelPtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray =
            intArrayOf(1, 2, 3)

        override fun prefill(sessionPtr: Long, tokens: IntArray) {
            onPrefill?.invoke(sessionPtr)
        }

        override fun prefillMultimodal(
            sessionPtr: Long,
            promptUtf8: ByteArray,
            imagesRgb: Array<ByteArray>,
            widths: IntArray,
            heights: IntArray,
            strides: IntArray,
            maxTokensPerImage: IntArray,
        ) {
            lastMultimodalImageCount = imagesRgb.size
        }

        override fun decodeStep(sessionPtr: Long): Int = 42

        override fun generate(
            sessionPtr: Long,
            promptUtf8: ByteArray,
            maxNewTokens: Int,
            callback: RawTokenCallback?,
        ): Boolean {
            onGenerate?.let { return it(sessionPtr, callback) }
            if (callback == null) return false
            for ((id, bytes) in scriptedTokens) {
                if (callback.onTokenBytes(id, bytes)) {
                    return true
                }
            }
            return false
        }

        override fun generateMultimodal(
            sessionPtr: Long,
            promptUtf8: ByteArray,
            imagesRgb: Array<ByteArray>,
            widths: IntArray,
            heights: IntArray,
            strides: IntArray,
            maxTokensPerImage: IntArray,
            maxNewTokens: Int,
            callback: RawTokenCallback?,
        ): Boolean {
            lastMultimodalImageCount = imagesRgb.size
            return generate(sessionPtr, promptUtf8, maxNewTokens, callback)
        }

        override fun cancelGeneration(sessionPtr: Long) {
            cancelledSessionCount.incrementAndGet()
        }

        override fun getStats(sessionPtr: Long): NativeStats =
            NativeStats(Backend.HEXAGON.nativeCode, 16, 10.0, 32, 400.0, 4_000_000L)

        override fun getSpecStats(sessionPtr: Long): NativeSpecStats =
            NativeSpecStats(1, 2, 1, 3, 9, 5, 4, 10.0, 20.0, 30.0)

        override fun getVisionStats(sessionPtr: Long): NativeVisionStats =
            NativeVisionStats(1, 256, 55.0, 12.0, Backend.VULKAN.nativeCode)

        override fun packFile(
            inputPath: String,
            outputPath: String,
            profile: Int,
            callback: AegonPackProgressCallback?,
        ) {
            lastPackKind = "pack"
        }

        override fun packFileWithVision(
            inputPath: String,
            visionPath: String?,
            outputPath: String,
            profile: Int,
            callback: AegonPackProgressCallback?,
        ) {
            lastPackKind = "packWithVision:$visionPath"
        }
    }
}
