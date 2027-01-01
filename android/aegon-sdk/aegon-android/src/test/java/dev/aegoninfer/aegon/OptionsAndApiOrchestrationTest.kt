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
    fun optionsDefaultsAndValidation() {
        val defaults = AegonOptions()
        assertEquals(Route.AUTO, defaults.route)
        assertEquals(0, defaults.threads)
        assertTrue(defaults.lowPriority)
        assertEquals(2000, defaults.npuWaitMs)
        assertEquals(emptySet<Route>(), defaults.skipRoutes)
        assertNull(defaults.dspLibDir)
        assertNull(defaults.vkCachePath)
        assertEquals(0, defaults.maxContextLen)
        assertEquals(SpeculativeMode.DEFAULT, defaults.speculativeMode)
        assertEquals(0, defaults.moeTopK)

        val custom = AegonOptions(
            route = Route.NPU,
            threads = 4,
            lowPriority = false,
            npuWaitMs = 500,
            skipRoutes = setOf(Route.GPU),
            dspLibDir = "/tmp/dsp",
            vkCachePath = "/tmp/custom-cache.bin",
            maxContextLen = 4096,
            speculativeMode = SpeculativeMode.OFF,
            moeTopK = 2,
        )
        assertEquals(Route.NPU, custom.route)
        assertEquals(4, custom.threads)
        assertFalse(custom.lowPriority)
        assertEquals(500, custom.npuWaitMs)
        assertEquals(setOf(Route.GPU), custom.skipRoutes)
        assertEquals("/tmp/dsp", custom.dspLibDir)
        assertEquals("/tmp/custom-cache.bin", custom.vkCachePath)
        assertEquals(4096, custom.maxContextLen)
        assertEquals(SpeculativeMode.OFF, custom.speculativeMode)
        assertEquals(2, custom.moeTopK)

        val genDefaults = GenerateOptions()
        assertTrue(genDefaults.job >= 1L)
        assertTrue(genDefaults.job < (1L shl 53))
        assertEquals(256, genDefaults.maxNewTokens)
        assertEquals(0, genDefaults.maxContextLen)
        assertEquals(0.0f, genDefaults.temperature, 0f)
        assertEquals(0.95f, genDefaults.topP, 0f)
        assertEquals(64, genDefaults.topK)
        assertEquals(0L, genDefaults.seed)
        assertEquals(SpeculativeMode.DEFAULT, genDefaults.speculativeMode)
        assertTrue(genDefaults.images.isEmpty())
    }

    @Test
    fun skipRoutesMaskEncodingForwardingAndInvalidUseRejection() {
        assertEquals(0, validateAndEncodeSkipRoutes(emptySet()))
        assertEquals(2, validateAndEncodeSkipRoutes(setOf(Route.NPU)))
        assertEquals(4, validateAndEncodeSkipRoutes(setOf(Route.GPU)))
        assertEquals(8, validateAndEncodeSkipRoutes(setOf(Route.CPU)))
        assertEquals(6, validateAndEncodeSkipRoutes(setOf(Route.NPU, Route.GPU)))
        assertEquals(10, validateAndEncodeSkipRoutes(setOf(Route.NPU, Route.CPU)))
        assertEquals(12, validateAndEncodeSkipRoutes(setOf(Route.GPU, Route.CPU)))

        val fake = FakeNativeBridge()
        val modelFile = File("/tmp/skip-test.aegon")

        Aegon.loadInternal(
            model = modelFile,
            options = AegonOptions(route = Route.AUTO, skipRoutes = setOf(Route.GPU)),
            extractedDspDir = null,
            cacheDir = null,
            native = fake,
        ).close()
        assertEquals(4, fake.lastSkipRoutes)

        Aegon.loadInternal(
            model = modelFile,
            options = AegonOptions(route = Route.CPU, skipRoutes = setOf(Route.NPU, Route.CPU)),
            extractedDspDir = null,
            cacheDir = null,
            native = fake,
        ).close()
        assertEquals(10, fake.lastSkipRoutes)

        val invalidSets = listOf(
            setOf(Route.AUTO),
            setOf(Route.AUTO, Route.GPU),
            setOf(Route.NPU, Route.GPU, Route.CPU),
        )
        for (route in listOf(Route.AUTO, Route.NPU, Route.GPU, Route.CPU)) {
            for (bad in invalidSets) {
                val spy = FakeNativeBridge()
                try {
                    Aegon.loadInternal(
                        model = modelFile,
                        options = AegonOptions(route = route, skipRoutes = bad),
                        extractedDspDir = null,
                        cacheDir = null,
                        native = spy,
                    )
                    fail("Expected INVALID_USE for route=$route skipRoutes=$bad")
                } catch (e: AegonException) {
                    assertEquals(ErrorKind.INVALID_USE, e.kind)
                    assertFalse(e.retryable)
                }
                assertEquals(-1, spy.lastSkipRoutes)
            }
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun optionsRejectsNegativeThreads() {
        AegonOptions(threads = -1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun optionsRejectsNegativeNpuWait() {
        AegonOptions(npuWaitMs = -1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun optionsRejectsNegativeMaxContextLen() {
        AegonOptions(maxContextLen = -1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun optionsRejectsNegativeMoeTopK() {
        AegonOptions(moeTopK = -1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun generateOptionsRejectsNegativeJob() {
        GenerateOptions(job = -1L)
    }

    @Test(expected = IllegalArgumentException::class)
    fun generateOptionsRejectsNaNTemperature() {
        GenerateOptions(temperature = Float.NaN)
    }

    @Test(expected = IllegalArgumentException::class)
    fun sessionOptionsValidationAndRejection() {
        val defaults = AegonSessionOptions()
        assertEquals(0, defaults.maxContextLen)
        assertEquals(0.0f, defaults.temperature, 0f)
        assertEquals(0.95f, defaults.topP, 0f)
        assertEquals(64, defaults.topK)
        assertEquals(0L, defaults.seed)
        assertEquals(SpeculativeMode.DEFAULT, defaults.speculativeMode)
        AegonSessionOptions(topP = 1.05f)
    }

    @Test
    fun modelInfoDefaults() {
        val info = ModelInfo(
            id = "my-model",
            name = "My Model",
            family = "qwen35",
            license = "",
        )
        assertEquals("my-model", info.id)
        assertEquals("", info.license)
        assertEquals(0L, info.memoryBytes)
        assertEquals(0, info.maxContextLen)
        assertEquals(0, info.vocabSize)
        assertFalse(info.hasVision)
        assertFalse(info.isMoE)
        assertEquals(1, info.maxLoops)
        assertEquals(0L, info.vtcmBytes)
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
        assertTrue(Aegon.isExtractNativeLibsEnabled(flag))
        assertTrue(Aegon.isExtractNativeLibsEnabled(flag or ApplicationInfo.FLAG_DEBUGGABLE))
        assertFalse(Aegon.isExtractNativeLibsEnabled(0))
        assertFalse(Aegon.isExtractNativeLibsEnabled(ApplicationInfo.FLAG_DEBUGGABLE))

        val warningsWhenEnabled = mutableListOf<String>()
        Aegon.warnIfExtractNativeLibsDisabled(flag) { warningsWhenEnabled += it }
        assertTrue(warningsWhenEnabled.isEmpty())

        val warningsWhenDisabled = mutableListOf<String>()
        Aegon.warnIfExtractNativeLibsDisabled(ApplicationInfo.FLAG_DEBUGGABLE) {
            warningsWhenDisabled += it
        }
        assertEquals(1, warningsWhenDisabled.size)
        assertTrue(
            warningsWhenDisabled.single().contains("packaging { jniLibs { useLegacyPackaging = true } }"),
        )
    }

    @Test
    fun isSupportedRespectsRouteAndAbi() {
        assertTrue(Aegon.isSupportedForDevice(Route.AUTO, arrayOf("x86_64"), hexagonAvailable = false))
        assertTrue(Aegon.isSupportedForDevice(Route.CPU, arrayOf("x86_64"), hexagonAvailable = false))
        assertFalse(Aegon.isSupportedForDevice(Route.NPU, arrayOf("arm64-v8a"), hexagonAvailable = false))
        assertTrue(Aegon.isSupportedForDevice(Route.NPU, arrayOf("arm64-v8a"), hexagonAvailable = true))
        assertFalse(Aegon.isSupportedForDevice(Route.GPU, arrayOf("x86_64"), hexagonAvailable = false))
        assertTrue(Aegon.isSupportedForDevice(Route.GPU, arrayOf("arm64-v8a"), hexagonAvailable = false))
    }

    @Test
    fun fullAegonSessionAndPackerLifecycleWithFakeBridge() {
        val fake = FakeNativeBridge()
        val dspDir = File("/tmp/fake-aegon-dsp")
        val cacheDir = File("/tmp/fake-aegon-cache")
        val modelFile = File("/data/local/tmp/custom-chat.aegon")

        val engine = Aegon.loadInternal(
            model = modelFile,
            options = AegonOptions(
                route = Route.NPU,
                threads = 4,
                lowPriority = false,
                npuWaitMs = 1500,
                maxContextLen = 4096,
                speculativeMode = SpeculativeMode.OFF,
                moeTopK = 3,
            ),
            extractedDspDir = dspDir,
            cacheDir = cacheDir,
            native = fake,
        )

        assertEquals(Route.NPU.nativeValue, fake.lastRoute)
        assertEquals(4, fake.lastThreads)
        assertFalse(fake.lastLowPriority)
        assertEquals(1500, fake.lastNpuWaitMs)
        assertEquals(dspDir.absolutePath, fake.lastDspLibDir)
        assertEquals(File(cacheDir, "aegon_vk_pipeline_cache.bin").absolutePath, fake.lastVkCachePath)
        assertEquals(4096, fake.lastMaxContextLen)
        assertEquals(SpeculativeMode.OFF.nativeCode, fake.lastSpeculativeMode)
        assertEquals(3, fake.lastMoeTopK)
        assertEquals("custom-chat", engine.model.id)
        assertEquals("", engine.model.license)
        assertEquals(Route.NPU, engine.route)
        assertFalse(engine.isHardwareYielded)
        assertTrue(engine.hasVision)
        assertArrayEquals(intArrayOf(1, 2, 3), engine.tokenize("hi", addBos = true))

        assertEquals(8192, Aegon.modelMaxContextInternal(Route.NPU, modelFile, fake))
        assertEquals(Route.NPU.nativeValue, fake.lastMaxContextRoute)

        Aegon.verifyModelInternal(modelFile, fake)
        assertEquals(modelFile.absolutePath, fake.lastVerifiedModelPath)

        val logged = mutableListOf<Pair<LogLevel, String>>()
        Aegon.setLoggerInternal({ level, message -> logged += level to message }, fake)
        fake.lastLogCallback?.onRawLog(LogLevel.WARN.nativeValue, "watch out")
        assertEquals(listOf(LogLevel.WARN to "watch out"), logged)
        Aegon.setLoggerInternal(null, fake)
        assertNull(fake.lastLogCallback)

        val events = mutableListOf<HardwareEvent>()
        engine.hardwareListener = HardwareListener { event -> events += event }
        fake.lastHardwareCallback?.onRawHardwareEvent(
            HardwareEventType.FELL_BACK.nativeValue,
            Route.GPU.nativeValue,
            HardwareReason.NPU_BUSY.nativeValue,
            7L,
            42.5,
        )
        assertEquals(1, events.size)
        assertEquals(HardwareEventType.FELL_BACK, events[0].type)
        assertEquals(Route.GPU, events[0].route)
        assertEquals(HardwareReason.NPU_BUSY, events[0].reason)
        assertEquals(7L, events[0].job)
        assertEquals(42.5, events[0].waitedMs, 1e-9)

        engine.hardwareListener = HardwareListener { throw RuntimeException("listener boom") }
        fake.lastHardwareCallback?.onRawHardwareEvent(
            HardwareEventType.YIELDED.nativeValue,
            Route.NPU.nativeValue,
            HardwareReason.APP_REQUEST.nativeValue,
            0L,
            1.0,
        )

        val emojiBytes = "🔥".toByteArray(Charsets.UTF_8)
        fake.scriptedTokens = listOf(
            10 to emojiBytes.copyOfRange(0, 2),
            11 to emojiBytes.copyOfRange(2, 4),
            12 to "!".toByteArray(Charsets.UTF_8),
        )
        val pieces = mutableListOf<String>()
        val result = engine.generate("prompt", GenerateOptions(job = 11L, maxNewTokens = 16)) { _, text ->
            pieces += text
            true
        }
        assertFalse(result.stopped)
        assertEquals(11L, result.job)
        assertEquals(listOf("🔥", "!"), pieces)

        val earlyPieces = mutableListOf<String>()
        val stoppedResult = engine.generate("prompt", GenerateOptions(job = 12L, maxNewTokens = 16)) { _, text ->
            earlyPieces += text
            false
        }
        assertTrue(stoppedResult.stopped)
        assertEquals(listOf("🔥"), earlyPieces)

        fake.yieldResult = false
        assertFalse(engine.yieldHardware(0))
        assertEquals(0, fake.lastYieldTimeoutMs)
        fake.yieldResult = true
        assertTrue(engine.yieldHardware(500))
        assertEquals(500, fake.lastYieldTimeoutMs)
        assertTrue(engine.isHardwareYielded)
        engine.resumeHardware()
        assertFalse(engine.isHardwareYielded)

        val session = engine.createSession(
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

        assertEquals(1024L, Aegon.trimMemoryInternal(AegonTrimLevel.BACKGROUND, fake))
        assertEquals(AegonTrimLevel.BACKGROUND.nativeCode, fake.lastTrimLevel)
        session.setDraftModel("/data/local/tmp/draft")
        assertEquals("/data/local/tmp/draft", fake.lastDraftDir)
        session.setDraftModel("")
        assertNull(fake.lastDraftDir)

        assertEquals(AegonLoops(loops = 2, maxLoops = 4), session.getLoops())
        session.setLoops(3, shareAttentionCache = true)
        assertEquals(3, fake.lastLoops)
        assertTrue(fake.lastShareAttentionCache)
        assertEquals(AegonLoops(loops = 3, maxLoops = 4), session.getLoops())

        session.prefill(intArrayOf(1, 2))
        assertEquals(42, session.decodeStep())

        val image = AegonImage(rgb = ByteArray(12), width = 2, height = 2)
        session.prefillMultimodal("Describe $AEGON_IMAGE_MARKER", listOf(image))
        assertEquals(1, fake.lastMultimodalImageCount)

        val mmPieces = mutableListOf<String>()
        val mmResult = session.generate(
            "Describe $AEGON_IMAGE_MARKER",
            GenerateOptions(job = 13L, maxNewTokens = 8, images = listOf(image)),
        ) { _, text ->
            mmPieces += text
            true
        }
        assertFalse(mmResult.stopped)
        assertEquals(listOf("🔥", "!"), mmPieces)
        assertEquals(Route.NPU, session.getStats().route)
        assertEquals(5L, session.getSpecStats().mtpAccepted)
        assertEquals(1, session.getVisionStats().images)
        assertEquals(Route.GPU, session.getVisionStats().encoderRoute)

        session.reset()
        assertEquals(1, fake.resetCount)
        session.close()
        session.close()
        assertTrue(session.isClosed)
        assertEquals(1, fake.destroyedSessions)

        engine.close()
        engine.close()
        assertTrue(engine.isClosed)
        assertNull(engine.hardwareListener)
        assertEquals(1, fake.unloadedEngines)

        AegonPacker.packFileInternal(fake, "/in.gguf", "/out.aegon", AegonPackProfile.Q3_M, null, null)
        assertEquals("pack", fake.lastPackKind)
        AegonPacker.packFileInternal(fake, "/in.gguf", "/out.aegon", AegonPackProfile.Q4, "/mmproj.gguf", null)
        assertEquals("packWithVision:/mmproj.gguf", fake.lastPackKind)
    }

    @Test
    fun yieldHardwareInsideJobListenerAllowsZeroAndRejectsNonZero() {
        val fake = FakeNativeBridge()
        val engine = Aegon.loadInternal(File("/tmp/test.aegon"), AegonOptions(), null, null, fake)
        fake.scriptedTokens = listOf(1 to "a".toByteArray(Charsets.UTF_8))

        val zeroResult = AtomicBoolean(true)
        fake.yieldResult = false
        val nonZeroError = AtomicReference<AegonException?>()
        engine.generate("hi", GenerateOptions(job = 21L)) { _, _ ->
            zeroResult.set(engine.yieldHardware(0))
            try {
                engine.yieldHardware(100)
            } catch (e: AegonException) {
                nonZeroError.set(e)
            }
            true
        }
        assertFalse(zeroResult.get())
        assertEquals(0, fake.lastYieldTimeoutMs)
        assertEquals(ErrorKind.INVALID_USE, nonZeroError.get()?.kind)
        engine.close()
    }

    @Test
    fun closeWaitsForInFlightGenerateAndUnloadsBeforeReturning() {
        val fake = FakeNativeBridge()
        val enteredGenerate = CountDownLatch(1)
        val releaseGenerate = CountDownLatch(1)
        val closeReturned = CountDownLatch(1)
        val unloadedDuringGenerate = AtomicBoolean(false)
        val cancelledDuringGenerate = AtomicBoolean(false)
        val workerFailure = AtomicReference<Throwable?>(null)
        val closerFailure = AtomicReference<Throwable?>(null)

        fake.onGenerate = { ptr, job, _ ->
            enteredGenerate.countDown()
            assertTrue(releaseGenerate.await(5, TimeUnit.SECONDS))
            unloadedDuringGenerate.set(fake.unloadedEngineCount.get() > 0)
            cancelledDuringGenerate.set(fake.cancelledCount.get() > 0)
            assertFalse(fake.isEngineUnloaded(ptr))
            NativeResult(job, Route.CPU.nativeValue, false, 0, 0.0, 1.0, 2.0, false, 1, 1.0, 1, 1.0, 0L)
        }

        val engine = Aegon.loadInternal(File("/tmp/test.aegon"), AegonOptions(), null, null, fake)
        val worker = Thread {
            try {
                engine.generate("hello", GenerateOptions(job = 99L, maxNewTokens = 16)) { _, _ -> true }
            } catch (t: Throwable) {
                workerFailure.set(t)
            }
        }
        worker.start()
        assertTrue(enteredGenerate.await(5, TimeUnit.SECONDS))

        val closer = Thread {
            try {
                engine.close()
                engine.close()
            } catch (t: Throwable) {
                closerFailure.set(t)
            } finally {
                closeReturned.countDown()
            }
        }
        closer.start()

        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        while (!engine.isClosed || fake.cancelledCount.get() < 1) {
            if (System.nanoTime() > deadline) {
                fail("Timed out waiting for close() to mark closed and cancel")
            }
            Thread.sleep(5)
        }
        assertFalse(closeReturned.await(50, TimeUnit.MILLISECONDS))
        assertEquals(0, fake.unloadedEngineCount.get())

        try {
            engine.generate("after close")
            fail("Expected AegonException after close()")
        } catch (e: AegonException) {
            assertEquals(ErrorKind.INVALID_USE, e.kind)
        }
        engine.cancel()

        releaseGenerate.countDown()
        assertTrue(closeReturned.await(5, TimeUnit.SECONDS))
        closer.join(5_000)
        worker.join(5_000)
        assertFalse(closer.isAlive)
        assertFalse(worker.isAlive)
        closerFailure.get()?.let { throw it }
        workerFailure.get()?.let { throw it }

        assertFalse(unloadedDuringGenerate.get())
        assertTrue(cancelledDuringGenerate.get())
        assertEquals(1, fake.unloadedEngineCount.get())
    }

    @Test
    fun overlappingGenerateDoesNotCancelActiveJob() {
        val fake = FakeNativeBridge()
        val enteredFirst = CountDownLatch(1)
        val releaseFirst = CountDownLatch(1)
        val activeCalls = AtomicInteger(0)
        val firstFailure = AtomicReference<Throwable?>(null)

        fake.onGenerate = { _, job, _ ->
            if (activeCalls.incrementAndGet() > 1) {
                activeCalls.decrementAndGet()
                throw AegonException(ErrorKind.ENGINE_BUSY, retryable = true, detail = "busy")
            }
            try {
                enteredFirst.countDown()
                assertTrue(releaseFirst.await(5, TimeUnit.SECONDS))
                NativeResult(job, Route.CPU.nativeValue, false, 0, 0.0, 1.0, 2.0, false, 1, 1.0, 1, 1.0, 0L)
            } finally {
                activeCalls.decrementAndGet()
            }
        }

        val engine = Aegon.loadInternal(File("/tmp/test.aegon"), AegonOptions(), null, null, fake)
        val first = Thread {
            try {
                engine.generate("first", GenerateOptions(job = 101L))
            } catch (t: Throwable) {
                firstFailure.set(t)
            }
        }
        first.start()
        assertTrue(enteredFirst.await(5, TimeUnit.SECONDS))

        try {
            engine.generate("second", GenerateOptions(job = 102L))
            fail("Expected ENGINE_BUSY on overlapping generate")
        } catch (e: AegonException) {
            assertEquals(ErrorKind.ENGINE_BUSY, e.kind)
        }
        assertEquals(0, fake.cancelledCount.get())

        releaseFirst.countDown()
        first.join(5_000)
        assertFalse(first.isAlive)
        firstFailure.get()?.let { throw it }
        assertEquals(0, fake.cancelledCount.get())
        engine.close()
    }

    @Test
    fun closingIdleSessionDoesNotCancelRunningEngineJob() {
        val fake = FakeNativeBridge()
        val enteredGenerate = CountDownLatch(1)
        val releaseGenerate = CountDownLatch(1)
        val workerFailure = AtomicReference<Throwable?>(null)

        fake.onGenerate = { _, job, _ ->
            enteredGenerate.countDown()
            assertTrue(releaseGenerate.await(5, TimeUnit.SECONDS))
            NativeResult(job, Route.CPU.nativeValue, false, 0, 0.0, 1.0, 2.0, false, 1, 1.0, 1, 1.0, 0L)
        }

        val engine = Aegon.loadInternal(File("/tmp/test.aegon"), AegonOptions(), null, null, fake)
        val idleSession = engine.createSession()
        val worker = Thread {
            try {
                engine.generate("running", GenerateOptions(job = 201L))
            } catch (t: Throwable) {
                workerFailure.set(t)
            }
        }
        worker.start()
        assertTrue(enteredGenerate.await(5, TimeUnit.SECONDS))

        idleSession.close()
        assertEquals(0, fake.cancelledCount.get())
        assertEquals(1, fake.destroyedSessionCount.get())

        releaseGenerate.countDown()
        worker.join(5_000)
        assertFalse(worker.isAlive)
        workerFailure.get()?.let { throw it }
        engine.close()
    }

    @Test
    fun closedGuardsThrowInvalidUse() {
        val fake = FakeNativeBridge()
        val engine = Aegon.loadInternal(File("/tmp/test.aegon"), AegonOptions(), null, null, fake)
        val session = engine.createSession()

        session.close()
        try {
            session.maxContext()
            fail("Expected AegonException on closed session")
        } catch (e: AegonException) {
            assertEquals(ErrorKind.INVALID_USE, e.kind)
        }

        engine.close()
        val checks = listOf<() -> Unit>(
            { engine.route },
            { engine.isHardwareYielded },
            { engine.hasVision },
            { engine.yieldHardware(100) },
            { engine.resumeHardware() },
            { engine.tokenize("hi") },
            { engine.createSession() },
        )
        for (check in checks) {
            try {
                check()
                fail("Expected AegonException on closed Aegon")
            } catch (e: AegonException) {
                assertEquals(ErrorKind.INVALID_USE, e.kind)
            }
        }
        engine.cancel(0L)
    }

    @Test
    fun listenerExceptionStopsGenerationAndIsRethrown() {
        val fake = FakeNativeBridge()
        val engine = Aegon.loadInternal(File("/tmp/test.aegon"), AegonOptions(), null, null, fake)
        fake.scriptedTokens = listOf(
            1 to "first".toByteArray(Charsets.UTF_8),
            2 to "second".toByteArray(Charsets.UTF_8),
        )
        val seen = mutableListOf<String>()
        try {
            engine.generate("hi", GenerateOptions(job = 55L)) { _, text ->
                seen += text
                throw IllegalStateException("user boom")
            }
            fail("Expected IllegalStateException")
        } catch (e: IllegalStateException) {
            assertEquals("user boom", e.message)
        }
        assertEquals(listOf("first"), seen)
        engine.close()
    }

    @Test
    fun sdkExposesNoRetiredEnvMutators() {
        val nativeMethodNames = AegonNative::class.java.declaredMethods.map { it.name }
        assertTrue(nativeMethodNames.none { it.contains("SetEnv", ignoreCase = true) })
        val bridgeMethodNames = AegonNativeBridge::class.java.declaredMethods.map { it.name }
        assertTrue(bridgeMethodNames.none { it.contains("setEnv", ignoreCase = true) })
    }

    private class FakeNativeBridge : AegonNativeBridge {
        var lastRoute: Int = -1
        var lastThreads: Int = -1
        var lastLowPriority: Boolean = true
        var lastNpuWaitMs: Int = -1
        var lastSkipRoutes: Int = -1
        var lastDspLibDir: String? = null
        var lastVkCachePath: String? = null
        var lastMaxContextLen: Int = -1
        var lastSpeculativeMode: Int = -1
        var lastMoeTopK: Int = -1
        var lastMaxContextRoute: Int = -1
        var lastVerifiedModelPath: String? = null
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
        var lastYieldTimeoutMs: Int = -1
        var yieldResult: Boolean = true
        var yieldedState: Boolean = false
        var lastLogCallback: RawLogCallback? = null
        var lastHardwareCallback: RawHardwareCallback? = null
        var resetCount: Int = 0
        val destroyedSessionCount = AtomicInteger(0)
        val cancelledCount = AtomicInteger(0)
        val unloadedEngineCount = AtomicInteger(0)
        val destroyedSessions: Int get() = destroyedSessionCount.get()
        val unloadedEngines: Int get() = unloadedEngineCount.get()
        private val unloadedEnginePtrs = java.util.concurrent.ConcurrentHashMap.newKeySet<Long>()
        var scriptedTokens: List<Pair<Int, ByteArray>> = emptyList()
        var onGenerate: ((Long, Long, RawTokenCallback?) -> NativeResult)? = null

        fun isEngineUnloaded(ptr: Long): Boolean = unloadedEnginePtrs.contains(ptr)

        override fun abiVersion(): Int = 1

        override fun statusName(status: Int): String = ErrorKind.fromNativeValueOrNull(status)?.name ?: "OK"

        override fun setLogger(callback: RawLogCallback?) {
            lastLogCallback = callback
        }

        override fun verifyModel(modelPath: String) {
            lastVerifiedModelPath = modelPath
        }

        override fun load(
            modelPath: String,
            route: Int,
            threads: Int,
            lowPriority: Boolean,
            npuWaitMs: Int,
            skipRoutes: Int,
            dspLibDir: String?,
            vkCachePath: String?,
            maxContextLen: Int,
            speculativeMode: Int,
            moeTopK: Int,
        ): Long {
            lastRoute = route
            lastThreads = threads
            lastLowPriority = lowPriority
            lastNpuWaitMs = npuWaitMs
            lastSkipRoutes = skipRoutes
            lastDspLibDir = dspLibDir
            lastVkCachePath = vkCachePath
            lastMaxContextLen = maxContextLen
            lastSpeculativeMode = speculativeMode
            lastMoeTopK = moeTopK
            return 100L
        }

        override fun unload(enginePtr: Long) {
            unloadedEnginePtrs.add(enginePtr)
            unloadedEngineCount.incrementAndGet()
        }

        override fun getModelInfo(enginePtr: Long): NativeModelInfo =
            NativeModelInfo(
                id = "",
                name = "",
                family = "",
                license = "",
                memoryBytes = 1_000_000L,
                route = lastRoute,
                maxContextLen = 4096,
                vocabSize = 32000,
                hasVision = true,
                isMoE = false,
                maxLoops = 1,
                vtcmBytes = 0L,
            )

        override fun getRoute(enginePtr: Long): Int = lastRoute

        override fun isYielded(enginePtr: Long): Boolean = yieldedState

        override fun generate(
            enginePtr: Long,
            promptUtf8: ByteArray,
            job: Long,
            maxNewTokens: Int,
            maxContextLen: Int,
            temperature: Float,
            topP: Float,
            topK: Int,
            seed: Long,
            speculativeMode: Int,
            imagesRgb: Array<ByteArray>,
            widths: IntArray,
            heights: IntArray,
            strides: IntArray,
            maxTokensPerImage: IntArray,
            callback: RawTokenCallback?,
        ): NativeResult {
            lastMultimodalImageCount = imagesRgb.size
            onGenerate?.let { return it(enginePtr, job, callback) }
            var stopped = false
            if (callback != null) {
                for ((id, bytes) in scriptedTokens) {
                    if (!callback.onTokenBytes(id, bytes)) {
                        stopped = true
                        break
                    }
                }
            }
            return NativeResult(
                job = job,
                route = lastRoute.takeIf { it >= 0 } ?: Route.CPU.nativeValue,
                fellBack = false,
                fallbackReason = 0,
                hardwareWaitMs = 0.0,
                firstOutputMs = 10.0,
                totalMs = 50.0,
                stopped = stopped,
                prefillTokens = 4,
                prefillMs = 10.0,
                decodeTokens = 2,
                decodeMs = 40.0,
                vtcmBytes = 0L,
            )
        }

        override fun cancel(enginePtr: Long, job: Long) {
            cancelledCount.incrementAndGet()
        }

        override fun yieldHardware(enginePtr: Long, timeoutMs: Int): Boolean {
            lastYieldTimeoutMs = timeoutMs
            yieldedState = true
            return yieldResult
        }

        override fun resumeHardware(enginePtr: Long) {
            yieldedState = false
        }

        override fun setHardwareListener(enginePtr: Long, callback: RawHardwareCallback?) {
            lastHardwareCallback = callback
        }

        override fun modelHasVision(enginePtr: Long): Boolean = true

        override fun modelMaxContext(route: Int, modelPath: String): Int {
            lastMaxContextRoute = route
            return 8192
        }

        override fun tokenize(enginePtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray =
            intArrayOf(1, 2, 3)

        override fun trimMemory(level: Int): Long {
            lastTrimLevel = level
            return 1024L
        }

        override fun sessionCreate(
            enginePtr: Long,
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

        override fun sessionDestroy(sessionPtr: Long) {
            destroyedSessionCount.incrementAndGet()
        }

        override fun sessionReset(sessionPtr: Long) {
            resetCount += 1
        }

        override fun sessionMaxContext(sessionPtr: Long): Int = 4096

        override fun sessionSetSampling(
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

        override fun sessionPrefill(sessionPtr: Long, tokens: IntArray) = Unit

        override fun sessionPrefillMultimodal(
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

        override fun sessionDecodeStep(sessionPtr: Long): Int = 42

        override fun sessionGenerate(
            sessionPtr: Long,
            promptUtf8: ByteArray,
            job: Long,
            maxNewTokens: Int,
            maxContextLen: Int,
            temperature: Float,
            topP: Float,
            topK: Int,
            seed: Long,
            speculativeMode: Int,
            imagesRgb: Array<ByteArray>,
            widths: IntArray,
            heights: IntArray,
            strides: IntArray,
            maxTokensPerImage: IntArray,
            callback: RawTokenCallback?,
        ): NativeResult = generate(
            enginePtr = 100L,
            promptUtf8 = promptUtf8,
            job = job,
            maxNewTokens = maxNewTokens,
            maxContextLen = maxContextLen,
            temperature = temperature,
            topP = topP,
            topK = topK,
            seed = seed,
            speculativeMode = speculativeMode,
            imagesRgb = imagesRgb,
            widths = widths,
            heights = heights,
            strides = strides,
            maxTokensPerImage = maxTokensPerImage,
            callback = callback,
        )

        override fun sessionGetStats(sessionPtr: Long): NativeStats =
            NativeStats(Route.NPU.nativeValue, 16, 10.0, 32, 400.0, 4_000_000L)

        override fun sessionSetDraftModel(sessionPtr: Long, draftDir: String?) {
            lastDraftDir = draftDir
        }

        override fun sessionGetSpecStats(sessionPtr: Long): NativeSpecStats =
            NativeSpecStats(1, 2, 1, 3, 9, 5, 4, 10.0, 20.0, 30.0)

        override fun sessionGetVisionStats(sessionPtr: Long): NativeVisionStats =
            NativeVisionStats(1, 256, 55.0, 12.0, Route.GPU.nativeValue)

        override fun sessionSetLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean) {
            lastLoops = loops
            lastShareAttentionCache = shareAttentionCache
        }

        override fun sessionGetLoops(sessionPtr: Long): IntArray = intArrayOf(lastLoops, lastMaxLoops)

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
