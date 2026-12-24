package dev.aegon.chat.engine

import dev.aegon.chat.models.DrafterStorage
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicLong

private data class RecordedEngineCreate(
  val backend: Int,
  val numThreads: Int,
  val dspLibDir: String?,
  val vkCachePath: String?,
  val maxContextLen: Int,
  val speculativeMode: Int,
)

private data class RecordedSessionCreate(
  val id: Long,
  val maxContextLen: Int,
  val temperature: Float,
  val speculativeMode: Int,
)

private data class RecordedSetSampling(
  val sessionPtr: Long,
  val temperature: Float,
  val topP: Float,
  val topK: Int,
  val seed: Long,
)

private class FakeNativeBridge(
  var draftStatus: Int = AegonNative.STATUS_OK,
  var draftThrow: Throwable? = null,
  var lastErrorMessage: String = "",
  var modelMaxContextLimit: Int = 0,
  var modelMaxContextThrow: Throwable? = null,
  var sessionMaxContextOverride: Int? = null,
  var resolvedBackendCode: Int = AegonNative.BACKEND_CPU,
  var defaultLoops: Int = 1,
  var maxLoops: Int = 1,
) : AegonNativeBridge {
  private val nextSessionId = AtomicLong(100L)
  private val sessionContexts = java.util.concurrent.ConcurrentHashMap<Long, Int>()
  private val sessionLoops = java.util.concurrent.ConcurrentHashMap<Long, Int>()
  val engineCreates = CopyOnWriteArrayList<RecordedEngineCreate>()
  val sessionCreates = CopyOnWriteArrayList<RecordedSessionCreate>()
  val createdSessions = CopyOnWriteArrayList<Long>()
  val destroyedSessions = CopyOnWriteArrayList<Long>()
  val setSamplingCalls = CopyOnWriteArrayList<RecordedSetSampling>()
  val setLoopsCalls = CopyOnWriteArrayList<Triple<Long, Int, Boolean>>()
  val attachCalls = CopyOnWriteArrayList<Pair<Long, String>>()
  val generateCalls = CopyOnWriteArrayList<Long>()
  val modelMaxContextCalls = CopyOnWriteArrayList<String>()

  override fun getLastError(): String = lastErrorMessage
  override fun createEngine(
    backend: Int,
    numThreads: Int,
    dspLibDir: String?,
    vkCachePath: String?,
    maxContextLen: Int,
    speculativeMode: Int,
  ): Long {
    engineCreates.add(
      RecordedEngineCreate(
        backend = backend,
        numThreads = numThreads,
        dspLibDir = dspLibDir,
        vkCachePath = vkCachePath,
        maxContextLen = maxContextLen,
        speculativeMode = speculativeMode,
      ),
    )
    return 1L
  }
  override fun destroyEngine(enginePtr: Long) {}
  override fun loadModel(enginePtr: Long, modelPath: String): Long = 2L
  override fun freeModel(modelPtr: Long) {}
  override fun modelHasVision(modelPtr: Long): Boolean = false
  override fun modelMaxContext(enginePtr: Long, modelPath: String): Int {
    modelMaxContextCalls.add(modelPath)
    modelMaxContextThrow?.let { throw it }
    return modelMaxContextLimit
  }

  override fun createSession(
    modelPtr: Long,
    maxContextLen: Int,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long,
    speculativeMode: Int,
  ): Long {
    val id = nextSessionId.incrementAndGet()
    sessionContexts[id] = sessionMaxContextOverride ?: maxContextLen
    sessionLoops[id] = defaultLoops
    createdSessions.add(id)
    sessionCreates.add(
      RecordedSessionCreate(
        id = id,
        maxContextLen = maxContextLen,
        temperature = temperature,
        speculativeMode = speculativeMode,
      ),
    )
    return id
  }

  override fun setSampling(
    sessionPtr: Long,
    temperature: Float,
    topP: Float,
    topK: Int,
    seed: Long,
  ) {
    setSamplingCalls.add(
      RecordedSetSampling(
        sessionPtr = sessionPtr,
        temperature = temperature,
        topP = topP,
        topK = topK,
        seed = seed,
      ),
    )
  }

  override fun setDraftModel(sessionPtr: Long, draftDir: String): Int {
    attachCalls.add(sessionPtr to draftDir)
    draftThrow?.let { throw it }
    return draftStatus
  }

  override fun setLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean) {
    sessionLoops[sessionPtr] = loops
    setLoopsCalls.add(Triple(sessionPtr, loops, shareAttentionCache))
  }

  override fun getLoops(sessionPtr: Long): IntArray =
    intArrayOf(sessionLoops[sessionPtr] ?: defaultLoops, maxLoops)

  override fun resetSession(sessionPtr: Long) {}

  override fun destroySession(sessionPtr: Long) {
    sessionContexts.remove(sessionPtr)
    destroyedSessions.add(sessionPtr)
  }

  override fun sessionMaxContext(sessionPtr: Long): Int =
    sessionMaxContextOverride ?: (sessionContexts[sessionPtr] ?: 0)

  override fun tokenize(modelPtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray = intArrayOf(1, 2)

  override fun generate(
    sessionPtr: Long,
    promptUtf8: ByteArray,
    maxNewTokens: Int,
    callback: TokenCallback?,
  ): Boolean {
    generateCalls.add(sessionPtr)
    callback?.onToken(42, "hello")
    return false
  }

  override fun generateMultimodal(
    sessionPtr: Long,
    promptUtf8: ByteArray,
    imagesRgb: Array<ByteArray>,
    widths: IntArray,
    heights: IntArray,
    maxTokensPerImage: IntArray,
    maxNewTokens: Int,
    callback: TokenCallback?,
  ): Boolean = generate(sessionPtr, promptUtf8, maxNewTokens, callback)

  override fun cancelGeneration(sessionPtr: Long) {}

  override fun getStats(sessionPtr: Long): NativeStats = NativeStats(
    activeBackend = resolvedBackendCode,
    prefillTokens = 4,
    prefillMs = 10.0,
    decodeTokens = 1,
    decodeMs = 5.0,
    vtcmBytes = 0L,
  )

  override fun getVisionStats(sessionPtr: Long): NativeVisionStats = NativeVisionStats(0, 0, 0.0, 0)
}

class AegonEngineDrafterTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  private fun createModelWithDrafter(
    name: String = "Qwen3.5-2B-q3_m.aegon",
    complete: Boolean = true,
  ): Pair<File, File> {
    val modelsDir = tempFolder.newFolder("models_${System.nanoTime()}")
    val modelFile = File(modelsDir, name).apply { writeBytes(ByteArray(32) { 1 }) }
    val drafterDir = File(DrafterStorage.draftersRoot(modelsDir), name.removeSuffix(".aegon")).apply { mkdirs() }
    File(drafterDir, DrafterStorage.CONFIG_FILE_NAME).writeText("""{"hidden_size":16}""")
    File(drafterDir, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).writeBytes(ByteArray(64) { 2 })
    if (complete) {
      DrafterStorage.writeCompleteMarker(drafterDir)
    }
    return modelFile to drafterDir
  }

  private fun newEngine(
    bridge: FakeNativeBridge,
    warnings: MutableList<String> = mutableListOf(),
  ): AegonEngine {
    val cacheDir = tempFolder.newFolder("cache_${System.nanoTime()}")
    return AegonEngine(
      cacheDirProvider = { cacheDir },
      dspExtractor = { null },
      native = bridge,
      warnLog = { warnings += it },
    )
  }

  @Test
  fun attachesWhenCompleteUpdatesSamplingInPlaceAndKeepsSessionAndDrafterAlive() = runTest {
    val (modelFile, drafterDir) = createModelWithDrafter(complete = true)
    val bridge = FakeNativeBridge()
    val engine = newEngine(bridge)
    try {
      engine.load(modelFile.absolutePath, Backend.CPU, speculative = true)
      assertEquals(listOf(101L), bridge.createdSessions)
      assertTrue(bridge.attachCalls.isEmpty())

      val events1 = engine.generate("hi", temperature = 0.2f).toList()
      assertTrue(events1.any { it is GenerationEvent.Token && it.text == "hello" })
      assertTrue(events1.any { it is GenerationEvent.Done })
      assertEquals(listOf(101L), bridge.createdSessions)
      assertTrue(bridge.destroyedSessions.isEmpty())
      assertEquals(listOf(101L to drafterDir.absolutePath), bridge.attachCalls)
      assertEquals(
        listOf(RecordedSetSampling(101L, 0.2f, AegonEngine.DEFAULT_TOP_P, AegonEngine.DEFAULT_TOP_K, 0L)),
        bridge.setSamplingCalls,
      )

      engine.reset()
      engine.generate("again", temperature = 0.2f).toList()
      assertEquals(1, bridge.attachCalls.size)
      assertEquals(1, bridge.setSamplingCalls.size)

      engine.generate("t3", temperature = 0.9f, topP = AegonEngine.DEFAULT_TOP_P, topK = AegonEngine.DEFAULT_TOP_K, seed = 0L).toList()
      engine.generate("t4", temperature = 0.9f, topP = 0.8f, topK = AegonEngine.DEFAULT_TOP_K, seed = 0L).toList()
      engine.generate("t5", temperature = 0.9f, topP = 0.8f, topK = 40, seed = 0L).toList()
      engine.generate("t6", temperature = 0.9f, topP = 0.8f, topK = 40, seed = 77L).toList()
      assertEquals(listOf(101L), bridge.createdSessions)
      assertTrue(bridge.destroyedSessions.isEmpty())
      assertEquals(listOf(101L to drafterDir.absolutePath), bridge.attachCalls)
      assertEquals(
        listOf(
          RecordedSetSampling(101L, 0.2f, AegonEngine.DEFAULT_TOP_P, AegonEngine.DEFAULT_TOP_K, 0L),
          RecordedSetSampling(101L, 0.9f, AegonEngine.DEFAULT_TOP_P, AegonEngine.DEFAULT_TOP_K, 0L),
          RecordedSetSampling(101L, 0.9f, 0.8f, AegonEngine.DEFAULT_TOP_K, 0L),
          RecordedSetSampling(101L, 0.9f, 0.8f, 40, 0L),
          RecordedSetSampling(101L, 0.9f, 0.8f, 40, 77L),
        ),
        bridge.setSamplingCalls,
      )
      assertEquals(listOf(101L, 101L, 101L, 101L, 101L, 101L), bridge.generateCalls)
    } finally {
      engine.close()
    }
  }

  @Test
  fun attachesToInitialSessionWhenDefaultSamplingIsUsed() = runTest {
    val (modelFile, drafterDir) = createModelWithDrafter(complete = true)
    val bridge = FakeNativeBridge()
    val engine = newEngine(bridge)
    try {
      engine.load(modelFile.absolutePath, Backend.CPU, speculative = true)
      engine.generate(
        prompt = "hi",
        temperature = AegonEngine.DEFAULT_TEMPERATURE,
        topP = AegonEngine.DEFAULT_TOP_P,
        topK = AegonEngine.DEFAULT_TOP_K,
        seed = 0L,
      ).toList()
      assertEquals(listOf(101L), bridge.createdSessions)
      assertEquals(listOf(101L to drafterDir.absolutePath), bridge.attachCalls)
    } finally {
      engine.close()
    }
  }

  @Test
  fun skipsAttachWhenAbsentPartialOrSpeculativeDisabled() = runTest {
    val modelsAbsent = tempFolder.newFolder("models_absent")
    val modelAbsent = File(modelsAbsent, "Qwen3.5-2B-q3_m.aegon").apply { writeBytes(ByteArray(16)) }
    val bridgeAbsent = FakeNativeBridge()
    val engineAbsent = newEngine(bridgeAbsent)
    try {
      engineAbsent.load(modelAbsent.absolutePath, Backend.CPU, speculative = true)
      engineAbsent.generate("hi").toList()
      assertTrue(bridgeAbsent.attachCalls.isEmpty())
    } finally {
      engineAbsent.close()
    }

    val (modelPartial, _) = createModelWithDrafter(complete = false)
    val bridgePartial = FakeNativeBridge()
    val enginePartial = newEngine(bridgePartial)
    try {
      enginePartial.load(modelPartial.absolutePath, Backend.CPU, speculative = true)
      enginePartial.generate("hi").toList()
      assertTrue(bridgePartial.attachCalls.isEmpty())
    } finally {
      enginePartial.close()
    }

    val (modelSpecOff, _) = createModelWithDrafter(complete = true)
    val bridgeSpecOff = FakeNativeBridge()
    val engineSpecOff = newEngine(bridgeSpecOff)
    try {
      engineSpecOff.load(modelSpecOff.absolutePath, Backend.CPU, speculative = false)
      engineSpecOff.generate("hi").toList()
      assertTrue(bridgeSpecOff.attachCalls.isEmpty())
    } finally {
      engineSpecOff.close()
    }
  }

  @Test
  fun survivesAttachErrorStatusAndThrowableWithoutBreakingGeneration() = runTest {
    val (modelFile, _) = createModelWithDrafter(complete = true)
    val warnings = mutableListOf<String>()
    val bridge = FakeNativeBridge(
      draftStatus = AegonNative.STATUS_ERR_FORMAT,
      lastErrorMessage = "incompatible drafter",
    )
    val engine = newEngine(bridge, warnings)
    try {
      engine.load(modelFile.absolutePath, Backend.CPU, speculative = true)
      val events1 = engine.generate("hi").toList()
      assertTrue(events1.any { it is GenerationEvent.Token && it.text == "hello" })
      assertTrue(events1.any { it is GenerationEvent.Done })
      assertEquals(1, bridge.attachCalls.size)
      assertEquals(1, warnings.size)
      assertTrue(warnings[0].contains("incompatible drafter"))

      engine.generate("turn 2").toList()
      assertEquals(1, bridge.attachCalls.size)

      engine.generate("turn 3", temperature = 0.1f).toList()
      assertEquals(1, bridge.attachCalls.size)
      assertEquals(1, bridge.setSamplingCalls.size)

      bridge.draftThrow = RuntimeException("native crash")
      engine.load(modelFile.absolutePath, Backend.CPU, speculative = true)
      val events4 = engine.generate("turn 4", temperature = 0.1f).toList()
      assertTrue(events4.any { it is GenerationEvent.Token && it.text == "hello" })
      assertTrue(events4.any { it is GenerationEvent.Done })
      assertEquals(2, bridge.attachCalls.size)
      assertEquals(2, warnings.size)
      assertTrue(warnings[1].contains("native crash"))
    } finally {
      engine.close()
    }
  }

  @Test
  fun loadAndSessionCreationPassExplicitOptionsWithoutEnvMutation() = runTest {
    val cacheDir = tempFolder.newFolder("cache_explicit")
    val dspDir = tempFolder.newFolder("dsp_explicit")
    val modelsDir = tempFolder.newFolder("models_explicit")
    val modelFile = File(modelsDir, "model.aegon").apply { writeBytes(ByteArray(32) { 7 }) }
    val bridge = FakeNativeBridge()
    val engine = AegonEngine(
      cacheDirProvider = { cacheDir },
      dspExtractor = { dspDir },
      native = bridge,
    )
    try {
      engine.load(
        path = modelFile.absolutePath,
        backend = Backend.HYBRID,
        contextLen = 2048,
        speculative = false,
        numThreads = 4,
      )
      assertEquals(1, bridge.engineCreates.size)
      val eng = bridge.engineCreates.single()
      assertEquals(Backend.HYBRID.nativeCode, eng.backend)
      assertEquals(4, eng.numThreads)
      assertEquals(dspDir.absolutePath, eng.dspLibDir)
      assertEquals(File(cacheDir, AegonEngine.VK_CACHE_FILENAME).absolutePath, eng.vkCachePath)
      assertEquals(2048, eng.maxContextLen)
      assertEquals(AegonNative.SPECULATIVE_OFF, eng.speculativeMode)

      assertEquals(1, bridge.sessionCreates.size)
      assertEquals(AegonNative.SPECULATIVE_OFF, bridge.sessionCreates[0].speculativeMode)
      assertEquals(2048, bridge.sessionCreates[0].maxContextLen)

      engine.generate("hello", temperature = 0.1f).toList()
      assertEquals(1, bridge.sessionCreates.size)
      assertTrue(bridge.destroyedSessions.isEmpty())
      assertEquals(
        listOf(RecordedSetSampling(101L, 0.1f, AegonEngine.DEFAULT_TOP_P, AegonEngine.DEFAULT_TOP_K, 0L)),
        bridge.setSamplingCalls,
      )

      val nativeMethodNames = AegonNative::class.java.declaredMethods.map { it.name }
      assertTrue(nativeMethodNames.none { it.contains("SetEnv", ignoreCase = true) })
      val bridgeMethodNames = AegonNativeBridge::class.java.declaredMethods.map { it.name }
      assertTrue(bridgeMethodNames.none { it.contains("setEnv", ignoreCase = true) })
    } finally {
      engine.close()
    }
  }

  @Test
  fun hexagonAndHybridQueryModelMaxContextAndLoadWithMinOfSettingAndLimit() = runTest {
    val modelsDir = tempFolder.newFolder("models_ctx_limit")
    val modelFile = File(modelsDir, "Qwen3.5-4B-q3_m.aegon").apply { writeBytes(ByteArray(32) { 3 }) }

    val hexBridge = FakeNativeBridge(
      modelMaxContextLimit = 9472,
      resolvedBackendCode = AegonNative.BACKEND_HEXAGON,
    )
    val hexEngine = newEngine(hexBridge)
    try {
      hexEngine.load(modelFile.absolutePath, Backend.HEXAGON, contextLen = 16384)
      assertEquals(listOf(modelFile.absolutePath), hexBridge.modelMaxContextCalls)
      assertEquals(2, hexBridge.engineCreates.size)
      assertEquals(16384, hexBridge.engineCreates[0].maxContextLen)
      assertEquals(9472, hexBridge.engineCreates[1].maxContextLen)
      assertEquals(9472, hexBridge.sessionCreates.single().maxContextLen)

      val st = hexEngine.state.value
      assertEquals(9472, st.contextLen)
      assertEquals(16384, st.requestedContextLen)
      assertTrue(st.isContextReduced)
      assertEquals("This model reads at most 9472 tokens on Hexagon.", st.contextLimitNote())
    } finally {
      hexEngine.close()
    }

    val hybBridge = FakeNativeBridge(
      modelMaxContextLimit = 9472,
      resolvedBackendCode = AegonNative.BACKEND_HYBRID,
    )
    val hybEngine = newEngine(hybBridge)
    try {
      hybEngine.load(modelFile.absolutePath, Backend.HYBRID, contextLen = 16384)
      val st = hybEngine.state.value
      assertEquals(9472, st.contextLen)
      assertEquals(16384, st.requestedContextLen)
      assertTrue(st.isContextReduced)
      assertEquals("This model reads at most 9472 tokens on Hybrid.", st.contextLimitNote())
    } finally {
      hybEngine.close()
    }

    val fitBridge = FakeNativeBridge(
      modelMaxContextLimit = 65536,
      resolvedBackendCode = AegonNative.BACKEND_HEXAGON,
    )
    val fitEngine = newEngine(fitBridge)
    try {
      fitEngine.load(modelFile.absolutePath, Backend.HEXAGON, contextLen = 8192)
      assertEquals(1, fitBridge.engineCreates.size)
      assertEquals(8192, fitBridge.engineCreates.single().maxContextLen)
      val st = fitEngine.state.value
      assertEquals(8192, st.contextLen)
      assertEquals(8192, st.requestedContextLen)
      assertFalse(st.isContextReduced)
      assertNull(st.contextLimitNote())
    } finally {
      fitEngine.close()
    }

    val vkBridge = FakeNativeBridge(
      modelMaxContextLimit = 9472,
      resolvedBackendCode = AegonNative.BACKEND_VULKAN,
    )
    val vkEngine = newEngine(vkBridge)
    try {
      vkEngine.load(modelFile.absolutePath, Backend.VULKAN, contextLen = 32768)
      assertTrue(vkBridge.modelMaxContextCalls.isEmpty())
      assertEquals(1, vkBridge.engineCreates.size)
      assertEquals(32768, vkEngine.state.value.contextLen)
      assertFalse(vkEngine.state.value.isContextReduced)
    } finally {
      vkEngine.close()
    }

    val autoBridge = FakeNativeBridge(
      sessionMaxContextOverride = 4096,
      resolvedBackendCode = AegonNative.BACKEND_HEXAGON,
    )
    val autoEngine = newEngine(autoBridge)
    try {
      autoEngine.load(modelFile.absolutePath, Backend.AUTO, contextLen = 8192)
      assertTrue(autoBridge.modelMaxContextCalls.isEmpty())
      val st = autoEngine.state.value
      assertEquals(Backend.HEXAGON, st.activeBackend)
      assertEquals(4096, st.contextLen)
      assertEquals(8192, st.requestedContextLen)
      assertTrue(st.isContextReduced)
      assertEquals("This model reads at most 4096 tokens on Hexagon.", st.contextLimitNote())
    } finally {
      autoEngine.close()
    }
  }

  @Test
  fun lfm3DsparkAttachesOnVulkanAndSkipsCleanlyOnHexagonAndHybridWithoutBreakingInference() = runTest {
    val modelsDir = tempFolder.newFolder("models_lfm3_engine")
    val modelFile = File(modelsDir, "LFM3-1.7B-q4.aegon").apply { writeBytes(ByteArray(32) { 1 }) }
    val drafterDir = File(DrafterStorage.draftersRoot(modelsDir), "LFM3-1.7B-q4").apply { mkdirs() }
    File(drafterDir, DrafterStorage.CONFIG_FILE_NAME).writeText(
      """{"architectures":["Lfm2DSparkDraftModel"],"hidden_size":2048,"block_size":9,"markov_rank":256}""",
    )
    File(drafterDir, DrafterStorage.DSPARK_WEIGHTS_FILE_NAME).writeBytes(ByteArray(64) { 2 })
    DrafterStorage.writeCompleteMarker(drafterDir)

    val vkWarnings = mutableListOf<String>()
    val vkBridge = FakeNativeBridge(resolvedBackendCode = AegonNative.BACKEND_VULKAN)
    val vkEngine = newEngine(vkBridge, vkWarnings)
    try {
      vkEngine.load(modelFile.absolutePath, Backend.VULKAN, speculative = true)
      val events = vkEngine.generate("hello").toList()
      assertTrue(events.any { it is GenerationEvent.Token && it.text == "hello" })
      assertTrue(events.any { it is GenerationEvent.Done })
      assertEquals(listOf(101L to drafterDir.absolutePath), vkBridge.attachCalls)
      assertTrue(vkWarnings.isEmpty())
    } finally {
      vkEngine.close()
    }

    val hexWarnings = mutableListOf<String>()
    val hexBridge = FakeNativeBridge(resolvedBackendCode = AegonNative.BACKEND_HEXAGON)
    val hexEngine = newEngine(hexBridge, hexWarnings)
    try {
      hexEngine.load(modelFile.absolutePath, Backend.HEXAGON, speculative = true)
      val events = hexEngine.generate("hello").toList()
      assertTrue(events.any { it is GenerationEvent.Token && it.text == "hello" })
      assertTrue(events.any { it is GenerationEvent.Done })
      assertTrue("DSpark must not attach on Hexagon", hexBridge.attachCalls.isEmpty())
      assertTrue(hexWarnings.isEmpty())
    } finally {
      hexEngine.close()
    }

    val hybWarnings = mutableListOf<String>()
    val hybBridge = FakeNativeBridge(resolvedBackendCode = AegonNative.BACKEND_HYBRID)
    val hybEngine = newEngine(hybBridge, hybWarnings)
    try {
      hybEngine.load(modelFile.absolutePath, Backend.HYBRID, speculative = true)
      val events = hybEngine.generate("hello").toList()
      assertTrue(events.any { it is GenerationEvent.Token && it.text == "hello" })
      assertTrue(events.any { it is GenerationEvent.Done })
      assertTrue("DSpark must not attach on Hybrid", hybBridge.attachCalls.isEmpty())
      assertTrue(hybWarnings.isEmpty())
    } finally {
      hybEngine.close()
    }
  }

  @Test
  fun changingLoopsRebuildsSessionWithoutReloadingModelAndIgnoresNonLoopedModels() = runTest {
    val modelFile = tempFolder.newFile("nemotron-dory2-4b-q4.aegon")
    modelFile.writeBytes(ByteArray(32))

    val loopedBridge = FakeNativeBridge(defaultLoops = 2, maxLoops = 4)
    val loopedEngine = newEngine(loopedBridge)
    try {
      loopedEngine.load(modelFile.absolutePath, Backend.VULKAN, speculative = false)
      assertEquals(2, loopedEngine.state.value.loops)
      assertEquals(4, loopedEngine.state.value.maxLoops)
      assertEquals(1, loopedBridge.createdSessions.size)
      assertTrue(loopedBridge.setLoopsCalls.isEmpty())

      loopedEngine.generate("turn 1", loops = 2).toList()
      assertEquals(1, loopedBridge.createdSessions.size)
      assertTrue(loopedBridge.setLoopsCalls.isEmpty())

      loopedEngine.generate("turn 2", loops = 4).toList()
      assertEquals(1, loopedBridge.engineCreates.size)
      assertEquals(2, loopedBridge.createdSessions.size)
      assertEquals(listOf(101L), loopedBridge.destroyedSessions)
      assertEquals(listOf(Triple(102L, 4, false)), loopedBridge.setLoopsCalls)
      assertEquals(4, loopedEngine.state.value.loops)
      assertEquals(listOf(101L, 102L), loopedBridge.generateCalls)
    } finally {
      loopedEngine.close()
    }

    val plainBridge = FakeNativeBridge(defaultLoops = 1, maxLoops = 1)
    val plainEngine = newEngine(plainBridge)
    try {
      plainEngine.load(modelFile.absolutePath, Backend.CPU, speculative = false)
      plainEngine.generate("turn 1", loops = 3).toList()
      assertEquals(1, plainBridge.createdSessions.size)
      assertTrue(plainBridge.setLoopsCalls.isEmpty())
      assertEquals(1, plainEngine.state.value.loops)
      assertEquals(1, plainEngine.state.value.maxLoops)
    } finally {
      plainEngine.close()
    }
  }
}
