package dev.aegon.chat.engine

import dev.aegon.chat.models.DrafterStorage
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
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

private class FakeNativeBridge(
  var draftStatus: Int = AegonNative.STATUS_OK,
  var draftThrow: Throwable? = null,
  var lastErrorMessage: String = "",
) : AegonNativeBridge {
  private val nextSessionId = AtomicLong(100L)
  val engineCreates = CopyOnWriteArrayList<RecordedEngineCreate>()
  val sessionCreates = CopyOnWriteArrayList<RecordedSessionCreate>()
  val createdSessions = CopyOnWriteArrayList<Long>()
  val destroyedSessions = CopyOnWriteArrayList<Long>()
  val attachCalls = CopyOnWriteArrayList<Pair<Long, String>>()
  val generateCalls = CopyOnWriteArrayList<Long>()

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

  override fun setDraftModel(sessionPtr: Long, draftDir: String): Int {
    attachCalls.add(sessionPtr to draftDir)
    draftThrow?.let { throw it }
    return draftStatus
  }

  override fun resetSession(sessionPtr: Long) {}

  override fun destroySession(sessionPtr: Long) {
    destroyedSessions.add(sessionPtr)
  }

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
    activeBackend = AegonNative.BACKEND_CPU,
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
  fun attachesWhenCompleteAvoidsDoubleLoadOnCustomSamplingAndReattachesOnRecreation() = runTest {
    val (modelFile, drafterDir) = createModelWithDrafter(complete = true)
    val bridge = FakeNativeBridge()
    val engine = newEngine(bridge)
    try {
      engine.load(modelFile.absolutePath, Backend.CPU, speculative = true)
      // Lazy attach: load() creates session 101 without attaching yet so custom sampling doesn't load twice.
      assertEquals(1, bridge.createdSessions.size)
      assertTrue(bridge.attachCalls.isEmpty())

      // First generate uses non-default temperature -> recreates session 102 and attaches ONCE (never on 101).
      val events1 = engine.generate("hi", temperature = 0.2f).toList()
      assertTrue(events1.any { it is GenerationEvent.Token && it.text == "hello" })
      assertTrue(events1.any { it is GenerationEvent.Done })
      assertEquals(listOf(102L to drafterDir.absolutePath), bridge.attachCalls)
      assertEquals(listOf(101L), bridge.destroyedSessions)

      // Second turn + reset with same sampling keeps session 102 and does NOT re-attach.
      engine.reset()
      engine.generate("again", temperature = 0.2f).toList()
      assertEquals(1, bridge.attachCalls.size)

      // Sampling change on turn 3 destroys 102, creates 103, and reattaches to 103.
      engine.generate("creative", temperature = 0.9f).toList()
      assertEquals(
        listOf(102L to drafterDir.absolutePath, 103L to drafterDir.absolutePath),
        bridge.attachCalls,
      )
      assertEquals(listOf(101L, 102L), bridge.destroyedSessions)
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
      // Reused session 101 from load() and attached once before prefill.
      assertEquals(listOf(101L), bridge.createdSessions)
      assertEquals(listOf(101L to drafterDir.absolutePath), bridge.attachCalls)
    } finally {
      engine.close()
    }
  }

  @Test
  fun skipsAttachWhenAbsentPartialOrSpeculativeDisabled() = runTest {
    // 1) Absent drafter directory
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

    // 2) Partial drafter directory (no .complete marker)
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

    // 3) Complete drafter directory, but speculative = false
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

      // Turn 2 on same session must NOT retry attach after prefill already ran.
      engine.generate("turn 2").toList()
      assertEquals(1, bridge.attachCalls.size)

      // Recreated session with throwing attacher also logs warning and still generates.
      bridge.draftThrow = RuntimeException("native crash")
      val events3 = engine.generate("turn 3", temperature = 0.1f).toList()
      assertTrue(events3.any { it is GenerationEvent.Token && it.text == "hello" })
      assertTrue(events3.any { it is GenerationEvent.Done })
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

      // Initial session inherits speculative = OFF explicitly.
      assertEquals(1, bridge.sessionCreates.size)
      assertEquals(AegonNative.SPECULATIVE_OFF, bridge.sessionCreates[0].speculativeMode)
      assertEquals(2048, bridge.sessionCreates[0].maxContextLen)

      // Recreating session for custom sampling also passes speculativeMode explicitly.
      engine.generate("hello", temperature = 0.1f).toList()
      assertEquals(2, bridge.sessionCreates.size)
      assertEquals(AegonNative.SPECULATIVE_OFF, bridge.sessionCreates[1].speculativeMode)
      assertEquals(2048, bridge.sessionCreates[1].maxContextLen)

      // Verify neither AegonNative nor AegonNativeBridge exposes any env-mutating method.
      val nativeMethodNames = AegonNative::class.java.declaredMethods.map { it.name }
      assertTrue(nativeMethodNames.none { it.contains("SetEnv", ignoreCase = true) })
      val bridgeMethodNames = AegonNativeBridge::class.java.declaredMethods.map { it.name }
      assertTrue(bridgeMethodNames.none { it.contains("setEnv", ignoreCase = true) })
    } finally {
      engine.close()
    }
  }
}
