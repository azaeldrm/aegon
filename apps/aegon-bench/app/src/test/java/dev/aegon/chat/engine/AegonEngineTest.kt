package dev.aegon.chat.engine

import dev.aegon.chat.settings.AppSettings
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList

class AegonEngineTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  private class StepDownBridge(
    private val limitsByRoute: Map<Int, Int> = emptyMap(),
    private val loadHook: (route: Int, ctx: Int) -> Throwable? = { _, _ -> null },
    private val sessionCtxFor: (route: Int, ctx: Int) -> Int = { _, ctx -> ctx },
    private val lastError: String = "",
  ) : AegonNativeBridge {
    val loadAttempts = CopyOnWriteArrayList<Pair<Int, Int>>()
    val queriedRoutes = CopyOnWriteArrayList<Int>()
    var destroyedCount = 0
    var unloadedCount = 0

    override fun getLastError(): String = lastError
    override fun load(
      modelPath: String,
      route: Int,
      numThreads: Int,
      dspLibDir: String?,
      vkCachePath: String?,
      maxContextLen: Int,
      speculativeMode: Int,
    ): Long {
      loadAttempts += route to maxContextLen
      loadHook(route, maxContextLen)?.let { throw it }
      return route.toLong() * 1_000_000L + maxContextLen
    }
    override fun unload(enginePtr: Long) {
      unloadedCount++
    }
    override fun modelHasVision(enginePtr: Long): Boolean = false
    override fun modelMaxContext(route: Int, modelPath: String): Int {
      queriedRoutes += route
      return limitsByRoute[route] ?: 0
    }
    override fun createSession(
      enginePtr: Long,
      maxContextLen: Int,
      temperature: Float,
      topP: Float,
      topK: Int,
      seed: Long,
      speculativeMode: Int,
    ): Long = enginePtr
    override fun setSampling(sessionPtr: Long, temperature: Float, topP: Float, topK: Int, seed: Long) {}
    override fun setLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean) {}
    override fun getLoops(sessionPtr: Long): IntArray = intArrayOf(1, 1)
    override fun setDraftModel(sessionPtr: Long, draftDir: String): Int = AegonNative.STATUS_OK
    override fun resetSession(sessionPtr: Long) {}
    override fun destroySession(sessionPtr: Long) {
      destroyedCount++
    }
    override fun sessionMaxContext(sessionPtr: Long): Int {
      val route = (sessionPtr / 1_000_000L).toInt()
      val ctx = (sessionPtr % 1_000_000L).toInt()
      return sessionCtxFor(route, ctx)
    }
    override fun tokenize(enginePtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray = intArrayOf(1)
    override fun generate(
      enginePtr: Long,
      sessionPtr: Long,
      promptUtf8: ByteArray,
      maxNewTokens: Int,
      callback: TokenCallback?,
    ): Boolean = false
    override fun generateMultimodal(
      enginePtr: Long,
      sessionPtr: Long,
      promptUtf8: ByteArray,
      imagesRgb: Array<ByteArray>,
      widths: IntArray,
      heights: IntArray,
      maxTokensPerImage: IntArray,
      maxNewTokens: Int,
      callback: TokenCallback?,
    ): Boolean = false
    override fun cancel(enginePtr: Long, job: Long) {}
    override fun getStats(sessionPtr: Long): NativeStats {
      val route = (sessionPtr / 1_000_000L).toInt().coerceAtLeast(1)
      return NativeStats(route, 0, 0.0, 0, 0.0, 0L)
    }
    override fun getVisionStats(sessionPtr: Long): NativeVisionStats = NativeVisionStats(0, 0, 0.0, 0)
  }

  private fun newModelFile(): File =
    File(tempFolder.newFolder("models_${System.nanoTime()}"), "model-q4.aegon").apply {
      writeBytes(ByteArray(32) { 1 })
    }

  private fun newEngine(bridge: AegonNativeBridge): AegonEngine = AegonEngine(
    cacheDirProvider = { tempFolder.newFolder("cache_${System.nanoTime()}") },
    dspExtractor = { null },
    native = bridge,
  )

  @Test
  fun stepDownCandidatesFollowHalvingAndLadderRules() {
    assertEquals(
      listOf(131072, 65536, 49152, 32768, 24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048),
      AegonEngine.buildStepDownCandidates(131072, 2048),
    )
    assertEquals(
      listOf(200000, 99328, 65536, 49152, 32768, 24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048),
      AegonEngine.buildStepDownCandidates(200000, 2048),
    )
    assertEquals(
      listOf(9472, 8192, 6144, 4096, 3072, 2048),
      AegonEngine.buildStepDownCandidates(9472, 2048),
    )
    assertEquals(listOf(1500), AegonEngine.buildStepDownCandidates(1500, 1500))
  }

  @Test
  fun memoryGuardRecognizesBothMessagesOomStatusAndNestedCauses() {
    assertTrue(
      EngineMemoryGuard.isMemoryGuardError(
        AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "needs 2 GB of pinned memory, 1 GB available"),
      ),
    )
    assertTrue(
      EngineMemoryGuard.isMemoryGuardError(
        AegonNativeException(
          AegonNative.STATUS_ERR_HARDWARE_FAILED,
          "Insufficient pinned headroom for MoE expert cache",
        ),
      ),
    )
    assertTrue(
      EngineMemoryGuard.isMemoryGuardError(
        AegonNativeException(AegonNative.STATUS_ERR_OUT_OF_MEMORY, "alloc failed"),
      ),
    )
    assertTrue(
      EngineMemoryGuard.isMemoryGuardError(
        RuntimeException("wrapped", LowMemoryLoadException(2048, "raw")),
      ),
    )
    assertFalse(
      EngineMemoryGuard.isMemoryGuardError(
        AegonNativeException(AegonNative.STATUS_ERR_MODEL_INVALID, "bad magic"),
      ),
    )
  }

  @Test
  fun reloadSignalConsumesAtomicallyAndMatchesPath() {
    val signal = EngineReloadSignal()
    assertFalse(signal.consumeIfMatching("/a"))
    signal.request("/a")
    assertEquals("/a", signal.pendingPath.value)
    assertFalse(signal.consumeIfMatching("/b"))
    assertEquals("/a", signal.pendingPath.value)
    assertTrue(signal.consumeIfMatching("/a"))
    assertNull(signal.pendingPath.value)
    assertFalse(signal.consumeIfMatching("/a"))
    signal.request("/a")
    signal.clearIfMatching("/b")
    assertEquals("/a", signal.pendingPath.value)
    signal.clearIfMatching("/a")
    assertNull(signal.pendingPath.value)
  }

  @Test
  fun queryModelContextLimitPrefersNpuThenGpuForAuto() {
    val npuFirst = queryModelContextLimit("/m", Backend.AUTO) { route, _ ->
      if (route == Backend.HEXAGON.nativeCode) 9472 else 32768
    }
    assertEquals(ModelContextLimitInfo(9472, Backend.HEXAGON), npuFirst)

    val gpuFallback = queryModelContextLimit("/m", Backend.AUTO) { route, _ ->
      if (route == Backend.VULKAN.nativeCode) 65536 else 0
    }
    assertEquals(ModelContextLimitInfo(65536, Backend.VULKAN), gpuFallback)

    val unknown = queryModelContextLimit("/m", Backend.AUTO) { _, _ -> 0 }
    assertEquals(ModelContextLimitInfo(null, Backend.AUTO), unknown)

    val explicit = queryModelContextLimit("/m", Backend.CPU) { route, _ ->
      assertEquals(Backend.CPU.nativeCode, route)
      16384
    }
    assertEquals(ModelContextLimitInfo(16384, Backend.CPU), explicit)
  }

  @Test
  fun autoStepsDownOnNpuBeforeTryingGpuAndIncrementsLoadId() = runTest {
    val modelFile = newModelFile()
    val bridge = StepDownBridge(
      limitsByRoute = mapOf(AegonNative.ROUTE_NPU to 32768, AegonNative.ROUTE_GPU to 32768),
      loadHook = { route, ctx ->
        if (route == AegonNative.ROUTE_NPU && ctx > 12288) {
          AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "needs pinned memory")
        } else {
          null
        }
      },
    )
    val engine = newEngine(bridge)
    try {
      val backend1 = engine.load(modelFile.absolutePath, Backend.AUTO, contextLen = 32768)
      assertEquals(Backend.HEXAGON, backend1)
      assertEquals(
        listOf(
          AegonNative.ROUTE_NPU to 32768,
          AegonNative.ROUTE_NPU to 24576,
          AegonNative.ROUTE_NPU to 16384,
          AegonNative.ROUTE_NPU to 12288,
        ),
        bridge.loadAttempts,
      )
      val st1 = engine.state.value
      assertEquals(12288, st1.contextLen)
      assertEquals(32768, st1.requestedContextLen)
      assertEquals(ContextLimit.MEMORY, st1.contextLimit)
      assertEquals(32768, st1.modelContextLimit)
      assertEquals(1L, st1.loadId)
      assertTrue(st1.isContextReduced)
      assertEquals("Running at 12288 instead of 32K to fit free memory.", st1.contextLimitNote())

      engine.load(modelFile.absolutePath, Backend.AUTO, contextLen = 12288)
      assertEquals(2L, engine.state.value.loadId)
      assertEquals(ContextLimit.NONE, engine.state.value.contextLimit)
    } finally {
      engine.close()
    }
  }

  @Test
  fun moeHeadroomErrorStepsDownAndFallsThroughToGpuAndCpuOrThrowsLowMemory() = runTest {
    val modelFile = newModelFile()
    val gpuBridge = StepDownBridge(
      limitsByRoute = mapOf(AegonNative.ROUTE_NPU to 8192, AegonNative.ROUTE_GPU to 8192),
      loadHook = { route, ctx ->
        when {
          route == AegonNative.ROUTE_NPU ->
            AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "insufficient pinned headroom for MoE expert cache")
          route == AegonNative.ROUTE_GPU && ctx > 4096 ->
            AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "insufficient pinned headroom for MoE expert cache")
          else -> null
        }
      },
    )
    val gpuEngine = newEngine(gpuBridge)
    try {
      val backend = gpuEngine.load(modelFile.absolutePath, Backend.AUTO, contextLen = 8192)
      assertEquals(Backend.VULKAN, backend)
      assertEquals(4096, gpuEngine.state.value.contextLen)
      assertEquals(ContextLimit.MEMORY, gpuEngine.state.value.contextLimit)
      assertEquals(
        listOf(
          AegonNative.ROUTE_NPU to 8192,
          AegonNative.ROUTE_NPU to 6144,
          AegonNative.ROUTE_NPU to 4096,
          AegonNative.ROUTE_NPU to 3072,
          AegonNative.ROUTE_NPU to 2048,
          AegonNative.ROUTE_GPU to 8192,
          AegonNative.ROUTE_GPU to 6144,
          AegonNative.ROUTE_GPU to 4096,
        ),
        gpuBridge.loadAttempts,
      )
    } finally {
      gpuEngine.close()
    }

    val oomBridge = StepDownBridge(
      limitsByRoute = mapOf(AegonNative.ROUTE_NPU to 4096),
      loadHook = { _, _ -> AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "out of pinned memory") },
    )
    val oomEngine = newEngine(oomBridge)
    try {
      try {
        oomEngine.load(modelFile.absolutePath, Backend.HEXAGON, contextLen = 4096)
        fail("Expected LowMemoryLoadException")
      } catch (e: LowMemoryLoadException) {
        assertEquals(2048, e.minimumContextLen)
        assertTrue(e.rawError.contains("pinned memory"))
        assertFalse(oomEngine.state.value.isLoaded)
      }
    } finally {
      oomEngine.close()
    }
  }

  @Test
  fun maxContextUsesModelLimitAbove32KAndHidesMemoryWarningNote() = runTest {
    val modelFile = newModelFile()
    val bigBridge = StepDownBridge(limitsByRoute = mapOf(AegonNative.ROUTE_NPU to 65536))
    val bigEngine = newEngine(bigBridge)
    try {
      bigEngine.load(modelFile.absolutePath, Backend.HEXAGON, contextLen = AppSettings.CONTEXT_MAX)
      assertEquals(65536, bigEngine.state.value.contextLen)
      assertEquals(AppSettings.CONTEXT_MAX, bigEngine.state.value.requestedContextLen)
      assertEquals(ContextLimit.NONE, bigEngine.state.value.contextLimit)
      assertFalse(bigEngine.state.value.isContextReduced)
      assertNull(bigEngine.state.value.contextLimitNote())
    } finally {
      bigEngine.close()
    }

    val steppedMaxBridge = StepDownBridge(
      limitsByRoute = mapOf(AegonNative.ROUTE_NPU to 65536),
      loadHook = { _, ctx ->
        if (ctx > 16384) AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "pinned memory") else null
      },
    )
    val steppedMaxEngine = newEngine(steppedMaxBridge)
    try {
      steppedMaxEngine.load(modelFile.absolutePath, Backend.HEXAGON, contextLen = AppSettings.CONTEXT_MAX)
      val st = steppedMaxEngine.state.value
      assertEquals(16384, st.contextLen)
      assertEquals(ContextLimit.MEMORY, st.contextLimit)
      assertTrue(st.isContextReduced)
      assertNull(st.contextLimitNote())
    } finally {
      steppedMaxEngine.close()
    }

    val unknownMaxBridge = StepDownBridge(limitsByRoute = mapOf(AegonNative.ROUTE_NPU to 0))
    val unknownMaxEngine = newEngine(unknownMaxBridge)
    try {
      unknownMaxEngine.load(modelFile.absolutePath, Backend.HEXAGON, contextLen = AppSettings.CONTEXT_MAX)
      assertEquals(AegonEngine.FALLBACK_MAX_CONTEXT, unknownMaxEngine.state.value.contextLen)
      assertEquals(ContextLimit.NONE, unknownMaxEngine.state.value.contextLimit)
    } finally {
      unknownMaxEngine.close()
    }
  }

  @Test
  fun reducedByBothModelAndMemoryReportsMemoryLimit() = runTest {
    val modelFile = newModelFile()
    val bridge = StepDownBridge(
      limitsByRoute = mapOf(AegonNative.ROUTE_NPU to 12288),
      loadHook = { _, ctx ->
        if (ctx > 6144) AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "pinned memory") else null
      },
    )
    val engine = newEngine(bridge)
    try {
      engine.load(modelFile.absolutePath, Backend.HEXAGON, contextLen = 32768)
      val st = engine.state.value
      assertEquals(6144, st.contextLen)
      assertEquals(32768, st.requestedContextLen)
      assertEquals(12288, st.modelContextLimit)
      assertEquals(ContextLimit.MEMORY, st.contextLimit)
      assertEquals("Running at 6144 instead of 32K to fit free memory.", st.contextLimitNote())
    } finally {
      engine.close()
    }
  }

  @Test
  fun nonMemoryErrorsDoNotStepDown() = runTest {
    val modelFile = newModelFile()
    val explicitBridge = StepDownBridge(
      loadHook = { _, _ -> AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "dsp driver crashed") },
    )
    val explicitEngine = newEngine(explicitBridge)
    try {
      try {
        explicitEngine.load(modelFile.absolutePath, Backend.HEXAGON, contextLen = 16384)
        fail("Expected non-memory exception")
      } catch (e: AegonNativeException) {
        assertEquals("dsp driver crashed", e.message)
      }
      assertEquals(listOf(AegonNative.ROUTE_NPU to 16384), explicitBridge.loadAttempts)
    } finally {
      explicitEngine.close()
    }

    val fatalAutoBridge = StepDownBridge(
      loadHook = { _, _ -> AegonNativeException(AegonNative.STATUS_ERR_MODEL_INVALID, "bad header") },
    )
    val fatalAutoEngine = newEngine(fatalAutoBridge)
    try {
      try {
        fatalAutoEngine.load(modelFile.absolutePath, Backend.AUTO, contextLen = 16384)
        fail("Expected fatal model exception")
      } catch (e: AegonNativeException) {
        assertEquals("bad header", e.message)
      }
      assertEquals(listOf(AegonNative.ROUTE_NPU to 16384), fatalAutoBridge.loadAttempts)
    } finally {
      fatalAutoEngine.close()
    }

    val autoNextRouteBridge = StepDownBridge(
      loadHook = { route, _ ->
        if (route == AegonNative.ROUTE_NPU) {
          AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "dsp library missing")
        } else {
          null
        }
      },
    )
    val autoNextRouteEngine = newEngine(autoNextRouteBridge)
    try {
      val backend = autoNextRouteEngine.load(modelFile.absolutePath, Backend.AUTO, contextLen = 16384)
      assertEquals(Backend.VULKAN, backend)
      assertEquals(
        listOf(AegonNative.ROUTE_NPU to 16384, AegonNative.ROUTE_GPU to 16384),
        autoNextRouteBridge.loadAttempts,
      )
    } finally {
      autoNextRouteEngine.close()
    }
  }

  @Test
  fun loadEventsDeliverEverySuccessfulMaxLoadEvenBeforeImmediateRelease() = runTest {
    val modelFile = newModelFile()
    val bridge = StepDownBridge(
      limitsByRoute = mapOf(AegonNative.ROUTE_NPU to 65536),
      loadHook = { _, ctx ->
        if (ctx > 12288) AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, "pinned memory") else null
      },
    )
    val engine = newEngine(bridge)
    val seen = CopyOnWriteArrayList<EngineState>()
    val collector = launch(start = CoroutineStart.UNDISPATCHED) {
      engine.loadEvents.collect { seen.add(it) }
    }
    try {
      engine.load(modelFile.absolutePath, Backend.HEXAGON, contextLen = AppSettings.CONTEXT_MAX)
      engine.release()
      assertEquals(1, seen.size)
      assertEquals(12288, seen.single().contextLen)
      assertEquals(AppSettings.CONTEXT_MAX, seen.single().requestedContextLen)
      assertEquals(1L, seen.single().loadId)
    } finally {
      collector.cancel()
      engine.close()
    }
  }
}
