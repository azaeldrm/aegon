package dev.aegon.chat.server

import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ChatEngine
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.GenerationEvent
import dev.aegon.chat.engine.ImagePixels
import dev.aegon.chat.settings.LocalServerAccess
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket

@OptIn(ExperimentalCoroutinesApi::class)
class LocalServerControllerTest {

  private class StubBackend : ApiBackend {
    override fun health(): ApiHealth = ApiHealth(model = "demo.aegon", backend = "hexagon", generating = false)
    override suspend fun models(): List<ApiModel> = emptyList()
    override fun chat(request: ApiChatRequest): Flow<ApiChatEvent> = emptyFlow()
  }

  private class StubChatEngine(initiallyLoaded: Boolean = true) : ChatEngine {
    private val _state = MutableStateFlow(
      if (initiallyLoaded) {
        EngineState(
          loadedModelPath = "/models/demo.aegon",
          requestedBackend = Backend.HEXAGON,
          activeBackend = Backend.HEXAGON,
        )
      } else {
        EngineState()
      },
    )
    override val state: StateFlow<EngineState> = _state.asStateFlow()
    override val loadedModelPath: String? get() = _state.value.loadedModelPath
    override val activeBackend: Backend? get() = _state.value.activeBackend
    override val requestedBackend: Backend? get() = _state.value.requestedBackend
    override val isLoaded: Boolean get() = _state.value.isLoaded
    override val isGenerating: Boolean get() = _state.value.isGenerating
    override val hasVision: Boolean get() = false

    var releaseCount = 0

    override suspend fun load(
      path: String,
      backend: Backend,
      contextLen: Int,
      speculative: Boolean,
      numThreads: Int,
    ): Backend = backend

    override fun generate(
      prompt: String,
      maxTokens: Int,
      temperature: Float,
      topP: Float,
      topK: Int,
      seed: Long,
      images: List<ImagePixels>,
      loops: Int?,
    ): Flow<GenerationEvent> = emptyFlow()

    override fun cancel() = Unit
    override suspend fun reset() = Unit
    override suspend fun tokenize(text: String, addBos: Boolean): IntArray = intArrayOf()
    override suspend fun release() {
      releaseCount += 1
      _state.value = EngineState()
    }
    override fun close() = Unit
  }

  private fun freeLoopbackPort(): Int = ServerSocket().use { ss ->
    ss.reuseAddress = true
    ss.bind(InetSocketAddress(InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1)), 0))
    ss.localPort
  }

  private fun httpGetHealthStatus(port: Int): String = Socket("127.0.0.1", port).use { sock ->
    sock.soTimeout = 3_000
    val out = sock.getOutputStream()
    out.write("GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nConnection: close\r\n\r\n".toByteArray())
    out.flush()
    BufferedReader(InputStreamReader(sock.getInputStream())).readLine().orEmpty()
  }

  @Test
  fun startMirrorsActivityStopAndRestartOnAnotherPort() = runBlocking {
    val activity = MutableStateFlow<ServerActivity>(ServerActivity.Idle())
    val controller = LocalServerController(
      backend = StubBackend(),
      activity = activity,
      scope = this,
      ioDispatcher = Dispatchers.IO,
    )
    val portA = freeLoopbackPort()
    var portB = freeLoopbackPort()
    while (portB == portA) portB = freeLoopbackPort()

    try {
      controller.start(portA).join()
      val runningA = controller.state.value as LocalServerState.Running
      assertEquals(portA, runningA.port)
      assertEquals(ServerActivity.Idle(), runningA.activity)
      assertTrue(httpGetHealthStatus(portA).contains("200"))

      val generating = ServerActivity.Generating("demo.aegon", "Demo", "Hexagon NPU", tokens = 12, waiting = 1)
      activity.value = generating
      withTimeout(2_000L) {
        while ((controller.state.value as? LocalServerState.Running)?.activity != generating) {
          kotlinx.coroutines.yield()
        }
      }
      assertEquals(generating, (controller.state.value as LocalServerState.Running).activity)

      controller.stop()
      assertEquals(LocalServerState.Stopped, controller.state.value)

      controller.start(portB).join()
      val runningB = controller.state.value as LocalServerState.Running
      assertEquals(portB, runningB.port)
      assertTrue(httpGetHealthStatus(portB).contains("200"))
    } finally {
      controller.stop()
    }
  }

  @Test
  fun portAlreadyInUseReportsPlainWordsFailure() = runBlocking {
    val activity = MutableStateFlow<ServerActivity>(ServerActivity.Idle())
    val controller = LocalServerController(
      backend = StubBackend(),
      activity = activity,
      scope = this,
      ioDispatcher = Dispatchers.IO,
    )
    val blocker = ServerSocket()
    try {
      blocker.reuseAddress = false
      blocker.bind(InetSocketAddress(InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1)), 0))
      val takenPort = blocker.localPort

      controller.start(takenPort).join()
      val state = controller.state.value
      assertTrue("Expected Failed when port is taken, got $state", state is LocalServerState.Failed)
      val message = (state as LocalServerState.Failed).message
      assertTrue("Expected plain-words message mentioning port $takenPort: $message", message.contains(takenPort.toString()))
      assertTrue("Expected message to say in use: $message", message.contains("in use", ignoreCase = true))
    } finally {
      controller.stop()
      runCatching { blocker.close() }
    }
  }

  @Test
  fun outOfRangePortFailsWithPlainMessage() = runBlocking {
    val controller = LocalServerController(
      backend = StubBackend(),
      activity = MutableStateFlow(ServerActivity.Idle()),
      scope = this,
      ioDispatcher = Dispatchers.IO,
    )
    controller.start(80).join()
    val state = controller.state.value as LocalServerState.Failed
    assertTrue(state.message.contains("1024"))
    assertTrue(state.message.contains("65535"))
  }

  @Test
  fun onStopAndIdleAndTrimPoliciesFollowServerState() = runTest {
    assertEquals(
      LocalServerLifecyclePolicy.OnStopAction.RELEASE_ENGINE,
      LocalServerLifecyclePolicy.onAppBackground(serverActive = false),
    )
    assertEquals(
      LocalServerLifecyclePolicy.OnStopAction.KEEP_ENGINE_STOP_CHAT,
      LocalServerLifecyclePolicy.onAppBackground(serverActive = true),
    )

    assertTrue(LocalServerLifecyclePolicy.shouldReleaseOnIdleTimeout(chatBusy = false, serverActive = false))
    assertFalse(LocalServerLifecyclePolicy.shouldReleaseOnIdleTimeout(chatBusy = false, serverActive = true))
    assertFalse(LocalServerLifecyclePolicy.shouldReleaseOnIdleTimeout(chatBusy = true, serverActive = false))

    assertTrue(LocalServerLifecyclePolicy.shouldReleaseOnServerStop(appInForeground = false, chatBusy = false, benchRunning = false))
    assertFalse(LocalServerLifecyclePolicy.shouldReleaseOnServerStop(appInForeground = true, chatBusy = false, benchRunning = false))
    assertFalse(LocalServerLifecyclePolicy.shouldReleaseOnServerStop(appInForeground = false, chatBusy = true, benchRunning = false))
    assertFalse(LocalServerLifecyclePolicy.shouldReleaseOnServerStop(appInForeground = false, chatBusy = false, benchRunning = true))

    val gate = EngineGate()
    val engine = StubChatEngine(initiallyLoaded = true)
    assertFalse(LocalServerLifecyclePolicy.releaseIdleServerModelIfFree(serverActive = false, gate = gate, engine = engine))
    assertEquals(0, engine.releaseCount)

    val entered = CompletableDeferred<Unit>()
    val done = CompletableDeferred<Unit>()
    val busyJob = launch {
      gate.withEngine(EngineOwner.SERVER) {
        entered.complete(Unit)
        done.await()
      }
    }
    entered.await()
    assertFalse(LocalServerLifecyclePolicy.releaseIdleServerModelIfFree(serverActive = true, gate = gate, engine = engine))
    assertEquals(0, engine.releaseCount)
    done.complete(Unit)
    busyJob.join()

    assertTrue(LocalServerLifecyclePolicy.releaseIdleServerModelIfFree(serverActive = true, gate = gate, engine = engine))
    assertEquals(1, engine.releaseCount)
    assertFalse(engine.isLoaded)
  }

  @Test
  fun notificationPolicyFormatsStatesAndControlsWakeLock() {
    assertFalse(LocalServerNotificationPolicy.needsWakeLock(LocalServerState.Stopped))
    assertFalse(LocalServerNotificationPolicy.needsWakeLock(LocalServerState.Starting))
    assertFalse(LocalServerNotificationPolicy.needsWakeLock(LocalServerState.Running(8080, ServerActivity.Idle(0))))
    assertTrue(LocalServerNotificationPolicy.needsWakeLock(LocalServerState.Running(8080, ServerActivity.Idle(1))))
    assertTrue(
      LocalServerNotificationPolicy.needsWakeLock(
        LocalServerState.Running(8080, ServerActivity.Loading("m", "Gemma 4", "Hexagon NPU")),
      ),
    )
    assertTrue(
      LocalServerNotificationPolicy.needsWakeLock(
        LocalServerState.Running(8080, ServerActivity.Generating("m", "Gemma 4", "Hexagon NPU", tokens = 5)),
      ),
    )

    val idleText = LocalServerNotificationPolicy.formatText(
      state = LocalServerState.Running(8080, ServerActivity.Idle()),
      configuredPort = 8080,
      loadedModelName = "gemma-4-e2b",
      loadedBackend = "Hexagon NPU",
      fallbackModelName = "qwen3.5-2b",
      fallbackBackend = "Auto",
    )
    assertEquals("gemma-4-e2b · Hexagon NPU · 127.0.0.1:8080 · Idle", idleText)

    val gen1 = LocalServerNotificationPolicy.formatText(
      state = LocalServerState.Running(
        8080,
        ServerActivity.Generating("m", "Gemma 4 E2B", "Vulkan GPU", tokens = 1, waiting = 2),
      ),
      configuredPort = 8080,
      loadedModelName = null,
      loadedBackend = null,
      fallbackModelName = null,
      fallbackBackend = "Auto",
    )
    val gen50 = LocalServerNotificationPolicy.formatText(
      state = LocalServerState.Running(
        8080,
        ServerActivity.Generating("m", "Gemma 4 E2B", "Vulkan GPU", tokens = 50, waiting = 2),
      ),
      configuredPort = 8080,
      loadedModelName = null,
      loadedBackend = null,
      fallbackModelName = null,
      fallbackBackend = "Auto",
    )
    assertEquals("Gemma 4 E2B · Vulkan GPU · 127.0.0.1:8080 · Answering (2 waiting)", gen1)
    assertEquals("Token count changes must not churn notification text", gen1, gen50)

    val tsStarting = LocalServerNotificationPolicy.formatText(
      state = LocalServerState.Starting,
      configuredPort = 8080,
      loadedModelName = null,
      loadedBackend = null,
      fallbackModelName = null,
      fallbackBackend = "Auto",
      access = LocalServerAccess.TAILSCALE,
    )
    assertEquals("Starting on port 8080", tsStarting)

    val tsStartingHost = LocalServerNotificationPolicy.formatText(
      state = LocalServerState.Starting,
      configuredPort = 8080,
      loadedModelName = null,
      loadedBackend = null,
      fallbackModelName = null,
      fallbackBackend = "Auto",
      access = LocalServerAccess.TAILSCALE,
      displayHost = "100.64.1.2",
    )
    assertEquals("Starting on 100.64.1.2:8080", tsStartingHost)

    val tsRunning = LocalServerNotificationPolicy.formatText(
      state = LocalServerState.Running(8080, ServerActivity.Idle(), LocalServerAccess.TAILSCALE),
      configuredPort = 8080,
      loadedModelName = "gemma-4",
      loadedBackend = "Hexagon NPU",
      fallbackModelName = null,
      fallbackBackend = "Auto",
      access = LocalServerAccess.TAILSCALE,
      displayHost = "100.64.1.2",
    )
    assertEquals("gemma-4 · Hexagon NPU · Tailscale 100.64.1.2:8080 · Idle", tsRunning)

    val tsRunningDisconnected = LocalServerNotificationPolicy.formatText(
      state = LocalServerState.Running(8080, ServerActivity.Idle(), LocalServerAccess.TAILSCALE),
      configuredPort = 8080,
      loadedModelName = "gemma-4",
      loadedBackend = "Hexagon NPU",
      fallbackModelName = null,
      fallbackBackend = "Auto",
      access = LocalServerAccess.TAILSCALE,
      displayHost = null,
    )
    assertEquals("gemma-4 · Hexagon NPU · Tailscale not connected · Idle", tsRunningDisconnected)

    val lanRunning = LocalServerNotificationPolicy.formatText(
      state = LocalServerState.Running(8080, ServerActivity.Idle(), LocalServerAccess.LAN),
      configuredPort = 8080,
      loadedModelName = "gemma-4",
      loadedBackend = "Vulkan GPU",
      fallbackModelName = null,
      fallbackBackend = "Auto",
      access = LocalServerAccess.LAN,
      displayHost = "192.168.1.20",
    )
    assertEquals("gemma-4 · Vulkan GPU · Local network 192.168.1.20:8080 · Idle", lanRunning)

    val lanRunningNoIp = LocalServerNotificationPolicy.formatText(
      state = LocalServerState.Running(8080, ServerActivity.Idle(), LocalServerAccess.LAN),
      configuredPort = 8080,
      loadedModelName = "gemma-4",
      loadedBackend = "Vulkan GPU",
      fallbackModelName = null,
      fallbackBackend = "Auto",
      access = LocalServerAccess.LAN,
      displayHost = null,
    )
    assertEquals("gemma-4 · Vulkan GPU · Local network not connected · Idle", lanRunningNoIp)
  }

  @Test
  fun restartsWhenAccessModeChangesAndExposesAccessInState() = runBlocking {
    val starts = ArrayList<Pair<LocalServerAccess, Int>>()
    var stops = 0
    val controller = LocalServerController(
      activity = MutableStateFlow(ServerActivity.Idle()),
      scope = this,
      serverFactory = { access ->
        object : ManagedHttpServer {
          override fun start(port: Int): Int {
            starts.add(access to port)
            return port
          }
          override fun stop() {
            stops += 1
          }
        }
      },
      ioDispatcher = Dispatchers.IO,
    )
    try {
      controller.start(8080, LocalServerAccess.LOOPBACK).join()
      assertEquals(LocalServerAccess.LOOPBACK, (controller.state.value as LocalServerState.Running).access)
      assertEquals(listOf(LocalServerAccess.LOOPBACK to 8080), starts)

      controller.start(8080, LocalServerAccess.LOOPBACK).join()
      assertEquals(1, starts.size)

      controller.start(8080, LocalServerAccess.TAILSCALE).join()
      assertEquals(LocalServerAccess.TAILSCALE, (controller.state.value as LocalServerState.Running).access)
      assertEquals(2, starts.size)
      assertEquals(LocalServerAccess.TAILSCALE to 8080, starts[1])
      assertEquals(1, stops)
    } finally {
      controller.stop()
    }
  }
}
