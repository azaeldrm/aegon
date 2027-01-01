package dev.aegon.chat.server

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.AegonNative
import dev.aegon.chat.engine.AegonNativeException
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ChatEngine
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.EngineStats
import dev.aegon.chat.engine.GenerationEvent
import dev.aegon.chat.engine.ImagePixels
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import dev.aegon.chat.models.ModelFormat
import dev.aegon.chat.settings.AppSettings
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.Inet6Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class LlamaRouterTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  private var server: LocalApiServer? = null

  @After
  fun tearDown() {
    server?.stop()
    server = null
  }

  private data class LoadAttempt(
    val path: String,
    val backend: Backend,
    val contextLen: Int,
    val speculative: Boolean,
  )

  private class RouterFakeEngine(
    var resolvedFor: (Backend) -> Backend = { b -> if (b == Backend.AUTO) Backend.HEXAGON else b },
    var contextFor: (Int) -> Int = { it },
    var visionFor: (String) -> Boolean = { false },
  ) : ChatEngine {
    private val _state = MutableStateFlow(EngineState())
    override val state: StateFlow<EngineState> = _state.asStateFlow()
    override val loadedModelPath: String? get() = _state.value.loadedModelPath
    override val activeBackend: Backend? get() = _state.value.activeBackend
    override val requestedBackend: Backend? get() = _state.value.requestedBackend
    override val isLoaded: Boolean get() = _state.value.isLoaded
    override val isGenerating: Boolean get() = _state.value.isGenerating
    override val hasVision: Boolean get() = _state.value.hasVision

    val loadAttempts = CopyOnWriteArrayList<LoadAttempt>()
    val releaseCount = AtomicInteger(0)
    val generatedPrompts = CopyOnWriteArrayList<String>()

    var onLoadHook: (suspend (LoadAttempt) -> Unit)? = null
    var loadException: ((LoadAttempt) -> Throwable?)? = null
    var outputTokens: List<String> = listOf("Hello!")

    override suspend fun load(
      path: String,
      backend: Backend,
      contextLen: Int,
      speculative: Boolean,
      numThreads: Int,
    ): Backend {
      val attempt = LoadAttempt(path, backend, contextLen, speculative)
      loadAttempts += attempt
      onLoadHook?.invoke(attempt)
      loadException?.invoke(attempt)?.let { throw it }
      val resolved = resolvedFor(backend)
      _state.value = EngineState(
        loadedModelPath = path,
        requestedBackend = backend,
        activeBackend = resolved,
        contextLen = contextFor(contextLen),
        requestedContextLen = contextLen,
        speculative = speculative,
        isGenerating = false,
        hasVision = visionFor(path),
      )
      return resolved
    }

    override fun generate(
      prompt: String,
      maxTokens: Int,
      temperature: Float,
      topP: Float,
      topK: Int,
      seed: Long,
      images: List<ImagePixels>,
      loops: Int?,
    ): Flow<GenerationEvent> = flow {
      generatedPrompts += prompt
      _state.value = _state.value.copy(isGenerating = true)
      try {
        for (tok in outputTokens) {
          emit(GenerationEvent.Token(tok))
        }
        emit(
          GenerationEvent.Done(
            EngineStats(
              activeBackend = _state.value.activeBackend ?: Backend.CPU,
              prefillTokens = 12,
              prefillMs = 5.0,
              decodeTokens = outputTokens.size,
              decodeMs = 5.0,
              outputTokens = outputTokens.size,
              cancelled = false,
            ),
          ),
        )
      } finally {
        _state.value = _state.value.copy(isGenerating = false)
      }
    }

    override fun cancel() = Unit
    override suspend fun reset() = Unit
    override suspend fun tokenize(text: String, addBos: Boolean): IntArray =
      IntArray((text.length / 4).coerceAtLeast(1))

    override suspend fun release() {
      releaseCount.incrementAndGet()
      _state.value = EngineState()
    }

    override fun close() {
      _state.value = EngineState()
    }
  }

  private data class RawResponse(
    val statusLine: String,
    val statusCode: Int,
    val headers: Map<String, List<String>>,
    val body: String,
  ) {
    fun header(name: String): String? = headers[name.lowercase()]?.firstOrNull()
    fun json(): MiniJsonValue.Obj = MiniJson.parse(body) as MiniJsonValue.Obj
  }

  private fun makeModel(
    fileName: String,
    family: ChatTemplateFamily,
    hasVision: Boolean = false,
    vulkanOnly: Boolean = false,
  ): InstalledModel {
    val file = File(tempFolder.root, fileName).apply {
      if (!exists()) writeBytes(ByteArray(32))
    }
    return InstalledModel(
      id = fileName,
      file = file,
      allFiles = listOf(file),
      format = ModelFormat.AEGON,
      sizeBytes = file.length(),
      familyLabel = fileName.removeSuffix(".aegon"),
      quantTag = "Q4",
      templateFamily = family,
      hasVision = hasVision,
      vulkanOnly = vulkanOnly,
    )
  }

  private fun startServer(
    backend: ApiBackend,
    limits: HttpLimits = HttpLimits(),
  ): Int {
    val srv = LocalApiServer(backend = backend, limits = limits, nowSec = { 1700000500L }, newId = { "chatcmpl-router-1" })
    server = srv
    return srv.start(0)
  }

  private fun sendRaw(
    port: Int,
    rawRequest: String,
    host: String = "127.0.0.1",
    timeoutMs: Int = 5000,
  ): RawResponse {
    Socket().use { socket ->
      socket.soTimeout = timeoutMs
      socket.connect(InetSocketAddress(host, port), 2000)
      val out = socket.getOutputStream()
      out.write(rawRequest.toByteArray(Charsets.UTF_8))
      out.flush()
      return readFullResponse(BufferedInputStream(socket.getInputStream()))
    }
  }

  private fun readFullResponse(input: BufferedInputStream): RawResponse {
    val (statusLine, headers) = readResponseHead(input)
    val bodyOut = ByteArrayOutputStream()
    val buf = ByteArray(4096)
    while (true) {
      val n = input.read(buf)
      if (n < 0) break
      bodyOut.write(buf, 0, n)
    }
    val code = statusLine.split(' ')[1].toInt()
    return RawResponse(statusLine, code, headers, bodyOut.toString(Charsets.UTF_8.name()))
  }

  private fun readResponseHead(input: BufferedInputStream): Pair<String, Map<String, List<String>>> {
    val statusLine = readLineCrlf(input)
    val headers = LinkedHashMap<String, MutableList<String>>()
    while (true) {
      val line = readLineCrlf(input)
      if (line.isEmpty()) break
      val colon = line.indexOf(':')
      val key = line.substring(0, colon).trim().lowercase()
      val value = line.substring(colon + 1).trim()
      headers.getOrPut(key) { ArrayList() }.add(value)
    }
    return statusLine to headers
  }

  private fun readLineCrlf(input: BufferedInputStream): String {
    val out = ByteArrayOutputStream()
    while (true) {
      val b = input.read()
      if (b < 0) break
      if (b == '\n'.code) break
      if (b != '\r'.code) out.write(b)
    }
    return out.toString(Charsets.UTF_8.name())
  }

  private fun readNextSseFrame(input: BufferedInputStream): String? {
    val lines = ArrayList<String>()
    while (true) {
      val out = ByteArrayOutputStream()
      var sawAny = false
      while (true) {
        val b = input.read()
        if (b < 0) {
          return if (!sawAny && lines.isEmpty()) null else lines.joinToString("\n")
        }
        sawAny = true
        if (b == '\n'.code) break
        if (b != '\r'.code) out.write(b)
      }
      val line = out.toString(Charsets.UTF_8.name())
      if (line.isEmpty()) {
        if (lines.isNotEmpty()) return lines.joinToString("\n")
      } else {
        lines.add(line)
      }
    }
  }

  private fun postJson(
    port: Int,
    path: String,
    jsonBody: String,
    extraHeaders: String = "",
    host: String = "127.0.0.1",
    hostHeader: String = "$host:$port",
  ): RawResponse {
    val bytes = jsonBody.toByteArray(Charsets.UTF_8)
    val req =
      "POST $path HTTP/1.1\r\n" +
        "Host: $hostHeader\r\n" +
        "Content-Type: application/json\r\n" +
        "Content-Length: ${bytes.size}\r\n" +
        extraHeaders +
        "\r\n" +
        jsonBody
    return sendRaw(port, req, host = host)
  }

  @Test
  fun modelsEndpointSupportsGetHeadReloadPost501AndBearerAuth() = runBlocking {
    val qwen = makeModel("qwen3.5-4b-q4.aegon", ChatTemplateFamily.QWEN35, hasVision = true)
    val gemma = makeModel("gemma-4-e2b-q4.aegon", ChatTemplateFamily.GEMMA4, hasVision = false)
    val reloadCalls = AtomicInteger(0)
    val engine = RouterFakeEngine()
    val session = ServerSession(
      engine = engine,
      gate = EngineGate(),
      templateFor = ToolTemplates::of,
      installedModels = { listOf(qwen, gemma) },
      activeModel = { qwen },
      settings = { AppSettings(contextSize = 8192) },
      reloadInstalledModels = {
        reloadCalls.incrementAndGet()
        listOf(qwen, gemma)
      },
    )
    val port = startServer(session)

    val listNoAuth = sendRaw(port, "GET /models HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(200, listNoAuth.statusCode)
    val data = (listNoAuth.json().entries["data"] as MiniJsonValue.Arr).items
    assertEquals(2, data.size)

    val m0 = data[0] as MiniJsonValue.Obj
    assertEquals("qwen3.5-4b-q4.aegon", (m0.entries["id"] as MiniJsonValue.Str).value)
    assertEquals("preset", (m0.entries["source"] as MiniJsonValue.Str).value)
    val st0 = m0.entries["status"] as MiniJsonValue.Obj
    assertEquals("unloaded", (st0.entries["value"] as MiniJsonValue.Str).value)
    assertEquals(false, (st0.entries["failed"] as MiniJsonValue.Bool).value)
    assertEquals(
      listOf("--ctx-size", "8192"),
      (st0.entries["args"] as MiniJsonValue.Arr).items.map { (it as MiniJsonValue.Str).value },
    )
    val meta0 = m0.entries["meta"] as MiniJsonValue.Obj
    assertEquals("8192", (meta0.entries["n_ctx"] as MiniJsonValue.Num).raw)
    val arch0 = m0.entries["architecture"] as MiniJsonValue.Obj
    assertEquals(
      listOf("text", "image"),
      (arch0.entries["input_modalities"] as MiniJsonValue.Arr).items.map { (it as MiniJsonValue.Str).value },
    )
    val outMod0 = (arch0.entries["output_modalities"] as MiniJsonValue.Arr).items.map { (it as MiniJsonValue.Str).value }
    assertEquals(listOf("text"), outMod0)
    assertFalse(outMod0.contains("decisions"))

    val headModels = sendRaw(
      port,
      "HEAD /models HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nAuthorization: Bearer local\r\n\r\n",
    )
    assertEquals(200, headModels.statusCode)
    assertEquals("", headModels.body)
    assertTrue((headModels.header("content-length")?.toInt() ?: 0) > 0)

    assertEquals(0, reloadCalls.get())
    val reloaded = sendRaw(
      port,
      "GET /models?reload=1 HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nAuthorization: Bearer custom-key\r\n\r\n",
    )
    assertEquals(200, reloaded.statusCode)
    assertEquals(1, reloadCalls.get())

    val downloadAttempt = postJson(
      port,
      "/models",
      """{"model":"org/repo:Q4_K_M"}""",
      extraHeaders = "Authorization: Bearer local\r\n",
    )
    assertEquals(501, downloadAttempt.statusCode)
    val errObj = downloadAttempt.json().entries["error"] as MiniJsonValue.Obj
    assertTrue((errObj.entries["message"] as MiniJsonValue.Str).value.isNotBlank())
  }

  @Test
  fun propsEndpointReportsAutoloadModalitiesThinkingTemplateAndDoesNotLoad() = runBlocking {
    val qwen = makeModel("qwen3.5-4b-q4.aegon", ChatTemplateFamily.QWEN35, hasVision = true)
    val gemma = makeModel("gemma-4-e2b-q4.aegon", ChatTemplateFamily.GEMMA4, hasVision = false)
    val engine = RouterFakeEngine(contextFor = { 6144 })
    val session = ServerSession(
      engine = engine,
      gate = EngineGate(),
      templateFor = ToolTemplates::of,
      installedModels = { listOf(qwen, gemma) },
      activeModel = { qwen },
      settings = { AppSettings(contextSize = 8192) },
    )
    val port = startServer(session)

    val rootProps = sendRaw(
      port,
      "GET /props HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nAuthorization: Bearer local\r\n\r\n",
    )
    assertEquals(200, rootProps.statusCode)
    val rootJson = rootProps.json()
    assertEquals(true, (rootJson.entries["models_autoload"] as MiniJsonValue.Bool).value)
    assertEquals("1", (rootJson.entries["total_slots"] as MiniJsonValue.Num).raw)
    assertEquals(MiniJsonValue.Null, rootJson.entries["model_alias"])
    val rootGen = rootJson.entries["default_generation_settings"] as MiniJsonValue.Obj
    assertEquals("8192", (rootGen.entries["n_ctx"] as MiniJsonValue.Num).raw)

    val headProps = sendRaw(port, "HEAD /props HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(200, headProps.statusCode)
    assertEquals("", headProps.body)

    val qwenPropsRes = sendRaw(
      port,
      "GET /props?model=qwen3.5-4b-q4.aegon&autoload=false HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n",
    )
    assertEquals(200, qwenPropsRes.statusCode)
    val qwenProps = qwenPropsRes.json()
    assertEquals("qwen3.5-4b-q4.aegon", (qwenProps.entries["model_alias"] as MiniJsonValue.Str).value)
    assertTrue((qwenProps.entries["chat_template"] as MiniJsonValue.Str).value.contains("enable_thinking"))
    val qwenMod = qwenProps.entries["modalities"] as MiniJsonValue.Obj
    assertEquals(true, (qwenMod.entries["vision"] as MiniJsonValue.Bool).value)
    assertEquals(false, (qwenMod.entries["audio"] as MiniJsonValue.Bool).value)
    assertEquals(0, engine.loadAttempts.size)

    val gemmaPropsRes = sendRaw(
      port,
      "GET /props?model=gemma-4-e2b-q4.aegon&autoload=false HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n",
    )
    assertEquals(200, gemmaPropsRes.statusCode)
    val gemmaProps = gemmaPropsRes.json()
    assertFalse((gemmaProps.entries["chat_template"] as MiniJsonValue.Str).value.contains("enable_thinking"))
    val gemmaMod = gemmaProps.entries["modalities"] as MiniJsonValue.Obj
    assertEquals(false, (gemmaMod.entries["vision"] as MiniJsonValue.Bool).value)
    assertEquals(0, engine.loadAttempts.size)

    val unknownProps = sendRaw(
      port,
      "GET /props?model=does-not-exist&autoload=false HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n",
    )
    assertEquals(404, unknownProps.statusCode)
    val err = unknownProps.json().entries["error"] as MiniJsonValue.Obj
    assertEquals("model_not_found", (err.entries["code"] as MiniJsonValue.Str).value)

    engine.load(qwen.file.absolutePath, Backend.AUTO, 8192, true)
    val loadedQwenProps = sendRaw(
      port,
      "GET /props?model=qwen3.5-4b-q4.aegon&autoload=false HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n",
    ).json()
    val loadedGen = loadedQwenProps.entries["default_generation_settings"] as MiniJsonValue.Obj
    assertEquals("6144", (loadedGen.entries["n_ctx"] as MiniJsonValue.Num).raw)
  }

  @Test
  fun loadUnloadSwitchFailureBusyAndCancelFlow() = runBlocking {
    val modelA = makeModel("qwen3.5-2b-q4.aegon", ChatTemplateFamily.QWEN35)
    val modelB = makeModel("gemma-4-e2b-q4.aegon", ChatTemplateFamily.GEMMA4)
    val engine = RouterFakeEngine()
    val gate = EngineGate()
    val session = ServerSession(
      engine = engine,
      gate = gate,
      templateFor = ToolTemplates::of,
      installedModels = { listOf(modelA, modelB) },
      activeModel = { modelA },
      settings = { AppSettings(backend = Backend.AUTO, contextSize = 4096) },
    )
    val port = startServer(session)

    val badBody = postJson(port, "/models/load", """{"wrong":"x"}""")
    assertEquals(400, badBody.statusCode)

    val unknown = postJson(port, "/models/load", """{"model":"missing.aegon"}""")
    assertEquals(404, unknown.statusCode)

    val loadEntered = CompletableDeferred<Unit>()
    val releaseLoad = CompletableDeferred<Unit>()
    engine.onLoadHook = {
      loadEntered.complete(Unit)
      releaseLoad.await()
    }

    val loadA = postJson(port, "/models/load", """{"model":"qwen3.5-2b-q4.aegon"}""")
    assertEquals(200, loadA.statusCode)
    withTimeout(2_000L) { loadEntered.await() }

    val duringLoad = sendRaw(port, "GET /models HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n").json()
    val entriesDuring = (duringLoad.entries["data"] as MiniJsonValue.Arr).items.map { it as MiniJsonValue.Obj }
    val statusA = entriesDuring.first { (it.entries["id"] as MiniJsonValue.Str).value == modelA.id }
      .entries["status"] as MiniJsonValue.Obj
    assertEquals("loading", (statusA.entries["value"] as MiniJsonValue.Str).value)

    val busyWhileLoading = postJson(port, "/models/load", """{"model":"gemma-4-e2b-q4.aegon"}""")
    assertEquals(503, busyWhileLoading.statusCode)

    releaseLoad.complete(Unit)
    withTimeout(3_000L) {
      while (true) {
        val list = session.models()
        if (list.first { it.id == modelA.id }.status == ApiModelLoadState.LOADED) break
        kotlinx.coroutines.delay(20L)
      }
    }

    engine.onLoadHook = null
    val loadB = postJson(port, "/models/load", """{"model":"gemma-4-e2b-q4.aegon"}""")
    assertEquals(200, loadB.statusCode)
    withTimeout(3_000L) {
      while (true) {
        val list = session.models()
        val a = list.first { it.id == modelA.id }
        val b = list.first { it.id == modelB.id }
        if (a.status == ApiModelLoadState.UNLOADED && b.status == ApiModelLoadState.LOADED) break
        kotlinx.coroutines.delay(20L)
      }
    }

    val unloadNonLoaded = postJson(port, "/models/unload", """{"model":"qwen3.5-2b-q4.aegon"}""")
    assertEquals(200, unloadNonLoaded.statusCode)
    val unloadUnknown = postJson(port, "/models/unload", """{"model":"nope.aegon"}""")
    assertEquals(200, unloadUnknown.statusCode)
    val unloadBad = postJson(port, "/models/unload", """{}""")
    assertEquals(400, unloadBad.statusCode)

    val unloadB = postJson(port, "/models/unload", """{"model":"gemma-4-e2b-q4.aegon"}""")
    assertEquals(200, unloadB.statusCode)
    assertEquals(ApiModelLoadState.UNLOADED, session.models().first { it.id == modelB.id }.status)
    assertFalse(engine.isLoaded)

    val benchEntered = CompletableDeferred<Unit>()
    val releaseBench = CompletableDeferred<Unit>()
    val benchJob = launch(Dispatchers.Default) {
      gate.withEngine(EngineOwner.BENCH) {
        benchEntered.complete(Unit)
        releaseBench.await()
      }
    }
    benchEntered.await()
    val loadDuringBench = postJson(port, "/models/load", """{"model":"qwen3.5-2b-q4.aegon"}""")
    assertEquals(503, loadDuringBench.statusCode)
    assertEquals("benchmark_running", ((loadDuringBench.json().entries["error"] as MiniJsonValue.Obj).entries["code"] as MiniJsonValue.Str).value)
    releaseBench.complete(Unit)
    benchJob.join()

    engine.load(modelA.file.absolutePath, Backend.AUTO, 4096, true)
    val unloadBenchEntered = CompletableDeferred<Unit>()
    val unloadBenchRelease = CompletableDeferred<Unit>()
    val unloadBenchJob = launch(Dispatchers.Default) {
      gate.withEngine(EngineOwner.BENCH) {
        unloadBenchEntered.complete(Unit)
        unloadBenchRelease.await()
      }
    }
    unloadBenchEntered.await()
    val unloadDuringBench = postJson(port, "/models/unload", """{"model":"qwen3.5-2b-q4.aegon"}""")
    assertEquals(503, unloadDuringBench.statusCode)
    assertEquals(
      "benchmark_running",
      ((unloadDuringBench.json().entries["error"] as MiniJsonValue.Obj).entries["code"] as MiniJsonValue.Str).value,
    )
    unloadBenchRelease.complete(Unit)
    unloadBenchJob.join()

    val unloadBusyEntered = CompletableDeferred<Unit>()
    val unloadBusyRelease = CompletableDeferred<Unit>()
    val unloadBusyJob = launch(Dispatchers.Default) {
      gate.withEngine(EngineOwner.SERVER) {
        unloadBusyEntered.complete(Unit)
        unloadBusyRelease.await()
      }
    }
    unloadBusyEntered.await()
    val unloadDuringBusy = postJson(port, "/models/unload", """{"model":"qwen3.5-2b-q4.aegon"}""")
    assertEquals(503, unloadDuringBusy.statusCode)
    assertEquals(
      "server_busy",
      ((unloadDuringBusy.json().entries["error"] as MiniJsonValue.Obj).entries["code"] as MiniJsonValue.Str).value,
    )
    unloadBusyRelease.complete(Unit)
    unloadBusyJob.join()
    engine.release()

    engine.loadException = { RuntimeException("corrupted weights") }
    val failLoad = postJson(port, "/models/load", """{"model":"qwen3.5-2b-q4.aegon"}""")
    assertEquals(200, failLoad.statusCode)
    withTimeout(3_000L) {
      while (true) {
        val m = session.models().first { it.id == modelA.id }
        if (m.status == ApiModelLoadState.UNLOADED && m.failed) break
        kotlinx.coroutines.delay(20L)
      }
    }
    val failedEntry = (sendRaw(port, "GET /models HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n").json()
      .entries["data"] as MiniJsonValue.Arr).items
      .map { it as MiniJsonValue.Obj }
      .first { (it.entries["id"] as MiniJsonValue.Str).value == modelA.id }
    val failedStatus = failedEntry.entries["status"] as MiniJsonValue.Obj
    assertEquals(true, (failedStatus.entries["failed"] as MiniJsonValue.Bool).value)
    assertTrue((failedStatus.entries["error"] as MiniJsonValue.Str).value.contains("corrupted weights"))

    engine.loadException = null
    val cancelEntered = CompletableDeferred<Unit>()
    val cancelGate = CompletableDeferred<Unit>()
    engine.onLoadHook = {
      cancelEntered.complete(Unit)
      cancelGate.await()
    }
    assertEquals(200, postJson(port, "/models/load", """{"model":"qwen3.5-2b-q4.aegon"}""").statusCode)
    withTimeout(2_000L) { cancelEntered.await() }
    assertEquals(200, postJson(port, "/models/unload", """{"model":"qwen3.5-2b-q4.aegon"}""").statusCode)
    withTimeout(3_000L) {
      while (true) {
        val m = session.models().first { it.id == modelA.id }
        if (m.status == ApiModelLoadState.UNLOADED) break
        kotlinx.coroutines.delay(20L)
      }
    }
    val afterCancel = session.models().first { it.id == modelA.id }
    assertEquals(ApiModelLoadState.UNLOADED, afterCancel.status)
    assertFalse("Cancelled load must not be marked failed", afterCancel.failed)
    assertFalse(engine.isLoaded)
  }

  @Test
  fun modelSseStreamsStatusFramesKeepAlivesDoesNotBlockChatAndTearsDown() = runBlocking {
    val modelA = makeModel("qwen3.5-2b-q4.aegon", ChatTemplateFamily.QWEN35)
    val engine = RouterFakeEngine()
    val session = ServerSession(
      engine = engine,
      gate = EngineGate(),
      templateFor = ToolTemplates::of,
      installedModels = { listOf(modelA) },
      activeModel = { modelA },
      settings = { AppSettings(backend = Backend.AUTO, contextSize = 4096) },
    )
    val port = startServer(
      session,
      limits = HttpLimits(maxConnections = 1, maxSseConnections = 2, sseKeepAliveMs = 120L),
    )

    val sseSocket = Socket()
    sseSocket.soTimeout = 4000
    sseSocket.connect(InetSocketAddress("127.0.0.1", port), 2000)
    try {
      sseSocket.getOutputStream().write(
        (
          "GET /models/sse HTTP/1.1\r\n" +
            "Host: 127.0.0.1:$port\r\n" +
            "Authorization: Bearer local\r\n\r\n"
          ).toByteArray(Charsets.US_ASCII),
      )
      sseSocket.getOutputStream().flush()
      val sseIn = BufferedInputStream(sseSocket.getInputStream())
      val (statusLine, headers) = readResponseHead(sseIn)
      assertTrue(statusLine.startsWith("HTTP/1.1 200"))
      assertEquals("text/event-stream", headers["content-type"]?.firstOrNull())

      val healthWhileSseOpen = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
      assertEquals(200, healthWhileSseOpen.statusCode)

      val sse2 = Socket()
      sse2.soTimeout = 4000
      sse2.connect(InetSocketAddress("127.0.0.1", port), 2000)
      try {
        sse2.getOutputStream().write(
          "GET /models/sse HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n".toByteArray(Charsets.US_ASCII),
        )
        sse2.getOutputStream().flush()
        val (s2Line, _) = readResponseHead(BufferedInputStream(sse2.getInputStream()))
        assertTrue(s2Line.startsWith("HTTP/1.1 200"))

        val sse3 = sendRaw(port, "GET /models/sse HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
        assertEquals(503, sse3.statusCode)
      } finally {
        runCatching { sse2.close() }
      }

      assertEquals(200, postJson(port, "/models/load", """{"model":"qwen3.5-2b-q4.aegon"}""").statusCode)

      val statuses = ArrayList<String>()
      var sawPing = false
      withTimeout(4_000L) {
        while (!(sawPing && statuses.contains("loading") && statuses.contains("loaded"))) {
          val frame = readNextSseFrame(sseIn) ?: break
          if (frame.startsWith(": ping")) {
            sawPing = true
          } else if (frame.startsWith("data:")) {
            val payload = frame.removePrefix("data:").trimStart()
            val obj = MiniJson.parse(payload) as MiniJsonValue.Obj
            assertEquals("qwen3.5-2b-q4.aegon", (obj.entries["model"] as MiniJsonValue.Str).value)
            assertEquals("model_status", (obj.entries["event"] as MiniJsonValue.Str).value)
            val data = obj.entries["data"] as MiniJsonValue.Obj
            statuses += (data.entries["status"] as MiniJsonValue.Str).value
          }
        }
      }
      assertTrue("Expected keep-alive ping on /models/sse", sawPing)
      assertTrue("Expected loading status on /models/sse, got $statuses", statuses.contains("loading"))
      assertTrue("Expected loaded status on /models/sse, got $statuses", statuses.contains("loaded"))

      assertEquals(200, postJson(port, "/models/unload", """{"model":"qwen3.5-2b-q4.aegon"}""").statusCode)
      var sawUnloaded = false
      withTimeout(4_000L) {
        while (!sawUnloaded) {
          val frame = readNextSseFrame(sseIn) ?: break
          if (frame.startsWith("data:")) {
            val payload = frame.removePrefix("data:").trimStart()
            val obj = MiniJson.parse(payload) as MiniJsonValue.Obj
            val data = obj.entries["data"] as MiniJsonValue.Obj
            if ((data.entries["status"] as MiniJsonValue.Str).value == "unloaded") {
              sawUnloaded = true
            }
          }
        }
      }
      assertTrue("Expected unloaded status on /models/sse", sawUnloaded)
    } finally {
      runCatching { sseSocket.close() }
    }

    val sseStopSocket = Socket()
    sseStopSocket.soTimeout = 3000
    sseStopSocket.connect(InetSocketAddress("127.0.0.1", port), 2000)
    try {
      sseStopSocket.getOutputStream().write(
        "GET /models/sse HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n".toByteArray(Charsets.US_ASCII),
      )
      sseStopSocket.getOutputStream().flush()
      val stopIn = BufferedInputStream(sseStopSocket.getInputStream())
      val (line, _) = readResponseHead(stopIn)
      assertTrue(line.startsWith("HTTP/1.1 200"))

      val stoppedLatch = CountDownLatch(1)
      val stopThread = Thread {
        server?.stop()
        stoppedLatch.countDown()
      }
      stopThread.start()
      assertTrue("server.stop() should tear down open SSE promptly", stoppedLatch.await(3, TimeUnit.SECONDS))
      assertNull(readNextSseFrame(stopIn))
    } finally {
      runCatching { sseStopSocket.close() }
    }
  }

  @Test
  fun chatCompletionsAliasAndThinkingKwargsWorkWithBearerAuth() = runBlocking {
    val qwen = makeModel("qwen3.5-4b-q4.aegon", ChatTemplateFamily.QWEN35)
    val engine = RouterFakeEngine().apply {
      outputTokens = listOf("Let me calculate.", "</think>", "The answer is 42.")
    }
    val session = ServerSession(
      engine = engine,
      gate = EngineGate(),
      templateFor = ToolTemplates::of,
      installedModels = { listOf(qwen) },
      activeModel = { qwen },
      settings = { AppSettings(backend = Backend.AUTO) },
    )
    val port = startServer(session)

    val res = postJson(
      port,
      "/chat/completions",
      """{"model":"qwen3.5-4b-q4.aegon","messages":[{"role":"user","content":"Meaning?"}],"chat_template_kwargs":{"enable_thinking":true}}""",
      extraHeaders = "Authorization: Bearer local\r\n",
    )
    assertEquals(200, res.statusCode)
    val root = res.json()
    val choice = (root.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj
    val msg = choice.entries["message"] as MiniJsonValue.Obj
    assertEquals("The answer is 42.", (msg.entries["content"] as MiniJsonValue.Str).value)
    assertEquals("Let me calculate.", (msg.entries["reasoning_content"] as MiniJsonValue.Str).value.trim())
    assertTrue(engine.generatedPrompts.single().endsWith("<|im_start|>assistant\n<think>\n"))

    val streamRes = postJson(
      port,
      "/chat/completions",
      """{"model":"qwen3.5-4b-q4.aegon","messages":[{"role":"user","content":"Stream it"}],"stream":true}""",
      extraHeaders = "Authorization: Bearer custom-key\r\n",
    )
    assertEquals(200, streamRes.statusCode)
    assertEquals("text/event-stream", streamRes.header("content-type"))
    assertTrue(streamRes.body.contains("data: [DONE]"))
  }

  @Test
  fun bindsIpv6LoopbackBestEffortAcceptsIpv6HostAndOriginAndRebindsCleanly() = runBlocking {
    val qwen = makeModel("qwen3.5-2b-q4.aegon", ChatTemplateFamily.QWEN35)
    val session = ServerSession(
      engine = RouterFakeEngine(),
      gate = EngineGate(),
      templateFor = ToolTemplates::of,
      installedModels = { listOf(qwen) },
      activeModel = { qwen },
      settings = { AppSettings() },
    )
    val port = startServer(session)

    val v6HostCheck = sendRaw(
      port,
      "GET /models HTTP/1.1\r\nHost: [::1]:$port\r\nOrigin: http://[::1]:3000\r\n\r\n",
    )
    assertEquals(200, v6HostCheck.statusCode)

    val boundV6 = server!!.boundIpv6Address
    if (boundV6 != null) {
      assertTrue(boundV6 is Inet6Address)
      assertTrue(boundV6.isLoopbackAddress)
      val v6Res = sendRaw(
        port = port,
        host = "::1",
        rawRequest = "GET /models HTTP/1.1\r\nHost: [::1]:$port\r\nOrigin: http://[::1]:3000\r\n\r\n",
      )
      assertEquals(200, v6Res.statusCode)
      val data = (v6Res.json().entries["data"] as MiniJsonValue.Arr).items
      assertEquals(1, data.size)

      val v6NoPort = sendRaw(
        port = port,
        host = "::1",
        rawRequest = "GET /health HTTP/1.1\r\nHost: [::1]\r\n\r\n",
      )
      assertEquals(200, v6NoPort.statusCode)
    }

    val srv = server!!
    srv.stop()
    assertNull(srv.boundIpv6Address)

    val rebound = LocalApiServer(session)
    server = rebound
    assertEquals(port, rebound.start(port))
    if (rebound.boundIpv6Address != null) {
      val v6After = sendRaw(
        port = port,
        host = "::1",
        rawRequest = "GET /health HTTP/1.1\r\nHost: [::1]:$port\r\n\r\n",
      )
      assertEquals(200, v6After.statusCode)
    }
  }

  @Test
  fun autoBackendFallsBackToCpuOnPinnedMemoryGuardAndReusesCpuSession() = runBlocking {
    val pinnedErr =
      "model needs 1.2 GB of pinned memory, 1.0 GB available (MemAvailable 2.5 GB - 1.5 GB margin); try --backend cpu"
    val standardModel = makeModel("qwen3.5-4b-q4.aegon", ChatTemplateFamily.QWEN35, vulkanOnly = false)
    val vulkanOnlyModel = makeModel("granite-4.2-8b-q4.aegon", ChatTemplateFamily.GRANITE4, vulkanOnly = true)

    val engine = RouterFakeEngine(
      resolvedFor = { b -> if (b == Backend.CPU) Backend.CPU else b },
    ).apply {
      loadException = { attempt ->
        if (attempt.backend != Backend.CPU) {
          AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, pinnedErr)
        } else {
          null
        }
      }
    }
    val session = ServerSession(
      engine = engine,
      gate = EngineGate(),
      templateFor = ToolTemplates::of,
      installedModels = { listOf(standardModel, vulkanOnlyModel) },
      activeModel = { standardModel },
      settings = { AppSettings(backend = Backend.AUTO, contextSize = 4096) },
    )

    val seenGeneratingBackends = CopyOnWriteArrayList<String>()
    val activityJob = launch(Dispatchers.Default) {
      session.activity.collect { act ->
        if (act is ServerActivity.Generating) {
          seenGeneratingBackends += act.backend
        }
      }
    }
    try {
      val events1 = session.chat(
        ApiChatRequest(
          model = vulkanOnlyModel.id,
          messages = listOf(ApiMessage(ApiRole.USER, "Hi")),
        ),
      ).toList()
      assertEquals("Hello!", events1.filterIsInstance<ApiChatEvent.Content>().joinToString("") { it.text })
      assertEquals(listOf(Backend.VULKAN, Backend.CPU), engine.loadAttempts.map { it.backend })
      assertEquals("cpu", session.health().backend)
      val modelsAfterChat = session.models()
      val graniteEntry = modelsAfterChat.first { it.id == vulkanOnlyModel.id }
      assertEquals(ApiModelLoadState.LOADED, graniteEntry.status)
      assertEquals("cpu", graniteEntry.backend)
      if (seenGeneratingBackends.isNotEmpty()) {
        assertTrue(seenGeneratingBackends.all { it == Backend.CPU.badgeLabel })
      }
    } finally {
      activityJob.cancel()
    }

    val events2 = session.chat(
      ApiChatRequest(
        model = vulkanOnlyModel.id,
        messages = listOf(
          ApiMessage(ApiRole.USER, "Hi"),
          ApiMessage(ApiRole.ASSISTANT, "Hello!"),
          ApiMessage(ApiRole.USER, "Next"),
        ),
      ),
    ).toList()
    assertEquals("Hello!", events2.filterIsInstance<ApiChatEvent.Content>().joinToString("") { it.text })
    assertEquals(
      "Second turn must reuse CPU fallback session without retrying Vulkan",
      2,
      engine.loadAttempts.size,
    )
    assertTrue("Second turn should reuse KV cache", session.lastKvDecision is KvDecision.Reuse)

    engine.loadAttempts.clear()
    session.loadModel(standardModel.id)
    withTimeout(3_000L) {
      while (session.models().first { it.id == standardModel.id }.status != ApiModelLoadState.LOADED) {
        kotlinx.coroutines.delay(20L)
      }
    }
    assertEquals(listOf(Backend.AUTO, Backend.CPU), engine.loadAttempts.map { it.backend })
    assertEquals("cpu", session.health().backend)
    assertEquals("cpu", session.models().first { it.id == standardModel.id }.backend)

    engine.loadAttempts.clear()
    session.unloadModel(standardModel.id)
    engine.loadException = { attempt ->
      if (attempt.backend != Backend.CPU) {
        AegonNativeException(AegonNative.STATUS_ERR_OUT_OF_MEMORY, "out of memory")
      } else {
        null
      }
    }
    session.loadModel(standardModel.id)
    withTimeout(3_000L) {
      while (session.models().first { it.id == standardModel.id }.status != ApiModelLoadState.LOADED) {
        kotlinx.coroutines.delay(20L)
      }
    }
    assertEquals(listOf(Backend.AUTO, Backend.CPU), engine.loadAttempts.map { it.backend })
  }

  @Test
  fun forcedBackendDoesNotFallBackAndRewritesCliHintForAppUsers() = runBlocking {
    val pinnedErr =
      "model needs 1.2 GB of pinned memory, 1.0 GB available (MemAvailable 2.5 GB - 1.5 GB margin); try --backend cpu"
    val model = makeModel("qwen3.5-4b-q4.aegon", ChatTemplateFamily.QWEN35)

    for (forced in listOf(Backend.HEXAGON, Backend.VULKAN)) {
      val engine = RouterFakeEngine().apply {
        loadException = { AegonNativeException(AegonNative.STATUS_ERR_HARDWARE_FAILED, pinnedErr) }
      }
      val session = ServerSession(
        engine = engine,
        gate = EngineGate(),
        templateFor = ToolTemplates::of,
        installedModels = { listOf(model) },
        activeModel = { model },
        settings = { AppSettings(backend = forced) },
      )

      try {
        session.chat(
          ApiChatRequest(
            model = model.id,
            messages = listOf(ApiMessage(ApiRole.USER, "Hi")),
          ),
        ).toList()
        fail("Expected model_load_failed for forced backend $forced")
      } catch (e: ApiException) {
        assertEquals(503, e.status)
        assertEquals("model_load_failed", e.code)
        val msg = e.message.orEmpty()
        assertTrue("Expected pinned memory detail: $msg", msg.contains("pinned memory"))
        assertFalse("Must not contain CLI --backend flag: $msg", msg.contains("--backend"))
        assertTrue(
          "Expected actionable app settings hint: $msg",
          msg.contains("switch the backend to CPU or Auto in Aegon settings"),
        )
      }
      assertEquals(listOf(forced), engine.loadAttempts.map { it.backend })
    }

    val nonOomEngine = RouterFakeEngine().apply {
      loadException = { AegonNativeException(AegonNative.STATUS_ERR_MODEL_INVALID, "invalid magic bytes") }
    }
    val autoSession = ServerSession(
      engine = nonOomEngine,
      gate = EngineGate(),
      templateFor = ToolTemplates::of,
      installedModels = { listOf(model) },
      activeModel = { model },
      settings = { AppSettings(backend = Backend.AUTO) },
    )
    try {
      autoSession.chat(
        ApiChatRequest(model = model.id, messages = listOf(ApiMessage(ApiRole.USER, "Hi"))),
      ).toList()
      fail("Non-pinned-memory error must not fall back to CPU")
    } catch (e: ApiException) {
      assertEquals(503, e.status)
      assertTrue(e.message.orEmpty().contains("invalid magic bytes"))
    }
    assertEquals(listOf(Backend.AUTO), nonOomEngine.loadAttempts.map { it.backend })
  }

  @Test
  fun ipv6AvailableCheckUsesLoopbackAddress() {
    val v6 = InetAddress.getByAddress("localhost", byteArrayOf(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1))
    assertTrue(v6.isLoopbackAddress)
  }
}
