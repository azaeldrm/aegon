package dev.aegon.chat.server

import dev.aegon.chat.chat.ChatController
import dev.aegon.chat.chat.ChatTemplate
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.AegonNative
import dev.aegon.chat.engine.AegonNativeBridge
import dev.aegon.chat.engine.AegonNativeException
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ChatEngine
import dev.aegon.chat.engine.EngineReloadSignal
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.EngineStats
import dev.aegon.chat.engine.GenerationEvent
import dev.aegon.chat.engine.ImagePixels
import dev.aegon.chat.engine.LowMemoryLoadException
import dev.aegon.chat.engine.NativeStats
import dev.aegon.chat.engine.NativeVisionStats
import dev.aegon.chat.engine.TokenCallback
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import dev.aegon.chat.models.ModelFormat
import dev.aegon.chat.settings.AppSettings
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

@OptIn(ExperimentalCoroutinesApi::class)
class ServerSessionTest {

  @get:Rule
  val tempFolder = TemporaryFolder()

  private data class GenerateCall(
    val prompt: String,
    val maxTokens: Int,
    val temperature: Float,
    val topP: Float,
    val topK: Int,
    val seed: Long,
  )

  private data class LoadCall(
    val path: String,
    val backend: Backend,
    val contextLen: Int,
    val speculative: Boolean,
  )

  private class StrictFakeChatEngine(
    var resolvedBackend: Backend = Backend.VULKAN,
    var maxContextLimit: Int? = null,
  ) : ChatEngine {
    private val _state = MutableStateFlow(EngineState())
    override val state: StateFlow<EngineState> = _state.asStateFlow()
    override val loadedModelPath: String? get() = _state.value.loadedModelPath
    override val activeBackend: Backend? get() = _state.value.activeBackend
    override val requestedBackend: Backend? get() = _state.value.requestedBackend
    override val isLoaded: Boolean get() = _state.value.isLoaded
    override val isGenerating: Boolean get() = _state.value.isGenerating
    override val hasVision: Boolean get() = _state.value.hasVision

    private val activeOp = AtomicReference<String?>(null)
    val loadCalls = CopyOnWriteArrayList<LoadCall>()
    val generateCalls = CopyOnWriteArrayList<GenerateCall>()
    val resetCount = AtomicInteger(0)
    val cancelCount = AtomicInteger(0)
    val releaseCount = AtomicInteger(0)

    var loadError: Throwable? = null
    var onLoad: (suspend () -> Unit)? = null
    var onCancel: (() -> Unit)? = null
    var onRelease: (() -> Unit)? = null
    var tokenizer: (String, Boolean) -> IntArray = { text, _ -> IntArray((text.length / 4).coerceAtLeast(1)) }
    var generator: suspend (
      call: GenerateCall,
      isCancelled: () -> Boolean,
      emit: suspend (GenerationEvent) -> Unit,
    ) -> Unit = { _, _, emit ->
      emit(GenerationEvent.Token("Hello "))
      emit(GenerationEvent.Token("world"))
      emit(
        GenerationEvent.Done(
          EngineStats(
            activeBackend = resolvedBackend,
            prefillTokens = 20,
            prefillMs = 10.0,
            decodeTokens = 2,
            decodeMs = 5.0,
            outputTokens = 2,
            cancelled = false,
          ),
        ),
      )
    }

    @Volatile private var currentRunCancelled = false

    private fun enterExclusive(op: String) {
      val prev = activeOp.compareAndExchange(null, op)
      if (prev != null) {
        throw AssertionError("Overlapping engine call: '$op' started while '$prev' is still active")
      }
    }

    private fun exitExclusive(op: String) {
      check(activeOp.compareAndSet(op, null)) { "Engine op mismatch releasing '$op'" }
    }

    override suspend fun load(
      path: String,
      backend: Backend,
      contextLen: Int,
      speculative: Boolean,
      numThreads: Int,
    ): Backend {
      enterExclusive("load")
      try {
        loadCalls += LoadCall(path, backend, contextLen, speculative)
        onLoad?.invoke()
        loadError?.let { throw it }
        val effectiveCtx = maxContextLimit?.let { minOf(contextLen, it) } ?: contextLen
        _state.value = EngineState(
          loadedModelPath = path,
          requestedBackend = backend,
          activeBackend = resolvedBackend,
          contextLen = effectiveCtx,
          requestedContextLen = contextLen,
          speculative = speculative,
          isGenerating = false,
          hasVision = false,
        )
        return resolvedBackend
      } finally {
        exitExclusive("load")
      }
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
      enterExclusive("generate")
      currentRunCancelled = false
      val call = GenerateCall(prompt, maxTokens, temperature, topP, topK, seed)
      generateCalls += call
      _state.value = _state.value.copy(isGenerating = true)
      try {
        generator(call, { currentRunCancelled }) { event -> emit(event) }
      } finally {
        _state.value = _state.value.copy(isGenerating = false)
        exitExclusive("generate")
      }
    }

    override fun cancel() {
      cancelCount.incrementAndGet()
      currentRunCancelled = true
      onCancel?.invoke()
    }

    override suspend fun reset() {
      enterExclusive("reset")
      try {
        resetCount.incrementAndGet()
      } finally {
        exitExclusive("reset")
      }
    }

    override suspend fun tokenize(text: String, addBos: Boolean): IntArray {
      enterExclusive("tokenize")
      try {
        return tokenizer(text, addBos)
      } finally {
        exitExclusive("tokenize")
      }
    }

    override suspend fun release() {
      releaseCount.incrementAndGet()
      currentRunCancelled = true
      _state.value = EngineState()
      onRelease?.invoke()
    }

    override fun close() {
      _state.value = EngineState()
    }
  }

  private class FakeToolTemplate(private val family: ChatTemplateFamily) : ToolTemplate {
    override fun prompt(
      messages: List<ApiMessage>,
      tools: List<ApiTool>,
      choice: ApiToolChoice,
    ): String = buildString {
      append("PROMPT[$family|tools=${if (choice is ApiToolChoice.None) 0 else tools.size}|choice=$choice]:")
      for (m in messages) {
        append("[${m.role}:${m.content}")
        if (m.toolCalls.isNotEmpty()) {
          append("|calls=${m.toolCalls.joinToString(",") { it.name }}")
        }
        append("]")
      }
    }

    override fun continuation(
      answer: ApiMessage,
      added: List<ApiMessage>,
      tools: List<ApiTool>,
      choice: ApiToolChoice,
    ): String = buildString {
      append("CONT[$family|choice=$choice]:")
      for (m in added) {
        append("[${m.role}:${m.content}]")
      }
    }

    override fun assistantPrefix(tools: List<ApiTool>, choice: ApiToolChoice): String = ""

    override fun parser(tools: List<ApiTool>, choice: ApiToolChoice): ToolOutputParser =
      object : ToolOutputParser {
        private val buf = StringBuilder()
        private var inThink = false

        override fun feed(text: String): List<ParsedPart> {
          buf.append(text)
          return drain(final = false)
        }

        override fun finish(): List<ParsedPart> = drain(final = true)

        private fun drain(final: Boolean): List<ParsedPart> {
          val out = mutableListOf<ParsedPart>()
          while (buf.isNotEmpty()) {
            if (inThink) {
              val endIdx = buf.indexOf("</think>")
              if (endIdx >= 0) {
                if (endIdx > 0) out += ParsedPart.Reasoning(buf.substring(0, endIdx))
                buf.delete(0, endIdx + "</think>".length)
                inThink = false
                continue
              }
              if (final) {
                out += ParsedPart.Reasoning(buf.toString())
                buf.setLength(0)
              }
              break
            }

            val thinkIdx = buf.indexOf("<think>")
            val callIdx = buf.indexOf("[CALL:")
            val nextSpecial = listOf(thinkIdx, callIdx).filter { it >= 0 }.minOrNull()

            if (nextSpecial != null) {
              if (nextSpecial > 0) {
                out += ParsedPart.Content(buf.substring(0, nextSpecial))
                buf.delete(0, nextSpecial)
              }
              if (buf.startsWith("<think>")) {
                buf.delete(0, "<think>".length)
                inThink = true
                continue
              }
              if (buf.startsWith("[CALL:")) {
                val closeIdx = buf.indexOf("]")
                if (closeIdx < 0) {
                  if (final) {
                    out += ParsedPart.Content(buf.toString())
                    buf.setLength(0)
                  }
                  break
                }
                val body = buf.substring("[CALL:".length, closeIdx)
                buf.delete(0, closeIdx + 1)
                val colon = body.indexOf(':')
                val name = body.substring(0, colon)
                val args = MiniJson.parse(body.substring(colon + 1)) as MiniJsonValue.Obj
                out += ParsedPart.Call(name, args)
                continue
              }
            }

            val hold = if (final) 0 else partialTagSuffix(buf)
            val safe = buf.length - hold
            if (safe > 0) {
              out += ParsedPart.Content(buf.substring(0, safe))
              buf.delete(0, safe)
            }
            break
          }
          return out
        }

        private fun partialTagSuffix(s: CharSequence): Int {
          val tags = listOf("<think>", "[CALL:")
          val maxLen = minOf(s.length, tags.maxOf { it.length } - 1)
          for (len in maxLen downTo 1) {
            val start = s.length - len
            if (tags.any { it.length > len && s.regionMatches(start, it, 0, len) }) {
              return len
            }
          }
          return 0
        }
      }
  }

  private fun model(
    id: String = "Qwen3.5-2B-q4.aegon",
    family: ChatTemplateFamily = ChatTemplateFamily.QWEN35,
    vulkanOnly: Boolean = false,
  ): InstalledModel = InstalledModel(
    id = id,
    file = File("/tmp/models/$id"),
    allFiles = listOf(File("/tmp/models/$id")),
    format = ModelFormat.AEGON,
    sizeBytes = 1_500_000_000L,
    familyLabel = id.removeSuffix(".aegon"),
    quantTag = "q4",
    templateFamily = family,
    vulkanOnly = vulkanOnly,
  )

  private fun jsonObj(raw: String): MiniJsonValue.Obj = MiniJson.parse(raw) as MiniJsonValue.Obj

  private val sampleTool = ApiTool(
    name = "get_weather",
    description = "Get weather",
    parameters = jsonObj("""{"type":"object"}"""),
    raw = jsonObj("""{"type":"function","function":{"name":"get_weather"}}"""),
  )

  private fun newSession(
    engine: ChatEngine,
    gate: EngineGate = EngineGate(),
    models: () -> List<InstalledModel> = { listOf(model()) },
    active: () -> InstalledModel? = { models().firstOrNull() },
    settings: () -> AppSettings = { AppSettings() },
    limits: QueueLimits = QueueLimits(maxWaiting = 4, waitMs = 60_000L),
    callIdGenerator: () -> String = ServerSession::randomCallId,
  ): ServerSession = ServerSession(
    engine = engine,
    gate = gate,
    templateFor = { FakeToolTemplate(it) },
    installedModels = { models() },
    activeModel = active,
    settings = settings,
    limits = limits,
    callIdGenerator = callIdGenerator,
  )

  private fun req(
    text: String,
    model: String? = null,
    tools: List<ApiTool> = emptyList(),
    toolChoice: ApiToolChoice = ApiToolChoice.Auto,
    maxTokens: Int? = null,
    temperature: Float? = null,
    topP: Float? = null,
    seed: Long? = null,
    stop: List<String> = emptyList(),
  ): ApiChatRequest = ApiChatRequest(
    model = model,
    messages = listOf(ApiMessage(ApiRole.USER, text)),
    tools = tools,
    toolChoice = toolChoice,
    maxTokens = maxTokens,
    temperature = temperature,
    topP = topP,
    seed = seed,
    stop = stop,
  )

  private suspend fun collectApiError(flow: Flow<ApiChatEvent>): Pair<List<ApiChatEvent>, ApiException> {
    val events = mutableListOf<ApiChatEvent>()
    try {
      flow.collect { events += it }
      fail("Expected ApiException")
      error("unreachable")
    } catch (e: ApiException) {
      return events to e
    }
  }

  @Test
  fun serializesThreeParallelRequestsInStrictFifoOrder() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    val session = newSession(engine, gate)

    val r1Started = CompletableDeferred<Unit>()
    val r1Release = CompletableDeferred<Unit>()
    val completedOrder = CopyOnWriteArrayList<String>()

    engine.generator = { call, _, emit ->
      val label = when {
        call.prompt.contains("REQ-1") -> "REQ-1"
        call.prompt.contains("REQ-2") -> "REQ-2"
        else -> "REQ-3"
      }
      if (label == "REQ-1") {
        r1Started.complete(Unit)
        r1Release.await()
      }
      emit(GenerationEvent.Token("ans-$label"))
      emit(
        GenerationEvent.Done(
          EngineStats(
            activeBackend = Backend.VULKAN,
            prefillTokens = 10,
            prefillMs = 5.0,
            decodeTokens = 1,
            decodeMs = 5.0,
            outputTokens = 1,
          ),
        ),
      )
      completedOrder += label
    }

    val d1 = async { session.chat(req("REQ-1")).toList() }
    r1Started.await()

    val d2 = async { session.chat(req("REQ-2")).toList() }
    runCurrent()
    val d3 = async { session.chat(req("REQ-3")).toList() }
    runCurrent()

    assertEquals(2, session.activity.value.waiting)

    r1Release.complete(Unit)
    val e1 = d1.await()
    val e2 = d2.await()
    val e3 = d3.await()

    assertEquals(listOf("REQ-1", "REQ-2", "REQ-3"), completedOrder)
    assertEquals("ans-REQ-1", e1.filterIsInstance<ApiChatEvent.Content>().single().text)
    assertEquals("ans-REQ-2", e2.filterIsInstance<ApiChatEvent.Content>().single().text)
    assertEquals("ans-REQ-3", e3.filterIsInstance<ApiChatEvent.Content>().single().text)
    assertEquals(ServerActivity.Idle(waiting = 0), session.activity.value)
  }

  @Test
  fun rejectsWhenQueueIsFullAndWhenWaitTimesOut() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    val session = newSession(engine, gate, limits = QueueLimits(maxWaiting = 1, waitMs = 1_000L))

    val r1Started = CompletableDeferred<Unit>()
    val r1Release = CompletableDeferred<Unit>()
    engine.generator = { call, _, emit ->
      if (call.prompt.contains("R1")) {
        r1Started.complete(Unit)
        r1Release.await()
      }
      emit(GenerationEvent.Token("ok"))
      emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 5, 1.0, 1, 1.0, outputTokens = 1)))
    }

    val j1 = async { session.chat(req("R1")).toList() }
    r1Started.await()

    val j2 = async { collectApiError(session.chat(req("R2"))) }
    runCurrent()
    assertEquals(1, session.activity.value.waiting)

    val (ev3, err3) = collectApiError(session.chat(req("R3")))
    assertTrue(ev3.isEmpty())
    assertEquals(429, err3.status)
    assertEquals("rate_limit_error", err3.type)
    assertEquals("server_busy", err3.code)
    assertTrue((err3.retryAfterSec ?: 0) >= 1)

    advanceTimeBy(1_000L)
    runCurrent()
    val (ev2, err2) = j2.await()
    assertTrue(ev2.isEmpty())
    assertEquals(429, err2.status)
    assertEquals("rate_limit_error", err2.type)
    assertEquals("server_busy", err2.code)
    assertTrue((err2.retryAfterSec ?: 0) >= 1)
    assertEquals(0, session.activity.value.waiting)

    r1Release.complete(Unit)
    j1.await()
  }

  @Test
  fun cancelWhileWaitingLeavesQueueWithoutCancellingRunningRequest() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    val session = newSession(engine, gate, limits = QueueLimits(maxWaiting = 1, waitMs = 60_000L))

    val r1Started = CompletableDeferred<Unit>()
    val r1Release = CompletableDeferred<Unit>()
    engine.generator = { call, _, emit ->
      if (call.prompt.contains("R1")) {
        r1Started.complete(Unit)
        r1Release.await()
      }
      emit(GenerationEvent.Token("done"))
      emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 5, 1.0, 1, 1.0, outputTokens = 1)))
    }

    val j1 = async { session.chat(req("R1")).toList() }
    r1Started.await()

    val j2 = launch { session.chat(req("R2")).collect() }
    runCurrent()
    assertEquals(1, session.activity.value.waiting)

    j2.cancel()
    runCurrent()
    assertEquals(0, session.activity.value.waiting)
    assertEquals(0, engine.cancelCount.get())

    val j3 = async { session.chat(req("R3")).toList() }
    runCurrent()
    assertEquals(1, session.activity.value.waiting)

    r1Release.complete(Unit)
    j1.await()
    val e3 = j3.await()
    assertEquals("done", e3.filterIsInstance<ApiChatEvent.Content>().single().text)
  }

  @Test
  fun cancelWhileGeneratingCallsEngineCancelWaitsForStopThenNextRequestWorks() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    val session = newSession(engine, gate)

    val tokEmitted = CompletableDeferred<Unit>()
    val cancelObserved = CompletableDeferred<Unit>()
    val engineStopped = CompletableDeferred<Unit>()
    var turn = 0

    engine.onCancel = { cancelObserved.complete(Unit) }
    engine.generator = { _, _, emit ->
      turn++
      if (turn == 1) {
        emit(GenerationEvent.Token("partial"))
        tokEmitted.complete(Unit)
        withContext(NonCancellable) {
          cancelObserved.await()
          engineStopped.await()
        }
        emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 10, 1.0, 1, 1.0, outputTokens = 1, cancelled = true)))
      } else {
        emit(GenerationEvent.Token("recovered"))
        emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 12, 1.0, 1, 1.0, outputTokens = 1, cancelled = false)))
      }
    }

    val j1 = launch {
      session.chat(req("First")).collect()
    }
    tokEmitted.await()

    j1.cancel()
    cancelObserved.await()
    assertEquals(1, engine.cancelCount.get())

    runCurrent()
    assertEquals(EngineOwner.SERVER, gate.owner.value)

    engineStopped.complete(Unit)
    j1.join()
    assertNull(gate.owner.value)

    val events2 = session.chat(req("Second")).toList()
    assertEquals(1, engine.resetCount.get())
    assertEquals(KvDecision.Reset(KvMissReason.EMPTY), session.lastKvDecision)
    assertEquals("recovered", events2.filterIsInstance<ApiChatEvent.Content>().single().text)
  }

  @Test
  fun kvReuseForTextAndToolTurnsSendsExactContinuationPromptsAndCountsCachedTokens() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    var nextId = 1
    val session = newSession(engine, gate, callIdGenerator = { "call_id_${nextId++}" })

    var turn = 0
    engine.generator = { _, _, emit ->
      turn++
      when (turn) {
        1 -> {
          emit(GenerationEvent.Token("<think>secret</think>Hi there!"))
          emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 30, 10.0, 5, 5.0, outputTokens = 5)))
        }
        2 -> {
          emit(GenerationEvent.Token("[CALL:get_weather:{\"city\":\"NYC\",\"units\":\"F\"}]"))
          emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 12, 4.0, 8, 6.0, outputTokens = 8)))
        }
        else -> {
          emit(GenerationEvent.Token("It is 72F in NYC."))
          emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 15, 5.0, 6, 4.0, outputTokens = 6)))
        }
      }
    }

    val t1 = session.chat(req("Hello", tools = listOf(sampleTool))).toList()
    assertEquals(KvDecision.Reset(KvMissReason.EMPTY), session.lastKvDecision)
    assertEquals(
      "PROMPT[QWEN35|tools=1|choice=Auto]:[USER:Hello]",
      engine.generateCalls[0].prompt,
    )
    assertEquals("secret", t1.filterIsInstance<ApiChatEvent.Reasoning>().single().text)
    assertEquals("Hi there!", t1.filterIsInstance<ApiChatEvent.Content>().single().text)
    val f1 = t1.filterIsInstance<ApiChatEvent.Finished>().single()
    assertEquals(ApiFinishReason.STOP, f1.reason)
    assertEquals(ApiUsage(promptTokens = 30, completionTokens = 5, cachedTokens = 0), f1.usage)

    val t2Req = ApiChatRequest(
      model = null,
      messages = listOf(
        ApiMessage(ApiRole.USER, " Hello "),
        ApiMessage(ApiRole.ASSISTANT, "Hi there!\n"),
        ApiMessage(ApiRole.USER, "Weather in NYC?"),
      ),
      tools = listOf(sampleTool),
      toolChoice = ApiToolChoice.Required,
    )
    val t2 = session.chat(t2Req).toList()
    assertTrue(session.lastKvDecision is KvDecision.Reuse)
    assertEquals(0, engine.resetCount.get())
    assertEquals(
      "CONT[QWEN35|choice=Required]:[USER:Weather in NYC?]",
      engine.generateCalls[1].prompt,
    )
    val tc = t2.filterIsInstance<ApiChatEvent.ToolCall>().single()
    assertEquals(0, tc.index)
    assertEquals("call_id_1", tc.call.id)
    assertEquals("get_weather", tc.call.name)
    val f2 = t2.filterIsInstance<ApiChatEvent.Finished>().single()
    assertEquals(ApiFinishReason.TOOL_CALLS, f2.reason)
    assertEquals(ApiUsage(promptTokens = 47, completionTokens = 8, cachedTokens = 35), f2.usage)

    val t3Req = ApiChatRequest(
      model = null,
      messages = listOf(
        ApiMessage(ApiRole.USER, "Hello"),
        ApiMessage(ApiRole.ASSISTANT, "Hi there!"),
        ApiMessage(ApiRole.USER, "Weather in NYC?"),
        ApiMessage(
          role = ApiRole.ASSISTANT,
          content = "",
          toolCalls = listOf(
            ApiToolCall(
              id = "client_custom_id_99",
              name = "get_weather",
              arguments = jsonObj("""{"units":"F","city":"NYC"}"""),
            ),
          ),
        ),
        ApiMessage(ApiRole.TOOL, """{"temp":72}""", toolCallId = "client_custom_id_99", name = "get_weather"),
      ),
      tools = listOf(sampleTool),
      toolChoice = ApiToolChoice.Auto,
    )
    val t3 = session.chat(t3Req).toList()
    assertTrue(session.lastKvDecision is KvDecision.Reuse)
    assertEquals(0, engine.resetCount.get())
    assertEquals(
      """CONT[QWEN35|choice=Auto]:[TOOL:{"temp":72}]""",
      engine.generateCalls[2].prompt,
    )
    val f3 = t3.filterIsInstance<ApiChatEvent.Finished>().single()
    assertEquals(ApiFinishReason.STOP, f3.reason)
    assertEquals(ApiUsage(promptTokens = 70, completionTokens = 6, cachedTokens = 55), f3.usage)
  }

  @Test
  fun kvReusesAcrossSamplingChangesAndMissesOnToolsToolChoiceNoneLengthAndChatInBetween() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    val m = model()
    val settings = AppSettings()
    val session = newSession(engine, gate, models = { listOf(m) }, settings = { settings })
    val chat = ChatController(engine = engine, scope = this, gate = gate)

    val turn1Msgs = listOf(ApiMessage(ApiRole.USER, "Hi"))
    val turn2Msgs = listOf(
      ApiMessage(ApiRole.USER, "Hi"),
      ApiMessage(ApiRole.ASSISTANT, "Hello world"),
      ApiMessage(ApiRole.USER, "Next"),
    )

    session.chat(ApiChatRequest(null, turn1Msgs, tools = listOf(sampleTool))).toList()
    assertEquals(0, engine.resetCount.get())

    session.chat(
      ApiChatRequest(null, turn2Msgs, tools = listOf(sampleTool), temperature = 0.2f, topP = 0.8f, seed = 42L),
    ).toList()
    assertTrue(session.lastKvDecision is KvDecision.Reuse)
    assertEquals(0, engine.resetCount.get())
    assertTrue(engine.generateCalls.last().prompt.startsWith("CONT["))
    assertEquals(0.2f, engine.generateCalls.last().temperature, 1e-6f)
    assertEquals(0.8f, engine.generateCalls.last().topP, 1e-6f)
    assertEquals(42L, engine.generateCalls.last().seed)

    val turn3Msgs = turn2Msgs + listOf(
      ApiMessage(ApiRole.ASSISTANT, "Hello world"),
      ApiMessage(ApiRole.USER, "Again"),
    )
    session.chat(ApiChatRequest(null, turn3Msgs, tools = emptyList(), temperature = 0.2f)).toList()
    assertEquals(KvDecision.Reset(KvMissReason.TOOLS_CHANGED), session.lastKvDecision)
    assertEquals(1, engine.resetCount.get())

    val turn4Msgs = turn3Msgs + listOf(
      ApiMessage(ApiRole.ASSISTANT, "Hello world"),
      ApiMessage(ApiRole.USER, "No tools"),
    )
    session.chat(
      ApiChatRequest(null, turn4Msgs, tools = emptyList(), toolChoice = ApiToolChoice.None, temperature = 0.2f),
    ).toList()
    assertEquals(KvDecision.Reset(KvMissReason.TOOL_CHOICE_NONE_CHANGED), session.lastKvDecision)
    assertEquals(2, engine.resetCount.get())

    val turn5Msgs = turn4Msgs + listOf(
      ApiMessage(ApiRole.ASSISTANT, "Hello world"),
      ApiMessage(ApiRole.USER, "Short limit"),
    )
    val lengthEvents = session.chat(
      ApiChatRequest(
        null,
        turn5Msgs,
        tools = emptyList(),
        toolChoice = ApiToolChoice.None,
        temperature = 0.2f,
        maxTokens = 2,
      ),
    ).toList()
    assertEquals(ApiFinishReason.LENGTH, lengthEvents.filterIsInstance<ApiChatEvent.Finished>().single().reason)
    assertTrue(session.lastKvDecision is KvDecision.Reuse)

    val turn6Msgs = turn5Msgs + listOf(
      ApiMessage(ApiRole.ASSISTANT, "Hello world"),
      ApiMessage(ApiRole.USER, "After length"),
    )
    session.chat(
      ApiChatRequest(null, turn6Msgs, tools = emptyList(), toolChoice = ApiToolChoice.None, temperature = 0.2f),
    ).toList()
    assertEquals(KvDecision.Reset(KvMissReason.EMPTY), session.lastKvDecision)
    assertEquals(3, engine.resetCount.get())

    chat.sendMessage("Chat turn", m, settings)!!.join()
    val turn7Msgs = turn6Msgs + listOf(
      ApiMessage(ApiRole.ASSISTANT, "Hello world"),
      ApiMessage(ApiRole.USER, "After chat"),
    )
    session.chat(
      ApiChatRequest(null, turn7Msgs, tools = emptyList(), toolChoice = ApiToolChoice.None, temperature = 0.2f),
    ).toList()
    assertEquals(KvDecision.Reset(KvMissReason.GATE_USED_BY_OTHER), session.lastKvDecision)
    assertTrue(engine.generateCalls.last().prompt.startsWith("PROMPT["))
  }

  @Test
  fun modelResolutionMatchingSwapErrorsAndSettingsUnchanged() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    val modelA = model("Qwen3.5-2B-q4.aegon", ChatTemplateFamily.QWEN35)
    val modelB = model("granite-4.2-8B-q4.aegon", ChatTemplateFamily.GRANITE4, vulkanOnly = true)
    var activeModelRef: InstalledModel? = modelA
    var installedList = listOf(modelA, modelB)

    val session = newSession(
      engine = engine,
      gate = gate,
      models = { installedList },
      active = { activeModelRef },
      settings = { AppSettings(backend = Backend.HEXAGON, systemPrompt = "DO NOT INCLUDE THIS") },
    )

    val events1 = session.chat(req("Hi ${ChatTemplate.IMAGE_MARKER}there", model = "default")).toList()
    assertEquals(modelA.id, events1.filterIsInstance<ApiChatEvent.Started>().single().modelId)
    assertEquals(modelA.file.absolutePath, engine.loadCalls[0].path)
    assertEquals(Backend.HEXAGON, engine.loadCalls[0].backend)
    assertFalse(engine.generateCalls[0].prompt.contains("DO NOT INCLUDE THIS"))
    assertFalse(engine.generateCalls[0].prompt.contains(ChatTemplate.IMAGE_MARKER))
    assertTrue(engine.generateCalls[0].prompt.contains("Hi there"))

    val events2 = session.chat(req("Swap", model = "GRANITE-4.2-8B-Q4")).toList()
    assertEquals(modelB.id, events2.filterIsInstance<ApiChatEvent.Started>().single().modelId)
    assertEquals(modelB.file.absolutePath, engine.loadCalls[1].path)
    assertEquals(Backend.VULKAN, engine.loadCalls[1].backend)
    assertEquals(modelA, activeModelRef)
    assertEquals(KvDecision.Reset(KvMissReason.LOAD_CONFIG_CHANGED), session.lastKvDecision)

    val (unknownEvents, unknownErr) = collectApiError(session.chat(req("Hi", model = "nonexistent")))
    assertTrue(unknownEvents.isEmpty())
    assertEquals(404, unknownErr.status)
    assertEquals("invalid_request_error", unknownErr.type)
    assertEquals("model_not_found", unknownErr.code)
    assertTrue(unknownErr.message!!.contains(modelA.id))
    assertTrue(unknownErr.message!!.contains(modelB.id))

    engine.loadError = RuntimeException("OOM")
    val (loadFailEvents, loadFailErr) = collectApiError(session.chat(req("Hi", model = modelA.id)))
    assertTrue(loadFailEvents.isEmpty())
    assertEquals(503, loadFailErr.status)
    assertEquals("server_error", loadFailErr.type)
    assertEquals("model_load_failed", loadFailErr.code)
    engine.loadError = null

    installedList = emptyList()
    activeModelRef = null
    val (noModelEvents, noModelErr) = collectApiError(session.chat(req("Hi")))
    assertTrue(noModelEvents.isEmpty())
    assertEquals(503, noModelErr.status)
    assertEquals("server_error", noModelErr.type)
    assertEquals("no_model", noModelErr.code)
  }

  @Test
  fun benchOwningEngineReturns503AtOnceAndHealthModelsNeverWait() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    val m = model()
    val session = newSession(engine, gate, models = { listOf(m) })

    val benchEntered = CompletableDeferred<Unit>()
    val benchRelease = CompletableDeferred<Unit>()
    val benchJob = launch {
      gate.withEngine(EngineOwner.BENCH) {
        benchEntered.complete(Unit)
        benchRelease.await()
      }
    }
    benchEntered.await()

    val health = session.health()
    assertNull(health.model)
    assertFalse(health.generating)
    val models = session.models()
    assertEquals(1, models.size)
    assertEquals(m.id, models.single().id)
    assertFalse(models.single().loaded)

    val (events, err) = collectApiError(session.chat(req("Hi")))
    assertTrue(events.isEmpty())
    assertEquals(503, err.status)
    assertEquals("server_error", err.type)
    assertEquals("benchmark_running", err.code)

    benchRelease.complete(Unit)
    benchJob.join()
  }

  @Test
  fun releaseEngineDuringServerAnswerInterruptsCleanlyWithoutDeadlock() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    val m = model()
    val session = newSession(engine, gate, models = { listOf(m) })
    val chat = ChatController(engine = engine, scope = this, gate = gate)

    val tokenEmitted = CompletableDeferred<Unit>()
    val releaseDone = CompletableDeferred<Unit>()
    engine.onRelease = { releaseDone.complete(Unit) }
    engine.generator = { _, _, emit ->
      emit(GenerationEvent.Token("Halfway"))
      tokenEmitted.complete(Unit)
      releaseDone.await()
      emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 10, 1.0, 1, 1.0, outputTokens = 1, cancelled = true)))
    }

    val serverResult = async { collectApiError(session.chat(req("Answer me"))) }
    tokenEmitted.await()

    chat.releaseEngine().join()

    val (events, err) = serverResult.await()
    assertTrue(events.any { it is ApiChatEvent.Started })
    assertEquals(503, err.status)
    assertEquals("server_error", err.type)
    assertEquals("interrupted", err.code)
    assertNull(gate.owner.value)
    assertEquals(ServerActivity.Idle(waiting = 0), session.activity.value)
  }

  @Test
  fun stopStringsAcrossTokenBordersApplyToContentOnlyAndCancelEngine() = runTest {
    val engine = StrictFakeChatEngine()
    val gate = EngineGate()
    val session = newSession(engine, gate)

    var sawCancelAfterStop = false
    engine.generator = { _, isCancelled, emit ->
      emit(GenerationEvent.Token("<think>do not END! here</think>"))
      emit(GenerationEvent.Token("Hello "))
      emit(GenerationEvent.Token("EN"))
      emit(GenerationEvent.Token("D! trailing"))
      sawCancelAfterStop = isCancelled()
      emit(GenerationEvent.Token("more ignored"))
      emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 10, 1.0, 5, 1.0, outputTokens = 5, cancelled = sawCancelAfterStop)))
    }

    val events = session.chat(req("Go", stop = listOf("END!"))).toList()
    assertTrue(sawCancelAfterStop)
    assertEquals("do not END! here", events.filterIsInstance<ApiChatEvent.Reasoning>().single().text)
    assertEquals("Hello ", events.filterIsInstance<ApiChatEvent.Content>().joinToString("") { it.text })
    val finished = events.filterIsInstance<ApiChatEvent.Finished>().single()
    assertEquals(ApiFinishReason.STOP, finished.reason)

    session.chat(
      ApiChatRequest(
        model = null,
        messages = listOf(
          ApiMessage(ApiRole.USER, "Go"),
          ApiMessage(ApiRole.ASSISTANT, "Hello "),
          ApiMessage(ApiRole.USER, "Next"),
        ),
      ),
    ).toList()
    assertEquals(KvDecision.Reset(KvMissReason.EMPTY), session.lastKvDecision)
  }

  @Test
  fun serverAcceptsPromptsOver2048TokensOnHexagonAndEnforcesRealLoadedLimit() = runTest {
    val engine = StrictFakeChatEngine(resolvedBackend = Backend.HEXAGON)
    engine.tokenizer = { _, _ -> IntArray(4000) }
    val session = newSession(
      engine = engine,
      settings = { AppSettings(backend = Backend.HEXAGON, contextSize = 8192) },
    )

    val events = session.chat(req("Long prompt accepted on HEXAGON")).toList()
    assertTrue("HEXAGON should emit Started for 4000-token prompt", events.first() is ApiChatEvent.Started)
    assertTrue("HEXAGON should finish cleanly", events.last() is ApiChatEvent.Finished)
    assertEquals("HEXAGON should run generate()", 1, engine.generateCalls.size)

    val engineLimited = StrictFakeChatEngine(
      resolvedBackend = Backend.HEXAGON,
      maxContextLimit = 9472,
    )
    engineLimited.tokenizer = { _, _ -> IntArray(9473) }
    val sessionLimited = newSession(
      engine = engineLimited,
      settings = { AppSettings(backend = Backend.HEXAGON, contextSize = 16384) },
    )

    val (ev1, err1) = collectApiError(sessionLimited.chat(req("Prompt exceeding real limit")))
    assertTrue("No Started event before 400 error", ev1.isEmpty())
    assertEquals(400, err1.status)
    assertEquals("invalid_request_error", err1.type)
    assertEquals("context_length_exceeded", err1.code)
    assertTrue("Error must name real limit 9472: ${err1.message}", err1.message!!.contains("9472"))
    assertFalse("Error must not repeat stale 2048 cap: ${err1.message}", err1.message!!.contains("2048"))
    assertTrue("generate() must not run when tokenize already exceeds limit", engineLimited.generateCalls.isEmpty())

    val engineNative = StrictFakeChatEngine(
      resolvedBackend = Backend.HEXAGON,
      maxContextLimit = 9472,
    )
    engineNative.tokenizer = { _, _ -> throw UnsupportedOperationException("skip precheck") }
    engineNative.generator = { _, _, emit ->
      emit(GenerationEvent.Error("KV cache full", statusCode = AegonNative.STATUS_ERR_INPUT_TOO_LONG))
    }
    val sessionNative = newSession(
      engine = engineNative,
      settings = { AppSettings(backend = Backend.HEXAGON, contextSize = 16384) },
    )

    val (ev2, err2) = collectApiError(sessionNative.chat(req("Overflow during prefill")))
    assertTrue("Errors during prompt reading must come before Started", ev2.isEmpty())
    assertEquals(400, err2.status)
    assertEquals("invalid_request_error", err2.type)
    assertEquals("context_length_exceeded", err2.code)
    assertTrue("Error must name real limit 9472: ${err2.message}", err2.message!!.contains("9472"))
  }

  @Test
  fun reducedHexagonContextDoesNotTriggerServerReloadLoop() = runTest {
    val engine = StrictFakeChatEngine(
      resolvedBackend = Backend.HEXAGON,
      maxContextLimit = 9472,
    )
    val session = newSession(
      engine = engine,
      settings = { AppSettings(backend = Backend.HEXAGON, contextSize = 16384) },
    )

    session.chat(req("Turn 1")).toList()
    assertEquals(1, engine.loadCalls.size)
    assertEquals(9472, engine.state.value.contextLen)
    assertEquals(16384, engine.state.value.requestedContextLen)

    session.chat(
      ApiChatRequest(
        model = null,
        messages = listOf(
          ApiMessage(ApiRole.USER, "Turn 1"),
          ApiMessage(ApiRole.ASSISTANT, "Hello world"),
          ApiMessage(ApiRole.USER, "Turn 2"),
        ),
      ),
    ).toList()
    assertEquals("Engine must not reload when reduced context matches setting", 1, engine.loadCalls.size)
    assertTrue("KV prefix should be reused on turn 2", session.lastKvDecision is KvDecision.Reuse)
  }

  @Test
  fun contextFullMidAnswerFinishesWithLength() = runTest {
    val engine = StrictFakeChatEngine(resolvedBackend = Backend.VULKAN)
    engine.tokenizer = { _, _ -> IntArray(100) }
    engine.generator = { _, _, emit ->
      emit(GenerationEvent.Token("Part 1 "))
      emit(GenerationEvent.Token("Part 2"))
      emit(GenerationEvent.Error("KV cache full", statusCode = AegonNative.STATUS_ERR_INPUT_TOO_LONG))
    }
    val session = newSession(engine)

    val events = session.chat(req("Write a book")).toList()
    assertTrue(events.first() is ApiChatEvent.Started)
    assertEquals("Part 1 Part 2", events.filterIsInstance<ApiChatEvent.Content>().joinToString("") { it.text })
    val finished = events.filterIsInstance<ApiChatEvent.Finished>().single()
    assertEquals(ApiFinishReason.LENGTH, finished.reason)
    assertEquals(100, finished.usage.promptTokens)
    assertEquals(2, finished.usage.completionTokens)
  }

  @Test
  fun finishReasonsAndToolCallIdsAndImmediateEos() = runTest {
    val engine = StrictFakeChatEngine()
    val session = newSession(engine)

    engine.generator = { _, _, emit ->
      emit(GenerationEvent.Token("[CALL:get_weather:{\"city\":\"LA\"}]"))
      emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 10, 1.0, 3, 1.0, outputTokens = 3)))
    }
    val evTools = session.chat(req("Weather?", maxTokens = 50)).toList()
    val tc = evTools.filterIsInstance<ApiChatEvent.ToolCall>().single()
    assertTrue("Expected call_ + 24 chars, got ${tc.call.id}", tc.call.id.matches(Regex("^call_[A-Za-z0-9]{24}$")))
    assertEquals(ApiFinishReason.TOOL_CALLS, evTools.filterIsInstance<ApiChatEvent.Finished>().single().reason)

    val evTools2 = session.chat(req("Weather again?", maxTokens = 50)).toList()
    val tc2 = evTools2.filterIsInstance<ApiChatEvent.ToolCall>().single()
    assertNotEquals(tc.call.id, tc2.call.id)

    engine.generator = { _, _, emit ->
      emit(GenerationEvent.Token("[CALL:get_weather:{\"city\":\"LA\"}]"))
      emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 10, 1.0, 10, 1.0, outputTokens = 10)))
    }
    val evToolLength = session.chat(req("Weather tight?", maxTokens = 10)).toList()
    assertEquals(1, evToolLength.filterIsInstance<ApiChatEvent.ToolCall>().size)
    assertEquals(ApiFinishReason.LENGTH, evToolLength.filterIsInstance<ApiChatEvent.Finished>().single().reason)

    engine.generator = { _, _, emit ->
      emit(GenerationEvent.Done(EngineStats(Backend.VULKAN, 8, 1.0, 0, 0.0, outputTokens = 0)))
    }
    val evEmpty = session.chat(req("Empty")).toList()
    assertEquals(2, evEmpty.size)
    assertTrue(evEmpty[0] is ApiChatEvent.Started)
    val finEmpty = evEmpty[1] as ApiChatEvent.Finished
    assertEquals(ApiFinishReason.STOP, finEmpty.reason)
    assertEquals(0, finEmpty.usage.completionTokens)
  }

  @Test
  fun aegonEnginePropagatesNativeStatusCodeMinus6ToServerSession() = runTest {
    val cacheDir = tempFolder.newFolder("vk_cache")
    val modelFile = File(tempFolder.newFolder("models"), "Qwen3.5-2B-q4.aegon").apply {
      writeBytes(ByteArray(32))
    }
    val bridge = object : AegonNativeBridge {
      override fun getLastError(): String = "context full"
      override fun load(
        modelPath: String,
        route: Int,
        numThreads: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
      ): Long = 1L
      override fun unload(enginePtr: Long) {}
      override fun modelHasVision(enginePtr: Long): Boolean = false
      override fun modelMaxContext(route: Int, modelPath: String): Int = 0
      override fun createSession(
        enginePtr: Long,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
      ): Long = 3L
      override fun setSampling(
        sessionPtr: Long,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
      ) {}
      override fun setLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean) {}
      override fun getLoops(sessionPtr: Long): IntArray = intArrayOf(1, 1)
      override fun setDraftModel(sessionPtr: Long, draftDir: String): Int = AegonNative.STATUS_OK
      override fun resetSession(sessionPtr: Long) {}
      override fun destroySession(sessionPtr: Long) {}
      override fun sessionMaxContext(sessionPtr: Long): Int = 0
      override fun tokenize(enginePtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray = intArrayOf(1, 2)
      override fun generate(
        enginePtr: Long,
        sessionPtr: Long,
        promptUtf8: ByteArray,
        maxNewTokens: Int,
        callback: TokenCallback?,
      ): Boolean {
        throw AegonNativeException(AegonNative.STATUS_ERR_INPUT_TOO_LONG, "context full")
      }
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
      override fun getStats(sessionPtr: Long): NativeStats =
        NativeStats(AegonNative.ROUTE_CPU, 0, 0.0, 0, 0.0, 0L)
      override fun getVisionStats(sessionPtr: Long): NativeVisionStats = NativeVisionStats(0, 0, 0.0, 0)
    }

    val engine = AegonEngine(
      cacheDirProvider = { cacheDir },
      dspExtractor = { null },
      native = bridge,
    )
    try {
      val installed = InstalledModel(
        id = modelFile.name,
        file = modelFile,
        allFiles = listOf(modelFile),
        format = ModelFormat.AEGON,
        sizeBytes = 32L,
        familyLabel = "Qwen3.5 2B",
        quantTag = "q4",
        templateFamily = ChatTemplateFamily.QWEN35,
      )
      val session = newSession(
        engine = engine,
        models = { listOf(installed) },
        settings = { AppSettings(backend = Backend.CPU, contextSize = 4096) },
      )

      val (events, err) = collectApiError(session.chat(req("Trigger native -6")))
      assertTrue(events.isEmpty())
      assertEquals(400, err.status)
      assertEquals("context_length_exceeded", err.code)
    } finally {
      engine.close()
    }
  }

  @Test
  fun activityTracksIdleLoadingGeneratingTokensAndWaitingCount() = runTest {
    val engine = StrictFakeChatEngine(resolvedBackend = Backend.HEXAGON)
    val gate = EngineGate()
    val m = model()
    val session = newSession(engine, gate, models = { listOf(m) })

    val loadEntered = CompletableDeferred<Unit>()
    val loadRelease = CompletableDeferred<Unit>()
    val tok1Emitted = CompletableDeferred<Unit>()
    val tok2Release = CompletableDeferred<Unit>()

    engine.onLoad = {
      loadEntered.complete(Unit)
      loadRelease.await()
    }
    engine.generator = { call, _, emit ->
      if (call.prompt.contains("First")) {
        emit(GenerationEvent.Token("one"))
        tok1Emitted.complete(Unit)
        tok2Release.await()
        emit(GenerationEvent.Token(" two"))
      } else {
        emit(GenerationEvent.Token("second"))
      }
      emit(GenerationEvent.Done(EngineStats(Backend.HEXAGON, 10, 1.0, 2, 1.0, outputTokens = 2)))
    }

    assertEquals(ServerActivity.Idle(waiting = 0), session.activity.value)

    val j1 = async { session.chat(req("First")).toList() }
    loadEntered.await()
    val loading = session.activity.value as ServerActivity.Loading
    assertEquals(m.id, loading.modelId)
    assertEquals(0, loading.waiting)

    val j2 = async { session.chat(req("Second")).toList() }
    runCurrent()
    assertEquals(1, session.activity.value.waiting)

    loadRelease.complete(Unit)
    tok1Emitted.await()
    val gen = session.activity.value as ServerActivity.Generating
    assertEquals(m.id, gen.modelId)
    assertEquals(Backend.HEXAGON.badgeLabel, gen.backend)
    assertEquals(1, gen.tokens)
    assertEquals(1, gen.waiting)

    tok2Release.complete(Unit)
    j1.await()
    j2.await()

    assertEquals(ServerActivity.Idle(waiting = 0), session.activity.value)
  }

  @Test
  fun serverSessionWithRealAegonEngineReusesKvAndUpdatesSamplingInPlaceWithoutResetOrRecreate() = runTest {
    data class SetSamplingRecord(
      val sessionPtr: Long,
      val temperature: Float,
      val topP: Float,
      val topK: Int,
      val seed: Long,
    )

    val cacheDir = tempFolder.newFolder("vk_cache_sampling")
    val modelFile = File(tempFolder.newFolder("models_sampling"), "Qwen3.5-2B-q4.aegon").apply {
      writeBytes(ByteArray(32))
    }

    val createdSessions = CopyOnWriteArrayList<Long>()
    val destroyedSessions = CopyOnWriteArrayList<Long>()
    val resetSessions = CopyOnWriteArrayList<Long>()
    val setSamplingCalls = CopyOnWriteArrayList<SetSamplingRecord>()
    val generatedPrompts = CopyOnWriteArrayList<Pair<Long, String>>()
    var nextSessionId = 200L
    var totalPrefill = 0
    var totalDecode = 0

    val bridge = object : AegonNativeBridge {
      override fun getLastError(): String = ""
      override fun load(
        modelPath: String,
        route: Int,
        numThreads: Int,
        dspLibDir: String?,
        vkCachePath: String?,
        maxContextLen: Int,
        speculativeMode: Int,
      ): Long = 1L
      override fun unload(enginePtr: Long) {}
      override fun modelHasVision(enginePtr: Long): Boolean = false
      override fun modelMaxContext(route: Int, modelPath: String): Int = 0
      override fun createSession(
        enginePtr: Long,
        maxContextLen: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
        speculativeMode: Int,
      ): Long {
        val id = ++nextSessionId
        createdSessions.add(id)
        return id
      }
      override fun setSampling(
        sessionPtr: Long,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Long,
      ) {
        setSamplingCalls.add(SetSamplingRecord(sessionPtr, temperature, topP, topK, seed))
      }
      override fun setLoops(sessionPtr: Long, loops: Int, shareAttentionCache: Boolean) {}
      override fun getLoops(sessionPtr: Long): IntArray = intArrayOf(1, 1)
      override fun setDraftModel(sessionPtr: Long, draftDir: String): Int = AegonNative.STATUS_OK
      override fun resetSession(sessionPtr: Long) {
        resetSessions.add(sessionPtr)
      }
      override fun destroySession(sessionPtr: Long) {
        destroyedSessions.add(sessionPtr)
      }
      override fun sessionMaxContext(sessionPtr: Long): Int = 4096
      override fun tokenize(enginePtr: Long, textUtf8: ByteArray, addBos: Boolean): IntArray =
        IntArray((textUtf8.size / 4).coerceAtLeast(1))
      override fun generate(
        enginePtr: Long,
        sessionPtr: Long,
        promptUtf8: ByteArray,
        maxNewTokens: Int,
        callback: TokenCallback?,
      ): Boolean {
        val prompt = String(promptUtf8, Charsets.UTF_8)
        generatedPrompts.add(sessionPtr to prompt)
        totalPrefill += 10
        totalDecode += 2
        callback?.onToken(1, "Reply ")
        callback?.onToken(2, "#${generatedPrompts.size}")
        return false
      }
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
      ): Boolean = generate(enginePtr, sessionPtr, promptUtf8, maxNewTokens, callback)
      override fun cancel(enginePtr: Long, job: Long) {}
      override fun getStats(sessionPtr: Long): NativeStats =
        NativeStats(AegonNative.ROUTE_CPU, totalPrefill, 5.0, totalDecode, 3.0, 0L)
      override fun getVisionStats(sessionPtr: Long): NativeVisionStats = NativeVisionStats(0, 0, 0.0, 0)
    }

    val engine = AegonEngine(
      cacheDirProvider = { cacheDir },
      dspExtractor = { null },
      native = bridge,
    )
    try {
      val installed = InstalledModel(
        id = modelFile.name,
        file = modelFile,
        allFiles = listOf(modelFile),
        format = ModelFormat.AEGON,
        sizeBytes = 32L,
        familyLabel = "Qwen3.5 2B",
        quantTag = "q4",
        templateFamily = ChatTemplateFamily.QWEN35,
      )
      val session = newSession(
        engine = engine,
        models = { listOf(installed) },
        settings = { AppSettings(backend = Backend.CPU, contextSize = 4096) },
      )

      val t1 = session.chat(
        ApiChatRequest(
          model = null,
          messages = listOf(ApiMessage(ApiRole.USER, "Hello")),
          temperature = 0.7f,
        ),
      ).toList()
      assertEquals("Reply #1", t1.filterIsInstance<ApiChatEvent.Content>().joinToString("") { it.text })
      assertEquals(KvDecision.Reset(KvMissReason.EMPTY), session.lastKvDecision)
      assertEquals(listOf(201L), createdSessions)
      assertTrue(generatedPrompts[0].second.startsWith("PROMPT["))

      val t2 = session.chat(
        ApiChatRequest(
          model = null,
          messages = listOf(
            ApiMessage(ApiRole.USER, "Hello"),
            ApiMessage(ApiRole.ASSISTANT, "Reply #1"),
            ApiMessage(ApiRole.USER, "Follow up"),
          ),
          temperature = 0.0f,
        ),
      ).toList()
      assertEquals("Reply #2", t2.filterIsInstance<ApiChatEvent.Content>().joinToString("") { it.text })
      assertTrue("Turn 2 must reuse KV on temperature change", session.lastKvDecision is KvDecision.Reuse)
      assertEquals(listOf(201L), createdSessions)
      assertTrue("Session must not be destroyed on temperature change", destroyedSessions.isEmpty())
      assertTrue("Session must not be reset on temperature change", resetSessions.isEmpty())
      assertEquals(201L, generatedPrompts[1].first)
      assertEquals("CONT[QWEN35|choice=Auto]:[USER:Follow up]", generatedPrompts[1].second)
      assertEquals(
        listOf(SetSamplingRecord(201L, 0.0f, AegonEngine.DEFAULT_TOP_P, AegonEngine.DEFAULT_TOP_K, 0L)),
        setSamplingCalls,
      )

      val t3Msgs = listOf(
        ApiMessage(ApiRole.USER, "Hello"),
        ApiMessage(ApiRole.ASSISTANT, "Reply #1"),
        ApiMessage(ApiRole.USER, "Follow up"),
        ApiMessage(ApiRole.ASSISTANT, "Reply #2"),
        ApiMessage(ApiRole.USER, "Third turn"),
      )
      val t3 = session.chat(
        ApiChatRequest(
          model = null,
          messages = t3Msgs,
          temperature = 0.0f,
          topP = 0.85f,
        ),
      ).toList()
      assertEquals("Reply #3", t3.filterIsInstance<ApiChatEvent.Content>().joinToString("") { it.text })
      assertTrue("Turn 3 must reuse KV on topP change", session.lastKvDecision is KvDecision.Reuse)
      assertEquals(listOf(201L), createdSessions)
      assertTrue(destroyedSessions.isEmpty())
      assertTrue(resetSessions.isEmpty())
      assertEquals(201L, generatedPrompts[2].first)
      assertEquals("CONT[QWEN35|choice=Auto]:[USER:Third turn]", generatedPrompts[2].second)
      assertEquals(
        SetSamplingRecord(201L, 0.0f, 0.85f, AegonEngine.DEFAULT_TOP_K, 0L),
        setSamplingCalls.last(),
      )

      val t4 = session.chat(
        ApiChatRequest(
          model = null,
          messages = t3Msgs + listOf(
            ApiMessage(ApiRole.ASSISTANT, "Reply #3"),
            ApiMessage(ApiRole.USER, "Fourth turn"),
          ),
          temperature = 0.0f,
          topP = 0.85f,
          seed = 1234L,
        ),
      ).toList()
      assertEquals("Reply #4", t4.filterIsInstance<ApiChatEvent.Content>().joinToString("") { it.text })
      assertTrue("Turn 4 must reuse KV on seed change", session.lastKvDecision is KvDecision.Reuse)
      assertEquals(listOf(201L), createdSessions)
      assertTrue(destroyedSessions.isEmpty())
      assertTrue(resetSessions.isEmpty())
      assertEquals(201L, generatedPrompts[3].first)
      assertEquals("CONT[QWEN35|choice=Auto]:[USER:Fourth turn]", generatedPrompts[3].second)
      assertEquals(
        SetSamplingRecord(201L, 0.0f, 0.85f, AegonEngine.DEFAULT_TOP_K, 1234L),
        setSamplingCalls.last(),
      )
    } finally {
      engine.close()
    }
  }

  @Test
  fun perModelContextOverridesUnloadedContextLenReloadSignalAndLowMemoryError() = runTest {
    val engine = StrictFakeChatEngine(resolvedBackend = Backend.HEXAGON)
    val modelA = model("alpha-q4.aegon", ChatTemplateFamily.QWEN35)
    val modelB = model("beta-q4.aegon", ChatTemplateFamily.GEMMA4)
    val reloadSignal = EngineReloadSignal()
    val warnings = CopyOnWriteArrayList<String>()
    val session = ServerSession(
      engine = engine,
      gate = EngineGate(),
      templateFor = { FakeToolTemplate(it) },
      installedModels = { listOf(modelA, modelB) },
      activeModel = { modelA },
      settings = {
        AppSettings(
          backend = Backend.HEXAGON,
          contextSize = AppSettings.CONTEXT_MAX,
          contextOverrides = mapOf(modelA.id to 16384),
        )
      },
      reloadSignal = reloadSignal,
      modelMaxContext = { _, path ->
        when {
          path.endsWith(modelA.id) -> 9472
          path.endsWith(modelB.id) -> 65536
          else -> 0
        }
      },
      warnLog = { warnings += it },
    )

    val list = session.models()
    assertEquals(9472, list.first { it.id == modelA.id }.contextLen)
    assertEquals(65536, list.first { it.id == modelB.id }.contextLen)
    assertEquals(9472, session.props(modelA.id).contextLen)
    assertEquals(65536, session.props(modelB.id).contextLen)
    assertEquals(9472, session.props(null).contextLen)

    session.chat(req("First", model = modelA.id)).toList()
    assertEquals(16384, engine.loadCalls.last().contextLen)

    session.chat(req("Second", model = modelA.id)).toList()
    assertEquals(1, engine.loadCalls.size)

    reloadSignal.request(modelA.file.absolutePath)
    session.chat(req("Reloaded", model = modelA.id)).toList()
    assertEquals(2, engine.loadCalls.size)
    assertNull(reloadSignal.pendingPath.value)

    engine.loadError = LowMemoryLoadException(1536, "insufficient pinned headroom for MoE expert cache")
    val (_, lowMemErr) = collectApiError(session.chat(req("Too big", model = modelB.id)))
    assertEquals(503, lowMemErr.status)
    assertEquals("model_load_failed", lowMemErr.code)
    assertEquals(
      "Not enough free memory to load '${modelB.id}', even with 1536 tokens of context. Close other apps or use a smaller model.",
      lowMemErr.message,
    )
    assertTrue(warnings.any { it.contains("insufficient pinned headroom for MoE expert cache") })
  }

  @Test
  fun busyLoadModelPreservesReloadSignalForSubsequentLoad() = runTest {
    val engine = StrictFakeChatEngine(resolvedBackend = Backend.HEXAGON)
    val gate = EngineGate()
    val m = model()
    val reloadSignal = EngineReloadSignal()
    val session = ServerSession(
      engine = engine,
      gate = gate,
      templateFor = { FakeToolTemplate(it) },
      installedModels = { listOf(m) },
      activeModel = { m },
      settings = { AppSettings(backend = Backend.HEXAGON, contextSize = 8192) },
      reloadSignal = reloadSignal,
    )

    session.chat(req("Initial", model = m.id)).toList()
    assertEquals(1, engine.loadCalls.size)

    reloadSignal.request(m.file.absolutePath)
    val holderEntered = CompletableDeferred<Unit>()
    val holderRelease = CompletableDeferred<Unit>()
    val holderJob = launch {
      gate.withEngine(EngineOwner.CHAT) {
        holderEntered.complete(Unit)
        holderRelease.await()
      }
    }
    holderEntered.await()

    try {
      session.loadModel(m.id)
      fail("Expected 503 server_busy when gate is held")
    } catch (e: ApiException) {
      assertEquals(503, e.status)
      assertEquals("server_busy", e.code)
    }
    assertTrue("Busy loadModel must preserve reloadSignal", reloadSignal.isPendingFor(m.file.absolutePath))

    holderRelease.complete(Unit)
    holderJob.join()

    session.chat(req("After busy", model = m.id)).toList()
    assertEquals(2, engine.loadCalls.size)
    assertNull(reloadSignal.pendingPath.value)
  }
}
