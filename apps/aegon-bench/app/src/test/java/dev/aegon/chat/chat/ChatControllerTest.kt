package dev.aegon.chat.chat

import dev.aegon.chat.engine.AegonNative
import dev.aegon.chat.engine.AegonNativeException
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ChatEngine
import dev.aegon.chat.engine.EngineReloadSignal
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.EngineStats
import dev.aegon.chat.engine.GenerationEvent
import dev.aegon.chat.engine.ImagePixels
import dev.aegon.chat.engine.LowMemoryLoadException
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelFormat
import dev.aegon.chat.server.EngineGate
import dev.aegon.chat.server.EngineOwner
import dev.aegon.chat.settings.AppSettings
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

@OptIn(ExperimentalCoroutinesApi::class)
class ChatControllerTest {

  private class FakeChatEngine(
    private val resolvedBackend: Backend = Backend.HEXAGON,
    private val visionCapable: Boolean = false,
    private val maxContextLimit: Int? = null,
  ) : ChatEngine {
    data class LoadCall(
      val path: String,
      val backend: Backend,
      val contextLen: Int,
      val speculative: Boolean,
    )

    private val _state = MutableStateFlow(EngineState())
    override val state: StateFlow<EngineState> = _state.asStateFlow()
    override val loadedModelPath: String? get() = _state.value.loadedModelPath
    override val activeBackend: Backend? get() = _state.value.activeBackend
    override val requestedBackend: Backend? get() = _state.value.requestedBackend
    override val isLoaded: Boolean get() = _state.value.isLoaded
    override val isGenerating: Boolean get() = _state.value.isGenerating
    override val hasVision: Boolean get() = _state.value.hasVision

    val loadCalls = mutableListOf<LoadCall>()
    val generatedPrompts = mutableListOf<String>()
    val generatedImages = mutableListOf<List<ImagePixels>>()
    val generatedLoops = mutableListOf<Int?>()
    var resetCount = 0
    var releaseCount = 0
    var cancelCount = 0

    var loadError: Throwable? = null
    var onLoad: (suspend () -> Unit)? = null
    var onReset: (suspend () -> Unit)? = null
    var generator: suspend (prompt: String, emit: suspend (GenerationEvent) -> Unit) -> Unit = { _, emit ->
      emit(GenerationEvent.Token("Hello "))
      emit(GenerationEvent.Token("world"))
      emit(
        GenerationEvent.Done(
          EngineStats(
            activeBackend = resolvedBackend,
            prefillTokens = 24,
            prefillMs = 120.0,
            decodeTokens = 2,
            decodeMs = 50.0,
            ttftMs = 120.0,
            outputTokens = 2,
            cancelled = false,
          ),
        ),
      )
    }

    override suspend fun load(
      path: String,
      backend: Backend,
      contextLen: Int,
      speculative: Boolean,
      numThreads: Int,
    ): Backend {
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
        hasVision = visionCapable,
      )
      return resolvedBackend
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
      generatedImages += images
      generatedLoops += loops
      _state.value = _state.value.copy(isGenerating = true)
      try {
        generator(prompt) { event -> emit(event) }
      } finally {
        _state.value = _state.value.copy(isGenerating = false)
      }
    }

    override fun cancel() {
      cancelCount++
    }

    override suspend fun reset() {
      resetCount++
      onReset?.invoke()
    }

    override suspend fun tokenize(text: String, addBos: Boolean): IntArray = IntArray(text.length / 3 + 1)

    override suspend fun release() {
      releaseCount++
      _state.value = EngineState()
    }

    override fun close() {
      _state.value = EngineState()
    }
  }

  private fun sampleModel(
    fileName: String = "gemma-4-E2B-it-q4.aegon",
    family: ChatTemplateFamily = ChatTemplateFamily.GEMMA4,
    hasVision: Boolean = false,
  ): InstalledModel = InstalledModel(
    id = fileName,
    file = File("/tmp/models/$fileName"),
    allFiles = listOf(File("/tmp/models/$fileName")),
    format = ModelFormat.AEGON,
    sizeBytes = 2_000_000_000L,
    familyLabel = "Gemma 4 E2B",
    quantTag = "q4",
    templateFamily = family,
    hasVision = hasVision,
  )

  @Test
  fun sendStreamingDoneUpdatesMessagesAndStats() = runTest {
    val engine = FakeChatEngine(resolvedBackend = Backend.HEXAGON)
    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()
    val settings = AppSettings(backend = Backend.AUTO, contextSize = 4096, speculativeDecoding = true)

    val job = controller.sendMessage("Hi there", model, settings)
    assertNotNull(job)
    job!!.join()

    assertEquals(1, engine.loadCalls.size)
    assertEquals(model.file.absolutePath, engine.loadCalls.first().path)

    val messages = controller.messages.value
    assertEquals(2, messages.size)
    assertEquals(ChatRole.USER, messages[0].role)
    assertEquals("Hi there", messages[0].content)
    assertEquals(ChatRole.ASSISTANT, messages[1].role)
    assertEquals("Hello world", messages[1].content)
    assertFalse(messages[1].isStreaming)
    assertNull(messages[1].error)
    assertEquals("Hexagon NPU", messages[1].stats?.backendLabel)
    assertEquals(24, messages[1].stats?.promptTokens)
    assertEquals(2, messages[1].stats?.outputTokens)

    val status = controller.engineStatus.value
    assertTrue(status is ChatEngineStatus.Ready)
    assertEquals(Backend.HEXAGON, (status as ChatEngineStatus.Ready).backend)
  }

  @Test
  fun followUpTurnUsesIncrementalKvWithClosingTurnMarker() = runTest {
    val engine = FakeChatEngine(resolvedBackend = Backend.VULKAN)
    val controller = ChatController(engine = engine, scope = this)
    val gemmaModel = sampleModel("gemma-4-E2B-it-q4.aegon", ChatTemplateFamily.GEMMA4)
    val settings = AppSettings()

    controller.sendMessage("First question", gemmaModel, settings)!!.join()
    controller.sendMessage("Second question", gemmaModel, settings)!!.join()

    assertEquals(1, engine.loadCalls.size)
    assertEquals(0, engine.resetCount)
    assertEquals(2, engine.generatedPrompts.size)

    assertEquals("<|turn>user\nFirst question<turn|>\n<|turn>model\n", engine.generatedPrompts[0])
    assertEquals("<turn|>\n<|turn>user\nSecond question<turn|>\n<|turn>model\n", engine.generatedPrompts[1])
  }

  @Test
  fun followUpTurnQwenUsesImEndClosingMarker() = runTest {
    val engine = FakeChatEngine(resolvedBackend = Backend.CPU)
    val controller = ChatController(engine = engine, scope = this)
    val qwenModel = sampleModel("Qwen3.5-2B-q4.aegon", ChatTemplateFamily.QWEN35)
    val settings = AppSettings()

    controller.sendMessage("Hello", qwenModel, settings)!!.join()
    controller.sendMessage("Follow up", qwenModel, settings)!!.join()

    assertEquals(0, engine.resetCount)
    assertEquals(
      "<|im_end|>\n<|im_start|>user\nFollow up<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
      engine.generatedPrompts[1],
    )
  }

  @Test
  fun trimmedHistoryResetsKvAndSendsFullTrimmedPrompt() = runTest {
    val engine = FakeChatEngine()
    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()
    val settings = AppSettings(contextSize = 512, maxOutputTokens = 256)

    val longFirstMsg = "word ".repeat(180).trim()
    controller.sendMessage(longFirstMsg, model, settings)!!.join()
    controller.sendMessage("Now a new question", model, settings)!!.join()

    assertEquals(1, engine.resetCount)
    assertEquals("<|turn>user\nNow a new question<turn|>\n<|turn>model\n", engine.generatedPrompts[1])
  }

  @Test
  fun stopCancelsGenerationAndMarksTurnStoppedAndResetsNextTurn() = runTest {
    val engine = FakeChatEngine()
    val tokenGate = CompletableDeferred<Unit>()
    val cancelGate = CompletableDeferred<Unit>()
    var turn = 0
    engine.generator = { _, emit ->
      turn++
      if (turn == 1) {
        emit(GenerationEvent.Token("Partial"))
        tokenGate.complete(Unit)
        cancelGate.await()
        emit(
          GenerationEvent.Done(
            EngineStats(
              activeBackend = Backend.HEXAGON,
              prefillTokens = 10,
              prefillMs = 50.0,
              decodeTokens = 1,
              decodeMs = 20.0,
              outputTokens = 1,
              cancelled = true,
            ),
          ),
        )
      } else {
        emit(GenerationEvent.Token("Fresh reply"))
        emit(
          GenerationEvent.Done(
            EngineStats(
              activeBackend = Backend.HEXAGON,
              prefillTokens = 12,
              prefillMs = 60.0,
              decodeTokens = 2,
              decodeMs = 30.0,
              outputTokens = 2,
              cancelled = false,
            ),
          ),
        )
      }
    }

    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()
    val settings = AppSettings()

    val job1 = controller.sendMessage("Start", model, settings)!!
    tokenGate.await()
    controller.stopGeneration()
    assertEquals(1, engine.cancelCount)
    cancelGate.complete(Unit)
    job1.join()

    val assistantMsg = controller.messages.value.last()
    assertEquals("Partial", assistantMsg.content)
    assertFalse(assistantMsg.isStreaming)
    assertTrue(assistantMsg.stats?.stopped == true)

    controller.sendMessage("Next", model, settings)!!.join()
    assertEquals(1, engine.resetCount)
    assertTrue(engine.generatedPrompts[1].startsWith("<|turn>user\nStart"))
  }

  @Test
  fun modelSwitchReleasesOldEngineAndLoadsNewModel() = runTest {
    val engine = FakeChatEngine()
    val controller = ChatController(engine = engine, scope = this)
    val modelA = sampleModel("gemma-4-E2B-it-q4.aegon", ChatTemplateFamily.GEMMA4)
    val modelB = sampleModel("Qwen3.5-2B-q4.aegon", ChatTemplateFamily.QWEN35)
    val settings = AppSettings()

    controller.sendMessage("Hi A", modelA, settings)!!.join()
    assertTrue(engine.isLoaded)

    controller.onModelSwitched(modelB).join()
    assertEquals(1, engine.releaseCount)
    assertFalse(engine.isLoaded)
    assertEquals(ChatEngineStatus.Idle, controller.engineStatus.value)

    controller.sendMessage("Hi B", modelB, settings)!!.join()
    assertEquals(2, engine.loadCalls.size)
    assertEquals(modelB.file.absolutePath, engine.loadCalls[1].path)
  }

  @Test
  fun settingsChangeRequiringReloadReleasesEngine() = runTest {
    val engine = FakeChatEngine()
    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()
    val initial = AppSettings(backend = Backend.AUTO, contextSize = 4096, speculativeDecoding = true)

    controller.sendMessage("Hi", model, initial)!!.join()
    assertTrue(engine.isLoaded)

    val updated = initial.copy(backend = Backend.VULKAN)
    controller.onSettingsChanged(initial, updated)?.join()

    assertEquals(1, engine.releaseCount)
    assertFalse(engine.isLoaded)
    assertEquals(ChatEngineStatus.Idle, controller.engineStatus.value)
  }

  @Test
  fun errorPathSurfacesMessageOnAssistantAndStatus() = runTest {
    val engine = FakeChatEngine()
    engine.loadError = IllegalStateException("Failed to map model weights")
    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()

    controller.sendMessage("Hello", model, AppSettings())!!.join()

    val assistantMsg = controller.messages.value.last()
    assertFalse(assistantMsg.isStreaming)
    assertEquals("Failed to map model weights", assistantMsg.error)
    assertTrue(controller.engineStatus.value is ChatEngineStatus.Error)
    assertEquals(
      "Failed to map model weights",
      (controller.engineStatus.value as ChatEngineStatus.Error).message,
    )
  }

  @Test
  fun newChatClearsMessagesAndResetsLoadedSession() = runTest {
    val engine = FakeChatEngine()
    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()

    controller.sendMessage("Hello", model, AppSettings())!!.join()
    assertEquals(2, controller.messages.value.size)

    controller.newChat().join()
    assertTrue(controller.messages.value.isEmpty())
    assertEquals(1, engine.resetCount)
  }

  @Test
  fun releaseEngineUnloadsModelAndReloadsOnNextTurn() = runTest {
    val engine = FakeChatEngine()
    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()

    controller.sendMessage("Before background", model, AppSettings())!!.join()
    assertTrue(engine.isLoaded)

    controller.releaseEngine().join()
    assertEquals(1, engine.releaseCount)
    assertFalse(engine.isLoaded)
    assertEquals(ChatEngineStatus.Idle, controller.engineStatus.value)

    controller.sendMessage("After resume", model, AppSettings())!!.join()
    assertEquals(2, engine.loadCalls.size)
    assertTrue(engine.generatedPrompts[1].contains("Before background"))
    assertTrue(engine.generatedPrompts[1].contains("After resume"))
  }

  @Test
  fun vulkanBackendSurfacesVulkanBadgeInStatusAndTurnStats() = runTest {
    val engine = FakeChatEngine(resolvedBackend = Backend.VULKAN)
    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()
    val settings = AppSettings(backend = Backend.VULKAN)

    controller.sendMessage("Test vulkan", model, settings)!!.join()

    assertEquals(Backend.VULKAN, engine.loadCalls.single().backend)
    val assistantMsg = controller.messages.value.last()
    assertEquals("Vulkan GPU", assistantMsg.stats?.backendLabel)
    val status = controller.engineStatus.value
    assertTrue(status is ChatEngineStatus.Ready)
    assertEquals(Backend.VULKAN, (status as ChatEngineStatus.Ready).backend)
  }

  @Test
  fun contextUseAddsUpAcrossTurnsAndRestartsWithANewChat() = runTest {
    val engine = FakeChatEngine()
    val controller = ChatController(engine = engine, scope = this)
    val settings = AppSettings()

    controller.sendMessage("One", sampleModel(), settings)!!.join()
    assertEquals(26, controller.messages.value.last().stats?.contextTokens)
    controller.sendMessage("Two", sampleModel(), settings)!!.join()
    assertEquals(52, controller.messages.value.last().stats?.contextTokens)

    controller.newChat().join()
    controller.sendMessage("Three", sampleModel(), settings)!!.join()
    assertEquals(26, controller.messages.value.last().stats?.contextTokens)
  }

  @Test
  fun regenerateReplacesOnlyTheLastAnswerAndRebuildsThePrompt() = runTest {
    val engine = FakeChatEngine()
    val controller = ChatController(engine = engine, scope = this)
    val settings = AppSettings()

    controller.sendMessage("First", sampleModel(), settings)!!.join()
    controller.sendMessage("Second", sampleModel(), settings)!!.join()
    val firstAnswer = controller.messages.value[1]
    controller.regenerateLast(sampleModel(), settings)!!.join()

    val messages = controller.messages.value
    assertEquals(listOf("First", "Hello world", "Second", "Hello world"), messages.map { it.content })
    assertEquals(firstAnswer, messages[1])
    assertEquals(
      "<|turn>user\nFirst<turn|>\n<|turn>model\nHello world<turn|>\n<|turn>user\nSecond<turn|>\n<|turn>model\n",
      engine.generatedPrompts.last(),
    )
    assertEquals(1, engine.resetCount)
    assertEquals(1, engine.loadCalls.size)
  }

  @Test
  fun regenerateDoesNothingWithoutAQuestion() = runTest {
    val controller = ChatController(engine = FakeChatEngine(), scope = this)
    assertNull(controller.regenerateLast(sampleModel(), AppSettings()))
  }

  @Test
  fun incrementalTurnSendsOnlyNewImagesAndRebuildSendsKeptImagesInOrder() = runTest {
    val engine = FakeChatEngine(visionCapable = true)
    val loadedIds = mutableListOf<Pair<String, Int>>()
    val loader = ImagePixelLoader { att, maxTokens ->
      loadedIds += att.id to maxTokens
      val tag = att.id.toInt().toByte()
      ImagePixels(rgb = byteArrayOf(tag, 0, 0), width = 1, height = 1, maxTokens = maxTokens)
    }
    val controller = ChatController(engine = engine, scope = this, imagePixelLoader = loader)
    val gemma = sampleModel("gemma-4-E2B-it-q4.aegon", ChatTemplateFamily.GEMMA4, hasVision = true)
    val settings = AppSettings()

    val img1 = ChatImageAttachment("1", "/cache/1.jpg", 1, 1)
    val img2 = ChatImageAttachment("2", "/cache/2.jpg", 1, 1)
    val img3 = ChatImageAttachment("3", "/cache/3.jpg", 1, 1)

    controller.sendMessage("", gemma, settings, images = listOf(img1))!!.join()
    assertEquals(ChatController.DEFAULT_IMAGE_PROMPT, controller.messages.value.first().content)
    assertEquals("<|turn>user\n<__aegon_image__>Describe this image.<turn|>\n<|turn>model\n", engine.generatedPrompts[0])
    assertEquals(listOf<Byte>(1), engine.generatedImages[0].map { it.rgb[0] })
    assertEquals(0, engine.generatedImages[0].single().maxTokens)

    controller.sendMessage("Now check this", gemma, settings, images = listOf(img2))!!.join()
    assertEquals(0, engine.resetCount)
    assertEquals(
      "<turn|>\n<|turn>user\n<__aegon_image__>Now check this<turn|>\n<|turn>model\n",
      engine.generatedPrompts[1],
    )
    assertEquals(listOf<Byte>(2), engine.generatedImages[1].map { it.rgb[0] })

    val updatedSettings = settings.copy(temperature = 0.2)
    controller.onSettingsChanged(settings, updatedSettings)
    controller.sendMessage("Compare all", gemma, updatedSettings, images = listOf(img3))!!.join()
    assertEquals(1, engine.resetCount)
    assertEquals(
      "<|turn>user\n<__aegon_image__>Describe this image.<turn|>\n" +
        "<|turn>model\nHello world<turn|>\n" +
        "<|turn>user\n<__aegon_image__>Now check this<turn|>\n" +
        "<|turn>model\nHello world<turn|>\n" +
        "<|turn>user\n<__aegon_image__>Compare all<turn|>\n" +
        "<|turn>model\n",
      engine.generatedPrompts[2],
    )
    assertEquals(listOf<Byte>(1, 2, 3), engine.generatedImages[2].map { it.rgb[0] })
  }

  @Test
  fun qwenRequests512MaxTokensAndTrimmedRebuildDropsOldImages() = runTest {
    val engine = FakeChatEngine(visionCapable = true)
    val loader = ImagePixelLoader { att, maxTokens ->
      ImagePixels(rgb = byteArrayOf(att.id.toInt().toByte(), 0, 0), width = 1, height = 1, maxTokens = maxTokens)
    }
    val controller = ChatController(engine = engine, scope = this, imagePixelLoader = loader)
    val qwen = sampleModel("Qwen3.5-2B-q4.aegon", ChatTemplateFamily.QWEN35, hasVision = true)
    val settings = AppSettings(contextSize = 1200, maxOutputTokens = 256)

    val img1 = ChatImageAttachment("1", "/cache/1.jpg", 1, 1)
    val img2 = ChatImageAttachment("2", "/cache/2.jpg", 1, 1)

    controller.sendMessage("First photo", qwen, settings, images = listOf(img1))!!.join()
    assertEquals(512, engine.generatedImages[0].single().maxTokens)

    controller.sendMessage("Second photo", qwen, settings, images = listOf(img2))!!.join()
    assertEquals(1, engine.resetCount)
    assertEquals(listOf<Byte>(2), engine.generatedImages[1].map { it.rgb[0] })
    assertEquals(512, engine.generatedImages[1].single().maxTokens)
  }

  @Test
  fun nonVisionModelRejectsImagesAndAttachmentLimitAndCleanupWork() = runTest {
    val engine = FakeChatEngine(visionCapable = false)
    val deleted = mutableListOf<String>()
    val controller = ChatController(
      engine = engine,
      scope = this,
      onClearImages = { list -> deleted += list.map { it.id } },
    )

    for (i in 1..4) {
      assertTrue(controller.addAttachment(ChatImageAttachment("$i", "/cache/$i.jpg", 10, 10)))
    }
    assertEquals(4, controller.pendingAttachments.value.size)
    assertFalse(controller.addAttachment(ChatImageAttachment("5", "/cache/5.jpg", 10, 10)))
    assertEquals(4, controller.pendingAttachments.value.size)
    assertNotNull(controller.attachmentError.value)
    assertEquals(listOf("5"), deleted)

    controller.removeAttachment("2")
    assertEquals(listOf("1", "3", "4"), controller.pendingAttachments.value.map { it.id })
    assertEquals(listOf("5", "2"), deleted)

    val textOnly = sampleModel(hasVision = false)
    val img = controller.pendingAttachments.value.first()
    controller.sendMessage("Look", textOnly, AppSettings(), images = listOf(img))!!.join()
    assertTrue(engine.generatedPrompts.isEmpty())
    assertTrue(controller.engineStatus.value is ChatEngineStatus.Error)

    controller.newChat().join()
    assertTrue(controller.pendingAttachments.value.isEmpty())
    assertTrue(controller.messages.value.isEmpty())
    assertTrue(deleted.containsAll(listOf("1", "3", "4")))
  }

  @Test
  fun busyGateRejectsConcurrentTurnsDuringResetAndImageDecode() = runTest {
    val engine = FakeChatEngine(visionCapable = true)
    val resetEntered = CompletableDeferred<Unit>()
    val resetRelease = CompletableDeferred<Unit>()
    val imageEntered = CompletableDeferred<Unit>()
    val imageRelease = CompletableDeferred<Unit>()

    val controller = ChatController(
      engine = engine,
      scope = this,
      imagePixelLoader = ImagePixelLoader { _, maxTokens ->
        imageEntered.complete(Unit)
        imageRelease.await()
        ImagePixels(rgb = ByteArray(12), width = 2, height = 2, maxTokens = maxTokens)
      },
    )
    val model = sampleModel(hasVision = true)
    val settings = AppSettings(systemPrompt = "v1")

    controller.sendMessage("Turn 1", model, settings)!!.join()
    assertFalse(controller.isBusy)

    engine.onReset = {
      resetEntered.complete(Unit)
      resetRelease.await()
    }
    val img = ChatImageAttachment("img-1", "/cache/1.jpg", 2, 2)
    val job2 = controller.sendMessage(
      "Turn 2",
      model,
      settings.copy(systemPrompt = "v2"),
      images = listOf(img),
    )
    assertNotNull(job2)
    assertTrue(controller.isBusy)
    assertNull(controller.sendMessage("Concurrent before start", model, settings))

    resetEntered.await()
    assertTrue(controller.isBusy)
    assertNull(controller.sendMessage("Concurrent during reset", model, settings))
    assertNull(controller.regenerateLast(model, settings))
    resetRelease.complete(Unit)

    imageEntered.await()
    assertTrue(controller.isBusy)
    assertNull(controller.sendMessage("Concurrent during image decode", model, settings))
    assertNull(controller.regenerateLast(model, settings))
    imageRelease.complete(Unit)

    job2!!.join()
    assertFalse(controller.isBusy)
    assertEquals(2, engine.generatedPrompts.size)
  }

  @Test
  fun stopGenerationDuringModelLoadSkipsGenerate() = runTest {
    val engine = FakeChatEngine()
    val loadEntered = CompletableDeferred<Unit>()
    val loadRelease = CompletableDeferred<Unit>()
    engine.onLoad = {
      loadEntered.complete(Unit)
      loadRelease.await()
    }

    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()
    val settings = AppSettings()

    val job = controller.sendMessage("Hello during load", model, settings)!!
    loadEntered.await()
    controller.stopGeneration()
    loadRelease.complete(Unit)
    job.join()

    assertEquals(1, engine.loadCalls.size)
    assertTrue("generate() must not run when Stop was pressed during load", engine.generatedPrompts.isEmpty())
    assertFalse(controller.messages.value.last().isStreaming)
    assertTrue(controller.engineStatus.value is ChatEngineStatus.Ready)
    assertFalse(controller.isBusy)
  }

  @Test
  fun newChatDuringModelLoadSkipsGenerateAndClearsConversation() = runTest {
    val engine = FakeChatEngine()
    val loadEntered = CompletableDeferred<Unit>()
    val loadRelease = CompletableDeferred<Unit>()
    engine.onLoad = {
      loadEntered.complete(Unit)
      loadRelease.await()
    }

    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel()
    val settings = AppSettings()

    val sendJob = controller.sendMessage("Cancel me", model, settings)!!
    loadEntered.await()
    val newChatJob = controller.newChat()
    loadRelease.complete(Unit)
    sendJob.join()
    newChatJob.join()

    assertTrue("generate() must not run when New chat was pressed during load", engine.generatedPrompts.isEmpty())
    assertTrue(controller.messages.value.isEmpty())
    assertFalse(controller.isBusy)
  }

  @Test
  fun stopGenerationDuringImageDecodeSkipsGenerate() = runTest {
    val engine = FakeChatEngine(visionCapable = true)
    val imageEntered = CompletableDeferred<Unit>()
    val imageRelease = CompletableDeferred<Unit>()

    val controller = ChatController(
      engine = engine,
      scope = this,
      imagePixelLoader = ImagePixelLoader { _, maxTokens ->
        imageEntered.complete(Unit)
        imageRelease.await()
        ImagePixels(rgb = ByteArray(12), width = 2, height = 2, maxTokens = maxTokens)
      },
    )
    val model = sampleModel(hasVision = true)
    val settings = AppSettings()
    val img = ChatImageAttachment("img-2", "/cache/2.jpg", 2, 2)

    val job = controller.sendMessage("Describe", model, settings, images = listOf(img))!!
    imageEntered.await()
    controller.stopGeneration()
    imageRelease.complete(Unit)
    job.join()

    assertTrue("generate() must not run when Stop was pressed during image decode", engine.generatedPrompts.isEmpty())
    assertFalse(controller.messages.value.last().isStreaming)
    assertFalse(controller.isBusy)
  }

  @Test
  fun chatWaitingOnSharedGateCanBeStoppedWithoutCancellingOtherOwner() = runTest {
    val engine = FakeChatEngine()
    val gate = EngineGate()
    val controller = ChatController(engine = engine, scope = this, gate = gate)
    val model = sampleModel()

    val serverEntered = CompletableDeferred<Unit>()
    val serverRelease = CompletableDeferred<Unit>()
    val serverJob = launch {
      gate.withEngine(EngineOwner.SERVER) {
        serverEntered.complete(Unit)
        serverRelease.await()
      }
    }
    serverEntered.await()

    val chatJob = controller.sendMessage("Queued chat", model, AppSettings())!!
    runCurrent()
    assertTrue(controller.isBusy)
    assertEquals(1, gate.waitingCount.value)

    controller.stopGeneration()
    chatJob.join()

    assertEquals("Stop while waiting on gate must not cancel the server's run", 0, engine.cancelCount)
    assertTrue(engine.generatedPrompts.isEmpty())
    assertFalse(controller.isBusy)
    assertFalse(controller.messages.value.last().isStreaming)
    assertEquals(0, gate.waitingCount.value)

    serverRelease.complete(Unit)
    serverJob.join()
  }

  @Test
  fun chatResetsKvAndRebuildsHistoryAfterServerUsesSameModelAndReloadsAfterModelSwap() = runTest {
    val engine = FakeChatEngine(resolvedBackend = Backend.VULKAN)
    val gate = EngineGate()
    val controller = ChatController(engine = engine, scope = this, gate = gate)
    val modelA = sampleModel("gemma-4-E2B-it-q4.aegon", ChatTemplateFamily.GEMMA4)
    val modelB = sampleModel("Qwen3.5-2B-q4.aegon", ChatTemplateFamily.QWEN35)
    val settings = AppSettings(backend = Backend.VULKAN)

    controller.sendMessage("Chat 1", modelA, settings)!!.join()
    assertEquals(1, engine.loadCalls.size)
    assertEquals(0, engine.resetCount)

    gate.withEngine(EngineOwner.SERVER) {
      engine.generate("server prompt").collect {}
    }

    controller.sendMessage("Chat 2", modelA, settings)!!.join()
    assertEquals(1, engine.loadCalls.size)
    assertEquals(1, engine.resetCount)
    assertEquals(
      "<|turn>user\nChat 1<turn|>\n<|turn>model\nHello world<turn|>\n<|turn>user\nChat 2<turn|>\n<|turn>model\n",
      engine.generatedPrompts.last(),
    )

    gate.withEngine(EngineOwner.SERVER) {
      engine.load(modelB.file.absolutePath, Backend.VULKAN, settings.contextSize, settings.speculativeDecoding)
      engine.generate("server prompt B").collect {}
    }

    controller.sendMessage("Chat 3", modelA, settings)!!.join()
    assertEquals(3, engine.loadCalls.size)
    assertEquals(modelA.file.absolutePath, engine.loadCalls.last().path)
    assertTrue(engine.generatedPrompts.last().contains("Chat 1"))
    assertTrue(engine.generatedPrompts.last().contains("Chat 2"))
    assertTrue(engine.generatedPrompts.last().contains("Chat 3"))
  }

  @Test
  fun releaseEngineDoesNotDeadlockWhenServerHoldsGate() = runTest {
    val engine = FakeChatEngine()
    val gate = EngineGate()
    val controller = ChatController(engine = engine, scope = this, gate = gate)

    val serverEntered = CompletableDeferred<Unit>()
    val serverRelease = CompletableDeferred<Unit>()
    val serverJob = launch {
      gate.withEngine(EngineOwner.SERVER) {
        engine.load(sampleModel().file.absolutePath, Backend.VULKAN, 4096, true)
        serverEntered.complete(Unit)
        serverRelease.await()
      }
    }
    serverEntered.await()

    controller.releaseEngine().join()
    assertEquals(1, engine.releaseCount)
    assertFalse(engine.isLoaded)

    serverRelease.complete(Unit)
    serverJob.join()
  }

  @Test
  fun reducedLoadedContextDoesNotReloadOnEveryMessageAndTrimsHistoryToRealLimit() = runTest {
    val engine = FakeChatEngine(
      resolvedBackend = Backend.HEXAGON,
      maxContextLimit = 700,
    )
    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel("Qwen3.5-4B-q4.aegon", ChatTemplateFamily.QWEN35)
    val settings = AppSettings(
      backend = Backend.HEXAGON,
      contextSize = 16384,
      maxOutputTokens = 256,
    )

    val longTurn1 = "alpha ".repeat(140)
    controller.sendMessage(longTurn1, model, settings)!!.join()
    assertEquals(1, engine.loadCalls.size)
    assertEquals(700, engine.state.value.contextLen)
    assertEquals(16384, engine.state.value.requestedContextLen)

    val longTurn2 = "beta ".repeat(140)
    controller.sendMessage(longTurn2, model, settings)!!.join()
    assertEquals("Reduced context must not trigger reload loop", 1, engine.loadCalls.size)
    assertFalse(
      "HistoryTrimmer must budget against loaded 700 tokens, dropping turn 1",
      engine.generatedPrompts.last().contains("alpha alpha"),
    )
    assertTrue(engine.generatedPrompts.last().contains("beta beta"))
  }

  @Test
  fun changingLoopsDuringChatResetsAndRereadsHistoryWithoutReloadingModel() = runTest {
    val engine = FakeChatEngine(resolvedBackend = Backend.VULKAN)
    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel("nemotron-dory2-4b-q4.aegon", ChatTemplateFamily.DORY2)
    val initialSettings = AppSettings(backend = Backend.VULKAN, loops = 2)

    controller.sendMessage("Remember the word mango.", model, initialSettings)!!.join()
    assertEquals(1, engine.loadCalls.size)
    assertEquals(0, engine.resetCount)
    assertEquals(listOf(2), engine.generatedLoops)

    val updatedSettings = initialSettings.copy(loops = 4)
    controller.onSettingsChanged(initialSettings, updatedSettings)

    controller.sendMessage("What word did I say?", model, updatedSettings)!!.join()
    assertEquals("Changing loops must not reload the model", 1, engine.loadCalls.size)
    assertEquals("Changing loops must reset the session before re-reading history", 1, engine.resetCount)
    assertEquals(listOf(2, 4), engine.generatedLoops)
    val secondPrompt = engine.generatedPrompts.last()
    assertTrue("Expected history to be re-read: $secondPrompt", secondPrompt.contains("Remember the word mango."))
    assertTrue("Expected prior answer in re-read history: $secondPrompt", secondPrompt.contains("Hello world"))
    assertTrue("Expected new user turn in prompt: $secondPrompt", secondPrompt.contains("What word did I say?"))
  }

  @Test
  fun changingContextDuringAnswerDoesNotCancelAndUsesOverrideOnNextTurn() = runTest {
    val engine = FakeChatEngine(resolvedBackend = Backend.HEXAGON)
    val tokGate = CompletableDeferred<Unit>()
    val finishGate = CompletableDeferred<Unit>()
    var turn = 0
    engine.generator = { _, emit ->
      turn++
      emit(GenerationEvent.Token("answer-$turn"))
      if (turn == 1) {
        tokGate.complete(Unit)
        finishGate.await()
      }
      emit(GenerationEvent.Done(EngineStats(Backend.HEXAGON, 10, 5.0, 1, 5.0, outputTokens = 1)))
    }

    val controller = ChatController(engine = engine, scope = this)
    val model = sampleModel("Qwen3.5-4B-q4.aegon", ChatTemplateFamily.QWEN35)
    val initial = AppSettings(contextSize = 16384)
    val updated = initial.copy(contextOverrides = mapOf(model.id to 8192))

    val job1 = controller.sendMessage("First", model, initial)!!
    tokGate.await()
    assertNull(controller.onSettingsChanged(initial, updated))
    assertEquals(0, engine.cancelCount)
    assertEquals(0, engine.releaseCount)
    finishGate.complete(Unit)
    job1.join()

    assertEquals("answer-1", controller.messages.value.last().content)
    assertEquals(16384, engine.loadCalls.single().contextLen)

    controller.sendMessage("Second", model, updated)!!.join()
    assertEquals(2, engine.loadCalls.size)
    assertEquals(8192, engine.loadCalls.last().contextLen)
  }

  @Test
  fun reloadSignalForcesOneReloadAndClears() = runTest {
    val engine = FakeChatEngine(resolvedBackend = Backend.HEXAGON)
    val reloadSignal = EngineReloadSignal()
    val controller = ChatController(engine = engine, scope = this, reloadSignal = reloadSignal)
    val model = sampleModel()
    val settings = AppSettings(contextSize = 8192)

    controller.sendMessage("One", model, settings)!!.join()
    assertEquals(1, engine.loadCalls.size)

    controller.sendMessage("Two", model, settings)!!.join()
    assertEquals(1, engine.loadCalls.size)

    reloadSignal.request(model.file.absolutePath)
    controller.sendMessage("Three", model, settings)!!.join()
    assertEquals(2, engine.loadCalls.size)
    assertNull(reloadSignal.pendingPath.value)

    controller.sendMessage("Four", model, settings)!!.join()
    assertEquals(2, engine.loadCalls.size)
  }

  @Test
  fun lowMemoryAndBackgroundCancelSurfaceStructuredNotes() = runTest {
    val oomEngine = FakeChatEngine()
    oomEngine.loadError = LowMemoryLoadException(1536, "needs pinned memory")
    val oomController = ChatController(engine = oomEngine, scope = this)
    val model = sampleModel()

    oomController.sendMessage("Try", model, AppSettings())!!.join()
    val oomMsg = oomController.messages.value.last()
    assertEquals(ChatErrorKind.LOW_MEMORY, oomMsg.errorKind)
    assertEquals(1536, oomMsg.errorMinContextLen)
    assertEquals("needs pinned memory", oomMsg.error)

    val rawOomEngine = FakeChatEngine()
    rawOomEngine.loadError = AegonNativeException(
      AegonNative.STATUS_ERR_HARDWARE_FAILED,
      "insufficient pinned headroom for MoE expert cache",
    )
    val rawOomController = ChatController(engine = rawOomEngine, scope = this)
    rawOomController.sendMessage("Try raw", model, AppSettings(contextSize = 1024))!!.join()
    val rawOomMsg = rawOomController.messages.value.last()
    assertEquals(ChatErrorKind.LOW_MEMORY, rawOomMsg.errorKind)
    assertEquals(1024, rawOomMsg.errorMinContextLen)

    val bgEngine = FakeChatEngine()
    val loadEntered = CompletableDeferred<Unit>()
    val loadRelease = CompletableDeferred<Unit>()
    bgEngine.onLoad = {
      loadEntered.complete(Unit)
      loadRelease.await()
    }
    val bgController = ChatController(engine = bgEngine, scope = this)
    val bgJob = bgController.sendMessage("Before leaving", model, AppSettings())!!
    loadEntered.await()
    val releaseJob = bgController.releaseEngine(fromBackground = true)
    loadRelease.complete(Unit)
    bgJob.join()
    releaseJob.join()

    val bgMsg = bgController.messages.value.last()
    assertFalse(bgMsg.isStreaming)
    assertEquals(ChatErrorKind.CANCELLED, bgMsg.errorKind)
    assertEquals("Stopped when the app left the screen", bgMsg.error)

    val stopEngine = FakeChatEngine()
    val stopEntered = CompletableDeferred<Unit>()
    val stopRelease = CompletableDeferred<Unit>()
    stopEngine.onLoad = {
      stopEntered.complete(Unit)
      stopRelease.await()
    }
    val stopController = ChatController(engine = stopEngine, scope = this)
    val stopJob = stopController.sendMessage("Stop me", model, AppSettings())!!
    stopEntered.await()
    stopController.stopGeneration()
    stopRelease.complete(Unit)
    stopJob.join()

    val stopMsg = stopController.messages.value.last()
    assertFalse(stopMsg.isStreaming)
    assertEquals(ChatErrorKind.CANCELLED, stopMsg.errorKind)
    assertEquals("Stopped", stopMsg.error)

    val prefillStopEngine = FakeChatEngine()
    val genEntered = CompletableDeferred<Unit>()
    val genRelease = CompletableDeferred<Unit>()
    prefillStopEngine.generator = { _, emit ->
      genEntered.complete(Unit)
      genRelease.await()
      emit(
        GenerationEvent.Done(
          EngineStats(
            activeBackend = Backend.HEXAGON,
            prefillTokens = 12,
            prefillMs = 40.0,
            decodeTokens = 0,
            decodeMs = 0.0,
            outputTokens = 0,
            cancelled = true,
          ),
        ),
      )
    }
    val prefillStopController = ChatController(engine = prefillStopEngine, scope = this)
    val prefillStopJob = prefillStopController.sendMessage("Stop during prefill", model, AppSettings())!!
    genEntered.await()
    prefillStopController.stopGeneration()
    genRelease.complete(Unit)
    prefillStopJob.join()

    val prefillStopMsg = prefillStopController.messages.value.last()
    assertFalse(prefillStopMsg.isStreaming)
    assertEquals(ChatErrorKind.CANCELLED, prefillStopMsg.errorKind)
    assertEquals("Stopped", prefillStopMsg.error)
  }

  @Test
  fun vulkanOnlyModelFallsBackToCpuOnMemoryGuardAndReusesCpuSession() = runTest {
    val engine = FakeChatEngine(resolvedBackend = Backend.CPU)
    val vulkanOnly = sampleModel("granite-4.2-8b-q4.aegon", ChatTemplateFamily.GRANITE4).copy(vulkanOnly = true)
    var failVulkan = true
    val loadAttempts = mutableListOf<Backend>()
    val fallbackEngine = object : ChatEngine by engine {
      override suspend fun load(
        path: String,
        backend: Backend,
        contextLen: Int,
        speculative: Boolean,
        numThreads: Int,
      ): Backend {
        loadAttempts += backend
        if (backend == Backend.VULKAN && failVulkan) {
          throw LowMemoryLoadException(2048, "pinned memory")
        }
        return engine.load(path, backend, contextLen, speculative, numThreads)
      }
    }
    val controller = ChatController(engine = fallbackEngine, scope = this)
    val settings = AppSettings(backend = Backend.AUTO)

    controller.sendMessage("One", vulkanOnly, settings)!!.join()
    assertEquals(listOf(Backend.VULKAN, Backend.CPU), loadAttempts)

    failVulkan = false
    controller.sendMessage("Two", vulkanOnly, settings)!!.join()
    assertEquals(listOf(Backend.VULKAN, Backend.CPU), loadAttempts)
  }
}
