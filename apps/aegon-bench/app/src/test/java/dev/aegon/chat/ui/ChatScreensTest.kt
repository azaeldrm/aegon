package dev.aegon.chat.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isRoot
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextInput
import androidx.test.core.app.ActivityScenario
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.chat.ChatErrorKind
import dev.aegon.chat.chat.ChatImageAttachment
import dev.aegon.chat.chat.ChatRole
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.chat.ChatUiMessage
import dev.aegon.chat.chat.TurnStats
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ContextLimit
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelTier
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.ui.theme.Aegon
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import java.io.FileOutputStream

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class ChatScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  @get:Rule
  val tempFolder = TemporaryFolder()

  private val harness = ScreenHarness(rule)
  private val ready = ChatEngineStatus.Ready("m", Backend.HEXAGON, loadMs = 420)

  private fun sampleImageAttachment(name: String, bg: Int, accent: Int): ChatImageAttachment {
    val file = File(tempFolder.root, "$name.jpg")
    if (!file.exists()) {
      val bmp = Bitmap.createBitmap(320, 240, Bitmap.Config.ARGB_8888)
      val canvas = Canvas(bmp)
      canvas.drawColor(bg)
      val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = accent }
      canvas.drawCircle(160f, 120f, 64f, paint)
      FileOutputStream(file).use { bmp.compress(Bitmap.CompressFormat.JPEG, 90, it) }
      bmp.recycle()
    }
    return ChatImageAttachment(id = name, filePath = file.absolutePath, width = 320, height = 240)
  }

  @Composable
  private fun Chat(
    messages: List<ChatUiMessage> = emptyList(),
    status: ChatEngineStatus = ChatEngineStatus.Idle,
    model: InstalledModel? = SampleData.gemma,
    attachedImages: List<ChatImageAttachment> = emptyList(),
    settings: AppSettings = AppSettings(),
    engineState: EngineState = EngineState(),
    onOpenContext: () -> Unit = {},
    onOpenModels: () -> Unit = {},
    onRegenerate: () -> Unit = {},
    onSend: (String) -> Unit = {},
    externalDismissedMemoryLoadId: Long = -1L,
    onDismissMemoryNote: (Long) -> Unit = {},
  ) = AppShell(tab = AppTab.CHAT, onTabChange = {}) {
    ChatScreen(
      messages = messages,
      engineStatus = status,
      activeModel = model,
      settings = settings,
      engineState = engineState,
      onSend = onSend,
      onStop = {},
      onNewChat = {},
      onRegenerate = onRegenerate,
      onOpenModels = onOpenModels,
      onOpenBackends = {},
      onOpenContext = onOpenContext,
      externalDismissedMemoryLoadId = externalDismissedMemoryLoadId,
      onDismissMemoryNote = onDismissMemoryNote,
      attachedImages = attachedImages,
      noModelContent = { modifier -> FirstRunPane(SampleData.device, {}, {}, modifier) },
    )
  }

  @Test
  fun firstRun() {
    harness.each("first-run", Look.ALL) { Chat(model = null) }
    harness.each("first-run-downloading") {
      FirstRunPane(
        device = SampleData.device,
        onBrowse = {},
        onImport = {},
        progress = { TransferSection(SampleData.downloading, SampleData.modelsActions) },
      )
    }
    harness.assertClean()
  }

  @Test
  fun chat() {
    harness.each("chat-empty", Look.ALL) { Chat(status = ready) }
    harness.each("chat-loading") { Chat(SampleData.thinking, ChatEngineStatus.Loading("m", Backend.AUTO)) }
    harness.each("chat-thinking") { Chat(SampleData.thinking, ChatEngineStatus.Generating("m", Backend.HEXAGON)) }
    harness.each("chat-streaming", Look.ALL) {
      Chat(SampleData.streaming, ChatEngineStatus.Generating("m", Backend.HEXAGON, 22, 19.0))
    }
    harness.each("chat-done", Look.ALL) { Chat(SampleData.done, ready) }
    harness.each("chat-error") { Chat(SampleData.failed, ChatEngineStatus.Error("x")) }
    harness.each("chat-markdown", Look.ALL) { Chat(SampleData.markdown, ready.copy(backend = Backend.VULKAN)) }
    harness.each("chat-keyboard", listOf(Look.DARK.copy(tag = "dark", keyboard = true))) { Chat(SampleData.done, ready) }
    harness.assertClean()
  }

  @Test
  fun visionScreens() {
    val photo1 = sampleImageAttachment("thumb1", Color.rgb(42, 68, 92), Color.rgb(244, 212, 56))
    val photo2 = sampleImageAttachment("thumb2", Color.rgb(58, 76, 62), Color.rgb(232, 231, 224))

    harness.each("chat-composer-thumbnails") {
      Chat(
        messages = SampleData.done,
        status = ready,
        model = SampleData.gemma,
        attachedImages = listOf(photo1, photo2),
      )
    }

    harness.each("chat-attach-sheet") {
      Box(Modifier.background(Aegon.colors.surface)) {
        AttachImageSheetContent(
          remainingSlots = 4,
          onChoosePhoto = {},
          onTakePhoto = {},
        )
      }
    }

    val imageConversation = listOf(
      ChatUiMessage(
        id = 10,
        role = ChatRole.USER,
        content = "What stands out in this photo?",
        images = listOf(photo1),
      ),
      ChatUiMessage(
        id = 11,
        role = ChatRole.ASSISTANT,
        content = "A bright yellow circle sits centered against a deep slate-blue background with clean edges.",
        stats = TurnStats(
          backendLabel = Backend.VULKAN.badgeLabel,
          ttftMs = 480.0,
          prefillTokensPerSec = 118.4,
          decodeTokensPerSec = 18.5,
          promptTokens = 294,
          outputTokens = 18,
          contextTokens = 312,
        ),
      ),
    )
    harness.each("chat-image-bubble") {
      Chat(messages = imageConversation, status = ready, model = SampleData.gemma)
    }

    harness.assertClean()
  }

  @Test
  fun reducedContextDisplaysLoadedLimitWithoutPermanentChatNote() {
    val reducedState = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 9472,
      requestedContextLen = 16384,
      contextLimit = ContextLimit.MODEL,
      modelContextLimit = 9472,
      loadId = 1L,
    )
    harness.interact({
      Chat(
        messages = SampleData.done,
        status = ready,
        model = SampleData.gemma,
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
        engineState = reducedState,
      )
    }) {
      assertTrue(
        rule.onAllNodesWithText("This model reads at most 9472 tokens on Hexagon.")
          .fetchSemanticsNodes().isEmpty(),
      )
      rule.onNodeWithText("ctx 92 / 9472", useUnmergedTree = true).assertIsDisplayed()
    }
  }

  @Test
  fun contextReadoutStatesAndOneTimeMemoryNote() {
    val fixedMemoryState = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 8192,
      requestedContextLen = 32768,
      contextLimit = ContextLimit.MEMORY,
      modelContextLimit = 32768,
      loadId = 5L,
    )
    harness.each("chat-stepped", Look.ALL) {
      Chat(
        messages = SampleData.done,
        status = ready,
        model = SampleData.gemma,
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = 32768),
        engineState = fixedMemoryState,
      )
    }

    val maxMemoryState = fixedMemoryState.copy(requestedContextLen = AppSettings.CONTEXT_MAX)
    harness.each("chat-max-reduced", Look.ALL) {
      Chat(
        messages = SampleData.done,
        status = ready,
        model = SampleData.gemma,
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = AppSettings.CONTEXT_MAX),
        engineState = maxMemoryState,
      )
    }

    harness.each("chat-max-unloaded", Look.ALL) {
      Chat(
        messages = SampleData.done,
        status = ChatEngineStatus.Idle,
        model = SampleData.gemma,
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = AppSettings.CONTEXT_MAX),
        engineState = EngineState(),
      )
    }
    harness.assertClean()

    var opened = 0
    harness.interact({
      Chat(
        messages = SampleData.done,
        status = ready,
        model = SampleData.gemma,
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = 32768),
        engineState = fixedMemoryState,
        onOpenContext = { opened++ },
      )
    }) {
      rule.onNodeWithText("↓ ctx 92 / 8192", useUnmergedTree = true).assertIsDisplayed()
      rule.onNodeWithText("Running at 8192 instead of 32K to fit free memory.").assertIsDisplayed()
      rule.onNodeWithContentDescription(
        "Context, 92 of 8192 tokens used, reduced from 32K to fit free memory. Change context length",
      ).performClick()
      rule.runOnIdle { assertEquals(1, opened) }
      assertTrue(
        rule.onAllNodesWithText("Running at 8192 instead of 32K to fit free memory.")
          .fetchSemanticsNodes().isEmpty(),
      )
      rule.onNodeWithText("↓ ctx 92 / 8192", useUnmergedTree = true).assertIsDisplayed()
    }

    var sent = 0
    harness.interact({
      Chat(
        messages = SampleData.done,
        status = ready,
        model = SampleData.gemma,
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = 32768),
        engineState = fixedMemoryState,
        onSend = { sent++ },
      )
    }) {
      rule.onNodeWithText("Running at 8192 instead of 32K to fit free memory.").assertIsDisplayed()
      rule.onNodeWithTag("chat_input").performTextInput("next turn")
      rule.onNodeWithContentDescription("Send").performClick()
      rule.runOnIdle { assertEquals(1, sent) }
      assertTrue(
        rule.onAllNodesWithText("Running at 8192 instead of 32K to fit free memory.")
          .fetchSemanticsNodes().isEmpty(),
      )
    }

    harness.interact({
      Chat(
        messages = SampleData.done,
        status = ready,
        model = SampleData.gemma,
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = AppSettings.CONTEXT_MAX),
        engineState = maxMemoryState,
      )
    }) {
      rule.onNodeWithText("ctx 92 / 8192", useUnmergedTree = true).assertIsDisplayed()
      assertTrue(
        rule.onAllNodesWithText("Running at 8192 instead of", substring = true)
          .fetchSemanticsNodes().isEmpty(),
      )
    }

    harness.interact({
      Chat(
        messages = SampleData.done,
        status = ChatEngineStatus.Idle,
        model = SampleData.gemma,
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = AppSettings.CONTEXT_MAX),
        engineState = EngineState(),
      )
    }) {
      rule.onNodeWithText("ctx 0 / max", useUnmergedTree = true).assertIsDisplayed()
    }
  }

  @Test
  fun lowMemoryAndCancelledErrorsRenderWithExpectedActions() {
    val lowMem = listOf(
      SampleData.question,
      ChatUiMessage(
        id = 2,
        role = ChatRole.ASSISTANT,
        content = "",
        error = "insufficient pinned headroom for MoE expert cache",
        errorKind = ChatErrorKind.LOW_MEMORY,
        errorMinContextLen = 2048,
      ),
    )
    harness.each("chat-lowram", Look.ALL) { Chat(messages = lowMem, status = ready) }

    val cancelled = listOf(
      SampleData.question,
      ChatUiMessage(
        id = 2,
        role = ChatRole.ASSISTANT,
        content = "",
        error = "Stopped when the app left the screen",
        errorKind = ChatErrorKind.CANCELLED,
      ),
    )
    harness.each("chat-cancelled", Look.ALL) { Chat(messages = cancelled, status = ready) }
    harness.assertClean()

    var retried = 0
    var openedModels = 0
    harness.interact({
      Chat(
        messages = lowMem,
        status = ready,
        onRegenerate = { retried++ },
        onOpenModels = { openedModels++ },
      )
    }) {
      rule.onNodeWithText("Not enough free memory for this model").assertIsDisplayed()
      rule.onNodeWithText(
        "Even 2K of context did not fit. Close other apps and try again, or use a smaller model.",
      ).assertIsDisplayed()
      assertTrue(
        rule.onAllNodesWithContentDescription("Regenerate answer").fetchSemanticsNodes().isEmpty(),
      )
      rule.onNodeWithText("Details").performClick()
      rule.onNodeWithText("insufficient pinned headroom for MoE expert cache").assertIsDisplayed()
      rule.onNodeWithText("Hide details").assertIsDisplayed()
      rule.onNodeWithText("Try again").performClick()
      rule.onNodeWithText("Open Models").performClick()
      rule.runOnIdle {
        assertEquals(1, retried)
        assertEquals(1, openedModels)
      }
    }

    harness.interact({ Chat(messages = cancelled, status = ready, onRegenerate = { retried++ }) }) {
      rule.onNodeWithText("Stopped when the app left the screen").assertIsDisplayed()
      rule.onNodeWithContentDescription("Regenerate answer").performClick()
      rule.runOnIdle { assertEquals(2, retried) }
    }
  }

  @Test
  fun externalSheetOpenDismissesOneTimeMemoryNoteForCurrentLoadId() {
    val memoryReduced = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 8192,
      requestedContextLen = 32768,
      contextLimit = ContextLimit.MEMORY,
      modelContextLimit = 32768,
      loadId = 7L,
    )
    harness.interact({
      Chat(
        messages = SampleData.done,
        status = ready,
        model = SampleData.gemma,
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = 32768),
        engineState = memoryReduced,
        externalDismissedMemoryLoadId = 7L,
      )
    }) {
      assertTrue(
        rule.onAllNodesWithText("Running at 8192 instead of", substring = true).fetchSemanticsNodes().isEmpty(),
      )
      rule.onNodeWithText("↓ ctx 92 / 8192", useUnmergedTree = true).assertIsDisplayed()
    }
  }

  @Test
  fun topBarShowsHexForEverySpecNameAcrossAllLooks() {
    val models = listOf(
      tieredModel("Gemma 4 E2B", "Gemma-4-E2B-XS.aegon", ModelTier.XS),
      tieredModel("Qwen3.5-4B", "Qwen3.5-4B-XS.aegon", ModelTier.XS),
      tieredModel("Nemotron-Dory2.0-4B", "Nemotron-Dory2.0-4B-XS.aegon", ModelTier.XS),
      tieredModel("MiniCPM5-15B-A2.5B", "MiniCPM5-15B-A2.5B-S.aegon", ModelTier.S),
      tieredModel("MiniCPM5-15B-A2.5B", "MiniCPM5-15B-A2.5B-M.aegon", ModelTier.M),
      tieredModel("MiniCPM5-15B-A2.5B", "MiniCPM5-15B-A2.5B-L.aegon", ModelTier.L),
      tieredModel("Qwen4-35B-A3B", "Qwen4-35B-A3B-M.aegon", ModelTier.M),
    )
    for (model in models) {
      harness.each("chat-topbar-${model.id}", Look.ALL) {
        Chat(messages = SampleData.done, status = ready, model = model)
      }
      harness.interact({ Chat(messages = SampleData.done, status = ready, model = model) }) {
        rule.onNodeWithTag("model_line_hex", useUnmergedTree = true).assertIsDisplayed()
      }
    }
    harness.assertClean()
  }

  @Test
  fun topBarHeightUnchangedBetweenNoModelAndTieredModel() {
    val tiered = tieredModel("Gemma 4 E2B", "Gemma-4-E2B-XS.aegon", ModelTier.XS)
    for (look in Look.ALL) {
      val noModelHeight = topBarHeightPx(look = look, model = null)
      val tieredHeight = topBarHeightPx(look = look, model = tiered)
      assertEquals("Top bar height changed on ${look.tag}", noModelHeight, tieredHeight)
    }
    harness.assertClean()
  }

  @Test
  fun backendPillRateHidesOnlyBelow300DpScaledWidth() {
    val tiered = tieredModel("Gemma 4 E2B", "Gemma-4-E2B-XS.aegon", ModelTier.XS)
    val generating = ChatEngineStatus.Generating("m", Backend.HEXAGON, 22, 19.0)

    interactWithLook(Look.NARROW_LARGE, { Chat(SampleData.streaming, generating, tiered) }) {
      assertTrue(rule.onAllNodesWithText("19.0", substring = true, useUnmergedTree = true).fetchSemanticsNodes().isEmpty())
      rule.onNodeWithContentDescription(
        "Backend hexagon, 19.0 tokens per second. Change backend",
      ).assertIsDisplayed()
    }

    val loading = ChatEngineStatus.Loading("m", Backend.HEXAGON)
    interactWithLook(Look.NARROW_LARGE, { Chat(SampleData.thinking, loading, tiered) }) {
      rule.onNodeWithText("loading", useUnmergedTree = true).assertIsDisplayed()
    }

    interactWithLook(Look.LARGE_TEXT, { Chat(SampleData.streaming, generating, tiered) }) {
      rule.onNodeWithText("19.0", useUnmergedTree = true).assertIsDisplayed()
    }

    interactWithLook(Look.NARROW, { Chat(SampleData.streaming, generating, tiered) }) {
      rule.onNodeWithText("19.0", useUnmergedTree = true).assertIsDisplayed()
    }

    interactWithLook(Look.DARK, { Chat(SampleData.streaming, generating, tiered) }) {
      rule.onNodeWithText("19.0 tok/s", useUnmergedTree = true).assertIsDisplayed()
    }
    harness.assertClean()
  }

  private fun tieredModel(family: String, fileName: String, tier: ModelTier) = InstalledModel(
    id = fileName,
    file = File("/data/models/$fileName"),
    allFiles = listOf(File("/data/models/$fileName")),
    sizeBytes = 2_500_000_000L,
    familyLabel = family,
    quantTag = "fitq",
    templateFamily = ChatTemplateFamily.AUTO,
    tier = tier,
  )

  private fun topBarHeightPx(look: Look, model: InstalledModel?): Int {
    var height = 0
    interactWithLook(look, { Chat(messages = emptyList(), status = ready, model = model) }) {
      val rootWidth = rule.onNode(isRoot()).fetchSemanticsNode().size.width
      val heading = hasText(if (model == null) "Chat" else "New chat") and
        SemanticsMatcher.keyIsDefined(SemanticsProperties.Heading)
      var info = rule.onNode(heading).fetchSemanticsNode().layoutInfo
      while (info.parentInfo != null && info.width < rootWidth) {
        info = info.parentInfo!!
      }
      height = info.height
    }
    return height
  }

  private fun interactWithLook(look: Look, content: @Composable () -> Unit, actions: () -> Unit) {
    harness.shoot("pill-check-${look.tag}", listOf(look).first(), content)
    RuntimeEnvironment.setQualifiers("w${look.widthDp}dp-h${look.heightDp}dp-xhdpi")
    RuntimeEnvironment.setFontScale(look.fontScale)
    rule.mainClock.autoAdvance = true
    ActivityScenario.launch(ComponentActivity::class.java).use { scenario ->
      scenario.onActivity {
        it.setContent {
          dev.aegon.chat.ui.theme.AegonTheme(darkTheme = look.dark, reducedMotion = true) { content() }
        }
      }
      actions()
    }
  }
}
