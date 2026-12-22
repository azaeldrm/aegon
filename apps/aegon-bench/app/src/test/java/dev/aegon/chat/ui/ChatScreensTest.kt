package dev.aegon.chat.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onNodeWithText
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.chat.ChatImageAttachment
import dev.aegon.chat.chat.ChatRole
import dev.aegon.chat.chat.ChatUiMessage
import dev.aegon.chat.chat.TurnStats
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.ui.theme.Aegon
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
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
  ) = AppShell(tab = AppTab.CHAT, onTabChange = {}) {
    ChatScreen(
      messages = messages,
      engineStatus = status,
      activeModel = model,
      settings = settings,
      engineState = engineState,
      onSend = {},
      onStop = {},
      onNewChat = {},
      onRegenerate = {},
      onOpenModels = {},
      onOpenBackends = {},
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
    harness.each("chat-markdown", Look.ALL) { Chat(SampleData.markdown, ready.copy(backend = Backend.HYBRID)) }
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
  fun reducedContextDisplaysLoadedLimitAndPlainWordsNote() {
    val reducedState = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 9472,
      requestedContextLen = 16384,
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
      rule.onNodeWithText("This model reads at most 9472 tokens on Hexagon.").assertIsDisplayed()
      rule.onNodeWithText("ctx 92 / 9472").assertIsDisplayed()
    }
  }
}
