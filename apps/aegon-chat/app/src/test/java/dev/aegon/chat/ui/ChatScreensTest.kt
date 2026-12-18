package dev.aegon.chat.ui

import android.app.Application
import androidx.compose.runtime.Composable
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.chat.ChatUiMessage
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.settings.AppSettings
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class ChatScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)
  private val ready = ChatEngineStatus.Ready("m", Backend.HEXAGON, loadMs = 420)

  @Composable
  private fun Chat(
    messages: List<ChatUiMessage> = emptyList(),
    status: ChatEngineStatus = ChatEngineStatus.Idle,
    model: InstalledModel? = SampleData.gemma,
  ) = AppShell(tab = AppTab.CHAT, onTabChange = {}) {
    ChatScreen(
      messages = messages,
      engineStatus = status,
      activeModel = model,
      settings = AppSettings(),
      onSend = {},
      onStop = {},
      onNewChat = {},
      onRegenerate = {},
      onOpenModels = {},
      onOpenBackends = {},
      noModelContent = { modifier -> FirstRunPane(SampleData.device, {}, {}, modifier) },
    )
  }

  @Test
  fun firstRun() {
    harness.each("first-run", Look.ALL) { Chat(model = null) }
    harness.each("first-run-optimizing") {
      FirstRunPane(
        device = SampleData.device,
        onBrowse = {},
        onImport = {},
        progress = { TransferSection(SampleData.optimizing, PackProfile.Q3_M, SampleData.modelsActions) },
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
}
