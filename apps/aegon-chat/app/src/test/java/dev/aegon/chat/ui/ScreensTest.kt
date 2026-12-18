package dev.aegon.chat.ui

import android.app.Application
import androidx.compose.runtime.Composable
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.chat.ChatUiMessage
import dev.aegon.chat.engine.Backend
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
class ScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)
  private val ready = ChatEngineStatus.Ready("m", Backend.HEXAGON, loadMs = 420)
  private val allLooks = listOf(Look.DARK, Look.LIGHT, Look.NARROW, Look.LARGE_TEXT, Look.NARROW_LARGE)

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

  private fun each(name: String, looks: List<Look> = listOf(Look.DARK, Look.LIGHT), content: @Composable () -> Unit) {
    looks.forEach { harness.shoot(name, it, content) }
  }

  @Test
  fun firstRun() {
    each("first-run", allLooks) { Chat(model = null) }
    harness.assertClean()
  }

  @Test
  fun chat() {
    each("chat-empty", allLooks) { Chat(status = ready) }
    each("chat-loading") { Chat(SampleData.thinking, ChatEngineStatus.Loading("m", Backend.AUTO)) }
    each("chat-thinking") { Chat(SampleData.thinking, ChatEngineStatus.Generating("m", Backend.HEXAGON)) }
    each("chat-streaming", allLooks) {
      Chat(SampleData.streaming, ChatEngineStatus.Generating("m", Backend.HEXAGON, 22, 19.0))
    }
    each("chat-done", allLooks) { Chat(SampleData.done, ready) }
    each("chat-error") { Chat(SampleData.failed, ChatEngineStatus.Error("x")) }
    each("chat-markdown", allLooks) { Chat(SampleData.markdown, ready.copy(backend = Backend.HYBRID)) }
    each("chat-keyboard", listOf(Look.DARK.copy(tag = "dark", keyboard = true))) { Chat(SampleData.done, ready) }
    harness.assertClean()
  }
}
