package dev.aegon.chat.ui

import android.app.Application
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.swipeDown
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.chat.ChatController
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.chat.ChatImageAttachment
import dev.aegon.chat.chat.ChatRole
import dev.aegon.chat.chat.ChatUiMessage
import dev.aegon.chat.chat.TurnStats
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ContextLimit
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.ModelContextLimitInfo
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.DownloadSource
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelUrlValidator
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.ui.components.AegonSheet
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class InteractionTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)

  @Composable
  private fun Chat(messages: List<ChatUiMessage>, onRegenerate: () -> Unit = {}) = ChatScreen(
    messages = messages,
    engineStatus = ChatEngineStatus.Ready("m", Backend.HEXAGON),
    activeModel = SampleData.gemma,
    settings = AppSettings(),
    onSend = {},
    onStop = {},
    onNewChat = {},
    onRegenerate = onRegenerate,
    onOpenModels = {},
    onOpenBackends = {},
  )

  @Composable
  private fun Models(state: ModelManagerUiState, page: ModelsPage) =
    ModelsScreen(state, SampleData.device, PackProfile.Q4, page, {}, SampleData.modelsActions)

  @Test
  fun anotherTabKeepsTheTypedMessageAndTheReadingPosition() {
    val messages = (1L..60L).map { ChatUiMessage(it, if (it % 2 == 1L) ChatRole.USER else ChatRole.ASSISTANT, "Message $it") }
    var tab by mutableStateOf(AppTab.CHAT)
    harness.interact({
      AppShell(tab, { tab = it }) { shown -> if (shown == AppTab.CHAT) Chat(messages) else Text("Other") }
    }) {
      rule.onNodeWithTag("chat_input").performTextInput("half a thought")
      rule.onNodeWithTag("chat_list").performTouchInput { swipeDown() }
      rule.onNodeWithContentDescription("Jump to latest").assertIsDisplayed()
      rule.onAllNodesWithText("Message 60").fetchSemanticsNodes().let { assertEquals(0, it.size) }
      tab = AppTab.SETTINGS
      rule.onNodeWithText("Other").assertIsDisplayed()
      tab = AppTab.CHAT
      rule.onNodeWithText("half a thought").assertIsDisplayed()
      rule.onNodeWithContentDescription("Jump to latest").assertIsDisplayed()
      rule.onAllNodesWithText("Message 60").fetchSemanticsNodes().let { assertEquals(0, it.size) }
    }
  }

  @Test
  fun anAnswerStoppedBeforeItsFirstWordSaysSoAndCanBeAskedAgain() {
    var asked = 0
    val stopped = ChatUiMessage(
      2,
      ChatRole.ASSISTANT,
      "",
      stats = TurnStats(backendLabel = Backend.HEXAGON.badgeLabel, stopped = true),
    )
    harness.interact({ Chat(listOf(SampleData.question, stopped), onRegenerate = { asked++ }) }) {
      rule.onNodeWithText("stopped", substring = true).assertIsDisplayed()
      rule.onNodeWithContentDescription("Regenerate answer").performClick()
      rule.runOnIdle { assertEquals(1, asked) }
    }
  }

  @Test
  fun anImportErrorIsShownNextToAPausedOrFailedDownload() {
    val error = "This file is not a model Aegon can run."
    var state by mutableStateOf(SampleData.paused.copy(errorMessage = error))
    harness.interact({ Models(state, ModelsPage.INSTALLED) }) {
      rule.onNodeWithText(error).assertIsDisplayed()
      state = SampleData.downloadFailed.copy(errorMessage = error)
      rule.onNodeWithText(error).assertIsDisplayed()
      rule.onNodeWithText("Not enough free storage", substring = true).assertIsDisplayed()
    }
  }

  @Test
  fun linkDialogRejectsDisallowedSourcesAndGgufAndAcceptsAegonInfer() {
    var submitted: DownloadSpec? = null
    harness.interact({ LinkDialogCard(onGet = { submitted = it }, onDismiss = {}) }) {
      val field = rule.onNodeWithContentDescription("Link to a model file")
      field.performTextInput("https://example.org/models/custom-q4.aegon")
      rule.onNodeWithText(DownloadSource.DISALLOWED_SOURCE_MESSAGE).assertIsDisplayed()
      rule.onNodeWithText("Get").assertIsNotEnabled()

      field.performTextClearance()
      field.performTextInput("https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-Q4_K_M.gguf")
      rule.onNodeWithText(ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE).assertIsDisplayed()
      rule.onNodeWithText("Get").assertIsNotEnabled()

      field.performTextClearance()
      val allowedUrl = "https://huggingface.co/AegonInfer/custom-repo/resolve/main/custom-q4.aegon"
      field.performTextInput(allowedUrl)
      rule.onNodeWithText("Get").assertIsEnabled().performClick()
      rule.runOnIdle {
        assertEquals("custom-q4.aegon", submitted?.fileName)
        assertEquals(allowedUrl, submitted?.url)
      }
    }
  }

  @Test
  fun attachButtonFollowsModelVisionAndSwitchingModelKeepsDraftAndExplains() {
    var activeModel by mutableStateOf<InstalledModel>(SampleData.gemma)
    var attached by mutableStateOf(listOf(ChatImageAttachment("1", "/tmp/missing.jpg", 100, 100)))
    var sentText: String? = null

    harness.interact({
      ChatScreen(
        messages = emptyList(),
        engineStatus = ChatEngineStatus.Ready("m", Backend.HEXAGON),
        activeModel = activeModel,
        settings = AppSettings(),
        onSend = { sentText = it },
        onStop = {},
        onNewChat = {},
        onRegenerate = {},
        onOpenModels = {},
        onOpenBackends = {},
        attachedImages = attached,
        onRemoveImage = { id -> attached = attached.filterNot { it.id == id } },
        onClearImages = { attached = emptyList() },
      )
    }) {
      rule.onNodeWithContentDescription("Attach image").assertIsDisplayed()
      rule.onNodeWithContentDescription("Attached image 1").assertIsDisplayed()
      rule.onNodeWithTag("chat_input").performTextInput("keep this draft")

      activeModel = SampleData.qwen
      assertEquals(0, rule.onAllNodesWithContentDescription("Attach image").fetchSemanticsNodes().size)
      rule.onNodeWithText("keep this draft").assertIsDisplayed()
      rule.onNodeWithContentDescription("Attached image 1").assertIsDisplayed()
      rule.onNodeWithText("can't read images", substring = true).assertIsDisplayed()
      rule.onNodeWithContentDescription("Send").assertIsNotEnabled()

      activeModel = SampleData.gemma
      rule.onNodeWithContentDescription("Send").assertIsEnabled()
    }

    attached = listOf(ChatImageAttachment("2", "/tmp/missing2.jpg", 100, 100))
    harness.interact({
      ChatScreen(
        messages = emptyList(),
        engineStatus = ChatEngineStatus.Ready("m", Backend.HEXAGON),
        activeModel = SampleData.gemma,
        settings = AppSettings(),
        onSend = { sentText = it },
        onStop = {},
        onNewChat = {},
        onRegenerate = {},
        onOpenModels = {},
        onOpenBackends = {},
        attachedImages = attached,
      )
    }) {
      rule.onNodeWithContentDescription("Send").assertIsEnabled().performClick()
      rule.runOnIdle { assertEquals(ChatController.DEFAULT_IMAGE_PROMPT, sentText) }
    }
  }

  @Test
  fun chatWaitingForLocalServerShowsStatusAndAllowsStop() {
    var stopped = 0
    harness.interact({
      ChatScreen(
        messages = SampleData.thinking,
        engineStatus = ChatEngineStatus.Ready("m", Backend.HEXAGON),
        activeModel = SampleData.gemma,
        settings = AppSettings(),
        onSend = {},
        onStop = { stopped++ },
        onNewChat = {},
        onRegenerate = {},
        onOpenModels = {},
        onOpenBackends = {},
        waitingForLocalServer = true,
      )
    }) {
      val waitingNodes = rule.onAllNodesWithText("Waiting for the local server").fetchSemanticsNodes()
      assertEquals("Waiting message should appear in message row and telemetry line", 2, waitingNodes.size)
      rule.onNodeWithContentDescription("Stop").assertIsEnabled().performClick()
      rule.runOnIdle { assertEquals(1, stopped) }
    }
  }

  @Test
  fun tappingContextReadoutOpensSheetPinsChoiceAndRestoresDefaultWithoutClosing() {
    var settings by mutableStateOf(AppSettings(backend = Backend.HEXAGON, contextSize = 32768))
    var showSheet by mutableStateOf(false)
    val steppedEngine = EngineState(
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
      ChatScreen(
        messages = SampleData.done,
        engineStatus = ChatEngineStatus.Ready("m", Backend.HEXAGON),
        activeModel = SampleData.gemma,
        settings = settings,
        engineState = steppedEngine,
        onSend = {},
        onStop = {},
        onNewChat = {},
        onRegenerate = {},
        onOpenModels = {},
        onOpenBackends = {},
        onOpenContext = { showSheet = true },
      )
      if (showSheet) {
        AegonSheet(onDismiss = { showSheet = false }) {
          ContextSheetContent(
            model = SampleData.gemma,
            settings = settings,
            engineState = steppedEngine,
            reloadPending = false,
            onSetOverride = { choice ->
              val updated = if (choice == null) {
                settings.contextOverrides - SampleData.gemma.id
              } else {
                settings.contextOverrides + (SampleData.gemma.id to choice)
              }
              settings = settings.copy(contextOverrides = updated)
            },
            onReload = {},
            queryLimit = { _, _ -> ModelContextLimitInfo(32768, Backend.HEXAGON) },
          )
        }
      }
    }) {
      rule.onNodeWithText("Running at 8192 instead of 32K to fit free memory.").assertIsDisplayed()
      rule.onNodeWithContentDescription(
        "Context, 92 of 8192 tokens used, reduced from 32K to fit free memory. Change context length",
      ).performClick()
      rule.onNodeWithText("Context length").assertIsDisplayed()
      rule.onNodeWithText("Use default").assertIsOn()

      rule.onNodeWithText("32K").performClick()
      rule.onNodeWithText("Context length").assertIsDisplayed()
      rule.onNodeWithText("Use default").assertIsOff()
      rule.runOnIdle { assertEquals(32768, settings.contextOverrides[SampleData.gemma.id]) }

      rule.onNodeWithText("Use default").performClick()
      rule.onNodeWithText("Context length").assertIsDisplayed()
      rule.onNodeWithText("Use default").assertIsOn()
      rule.runOnIdle { assertTrue(SampleData.gemma.id !in settings.contextOverrides) }
    }
  }
}
