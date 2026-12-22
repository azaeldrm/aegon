package dev.aegon.chat.ui

import android.app.Application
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
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import dev.aegon.chat.server.LocalServerState
import dev.aegon.chat.server.ServerActivity
import dev.aegon.chat.settings.AppSettings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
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
class LocalServerScreenTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)
  private val noopActions = LocalServerActions({}, {}, {}, {}, {})

  @Composable
  private fun ServerScreen(
    serverState: LocalServerState,
    settings: AppSettings = AppSettings(),
    models: ModelManagerUiState = SampleData.models,
    engineState: EngineState = EngineState(),
    actions: LocalServerActions = noopActions,
  ) = AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
    LocalServerScreen(
      serverState = serverState,
      settings = settings,
      models = models,
      engineState = engineState,
      actions = actions,
    )
  }

  @Test
  fun localServerScreenRendersCleanlyAcrossStatesAndThemes() {
    val loadedHexagon = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.AUTO,
      activeBackend = Backend.HEXAGON,
      contextLen = 4096,
    )

    harness.each("local-server-off", Look.ALL) {
      ServerScreen(LocalServerState.Stopped)
    }
    harness.each("local-server-idle", listOf(Look.DARK, Look.LIGHT)) {
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
        engineState = loadedHexagon,
      )
    }
    harness.each("local-server-answering", listOf(Look.DARK, Look.LIGHT)) {
      ServerScreen(
        serverState = LocalServerState.Running(
          8080,
          ServerActivity.Generating(
            modelId = SampleData.gemma.id,
            modelName = "Gemma 4 E2B",
            backend = Backend.HEXAGON.badgeLabel,
            tokens = 42,
            waiting = 2,
          ),
        ),
        engineState = loadedHexagon,
      )
    }
    harness.each("local-server-failed", listOf(Look.DARK, Look.LIGHT)) {
      ServerScreen(
        serverState = LocalServerState.Failed("Port 8080 is already in use. Choose another port."),
      )
    }
    harness.each("local-server-no-model", listOf(Look.DARK, Look.LIGHT)) {
      ServerScreen(
        serverState = LocalServerState.Stopped,
        models = SampleData.noModels,
      )
    }
    harness.each("local-server-full", listOf(Look.DARK.copy(tag = "dark", heightDp = 1600))) {
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
        engineState = loadedHexagon,
      )
    }
    harness.assertClean()
  }

  @Test
  fun portValidationToggleAndNoModelBehaviourWork() {
    var serverState by mutableStateOf<LocalServerState>(LocalServerState.Stopped)
    var savedPort by mutableStateOf(8080)
    var startedPort: Int? = null
    var stopped = 0
    var openedModels = 0
    var wentBack = 0

    harness.interact({
      ServerScreen(
        serverState = serverState,
        settings = AppSettings(localServerPort = savedPort),
        actions = LocalServerActions(
          onBack = { wentBack++ },
          onStart = {
            startedPort = it
            serverState = LocalServerState.Running(it, ServerActivity.Idle())
          },
          onStop = {
            stopped++
            serverState = LocalServerState.Stopped
          },
          onPortChange = { savedPort = it },
          onOpenModels = { openedModels++ },
        ),
      )
    }) {
      // Invalid port shows validation error and disables the switch.
      val portField = rule.onNodeWithContentDescription("Port")
      portField.performScrollTo().performTextClearance()
      portField.performTextInput("80")
      rule.onNodeWithText("Port must be between 1024 and 65535.").performScrollTo().assertIsDisplayed()
      rule.onNodeWithText("Run local server").performScrollTo().assertIsOff().assertIsNotEnabled()

      // Valid port clears error, saves port, and allows starting.
      portField.performScrollTo().performTextClearance()
      portField.performTextInput("9090")
      rule.runOnIdle { assertEquals(9090, savedPort) }
      rule.onNodeWithText("Run local server").performScrollTo().assertIsEnabled().performClick()
      rule.runOnIdle { assertEquals(9090, startedPort) }

      // While running, switch is on and port field is disabled.
      rule.onNodeWithText("Run local server").performScrollTo().assertIsOn()
      rule.onNodeWithContentDescription("Port").performScrollTo().assertIsNotEnabled()

      // Tapping switch stops server; tapping back returns to Settings.
      rule.onNodeWithText("Run local server").performScrollTo().performClick()
      rule.runOnIdle { assertEquals(1, stopped) }

      rule.onNodeWithContentDescription("Back").performClick()
      rule.runOnIdle { assertEquals(1, wentBack) }
    }

    // No model disables the switch and points to Models.
    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Stopped,
        models = SampleData.noModels,
        actions = LocalServerActions({}, {}, {}, {}, onOpenModels = { openedModels++ }),
      )
    }) {
      rule.onNodeWithText("Run local server").assertIsNotEnabled()
      rule.onNodeWithText("Open Models").assertIsDisplayed().performClick()
      rule.runOnIdle { assertEquals(1, openedModels) }
    }

    // Copy buttons provide confirmation feedback.
    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
      )
    }) {
      rule.onNodeWithContentDescription("Copy base URL").performScrollTo().performClick()
      rule.onNodeWithContentDescription("Base URL copied").assertIsDisplayed()
    }
  }

  @Test
  fun snippetsAndReducedContextNoteMatchRules() {
    assertEquals("http://127.0.0.1:8080/v1", LocalServerSnippets.baseUrl(8080))
    val curl = LocalServerSnippets.curlCommand(8080)
    assertFalse("curl example must be a single line", curl.contains('\n'))
    assertTrue(curl.contains("http://127.0.0.1:8080/v1/chat/completions"))
    assertTrue(curl.contains("\"stream\":true"))

    val piJson = LocalServerSnippets.piConfig(
      port = 8080,
      modelId = "gemma-4-E2B-it-q3_m.aegon",
      modelName = "Gemma 4 E2B",
      contextWindow = 9472,
      maxTokens = 512,
    )
    assertFalse("UI snippet must not expose .aegon", piJson.contains(".aegon"))
    val parsed = MiniJson.parse(piJson) as MiniJsonValue.Obj
    val providers = parsed.entries["providers"] as MiniJsonValue.Obj
    val aegon = providers.entries["aegon"] as MiniJsonValue.Obj
    assertEquals("http://127.0.0.1:8080/v1", (aegon.entries["baseUrl"] as MiniJsonValue.Str).value)
    assertEquals("openai-completions", (aegon.entries["api"] as MiniJsonValue.Str).value)
    val modelsArr = aegon.entries["models"] as MiniJsonValue.Arr
    val modelObj = modelsArr.items.single() as MiniJsonValue.Obj
    assertEquals("gemma-4-E2B-it-q3_m", (modelObj.entries["id"] as MiniJsonValue.Str).value)
    assertNotNull(modelObj.entries["contextWindow"])

    // Unloaded engine uses configured context without any hardcoded 2048 cap.
    assertEquals(8192, LocalServerSnippets.effectiveContextTokens(8192, EngineState()))
    assertNull(LocalServerSnippets.contextLimitNote(EngineState()))

    // Loaded Hexagon at full requested context: no reduction note.
    val fullHexagon = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 8192,
      requestedContextLen = 8192,
    )
    assertEquals(8192, LocalServerSnippets.effectiveContextTokens(8192, fullHexagon))
    assertNull(LocalServerSnippets.contextLimitNote(fullHexagon))

    // Loaded Hexagon reduced from 16384 to 9472: shows really loaded context and plain-words note.
    val reducedHexagon = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 9472,
      requestedContextLen = 16384,
    )
    assertEquals(9472, LocalServerSnippets.effectiveContextTokens(16384, reducedHexagon))
    assertEquals(
      "This model reads at most 9472 tokens on Hexagon.",
      LocalServerSnippets.contextLimitNote(reducedHexagon),
    )

    // Rendered LocalServerScreen shows the reduced context and plain-words note.
    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
        engineState = reducedHexagon,
      )
    }) {
      rule.onNodeWithText("Context up to 9472 tokens").performScrollTo().assertIsDisplayed()
      rule.onNodeWithText("This model reads at most 9472 tokens on Hexagon.")
        .performScrollTo()
        .assertIsDisplayed()
    }
  }
}
