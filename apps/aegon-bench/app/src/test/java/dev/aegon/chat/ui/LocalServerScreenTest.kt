package dev.aegon.chat.ui

import android.app.Application
import android.content.ClipDescription
import android.content.ClipboardManager
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import androidx.test.core.app.ApplicationProvider
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ContextLimit
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import dev.aegon.chat.models.ModelTier
import dev.aegon.chat.server.AddressKind
import dev.aegon.chat.server.LocalServerState
import dev.aegon.chat.server.ReachableAddress
import dev.aegon.chat.server.ServerActivity
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.LocalServerAccess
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
  private val testToken = "aegon_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdeWXYZ"
  private val altToken = "aegon_999999999999999999999999999999999999999991234"
  private val tsAddress = ReachableAddress(AddressKind.TAILSCALE, "100.101.102.103")
  private val lanAddress = ReachableAddress(AddressKind.LAN, "192.168.1.42")

  @Composable
  private fun ServerScreen(
    serverState: LocalServerState,
    settings: AppSettings = AppSettings(),
    models: ModelManagerUiState = SampleData.models,
    engineState: EngineState = EngineState(),
    actions: LocalServerActions = noopActions,
    addresses: List<ReachableAddress> = emptyList(),
  ) = AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
    LocalServerScreen(
      serverState = serverState,
      settings = settings,
      models = models,
      engineState = engineState,
      actions = actions,
      addresses = addresses,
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
    harness.each("local-server-ts-off", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Stopped,
        settings = AppSettings(
          localServerAccess = LocalServerAccess.TAILSCALE,
          localServerToken = testToken,
        ),
        addresses = listOf(tsAddress),
      )
    }
    harness.each("local-server-ts-missing-on", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Running(
          8080,
          ServerActivity.Idle(),
          access = LocalServerAccess.TAILSCALE,
        ),
        settings = AppSettings(
          localServerAccess = LocalServerAccess.TAILSCALE,
          localServerToken = testToken,
        ),
        addresses = emptyList(),
      )
    }
    harness.each("local-server-lan-both", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Running(
          8080,
          ServerActivity.Idle(),
          access = LocalServerAccess.LAN,
        ),
        settings = AppSettings(
          localServerAccess = LocalServerAccess.LAN,
          localServerToken = testToken,
        ),
        addresses = listOf(lanAddress, tsAddress),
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
      val portField = rule.onNodeWithContentDescription("Port")
      portField.performScrollTo().performTextClearance()
      portField.performTextInput("80")
      rule.onNodeWithText("Port must be between 1024 and 65535.").performScrollTo().assertIsDisplayed()
      rule.onNodeWithText("Run local server").performScrollTo().assertIsOff().assertIsNotEnabled()

      portField.performScrollTo().performTextClearance()
      portField.performTextInput("9090")
      rule.runOnIdle { assertEquals(9090, savedPort) }
      rule.onNodeWithText("Run local server").performScrollTo().assertIsEnabled().performClick()
      rule.runOnIdle { assertEquals(9090, startedPort) }

      rule.onNodeWithText("Run local server").performScrollTo().assertIsOn()
      rule.onNodeWithContentDescription("Port").performScrollTo().assertIsNotEnabled()

      rule.onNodeWithText("Run local server").performScrollTo().performClick()
      rule.runOnIdle { assertEquals(1, stopped) }

      rule.onNodeWithContentDescription("Back").performClick()
      rule.runOnIdle { assertEquals(1, wentBack) }
    }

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
  fun networkRunningControlsCopyHiddenKeyAndRegenerateDialogWork() {
    val ctx = ApplicationProvider.getApplicationContext<Application>()
    val clipboard = ctx.getSystemService(ClipboardManager::class.java)
    var token by mutableStateOf(testToken)
    var regenerations = 0
    var selectedAccess by mutableStateOf(LocalServerAccess.TAILSCALE)

    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Running(
          8080,
          ServerActivity.Idle(),
          access = LocalServerAccess.TAILSCALE,
        ),
        settings = AppSettings(
          localServerAccess = selectedAccess,
          localServerToken = token,
        ),
        addresses = listOf(tsAddress),
        actions = LocalServerActions(
          onBack = {},
          onStart = {},
          onStop = {},
          onPortChange = {},
          onOpenModels = {},
          onAccessChange = { selectedAccess = it },
          onRegenerateKey = {
            regenerations++
            token = altToken
          },
        ),
      )
    }) {
      fun segment(label: String) =
        hasText(label) and SemanticsMatcher.expectValue(SemanticsProperties.Role, Role.RadioButton)

      rule.onNode(segment("Loopback")).performScrollTo().assertIsNotEnabled()
      rule.onNode(segment("Tailscale")).performScrollTo().assertIsNotEnabled()
      rule.onNode(segment("Network")).performScrollTo().assertIsNotEnabled()
      rule.onNodeWithContentDescription("Port").performScrollTo().assertIsNotEnabled()

      rule.onNodeWithContentDescription("API key hidden, ends in WXYZ")
        .performScrollTo()
        .assertIsDisplayed()
      rule.onNodeWithContentDescription("Copy API key").performScrollTo().performClick()
      rule.onNodeWithContentDescription("API key copied").assertIsDisplayed()
      val clip = clipboard.primaryClip
      assertNotNull(clip)
      assertEquals(testToken, clip!!.getItemAt(0).text.toString())
      assertEquals(true, clip.description.extras?.getBoolean(ClipDescription.EXTRA_IS_SENSITIVE))

      rule.onNodeWithContentDescription("Show API key").performScrollTo().performClick()
      rule.onNodeWithText(testToken).performScrollTo().assertIsDisplayed()
      rule.onNodeWithContentDescription("Hide API key").performScrollTo().assertIsDisplayed()

      rule.onNodeWithText("Regenerate").performScrollTo().performClick()
      rule.onNodeWithText("Regenerate API key?").assertIsDisplayed()
      rule.onNodeWithText("Keep").performClick()
      rule.runOnIdle {
        assertEquals(0, regenerations)
        assertEquals(testToken, token)
      }

      rule.onNodeWithText("Regenerate").performScrollTo().performClick()
      rule.onNodeWithText("Regenerate API key?").assertIsDisplayed()
      rule.onAllNodesWithText("Regenerate")[1].performClick()
      rule.runOnIdle {
        assertEquals(1, regenerations)
        assertEquals(altToken, token)
      }
      rule.onNodeWithText(altToken).performScrollTo().assertIsDisplayed()
      rule.onNodeWithText("Regenerated").performScrollTo().assertIsDisplayed()
    }
  }

  @Test
  fun missingAddressUsesLoopbackExamplesWithoutKeyAndAllowsStarting() {
    var startedPort: Int? = null
    val expectedMissingCurl = LocalServerSnippets.curlCommand(8080)

    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Stopped,
        settings = AppSettings(
          localServerAccess = LocalServerAccess.TAILSCALE,
          localServerToken = testToken,
        ),
        addresses = emptyList(),
        actions = LocalServerActions(
          onBack = {},
          onStart = { startedPort = it },
          onStop = {},
          onPortChange = {},
          onOpenModels = {},
        ),
      )
    }) {
      rule.onNodeWithText("Tailscale · not connected").assertIsDisplayed()
      rule.onNodeWithText("Run local server").performScrollTo().assertIsEnabled().performClick()
      rule.runOnIdle { assertEquals(8080, startedPort) }
      rule.onNodeWithText(
        "Tailscale is not connected on this phone. Open Tailscale and connect to get an address.",
      ).performScrollTo().assertIsDisplayed()
      rule.onNodeWithText("Examples use this phone’s address until Tailscale connects.")
        .performScrollTo()
        .assertIsDisplayed()
      rule.onNodeWithText("curl (Termux)").performScrollTo().assertIsDisplayed()
      val ctx = ApplicationProvider.getApplicationContext<Application>()
      val clipboard = ctx.getSystemService(ClipboardManager::class.java)
      rule.onNodeWithContentDescription("Copy curl command").performScrollTo().performClick()
      val curlText = clipboard.primaryClip!!.getItemAt(0).text.toString()
      assertEquals(expectedMissingCurl, curlText)
      assertTrue(curlText.contains("http://127.0.0.1:8080/v1"))
      assertFalse(curlText.contains("aegon_"))
      rule.onNodeWithContentDescription("Copy pi config").performScrollTo().performClick()
      val piText = clipboard.primaryClip!!.getItemAt(0).text.toString()
      assertTrue(piText.contains("http://127.0.0.1:8080/v1"))
      assertFalse(piText.contains("aegon_"))
      assertTrue(piText.contains("\"apiKey\": \"local\""))
    }
  }

  @Test
  fun snippetsAndReducedContextNoteMatchRules() {
    assertEquals("http://127.0.0.1:8080/v1", LocalServerSnippets.baseUrl(8080))
    val expectedLoopbackCurl =
      "curl -N http://127.0.0.1:8080/v1/chat/completions " +
        "-H 'Content-Type: application/json' " +
        "-d '{\"model\":\"default\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'"
    val curl = LocalServerSnippets.curlCommand(8080)
    assertEquals(expectedLoopbackCurl, curl)
    assertFalse("curl example must be a single line", curl.contains('\n'))
    assertTrue(curl.contains("http://127.0.0.1:8080/v1/chat/completions"))
    assertTrue(curl.contains("\"stream\":true"))

    val authCurl = LocalServerSnippets.curlCommand(8080, "100.101.102.103", testToken)
    assertFalse(authCurl.contains('\n'))
    assertTrue(
      authCurl.contains(
        "http://100.101.102.103:8080/v1/chat/completions " +
          "-H 'Authorization: Bearer $testToken' " +
          "-H 'Content-Type: application/json'",
      ),
    )

    val piJson = LocalServerSnippets.piConfig(
      port = 8080,
      modelId = "gemma-4-E2B-it-q4.aegon",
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
    assertEquals("local", (aegon.entries["apiKey"] as MiniJsonValue.Str).value)
    val modelsArr = aegon.entries["models"] as MiniJsonValue.Arr
    val modelObj = modelsArr.items.single() as MiniJsonValue.Obj
    assertEquals("gemma-4-E2B-it-q4", (modelObj.entries["id"] as MiniJsonValue.Str).value)
    assertNotNull(modelObj.entries["contextWindow"])

    val netPiJson = LocalServerSnippets.piConfig(
      port = 8080,
      modelId = "gemma-4-E2B-it-q4.aegon",
      modelName = "Gemma 4 E2B",
      contextWindow = 9472,
      maxTokens = 512,
      host = "100.101.102.103",
      apiKey = testToken,
    )
    val netAegon = ((MiniJson.parse(netPiJson) as MiniJsonValue.Obj).entries["providers"] as MiniJsonValue.Obj)
      .entries["aegon"] as MiniJsonValue.Obj
    assertEquals("http://100.101.102.103:8080/v1", (netAegon.entries["baseUrl"] as MiniJsonValue.Str).value)
    assertEquals(testToken, (netAegon.entries["apiKey"] as MiniJsonValue.Str).value)

    assertEquals("aegon_" + "\u2022".repeat(12) + "WXYZ", LocalServerSnippets.maskApiKey(testToken))
    assertEquals("On · 8080", LocalServerSnippets.settingsRowValue(LocalServerState.Running(8080, ServerActivity.Idle())))
    assertEquals(
      "On · Tailscale",
      LocalServerSnippets.settingsRowValue(
        LocalServerState.Running(8080, ServerActivity.Idle(), LocalServerAccess.TAILSCALE),
      ),
    )
    assertEquals(
      "On · Network",
      LocalServerSnippets.settingsRowValue(
        LocalServerState.Running(8080, ServerActivity.Idle(), LocalServerAccess.LAN),
      ),
    )
    assertEquals("Off", LocalServerSnippets.settingsRowValue(LocalServerState.Stopped))
    assertEquals("Starting", LocalServerSnippets.settingsRowValue(LocalServerState.Starting))

    assertEquals(8192, LocalServerSnippets.effectiveContextTokens(8192, EngineState()))
    assertNull(LocalServerSnippets.contextLimitNote(EngineState()))

    val fullHexagon = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 8192,
      requestedContextLen = 8192,
    )
    assertEquals(8192, LocalServerSnippets.effectiveContextTokens(8192, fullHexagon))
    assertNull(LocalServerSnippets.contextLimitNote(fullHexagon))

    val reducedHexagon = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 9472,
      requestedContextLen = 16384,
      contextLimit = ContextLimit.MODEL,
      modelContextLimit = 9472,
    )
    assertEquals(9472, LocalServerSnippets.effectiveContextTokens(16384, reducedHexagon))
    assertEquals(
      "This model reads at most 9472 tokens on Hexagon.",
      LocalServerSnippets.contextLimitNote(reducedHexagon),
    )

    assertEquals(32768, LocalServerSnippets.effectiveContextTokens(AppSettings.CONTEXT_MAX, EngineState()))
    assertEquals(65536, LocalServerSnippets.effectiveContextTokens(AppSettings.CONTEXT_MAX, EngineState(), 65536))
    assertEquals(9472, LocalServerSnippets.effectiveContextTokens(16384, EngineState(), 9472))
    assertEquals(
      "Context set when the model loads",
      LocalServerSnippets.modelContextLine(AppSettings.CONTEXT_MAX, EngineState()),
    )
    assertEquals(
      "Context up to 8192 tokens",
      LocalServerSnippets.modelContextLine(8192, EngineState()),
    )

    val memoryReducedFixed = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 8192,
      requestedContextLen = 32768,
      contextLimit = ContextLimit.MEMORY,
      modelContextLimit = 32768,
    )
    assertEquals(
      "Running at 8192 instead of 32K to fit free memory.",
      LocalServerSnippets.contextLimitNote(memoryReducedFixed),
    )
    val memoryReducedMax = memoryReducedFixed.copy(requestedContextLen = AppSettings.CONTEXT_MAX)
    assertNull(LocalServerSnippets.contextLimitNote(memoryReducedMax))

    harness.each("local-server-memory-reduced", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = 32768),
        engineState = memoryReducedFixed,
      )
    }
    harness.each("local-server-model-limit", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
        settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
        engineState = reducedHexagon,
      )
    }
    harness.each("local-server-next-max", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Stopped,
        settings = AppSettings(
          backend = Backend.HEXAGON,
          contextSize = 16384,
          contextOverrides = mapOf(SampleData.gemma.id to AppSettings.CONTEXT_MAX),
        ),
        engineState = EngineState(),
      )
    }
    harness.each("local-server-next-override", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Stopped,
        settings = AppSettings(
          backend = Backend.HEXAGON,
          contextSize = 16384,
          contextOverrides = mapOf(SampleData.gemma.id to 8192),
        ),
        engineState = EngineState(),
      )
    }
    harness.assertClean()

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

    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Stopped,
        settings = AppSettings(
          backend = Backend.HEXAGON,
          contextSize = 16384,
          contextOverrides = mapOf(SampleData.gemma.id to AppSettings.CONTEXT_MAX),
        ),
      )
    }) {
      rule.onNodeWithText("Context set when the model loads").performScrollTo().assertIsDisplayed()
      val ctx = ApplicationProvider.getApplicationContext<Application>()
      val clipboard = ctx.getSystemService(ClipboardManager::class.java)
      rule.onNodeWithContentDescription("Copy pi config").performScrollTo().performClick()
      val piText = clipboard.primaryClip!!.getItemAt(0).text.toString()
      assertTrue(piText.contains("\"contextWindow\": 32768"))
    }

    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Stopped,
        settings = AppSettings(
          backend = Backend.HEXAGON,
          contextSize = 16384,
          contextOverrides = mapOf(SampleData.gemma.id to 8192),
        ),
      )
    }) {
      rule.onNodeWithText("Context up to 8192 tokens").performScrollTo().assertIsDisplayed()
      val ctx = ApplicationProvider.getApplicationContext<Application>()
      val clipboard = ctx.getSystemService(ClipboardManager::class.java)
      rule.onNodeWithContentDescription("Copy pi config").performScrollTo().performClick()
      val piText = clipboard.primaryClip!!.getItemAt(0).text.toString()
      assertTrue(piText.contains("\"contextWindow\": 8192"))
    }
  }

  @Test
  fun loadedNowAndNextRequestModelLineStatesAcrossAllLooks() {
    val gemmaXs = InstalledModel(
      id = "Gemma-4-E2B-XS.aegon",
      file = java.io.File("/data/models/Gemma-4-E2B-XS.aegon"),
      allFiles = listOf(java.io.File("/data/models/Gemma-4-E2B-XS.aegon")),
      sizeBytes = 2_495_844_736L,
      familyLabel = "Gemma 4 E2B",
      quantTag = "fitq",
      templateFamily = ChatTemplateFamily.GEMMA4,
      tier = ModelTier.XS,
    )
    val tieredModels = SampleData.noModels.copy(
      installed = listOf(gemmaXs),
      activeModel = gemmaXs,
    )
    val loadedInstalled = EngineState(
      loadedModelPath = gemmaXs.file.absolutePath,
      requestedBackend = Backend.AUTO,
      activeBackend = Backend.HEXAGON,
      contextLen = 4096,
    )
    val loadedUninstalled = EngineState(
      loadedModelPath = "/data/models/Qwen3.5-4B-XS.aegon",
      requestedBackend = Backend.AUTO,
      activeBackend = Backend.HEXAGON,
      contextLen = 4096,
    )

    harness.each("local-server-loaded-xs", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
        models = tieredModels,
        engineState = loadedInstalled,
      )
    }
    harness.each("local-server-loaded-uninstalled-xs", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
        models = tieredModels,
        engineState = loadedUninstalled,
      )
    }
    harness.each("local-server-next-xs", Look.ALL) {
      ServerScreen(
        serverState = LocalServerState.Stopped,
        models = tieredModels,
        engineState = EngineState(),
      )
    }
    harness.assertClean()

    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
        models = tieredModels,
        engineState = loadedInstalled,
      )
    }) {
      rule.onNodeWithText("Loaded now").performScrollTo().assertIsDisplayed()
      rule.onNodeWithContentDescription("gemma-4-e2b, size extra small, active").performScrollTo().assertIsDisplayed()
    }

    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Running(8080, ServerActivity.Idle()),
        models = tieredModels,
        engineState = loadedUninstalled,
      )
    }) {
      rule.onNodeWithText("Loaded now").performScrollTo().assertIsDisplayed()
      rule.onNodeWithContentDescription("qwen3.5-4b, size extra small, active").performScrollTo().assertIsDisplayed()
    }

    harness.interact({
      ServerScreen(
        serverState = LocalServerState.Stopped,
        models = tieredModels,
        engineState = EngineState(),
      )
    }) {
      rule.onNodeWithText("Next request").performScrollTo().assertIsDisplayed()
      rule.onNodeWithContentDescription("gemma-4-e2b, size extra small").performScrollTo().assertIsDisplayed()
    }
  }
}
