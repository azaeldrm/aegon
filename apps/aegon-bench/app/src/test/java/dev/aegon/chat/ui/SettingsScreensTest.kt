package dev.aegon.chat.ui

import android.app.Application
import android.content.Context
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.unit.dp
import androidx.test.core.app.ApplicationProvider
import dev.aegon.chat.AegonChatApp
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.R
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelTier
import dev.aegon.chat.models.lineName
import dev.aegon.chat.server.LocalServerState
import dev.aegon.chat.server.ServerActivity
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.LocalServerAccess
import dev.aegon.chat.settings.ThemeMode
import dev.aegon.chat.ui.components.SheetShape
import dev.aegon.chat.ui.theme.Aegon
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class SettingsScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)
  private val actions = SettingsActions({}, {}, {}, {}, {}, {}, {}, {}, {}, {})

  @Composable
  private fun Settings() = AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
    val theme = if (Aegon.colors.isDark) ThemeMode.DARK else ThemeMode.LIGHT
    SettingsScreen(AppSettings(theme = theme), SampleData.models, SampleData.device.name, actions)
  }

  @Test
  fun settings() {
    harness.each("settings", Look.ALL) { Settings() }
    harness.each("settings-full", listOf(Look.DARK.copy(tag = "dark", heightDp = 1600))) { Settings() }
    harness.assertClean()
  }

  @Test
  fun contextLengthShowsSixChoicesAndInstalledOverrideCount() {
    val oneOverride = AppSettings(
      contextOverrides = mapOf(
        SampleData.gemma.id to 8192,
        "deleted-model.aegon" to 32768,
      ),
    )
    harness.each("settings-one-override", Look.ALL) {
      AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
        SettingsScreen(oneOverride, SampleData.models, SampleData.device.name, actions)
      }
    }
    harness.assertClean()

    harness.interact({
      AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
        SettingsScreen(oneOverride, SampleData.models, SampleData.device.name, actions)
      }
    }) {
      rule.onNodeWithText("1 model uses its own, set in Models").performScrollTo().assertIsDisplayed()
      rule.onNodeWithText("Max").performScrollTo().assertIsDisplayed()
    }

    val twoOverrides = AppSettings(
      contextOverrides = mapOf(
        SampleData.gemma.id to 8192,
        SampleData.qwen.id to AppSettings.CONTEXT_MAX,
        "deleted-model.aegon" to 4096,
      ),
    )
    harness.interact({
      AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
        SettingsScreen(twoOverrides, SampleData.models, SampleData.device.name, actions)
      }
    }) {
      rule.onNodeWithText("2 models use their own, set in Models").performScrollTo().assertIsDisplayed()
    }
  }

  @Test
  fun legacyAuthPrefsAreDeletedOnUpgrade() {
    val ctx = ApplicationProvider.getApplicationContext<Application>()
    val legacy = ctx.getSharedPreferences("aegon_hf_auth", Context.MODE_PRIVATE)
    assertTrue(legacy.edit().putString("legacy_key", "stale_value").commit())

    AegonChatApp.deleteLegacyAuthPrefs(ctx)

    val reopened = ctx.getSharedPreferences("aegon_hf_auth", Context.MODE_PRIVATE)
    assertTrue("Legacy auth prefs should be empty after startup cleanup", reopened.all.isEmpty())
  }

  @Test
  fun settingsScreenHasNoHuggingFaceTokenUi() {
    harness.interact({ Settings() }) {
      val nodes = rule.onAllNodesWithText("Hugging Face", substring = true, ignoreCase = true)
        .fetchSemanticsNodes()
      assertTrue("Expected no Hugging Face token UI in Settings", nodes.isEmpty())
    }
  }

  @Test
  fun settingsScreenHasNoModelProfilePicker() {
    harness.interact({ Settings() }) {
      val nodes = rule.onAllNodesWithText("Model profile", substring = true, ignoreCase = true)
        .fetchSemanticsNodes()
      assertTrue("Expected no Model profile row in Settings", nodes.isEmpty())
    }
  }

  @Test
  fun loopsSettingShownOnlyForDory2Model() {
    harness.interact({ Settings() }) {
      val hidden = rule.onAllNodesWithText("More loops think harder but run slower").fetchSemanticsNodes()
      assertTrue("Loops control must be hidden for non-Dory2 models", hidden.isEmpty())
    }

    val dory2File = File("/models/nemotron-dory2-4b-q4.aegon")
    val dory2 = InstalledModel(
      id = dory2File.name,
      file = dory2File,
      allFiles = listOf(dory2File),
      sizeBytes = 2_400_000_000L,
      familyLabel = "Nemotron Dory2 4B",
      quantTag = "q4",
      templateFamily = ChatTemplateFamily.DORY2,
    )
    val dory2Models = ModelManagerUiState(
      installed = listOf(dory2),
      activeModel = dory2,
      availableFreeBytes = 10_000_000_000L,
      hasScanned = true,
    )
    var chosenLoops = -1
    val dory2Actions = SettingsActions(
      onThemeChange = {},
      onImportFile = {},
      onOpenBackends = {},
      onOpenModels = {},
      onSpeculativeChange = {},
      onContextSizeChange = {},
      onMaxOutputTokensChange = {},
      onTemperatureChange = {},
      onChatTemplateChange = {},
      onSystemPromptChange = {},
      onLoopsChange = { chosenLoops = it },
    )
    harness.interact({
      AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
        SettingsScreen(AppSettings(loops = 2), dory2Models, SampleData.device.name, dory2Actions)
      }
    }) {
      val help = rule.onAllNodesWithText("More loops think harder but run slower").fetchSemanticsNodes()
      assertEquals(1, help.size)
      rule.onNodeWithText("4").performClick()
      assertEquals(4, chosenLoops)
    }
  }

  @Test
  fun localServerRowShowsModeSubtitleAndRunningValue() {
    harness.interact({
      AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
        SettingsScreen(
          settings = AppSettings(localServerAccess = LocalServerAccess.TAILSCALE),
          models = SampleData.models,
          deviceName = SampleData.device.name,
          actions = actions,
          localServerValue = LocalServerSnippets.settingsRowValue(
            LocalServerState.Running(8080, ServerActivity.Idle(), LocalServerAccess.TAILSCALE),
          ),
        )
      }
    }) {
      rule.onNodeWithText("OpenAI-compatible endpoint for your Tailscale devices")
        .performScrollTo()
        .assertIsDisplayed()
      rule.onNodeWithText("On · Tailscale").performScrollTo().assertIsDisplayed()
    }

    harness.interact({
      AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
        SettingsScreen(
          settings = AppSettings(localServerAccess = LocalServerAccess.LAN),
          models = SampleData.models,
          deviceName = SampleData.device.name,
          actions = actions,
          localServerValue = LocalServerSnippets.settingsRowValue(
            LocalServerState.Running(8080, ServerActivity.Idle(), LocalServerAccess.LAN),
          ),
        )
      }
    }) {
      rule.onNodeWithText("OpenAI-compatible endpoint for devices on your network")
        .performScrollTo()
        .assertIsDisplayed()
      rule.onNodeWithText("On · Network").performScrollTo().assertIsDisplayed()
    }
  }

  @Test
  fun backendSheetVulkanOnlyDisablesHexagon() {
    harness.each("backend-sheet-gpu-only", listOf(Look.DARK)) {
      Box(Modifier.fillMaxSize().background(Aegon.colors.bg), contentAlignment = Alignment.BottomCenter) {
        Box(Modifier.background(Aegon.colors.surface, SheetShape)) {
          BackendSheetContent(Backend.VULKAN, "granite-4.2-8b · q4", vulkanOnly = true) {}
        }
      }
    }
    harness.assertClean()
  }

  @Test
  fun backendSheet() {
    val gemmaXs = InstalledModel(
      id = "Gemma-4-E2B-XS.aegon",
      file = File("/data/models/Gemma-4-E2B-XS.aegon"),
      allFiles = listOf(File("/data/models/Gemma-4-E2B-XS.aegon")),
      sizeBytes = 2_495_844_736L,
      familyLabel = "Gemma 4 E2B",
      quantTag = "fitq",
      templateFamily = ChatTemplateFamily.GEMMA4,
      tier = ModelTier.XS,
    )
    harness.each("backend-sheet", Look.ALL) {
      Box(Modifier.fillMaxSize().background(Aegon.colors.bg), contentAlignment = Alignment.BottomCenter) {
        Box(Modifier.background(Aegon.colors.surface, SheetShape)) {
          BackendSheetContent(
            selected = Backend.HEXAGON,
            modelLabel = gemmaXs.lineName,
            modelTier = gemmaXs.tier,
          ) {}
        }
      }
    }
    harness.each("backend-sheet-untiered", Look.ALL) {
      Box(Modifier.fillMaxSize().background(Aegon.colors.bg), contentAlignment = Alignment.BottomCenter) {
        Box(Modifier.background(Aegon.colors.surface, SheetShape)) {
          BackendSheetContent(
            selected = Backend.HEXAGON,
            modelLabel = SampleData.gemma.lineName,
            modelTier = null,
          ) {}
        }
      }
    }
    harness.assertClean()

    harness.interact({
      Box(Modifier.fillMaxSize().background(Aegon.colors.bg), contentAlignment = Alignment.BottomCenter) {
        Box(Modifier.background(Aegon.colors.surface, SheetShape)) {
          BackendSheetContent(
            selected = Backend.HEXAGON,
            modelLabel = gemmaXs.lineName,
            modelTier = gemmaXs.tier,
          ) {}
        }
      }
    }) {
      rule.onNodeWithContentDescription("gemma-4-e2b, size extra small, active").assertIsDisplayed()
    }

    harness.interact({
      Box(Modifier.fillMaxSize().background(Aegon.colors.bg), contentAlignment = Alignment.BottomCenter) {
        Box(Modifier.background(Aegon.colors.surface, SheetShape)) {
          BackendSheetContent(
            selected = Backend.HEXAGON,
            modelLabel = SampleData.gemma.lineName,
            modelTier = null,
          ) {}
        }
      }
    }) {
      rule.onNodeWithText("gemma-4-e2b · q4").assertIsDisplayed()
      assertTrue(rule.onAllNodesWithTag("model_line_hex", useUnmergedTree = true).fetchSemanticsNodes().isEmpty())
    }
  }

  @Test
  fun appIcons() {
    harness.each("app-icons", listOf(Look.DARK)) {
      Row {
        Box(Modifier.size(108.dp).background(Color(0xFF101113))) {
          Image(painterResource(R.drawable.ic_launcher_foreground), null, Modifier.size(108.dp))
        }
        Box(Modifier.size(108.dp).background(Color(0xFF3A5A40))) {
          Image(painterResource(R.drawable.ic_launcher_monochrome), null, Modifier.size(108.dp))
        }
        Box(Modifier.size(108.dp).background(Color(0xFF444444))) {
          Image(painterResource(R.drawable.ic_stat_aegon), null, Modifier.size(96.dp))
        }
      }
    }
    harness.assertClean()
  }
}
