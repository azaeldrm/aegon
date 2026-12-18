package dev.aegon.chat.ui

import android.app.Application
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.shortLabel
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.ThemeMode
import dev.aegon.chat.ui.components.SheetShape
import dev.aegon.chat.ui.theme.Aegon
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class SettingsScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)
  private val actions = SettingsActions({}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})

  @Composable
  private fun Settings() = AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
    val theme = if (Aegon.colors.isDark) ThemeMode.DARK else ThemeMode.LIGHT
    SettingsScreen(AppSettings(theme = theme), SampleData.models, actions)
  }

  @Test
  fun settings() {
    harness.each("settings", Look.ALL) { Settings() }
    // A tall window shows the part below the fold.
    harness.each("settings-full", listOf(Look.DARK.copy(tag = "dark", heightDp = 1300))) { Settings() }
    harness.assertClean()
  }

  @Test
  fun backendSheet() {
    harness.each("backend-sheet", Look.ALL) {
      Box(Modifier.fillMaxSize().background(Aegon.colors.bg), contentAlignment = Alignment.BottomCenter) {
        Box(Modifier.background(Aegon.colors.surface, SheetShape)) {
          BackendSheetContent(Backend.HEXAGON, SampleData.gemma.shortLabel) {}
        }
      }
    }
    harness.assertClean()
  }
}
