package dev.aegon.chat.ui

import android.app.Application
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
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.unit.dp
import dev.aegon.chat.R
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.shortLabel
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.HfTokenStore
import dev.aegon.chat.settings.ThemeMode
import dev.aegon.chat.ui.components.SheetShape
import dev.aegon.chat.ui.theme.Aegon
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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
class SettingsScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)
  private val actions = SettingsActions({}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})

  @Composable
  private fun Settings() = AppShell(tab = AppTab.SETTINGS, onTabChange = {}) {
    val theme = if (Aegon.colors.isDark) ThemeMode.DARK else ThemeMode.LIGHT
    SettingsScreen(AppSettings(theme = theme), SampleData.models, SampleData.device.name, actions)
  }

  @Test
  fun settings() {
    harness.each("settings", Look.ALL) { Settings() }
    // A tall window shows the part below the fold.
    harness.each("settings-full", listOf(Look.DARK.copy(tag = "dark", heightDp = 1600))) { Settings() }
    harness.assertClean()
  }

  @Test
  fun sharedPrefsHfTokenStorePersistsPrivatelyAndRedactsToString() {
    val ctx = ApplicationProvider.getApplicationContext<Application>()
    val store = HfTokenStore(ctx)
    store.clear()
    assertFalse(store.hasToken.value)
    assertNull(store.getToken())

    val secret = "hf_RobolectricToken123456"
    store.setToken(secret)
    assertTrue(store.hasToken.value)
    assertEquals(secret, store.getToken())
    assertFalse(store.toString().contains(secret))

    // Reloading a second store instance reads the persisted MODE_PRIVATE SharedPreferences value.
    val reloaded = HfTokenStore(ctx)
    assertTrue(reloaded.hasToken.value)
    assertEquals(secret, reloaded.getToken())

    reloaded.clear()
    assertFalse(reloaded.hasToken.value)
    assertNull(reloaded.getToken())
  }

  @Test
  fun backendSheetVulkanOnlyDisablesHexagonAndHybrid() {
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
    harness.each("backend-sheet", Look.ALL) {
      Box(Modifier.fillMaxSize().background(Aegon.colors.bg), contentAlignment = Alignment.BottomCenter) {
        Box(Modifier.background(Aegon.colors.surface, SheetShape)) {
          BackendSheetContent(Backend.HEXAGON, SampleData.gemma.shortLabel) {}
        }
      }
    }
    harness.assertClean()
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
