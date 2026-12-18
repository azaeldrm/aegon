package dev.aegon.chat.ui

import android.app.Application
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.engine.PackProfile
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
class ModelsScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)

  @Composable
  private fun Models(state: ModelManagerUiState, page: ModelsPage, device: DeviceProfile = SampleData.device) =
    AppShell(tab = AppTab.MODELS, onTabChange = {}) {
      ModelsScreen(state, device, PackProfile.Q3_M, page, {}, SampleData.modelsActions)
    }

  @Test
  fun models() {
    harness.each("browse", Look.ALL) { Models(SampleData.models, ModelsPage.BROWSE) }
    harness.each("browse-small-phone") {
      Models(SampleData.noModels, ModelsPage.BROWSE, SampleData.device.copy(totalRamBytes = 7_500_000_000L, ramLabel = "8 GB RAM"))
    }
    harness.each("models-installed", Look.ALL) { Models(SampleData.models, ModelsPage.INSTALLED) }
    harness.each("models-none") { Models(SampleData.noModels, ModelsPage.INSTALLED) }
    harness.each("models-downloading") { Models(SampleData.downloading, ModelsPage.BROWSE) }
    harness.each("models-optimizing", Look.ALL) { Models(SampleData.optimizing, ModelsPage.BROWSE) }
    harness.each("models-paused") { Models(SampleData.paused, ModelsPage.BROWSE) }
    harness.each("models-failed") { Models(SampleData.optimizeFailed, ModelsPage.BROWSE) }
    harness.each("models-ready") { Models(SampleData.justReady, ModelsPage.BROWSE) }
    harness.each("models-link-dialog") { LinkDialog({}, {}) }
    harness.each("profile-sheet") {
      Box(Modifier.background(Aegon.colors.surface)) { ProfileSheetContent(PackProfile.Q3_M) {} }
    }
    harness.assertClean()
  }
}
