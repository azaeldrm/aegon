package dev.aegon.chat.ui

import android.app.Application
import android.content.ComponentName
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.unit.dp
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import dev.aegon.chat.models.ModelTier
import dev.aegon.chat.ui.components.ModelLine
import dev.aegon.chat.ui.components.ModelLineSize
import dev.aegon.chat.ui.theme.AegonTheme
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class ModelLineTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)

  @Test
  fun allTiersActiveInactiveNoTierAndLongNameRenderCleanlyAcrossAllLooks() {
    harness.each("model-line-all", Look.ALL) {
      Column(Modifier.padding(16.dp)) {
        for (tier in ModelTier.entries) {
          ModelLine("gemma-4-e2b", tier, active = true, size = ModelLineSize.NAME)
          ModelLine("gemma-4-e2b", tier, active = false, size = ModelLineSize.NAME)
          ModelLine("gemma-4-e2b", tier, active = true, size = ModelLineSize.META)
          ModelLine("gemma-4-e2b", tier, active = false, size = ModelLineSize.META)
        }
        ModelLine("gemma-4-e2b · q4", tier = null, active = true, size = ModelLineSize.NAME)
        ModelLine("gemma-4-e2b · q4", tier = null, active = false, size = ModelLineSize.META)
        Box(Modifier.width(120.dp)) {
          ModelLine("nemotron-dory2.0-4b", ModelTier.XS, active = true, size = ModelLineSize.NAME)
        }
      }
    }
    harness.assertClean()
  }

  @Test
  fun talkBackStringsAndNoTierOmitsHex() {
    harness.interact({
      ModelLine("gemma-4-e2b", ModelTier.XS, active = true, size = ModelLineSize.META)
    }) {
      rule.onNodeWithContentDescription("gemma-4-e2b, size extra small, active").assertIsDisplayed()
      rule.onNodeWithTag("model_line_hex", useUnmergedTree = true).assertIsDisplayed()
    }

    harness.interact({
      ModelLine("gemma-4-e2b", ModelTier.XS, active = false, size = ModelLineSize.NAME)
    }) {
      rule.onNodeWithContentDescription("gemma-4-e2b, size extra small").assertIsDisplayed()
      rule.onNodeWithTag("model_line_hex", useUnmergedTree = true).assertIsDisplayed()
    }

    harness.interact({
      ModelLine("gemma-4-e2b · q4", tier = null, active = true, size = ModelLineSize.NAME)
    }) {
      rule.onNodeWithText("gemma-4-e2b · q4").assertIsDisplayed()
      assertTrue(rule.onAllNodesWithTag("model_line_hex", useUnmergedTree = true).fetchSemanticsNodes().isEmpty())
    }
  }

  @Test
  fun nameHexStaysFixedWhileMetaHexGrowsWithFontScale() {
    val (nameW1, nameH1) = hexSizeDp(fontScale = 1f) {
      ModelLine("gemma-4-e2b", ModelTier.XS, active = true, size = ModelLineSize.NAME)
    }
    val (nameW13, nameH13) = hexSizeDp(fontScale = 1.3f) {
      ModelLine("gemma-4-e2b", ModelTier.XS, active = true, size = ModelLineSize.NAME)
    }
    assertEquals(22f, nameW1, 0.5f)
    assertEquals(24f, nameH1, 0.5f)
    assertEquals(nameW1, nameW13, 0.5f)
    assertEquals(nameH1, nameH13, 0.5f)

    val (metaW1, metaH1) = hexSizeDp(fontScale = 1f) {
      ModelLine("gemma-4-e2b", ModelTier.XS, active = true, size = ModelLineSize.META)
    }
    val (metaW13, metaH13) = hexSizeDp(fontScale = 1.3f) {
      ModelLine("gemma-4-e2b", ModelTier.XS, active = true, size = ModelLineSize.META)
    }
    assertEquals(15f, metaW1, 0.5f)
    assertEquals(16f, metaH1, 0.5f)
    assertTrue("Expected meta hex width at 1.3x ($metaW13) to grow over 1.0x ($metaW1)", metaW13 > metaW1 + 3f)
    assertTrue("Expected meta hex height at 1.3x ($metaH13) to grow over 1.0x ($metaH1)", metaH13 > metaH1 + 3f)
    assertEquals(19.5f, metaW13, 1.0f)
    assertEquals(20.8f, metaH13, 1.0f)
  }

  private fun hexSizeDp(fontScale: Float, content: @Composable () -> Unit): Pair<Float, Float> {
    shadowOf(ApplicationProvider.getApplicationContext<Application>().packageManager)
      .addActivityIfNotPresent(ComponentName(ApplicationProvider.getApplicationContext(), ComponentActivity::class.java))
    RuntimeEnvironment.setQualifiers("w411dp-h891dp-xhdpi")
    RuntimeEnvironment.setFontScale(fontScale)
    rule.mainClock.autoAdvance = true
    var widthDp = 0f
    var heightDp = 0f
    ActivityScenario.launch(ComponentActivity::class.java).use { scenario ->
      scenario.onActivity {
        it.setContent {
          AegonTheme(darkTheme = true, reducedMotion = true) { content() }
        }
      }
      val node = rule.onNodeWithTag("model_line_hex", useUnmergedTree = true).fetchSemanticsNode()
      val density = node.layoutInfo.density.density
      widthDp = node.boundsInRoot.width / density
      heightDp = node.boundsInRoot.height / density
    }
    return widthDp to heightDp
  }
}
