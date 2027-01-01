package dev.aegon.chat.ui

import android.app.Application
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.test.core.app.ActivityScenario
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ContextLimit
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.ModelContextLimitInfo
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelTier
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.ui.components.SheetShape
import dev.aegon.chat.ui.theme.Aegon
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class ContextSheetTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)

  @Composable
  private fun Sheet(content: @Composable () -> Unit) =
    Box(Modifier.fillMaxSize().background(Aegon.colors.bg), contentAlignment = Alignment.BottomCenter) {
      Box(Modifier.background(Aegon.colors.surface, SheetShape)) { content() }
    }

  @Test
  fun allSheetStatesRenderCleanly() {
    val gemma = SampleData.gemma
    val limit65k = ModelContextLimitInfo(65536, Backend.HEXAGON)
    val limit9k = ModelContextLimitInfo(9472, Backend.HEXAGON)

    harness.each("context-sheet-default", Look.ALL) {
      Sheet {
        ContextSheetContent(
          model = gemma,
          settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          queryLimit = { _, _ -> limit65k },
        )
      }
    }

    harness.each("context-sheet-own", Look.ALL) {
      Sheet {
        ContextSheetContent(
          model = gemma,
          settings = AppSettings(
            backend = Backend.HEXAGON,
            contextSize = 16384,
            contextOverrides = mapOf(gemma.id to 8192),
          ),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          queryLimit = { _, _ -> limit65k },
        )
      }
    }

    harness.each("context-sheet-stepped-fixed", Look.ALL) {
      Sheet {
        ContextSheetContent(
          model = gemma,
          settings = AppSettings(
            backend = Backend.HEXAGON,
            contextSize = 16384,
            contextOverrides = mapOf(gemma.id to 32768),
          ),
          engineState = EngineState(
            loadedModelPath = gemma.file.absolutePath,
            requestedBackend = Backend.HEXAGON,
            activeBackend = Backend.HEXAGON,
            contextLen = 8192,
            requestedContextLen = 32768,
            contextLimit = ContextLimit.MEMORY,
            modelContextLimit = 32768,
            loadId = 1L,
          ),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
        )
      }
    }

    harness.each("context-sheet-stepped-max", Look.ALL) {
      Sheet {
        ContextSheetContent(
          model = gemma,
          settings = AppSettings(
            backend = Backend.HEXAGON,
            contextSize = 16384,
            contextOverrides = mapOf(gemma.id to AppSettings.CONTEXT_MAX),
          ),
          engineState = EngineState(
            loadedModelPath = gemma.file.absolutePath,
            requestedBackend = Backend.HEXAGON,
            activeBackend = Backend.HEXAGON,
            contextLen = 8192,
            requestedContextLen = AppSettings.CONTEXT_MAX,
            contextLimit = ContextLimit.MEMORY,
            modelContextLimit = 32768,
            loadId = 2L,
          ),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
        )
      }
    }

    harness.each("context-sheet-model-limit", Look.ALL) {
      Sheet {
        ContextSheetContent(
          model = gemma,
          settings = AppSettings(
            backend = Backend.HEXAGON,
            contextSize = 16384,
            contextOverrides = mapOf(gemma.id to 16384),
          ),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          queryLimit = { _, _ -> limit9k },
        )
      }
    }

    harness.each("context-sheet-max-last-fit", Look.ALL) {
      Sheet {
        ContextSheetContent(
          model = gemma,
          settings = AppSettings(
            backend = Backend.HEXAGON,
            contextSize = 16384,
            contextOverrides = mapOf(gemma.id to AppSettings.CONTEXT_MAX),
            lastFitContexts = mapOf(gemma.id to 12288),
          ),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          queryLimit = { _, _ -> limit65k },
        )
      }
    }

    harness.assertClean()
  }

  @Test
  fun segmentPinsChoiceSwitchRestoresDefaultAndReloadDisablesButton() {
    val gemma = SampleData.gemma
    var settings by mutableStateOf(AppSettings(backend = Backend.HEXAGON, contextSize = 16384))
    var reloadPending by mutableStateOf(false)
    var reloads = 0
    val steppedEngine = EngineState(
      loadedModelPath = gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 8192,
      requestedContextLen = 16384,
      contextLimit = ContextLimit.MEMORY,
      modelContextLimit = 32768,
      loadId = 1L,
    )

    harness.interact({
      Sheet {
        ContextSheetContent(
          model = gemma,
          settings = settings,
          engineState = steppedEngine,
          reloadPending = reloadPending,
          onSetOverride = { choice ->
            val updated = if (choice == null) {
              settings.contextOverrides - gemma.id
            } else {
              settings.contextOverrides + (gemma.id to choice)
            }
            settings = settings.copy(contextOverrides = updated)
          },
          onReload = {
            reloads++
            reloadPending = true
          },
          queryLimit = { _, _ -> ModelContextLimitInfo(32768, Backend.HEXAGON) },
        )
      }
    }) {
      rule.onNodeWithText("Use default").assertIsOn()
      rule.onNodeWithText("Running at 8192 instead of 16K").assertIsDisplayed()
      rule.onNodeWithText("Reload").assertIsEnabled().performClick()
      rule.runOnIdle { assertEquals(1, reloads) }
      rule.onNodeWithText("Reload").assertIsNotEnabled()
      rule.onNodeWithText("The model reloads on the next message.").assertIsDisplayed()

      rule.onNodeWithText("16K").performClick()
      rule.onNodeWithText("Use default").assertIsOff()
      rule.runOnIdle { assertEquals(16384, settings.contextOverrides[gemma.id]) }
      rule.onNodeWithText("Context length").assertIsDisplayed()

      rule.onNodeWithText("8K").performClick()
      rule.runOnIdle { assertEquals(8192, settings.contextOverrides[gemma.id]) }
      assertTrue(
        rule.onAllNodesWithText("Running at 8192 instead of 16K").fetchSemanticsNodes().isEmpty(),
      )
      rule.onNodeWithText("Context length").assertIsDisplayed()

      rule.onNodeWithText("Use default").performClick()
      rule.onNodeWithText("Use default").assertIsOn()
      rule.runOnIdle { assertTrue(gemma.id !in settings.contextOverrides) }
      rule.onNodeWithText("Running at 8192 instead of 16K").assertIsDisplayed()
      rule.onNodeWithText("Context length").assertIsDisplayed()
    }
  }

  @Test
  fun unknownLimitWhenUnloadedHidesFactsLine() {
    harness.interact({
      Sheet {
        ContextSheetContent(
          model = SampleData.gemma,
          settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          queryLimit = { _, _ -> ModelContextLimitInfo(null, Backend.HEXAGON) },
        )
      }
    }) {
      assertTrue(rule.onAllNodesWithText("Up to", substring = true).fetchSemanticsNodes().isEmpty())
      assertTrue(rule.onAllNodesWithText("Loaded at", substring = true).fetchSemanticsNodes().isEmpty())
    }
  }

  @Test
  fun activeAndInactiveModelLineStatesAndNarrowWrap() {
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
    val miniCpmM = InstalledModel(
      id = "MiniCPM5-15B-A2.5B-M.aegon",
      file = File("/data/models/MiniCPM5-15B-A2.5B-M.aegon"),
      allFiles = listOf(File("/data/models/MiniCPM5-15B-A2.5B-M.aegon")),
      sizeBytes = 5_300_000_000L,
      familyLabel = "MiniCPM5-15B-A2.5B",
      quantTag = "fitq",
      templateFamily = ChatTemplateFamily.MINICPM5,
      tier = ModelTier.M,
    )
    harness.each("context-sheet-xs-active", Look.ALL) {
      Sheet {
        ContextSheetContent(
          model = gemmaXs,
          settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          isActive = true,
          queryLimit = { _, _ -> ModelContextLimitInfo(32768, Backend.HEXAGON) },
        )
      }
    }
    harness.each("context-sheet-xs-inactive", Look.ALL) {
      Sheet {
        ContextSheetContent(
          model = gemmaXs,
          settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          isActive = false,
          queryLimit = { _, _ -> ModelContextLimitInfo(32768, Backend.HEXAGON) },
        )
      }
    }
    harness.each("context-sheet-minicpm-wrap", listOf(Look.NARROW_LARGE)) {
      Sheet {
        ContextSheetContent(
          model = miniCpmM,
          settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          isActive = false,
          queryLimit = { _, _ -> ModelContextLimitInfo(32768, Backend.HEXAGON) },
        )
      }
    }
    harness.assertClean()

    harness.interact({
      Sheet {
        ContextSheetContent(
          model = gemmaXs,
          settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          isActive = true,
          queryLimit = { _, _ -> ModelContextLimitInfo(32768, Backend.HEXAGON) },
        )
      }
    }) {
      rule.onNodeWithContentDescription("gemma-4-e2b, size extra small, active").assertIsDisplayed()
    }

    harness.interact({
      Sheet {
        ContextSheetContent(
          model = gemmaXs,
          settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
          engineState = EngineState(),
          reloadPending = false,
          onSetOverride = {},
          onReload = {},
          isActive = false,
          queryLimit = { _, _ -> ModelContextLimitInfo(32768, Backend.HEXAGON) },
        )
      }
    }) {
      rule.onNodeWithContentDescription("gemma-4-e2b, size extra small").assertIsDisplayed()
    }

    RuntimeEnvironment.setQualifiers("w${Look.NARROW_LARGE.widthDp}dp-h${Look.NARROW_LARGE.heightDp}dp-xhdpi")
    RuntimeEnvironment.setFontScale(Look.NARROW_LARGE.fontScale)
    ActivityScenario.launch(ComponentActivity::class.java).use { scenario ->
      scenario.onActivity {
        it.setContent {
          dev.aegon.chat.ui.theme.AegonTheme(darkTheme = Look.NARROW_LARGE.dark, reducedMotion = true) {
            Sheet {
              ContextSheetContent(
                model = miniCpmM,
                settings = AppSettings(backend = Backend.HEXAGON, contextSize = 16384),
                engineState = EngineState(),
                reloadPending = false,
                onSetOverride = {},
                onReload = {},
                isActive = false,
                queryLimit = { _, _ -> ModelContextLimitInfo(32768, Backend.HEXAGON) },
              )
            }
          }
        }
      }
      val titleBounds = rule.onNodeWithText("Context length").fetchSemanticsNode().boundsInRoot
      val lineBounds = rule.onNodeWithContentDescription("minicpm5-15b-a2.5b, size medium")
        .fetchSemanticsNode().boundsInRoot
      assertTrue(
        "Expected ModelLine top (${lineBounds.top}) below title bottom (${titleBounds.bottom})",
        lineBounds.top >= titleBounds.bottom,
      )
    }
  }
}
