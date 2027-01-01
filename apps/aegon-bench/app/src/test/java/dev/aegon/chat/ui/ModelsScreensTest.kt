package dev.aegon.chat.ui

import android.app.Application
import androidx.compose.runtime.Composable
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasScrollToNodeAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performTextInput
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ContextLimit
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.CatalogState
import dev.aegon.chat.models.CatalogSyncErrorKind
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.models.ModelPreset
import dev.aegon.chat.models.ModelTier
import dev.aegon.chat.settings.AppSettings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class ModelsScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)

  private val s24Ultra = DeviceProfile(
    name = "Galaxy S24 Ultra",
    totalRamBytes = 11_618_000_000L,
    ramLabel = "12 GB RAM",
    chipLabel = "Hexagon NPU",
  )

  private val flip4 = DeviceProfile(
    name = "Galaxy Z Flip4",
    totalRamBytes = 7_624_000_000L,
    ramLabel = "8 GB RAM",
    chipLabel = "Hexagon NPU",
  )

  private val s21Fe = DeviceProfile(
    name = "Galaxy S21 FE",
    totalRamBytes = 5_626_000_000L,
    ramLabel = "6 GB RAM",
    chipLabel = "Adreno GPU",
  )

  private val fixedNowMs = 1_767_139_200_000L

  @Composable
  private fun Models(
    state: ModelManagerUiState,
    page: ModelsPage,
    device: DeviceProfile = s24Ultra,
    actions: ModelsActions = SampleData.modelsActions,
    nowMs: Long = fixedNowMs,
    contextSize: Int = AppSettings.DEFAULT_CONTEXT_SIZE,
    backend: Backend? = null,
    contextOverrides: Map<String, Int> = emptyMap(),
    lastFitContexts: Map<String, Int> = emptyMap(),
    engineState: EngineState = EngineState(),
  ) = AppShell(tab = AppTab.MODELS, onTabChange = {}) {
    ModelsScreen(
      state = state,
      device = device,
      profile = PackProfile.Q4,
      page = page,
      onPageChange = {},
      actions = actions,
      contextSize = contextSize,
      backend = backend,
      nowMs = nowMs,
      contextOverrides = contextOverrides,
      lastFitContexts = lastFitContexts,
      engineState = engineState,
    )
  }

  @Test
  fun models() {
    harness.each("browse", Look.ALL) { Models(SampleData.models, ModelsPage.BROWSE) }
    harness.each("browse-flip4", Look.ALL) {
      Models(SampleData.noModels, ModelsPage.BROWSE, flip4)
    }
    harness.each("browse-s21fe") {
      Models(SampleData.noModels, ModelsPage.BROWSE, s21Fe)
    }
    harness.each("models-installed", Look.ALL) { Models(SampleData.models, ModelsPage.INSTALLED) }
    harness.each("models-none") { Models(SampleData.noModels, ModelsPage.INSTALLED) }
    harness.each("models-downloading", Look.ALL) { Models(SampleData.downloading, ModelsPage.BROWSE) }
    harness.each("models-paused") { Models(SampleData.paused, ModelsPage.BROWSE) }
    harness.each("models-failed") { Models(SampleData.downloadFailed, ModelsPage.BROWSE) }
    harness.each("models-ready") { Models(SampleData.justReady, ModelsPage.BROWSE) }
    harness.each("models-link-dialog") { LinkDialog({}, {}) }
    harness.assertClean()
  }

  @Test
  fun s24UltraTierMAndSyncedNewBadge() {
    val newRepo = ModelCatalog.QWEN_35_4B.repo.lowercase(Locale.US)
    val state = SampleData.noModels.copy(
      catalogState = CatalogState(
        presets = ModelCatalog.presets,
        hasSyncedSuccessfully = true,
        lastSyncedMs = fixedNowMs,
        newRepoIds = setOf(newRepo),
      ),
    )
    harness.interact({ Models(state, ModelsPage.BROWSE, s24Ultra) }) {
      rule.onNodeWithText("Hugging Face · 1 new").assertIsDisplayed()
      rule.onNode(hasContentDescription("M, 12 GB phones")).performClick()
      rule.onNodeWithText("M · 12 GB PHONES").assertIsDisplayed()
      rule.onNodeWithText("New").assertIsDisplayed()
      assertTrue(rule.onAllNodesWithText("S · 6–8 GB PHONES").fetchSemanticsNodes().isEmpty())
      assertTrue(rule.onAllNodesWithText("L · FLAGSHIP 12–16 GB+").fetchSemanticsNodes().isEmpty())
    }
  }

  @Test
  fun flip4ShowsHiddenNoteEmptyTierAndRevealsRamTags() {
    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, flip4) }) {
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("8 more models need more RAM."))
      rule.onNodeWithText("8 more models need more RAM.").assertIsDisplayed()
      rule.onNodeWithText("Show").performClick()
      assertTrue(rule.onAllNodesWithText("8 more models need more RAM.").fetchSemanticsNodes().isEmpty())
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("Needs 12 GB RAM"))
      assertTrue(rule.onAllNodesWithText("Needs 12 GB RAM").fetchSemanticsNodes().isNotEmpty())
    }

    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, flip4) }) {
      rule.onNode(hasContentDescription("L, flagship phones")).performClick()
      rule.onNodeWithText("No L model fits this phone.").assertIsDisplayed()
      rule.onNodeWithText("Show").performClick()
      rule.onNodeWithText("L · FLAGSHIP 12–16 GB+").assertIsDisplayed()
    }
  }

  @Test
  fun s21FeShowsFourFittingModelsAndHiddenNote() {
    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, s21Fe) }) {
      rule.onNodeWithText("12 more models need more RAM.").assertIsDisplayed()
      rule.onNodeWithText("lfm3-1.7b").assertIsDisplayed()
      rule.onNodeWithText("nemotron-dory2.0-4b").assertIsDisplayed()
      rule.onNodeWithText("qwen3.5-4b").assertIsDisplayed()
      rule.onNodeWithText("gemma-4-e2b").assertIsDisplayed()
    }
  }

  @Test
  fun browseSearchCasesCoverInstalledSplitOtherTierNoFitAndNoMatch() {
    val gemmaMInstalled = InstalledModel(
      id = "Gemma-4-E2B-M.aegon",
      file = File("/data/models/Gemma-4-E2B-M.aegon"),
      allFiles = listOf(File("/data/models/Gemma-4-E2B-M.aegon")),
      sizeBytes = ModelCatalog.GEMMA_4_E2B.sizeBytes,
      familyLabel = "Gemma 4 E2B",
      quantTag = "q4",
      templateFamily = ChatTemplateFamily.GEMMA4,
      tier = ModelTier.M,
    )
    val state = SampleData.noModels.copy(installed = listOf(gemmaMInstalled), activeModel = gemmaMInstalled)

    harness.interact({ Models(state, ModelsPage.BROWSE, s24Ultra) }) {
      rule.onNodeWithContentDescription("Search models").performTextInput("e2b")
      rule.onNodeWithText("Get").assertIsDisplayed()
      rule.onNodeWithText("On device").assertIsDisplayed()
    }

    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, s24Ultra) }) {
      rule.onNode(hasContentDescription("S, 6 to 8 GB phones")).performClick()
      rule.onNodeWithContentDescription("Search models").performTextInput("qwen4")
      rule.onNodeWithText("“qwen4” is not in S.").assertIsDisplayed()
      rule.onNodeWithText("Search all").performClick()
      rule.onNodeWithText("M · 12 GB PHONES").assertIsDisplayed()
    }

    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, flip4) }) {
      rule.onNodeWithContentDescription("Search models").performTextInput("qwen4")
      rule.onNodeWithText("“qwen4” needs more RAM than this phone has.").assertIsDisplayed()
      rule.onNodeWithText("Show").performClick()
      assertTrue(rule.onAllNodesWithText("Needs 12 GB RAM").fetchSemanticsNodes().isNotEmpty())
    }

    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, s24Ultra) }) {
      rule.onNodeWithContentDescription("Search models").performTextInput("llama")
      rule.onNodeWithText("No model matches “llama”.").assertIsDisplayed()
    }
  }

  @Test
  fun topBarSyncSubtitlesAndRefreshButtonState() {
    val savedDateMs = fixedNowMs - 2L * 86_400_000L
    val expectedDate = SimpleDateFormat("MMM d", Locale.US).format(Date(savedDateMs))

    assertEquals("Built-in list", catalogSubtitle(CatalogState(), fixedNowMs))
    assertEquals("Checking Hugging Face", catalogSubtitle(CatalogState(isSyncing = true), fixedNowMs))
    assertEquals(
      "Hugging Face · just now",
      catalogSubtitle(CatalogState(hasSyncedSuccessfully = true, lastSyncedMs = fixedNowMs - 30_000L), fixedNowMs),
    )
    assertEquals(
      "Hugging Face · 5 min ago",
      catalogSubtitle(CatalogState(hasSyncedSuccessfully = true, lastSyncedMs = fixedNowMs - 5L * 60_000L), fixedNowMs),
    )
    assertEquals(
      "Hugging Face · 3 h ago",
      catalogSubtitle(CatalogState(hasSyncedSuccessfully = true, lastSyncedMs = fixedNowMs - 3L * 3_600_000L), fixedNowMs),
    )
    assertEquals(
      "Hugging Face · $expectedDate",
      catalogSubtitle(CatalogState(hasSyncedSuccessfully = true, lastSyncedMs = savedDateMs), fixedNowMs),
    )
    assertEquals(
      "Offline · built-in list",
      catalogSubtitle(CatalogState(lastErrorKind = CatalogSyncErrorKind.OFFLINE), fixedNowMs),
    )
    assertEquals(
      "Offline · list from $expectedDate",
      catalogSubtitle(
        CatalogState(
          hasSyncedSuccessfully = true,
          lastSyncedMs = savedDateMs,
          lastErrorKind = CatalogSyncErrorKind.OFFLINE,
        ),
        fixedNowMs,
      ),
    )
    assertEquals(
      "Hugging Face unavailable",
      catalogSubtitle(CatalogState(lastErrorKind = CatalogSyncErrorKind.UNAVAILABLE), fixedNowMs),
    )

    var refreshed = 0
    val refreshActions = ModelsActions(
      onStartChat = {},
      onSelectModel = {},
      onDeleteModel = {},
      onGetPreset = {},
      onGetLink = {},
      onImportFile = {},
      onPause = {},
      onCancel = {},
      onRetry = {},
      onDiscard = {},
      onResumeDownload = {},
      onDiscardDownload = {},
      onRefreshCatalog = { refreshed++ },
      onRescan = {},
      onDismissNotice = {},
    )
    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, actions = refreshActions) }) {
      rule.onNode(hasContentDescription("Refresh models from Hugging Face")).assertIsEnabled().performClick()
      rule.runOnIdle { assertEquals(1, refreshed) }
    }

    val syncingState = SampleData.noModels.copy(catalogState = CatalogState(isSyncing = true))
    harness.interact({ Models(syncingState, ModelsPage.BROWSE, actions = refreshActions) }) {
      rule.onNodeWithText("Checking Hugging Face").assertIsDisplayed()
      rule.onNode(hasContentDescription("Refresh models from Hugging Face")).assertIsNotEnabled()
    }
  }

  @Test
  fun unsupportedLiveFamilyShowsNeedsAppUpdateInsteadOfGet() {
    val unsupported = ModelPreset(
      id = "future-llm-2b",
      displayName = "FutureLLM 2B",
      family = ChatTemplateFamily.CHATML,
      quant = "q4",
      fileName = "FutureLLM-2B-S.aegon",
      url = "https://huggingface.co/AegonInfer/FutureLLM-2B-S-aegon/resolve/main/FutureLLM-2B-S.aegon",
      sizeBytes = 1_100_000_000L,
      tier = ModelTier.S,
      minRamGb = 6,
      repo = "AegonInfer/FutureLLM-2B-S-aegon",
      isSupportedFamily = false,
    )
    val state = SampleData.noModels.copy(
      catalogState = CatalogState(presets = listOf(unsupported)),
    )
    harness.interact({ Models(state, ModelsPage.BROWSE, s24Ultra) }) {
      rule.onNodeWithText("futurellm-2b").assertIsDisplayed()
      rule.onNodeWithText("Needs app update").assertIsDisplayed()
      assertTrue(rule.onAllNodes(hasText("Get")).fetchSemanticsNodes().isEmpty())
    }
  }

  @Test
  fun installedCardsShowContextStatesAndInvokeCallback() {
    val overrides = mapOf(
      SampleData.gemma.id to 32768,
      SampleData.lfm.id to AppSettings.CONTEXT_MAX,
    )
    val lastFit = mapOf(SampleData.lfm.id to 12288)
    val steppedEngine = EngineState(
      loadedModelPath = SampleData.gemma.file.absolutePath,
      requestedBackend = Backend.HEXAGON,
      activeBackend = Backend.HEXAGON,
      contextLen = 8192,
      requestedContextLen = 32768,
      contextLimit = ContextLimit.MEMORY,
      modelContextLimit = 32768,
      loadId = 1L,
    )
    harness.each("models-installed-context", Look.ALL) {
      Models(
        state = SampleData.models,
        page = ModelsPage.INSTALLED,
        contextSize = 16384,
        contextOverrides = overrides,
        lastFitContexts = lastFit,
        engineState = steppedEngine,
      )
    }
    harness.assertClean()

    var openedModelId: String? = null
    val contextActions = ModelsActions(
      {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
      onOpenContext = { openedModelId = it.id },
    )
    harness.interact({
      Models(
        state = SampleData.models,
        page = ModelsPage.INSTALLED,
        actions = contextActions,
        contextSize = 16384,
        contextOverrides = overrides,
        lastFitContexts = lastFit,
        engineState = steppedEngine,
      )
    }) {
      rule.onNodeWithContentDescription(
        "Context length 32K, running at 8192 to fit free memory. Change",
      ).assertIsDisplayed().performClick()
      rule.runOnIdle { assertEquals(SampleData.gemma.id, openedModelId) }
      rule.onNodeWithContentDescription(
        "Context length Max, last fit 12288, set for this model. Change",
      ).assertIsDisplayed()
      rule.onNodeWithContentDescription(
        "Context length 16K, default. Change",
      ).assertIsDisplayed()
    }

    val loadedMaxEngine = EngineState(
      loadedModelPath = SampleData.lfm.file.absolutePath,
      requestedBackend = Backend.VULKAN,
      activeBackend = Backend.VULKAN,
      contextLen = 8192,
      requestedContextLen = AppSettings.CONTEXT_MAX,
      contextLimit = ContextLimit.MEMORY,
      modelContextLimit = 32768,
      loadId = 2L,
    )
    harness.interact({
      Models(
        state = SampleData.models,
        page = ModelsPage.INSTALLED,
        contextSize = 16384,
        contextOverrides = mapOf(SampleData.lfm.id to AppSettings.CONTEXT_MAX),
        engineState = loadedMaxEngine,
      )
    }) {
      rule.onNodeWithText("ctx Max · 8192", useUnmergedTree = true).assertIsDisplayed()
      rule.onNodeWithContentDescription("Context length Max, running at 8192. Change").assertIsDisplayed()
    }
  }

  @Test
  fun browseHidesContextCapTagWhenDefaultIsMax() {
    harness.interact({
      Models(
        state = SampleData.noModels,
        page = ModelsPage.BROWSE,
        device = s21Fe,
        contextSize = AppSettings.CONTEXT_MAX,
        backend = Backend.VULKAN,
      )
    }) {
      assertTrue(
        rule.onAllNodesWithText("Up to", substring = true).fetchSemanticsNodes().isEmpty(),
      )
    }
  }
}
