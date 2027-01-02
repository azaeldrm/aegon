package dev.aegon.chat.ui

import android.app.Application
import android.content.ComponentName
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasScrollToNodeAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isRoot
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.text.TextLayoutResult
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ContextLimit
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.CatalogState
import dev.aegon.chat.models.CatalogSyncErrorKind
import dev.aegon.chat.models.DownloadPhase
import dev.aegon.chat.models.DownloadProgress
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.models.ModelPreset
import dev.aegon.chat.models.ModelTier
import dev.aegon.chat.models.PipelineProgress
import dev.aegon.chat.models.PipelineStage
import dev.aegon.chat.settings.AppSettings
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
import org.robolectric.shadows.ShadowDialog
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

  private val phone16 = DeviceProfile(
    name = "Test phone",
    totalRamBytes = 16_100_000_000L,
    ramLabel = "16 GB RAM",
    chipLabel = "Hexagon NPU",
  )

  private val fourTierPresets = listOf(
    ModelPreset(
      id = "gemma-4-e2b-xs",
      displayName = "Gemma 4 E2B (XS)",
      family = ChatTemplateFamily.GEMMA4,
      quant = "fitq",
      fileName = "Gemma-4-E2B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/Gemma-4-E2B-XS-aegon/resolve/main/Gemma-4-E2B-XS.aegon",
      sizeBytes = 2_495_844_736L,
      tier = ModelTier.XS,
      minRamGb = 6,
      hasEmbeddedVision = true,
      repo = "AegonInfer/Gemma-4-E2B-XS-aegon",
    ),
    ModelPreset(
      id = "granite-4.2-3b-s",
      displayName = "Granite 4.2 3B (S)",
      family = ChatTemplateFamily.GRANITE4,
      quant = "q4",
      fileName = "Granite-4.2-3B-S.aegon",
      url = "https://huggingface.co/AegonInfer/Granite-4.2-3B-S-aegon/resolve/main/Granite-4.2-3B-S.aegon",
      sizeBytes = 2_061_488_128L,
      tier = ModelTier.S,
      minRamGb = 8,
      repo = "AegonInfer/Granite-4.2-3B-S-aegon",
    ),
    ModelPreset(
      id = "minicpm5-15b-a2.5b-m",
      displayName = "MiniCPM5-15B-A2.5B (M)",
      family = ChatTemplateFamily.MINICPM5,
      quant = "fitq",
      fileName = "MiniCPM5-15B-A2.5B-M.aegon",
      url = "https://huggingface.co/AegonInfer/MiniCPM5-15B-A2.5B-M-aegon/resolve/main/MiniCPM5-15B-A2.5B-M.aegon",
      sizeBytes = 5_300_000_000L,
      tier = ModelTier.M,
      minRamGb = 12,
      isMoE = true,
      repo = "AegonInfer/MiniCPM5-15B-A2.5B-M-aegon",
    ),
    ModelPreset(
      id = "minicpm5-15b-a2.5b-l",
      displayName = "MiniCPM5-15B-A2.5B (L)",
      family = ChatTemplateFamily.MINICPM5,
      quant = "fitq",
      fileName = "MiniCPM5-15B-A2.5B-L.aegon",
      url = "https://huggingface.co/AegonInfer/MiniCPM5-15B-A2.5B-L-aegon/resolve/main/MiniCPM5-15B-A2.5B-L.aegon",
      sizeBytes = 7_000_000_000L,
      tier = ModelTier.L,
      minRamGb = 16,
      isMoE = true,
      repo = "AegonInfer/MiniCPM5-15B-A2.5B-L-aegon",
    ),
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
      rule.onNode(hasContentDescription("Medium, 12 GB phones")).performClick()
      rule.onNodeWithText("M · 12 GB PHONES").assertIsDisplayed()
      rule.onNodeWithText("New").assertIsDisplayed()
      assertTrue(rule.onAllNodesWithText("XS · 6 GB PHONES").fetchSemanticsNodes().isEmpty())
      assertTrue(rule.onAllNodesWithText("S · 8 GB PHONES").fetchSemanticsNodes().isEmpty())
      assertTrue(rule.onAllNodesWithText("L · 16 GB+ FLAGSHIPS").fetchSemanticsNodes().isEmpty())
    }
  }

  @Test
  fun flip4ShowsHiddenNoteEmptyTierAndRevealsRamTags() {
    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, flip4) }) {
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("10 more models need more RAM."))
      rule.onNodeWithText("10 more models need more RAM.").assertIsDisplayed()
      rule.onNodeWithText("Show").performClick()
      assertTrue(rule.onAllNodesWithText("10 more models need more RAM.").fetchSemanticsNodes().isEmpty())
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("Needs 12 GB RAM"))
      assertTrue(rule.onAllNodesWithText("Needs 12 GB RAM").fetchSemanticsNodes().isNotEmpty())
    }

    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, flip4) }) {
      rule.onNode(hasContentDescription("Large, 16 GB and up")).performClick()
      rule.onNodeWithText("No L model fits this phone.").assertIsDisplayed()
      rule.onNodeWithText("Show").performClick()
      rule.onNodeWithText("L · 16 GB+ FLAGSHIPS").assertIsDisplayed()
    }
  }

  @Test
  fun s21FeShowsSixFittingModelsAndHiddenNote() {
    harness.interact({ Models(SampleData.noModels, ModelsPage.BROWSE, s21Fe) }) {
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("13 more models need more RAM."))
      rule.onNodeWithText("13 more models need more RAM.").assertIsDisplayed()
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("lfm3-1.7b"))
      rule.onNodeWithText("lfm3-1.7b").assertIsDisplayed()
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("minicpm5-2b"))
      rule.onNodeWithText("minicpm5-2b").assertIsDisplayed()
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("nemotron-dory2.0-4b"))
      rule.onNodeWithText("nemotron-dory2.0-4b").assertIsDisplayed()
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("qwen3.5-2b"))
      rule.onNodeWithText("qwen3.5-2b").assertIsDisplayed()
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("qwen3.5-4b"))
      rule.onNodeWithText("qwen3.5-4b").assertIsDisplayed()
      rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("gemma-4-e2b"))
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
      rule.onNode(hasContentDescription("Small, 8 GB phones")).performClick()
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

  @Test
  fun fourTierSegmentsHeadersDescriptionsAndThisPhone() {
    val fourTierState = SampleData.noModels.copy(catalogState = CatalogState(presets = fourTierPresets))
    harness.each("browse-four-tier", Look.ALL) {
      Models(fourTierState, ModelsPage.BROWSE, phone16)
    }
    harness.assertClean()

    harness.interact({ Models(fourTierState, ModelsPage.BROWSE, phone16) }) {
      rule.onNode(hasContentDescription("All sizes")).assertIsDisplayed()
      rule.onNode(hasContentDescription("Extra small, 6 GB phones")).assertIsDisplayed()
      rule.onNode(hasContentDescription("Small, 8 GB phones")).assertIsDisplayed()
      rule.onNode(hasContentDescription("Medium, 12 GB phones")).assertIsDisplayed()
      rule.onNode(hasContentDescription("Large, 16 GB and up")).assertIsDisplayed()

      val list = rule.onNode(hasScrollToNodeAction())
      list.performScrollToNode(hasText("XS · 6 GB PHONES"))
      rule.onNodeWithText("XS · 6 GB PHONES", useUnmergedTree = true).assertIsDisplayed()
      rule.onNodeWithText("Small models and the lightest builds").assertIsDisplayed()
      list.performScrollToNode(hasText("S · 8 GB PHONES"))
      rule.onNodeWithText("S · 8 GB PHONES", useUnmergedTree = true).assertIsDisplayed()
      rule.onNodeWithText("Mid-size models, compact builds").assertIsDisplayed()
      list.performScrollToNode(hasText("M · 12 GB PHONES"))
      rule.onNodeWithText("M · 12 GB PHONES", useUnmergedTree = true).assertIsDisplayed()
      rule.onNodeWithText("Higher precision and large MoE models").assertIsDisplayed()
      list.performScrollToNode(hasText("L · 16 GB+ FLAGSHIPS"))
      rule.onNodeWithText("L · 16 GB+ FLAGSHIPS", useUnmergedTree = true).assertIsDisplayed()
      rule.onNodeWithText("Highest precision. Some also run on 12 GB").assertIsDisplayed()
    }

    val expectedMarkers = listOf(
      s21Fe to "XS · 6 GB PHONES",
      flip4 to "S · 8 GB PHONES",
      s24Ultra to "M · 12 GB PHONES",
      phone16 to "L · 16 GB+ FLAGSHIPS",
    )
    for ((device, header) in expectedMarkers) {
      harness.interact({ Models(fourTierState, ModelsPage.BROWSE, device) }) {
        rule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText(header))
        rule.onNode(hasText(header) and hasText("THIS PHONE")).assertIsDisplayed()
        assertEquals(
          1,
          rule.onAllNodesWithText("THIS PHONE", useUnmergedTree = true).fetchSemanticsNodes().size,
        )
      }
    }
  }

  @Test
  fun wholeWordXsSearchFindsOnlyXsVariant() {
    val gemmaXs = fourTierPresets.first()
    val gemmaM = ModelPreset(
      id = "gemma-4-e2b",
      displayName = "Gemma 4 E2B",
      family = ChatTemplateFamily.GEMMA4,
      quant = "q4",
      fileName = "Gemma-4-E2B-M.aegon",
      url = "https://huggingface.co/AegonInfer/Gemma-4-E2B-M-aegon/resolve/main/Gemma-4-E2B-M.aegon",
      sizeBytes = 2_952_169_344L,
      tier = ModelTier.M,
      minRamGb = 12,
      hasEmbeddedVision = true,
      repo = "AegonInfer/Gemma-4-E2B-M-aegon",
    )
    val state = SampleData.noModels.copy(catalogState = CatalogState(presets = listOf(gemmaXs, gemmaM)))
    harness.interact({ Models(state, ModelsPage.BROWSE, s24Ultra) }) {
      rule.onNodeWithContentDescription("Search models").performTextInput("gemma xs")
      rule.onNodeWithText("XS · 6 GB PHONES", useUnmergedTree = true).assertIsDisplayed()
      rule.onNodeWithContentDescription("Size extra small").assertIsDisplayed()
      assertTrue(rule.onAllNodesWithText("M · 12 GB PHONES", useUnmergedTree = true).fetchSemanticsNodes().isEmpty())
      assertTrue(rule.onAllNodesWithContentDescription("Size medium").fetchSemanticsNodes().isEmpty())
    }
  }

  @Test
  fun xsInstalledBadgeActiveAndInactiveAcrossAllLooks() {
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
    val qwenXs = InstalledModel(
      id = "Qwen3.5-4B-XS.aegon",
      file = File("/data/models/Qwen3.5-4B-XS.aegon"),
      allFiles = listOf(File("/data/models/Qwen3.5-4B-XS.aegon")),
      sizeBytes = 2_170_186_752L,
      familyLabel = "Qwen3.5-4B",
      quantTag = "fitq",
      templateFamily = ChatTemplateFamily.QWEN35,
      tier = ModelTier.XS,
    )
    val state = SampleData.noModels.copy(
      installed = listOf(gemmaXs, qwenXs),
      activeModel = gemmaXs,
    )
    harness.each("models-installed-xs", Look.ALL) {
      Models(state, ModelsPage.INSTALLED)
    }
    harness.assertClean()

    harness.interact({ Models(state, ModelsPage.INSTALLED) }) {
      assertEquals(
        2,
        rule.onAllNodesWithContentDescription("Size extra small").fetchSemanticsNodes().size,
      )
      rule.onNodeWithText("Active").assertIsDisplayed()
      rule.onNodeWithText("Make active").assertIsDisplayed()
    }
  }

  @Test
  fun browseDescriptionsCoverMovedTierIdsAndMinicpm15b() {
    val base = ModelCatalog.GEMMA_4_E2B_XS
    val expected = mapOf(
      "lfm3-1.7b-xs" to "Liquid LFM3 · fastest replies",
      "minicpm5-2b-xs" to "OpenBMB MiniCPM5 · compact",
      "qwen3.5-2b-xs" to "Qwen 3.5 · fast",
      "granite-4.2-3b-s" to "IBM Granite 4.2 · crisp and capable",
      "nemotron-dory2.0-4b-xs" to "NVIDIA Nemotron · smaller build",
      "qwen3.5-4b-xs" to "Qwen 3.5 · smaller build",
      "gemma-4-e2b-xs" to "Google Gemma 4 · smaller build",
      "gemma-4-e4b-s" to "Google Gemma 4 · smaller build",
      "minicpm5-15b-a2.5b-s" to "OpenBMB MiniCPM5 · smallest build",
      "minicpm5-15b-a2.5b-m" to "OpenBMB MiniCPM5 · smaller build",
      "minicpm5-15b-a2.5b-l" to "OpenBMB MiniCPM5 · higher precision",
    )
    expected.forEach { (id, desc) ->
      assertEquals(desc, browseDescription(base.copy(id = id)))
    }
  }

  @Test
  fun deleteDialogShowsModelLineForActiveAndInactiveAcrossAllLooks() {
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
    val qwenXs = InstalledModel(
      id = "Qwen3.5-4B-XS.aegon",
      file = File("/data/models/Qwen3.5-4B-XS.aegon"),
      allFiles = listOf(File("/data/models/Qwen3.5-4B-XS.aegon")),
      sizeBytes = 2_170_186_752L,
      familyLabel = "Qwen3.5-4B",
      quantTag = "fitq",
      templateFamily = ChatTemplateFamily.QWEN35,
      tier = ModelTier.XS,
    )
    val state = SampleData.noModels.copy(
      installed = listOf(gemmaXs, qwenXs),
      activeModel = gemmaXs,
    )
    val problems = mutableListOf<String>()
    for (look in Look.ALL) {
      checkDialogLook(
        tag = "delete-active-${look.tag}",
        look = look,
        problems = problems,
        content = { Models(state, ModelsPage.INSTALLED) },
        open = { rule.onAllNodesWithText("Delete")[0].performClick() },
        assertDialog = {
          rule.onNodeWithText("Delete this model?").assertIsDisplayed()
          rule.onNodeWithContentDescription("gemma-4-e2b, size extra small, active").assertIsDisplayed()
        },
      )
      checkDialogLook(
        tag = "delete-inactive-${look.tag}",
        look = look,
        problems = problems,
        content = { Models(state, ModelsPage.INSTALLED) },
        open = { rule.onAllNodesWithText("Delete")[1].performClick() },
        assertDialog = {
          rule.onNodeWithText("Delete this model?").assertIsDisplayed()
          rule.onNodeWithContentDescription("qwen3.5-4b, size extra small").assertIsDisplayed()
        },
      )
    }
    assertTrue(problems.joinToString("\n"), problems.isEmpty())
  }

  @Test
  fun stopTransferDialogAndReadyCardUseTierFirstText() {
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
    val readyState = SampleData.noModels.copy(
      installed = listOf(gemmaXs),
      activeModel = gemmaXs,
      recentlyInstalledModelId = gemmaXs.id,
    )
    harness.interact({ Models(readyState, ModelsPage.BROWSE) }) {
      rule.onNodeWithText("XS · gemma-4-e2b").assertIsDisplayed()
    }

    val downloadingState = SampleData.noModels.copy(
      activeTransfer = PipelineProgress(
        stage = PipelineStage.DOWNLOADING,
        sourceFileName = "Gemma-4-E2B-XS.aegon",
        spec = DownloadSpec(
          url = "https://huggingface.co/AegonInfer/Gemma-4-E2B-XS-aegon/resolve/main/Gemma-4-E2B-XS.aegon",
          fileName = "Gemma-4-E2B-XS.aegon",
          expectedBytes = 2_495_844_736L,
        ),
        downloadProgress = DownloadProgress(DownloadPhase.DOWNLOADING, 1_000_000_000L, 2_495_844_736L, 40_000_000L),
      ),
    )
    harness.interact({ Models(downloadingState, ModelsPage.BROWSE) }) {
      rule.onNodeWithText("Cancel").performClick()
      rule.onNodeWithText("Stop getting XS · gemma-4-e2b?").assertIsDisplayed()
    }
  }

  private fun checkDialogLook(
    tag: String,
    look: Look,
    problems: MutableList<String>,
    content: @Composable () -> Unit,
    open: () -> Unit,
    assertDialog: () -> Unit,
  ) {
    shadowOf(ApplicationProvider.getApplicationContext<Application>().packageManager)
      .addActivityIfNotPresent(ComponentName(ApplicationProvider.getApplicationContext(), ComponentActivity::class.java))
    RuntimeEnvironment.setQualifiers("w${look.widthDp}dp-h${look.heightDp}dp-xhdpi")
    RuntimeEnvironment.setFontScale(look.fontScale)
    rule.mainClock.autoAdvance = true
    ShadowDialog.reset()
    ActivityScenario.launch(ComponentActivity::class.java).use { scenario ->
      scenario.onActivity { activity ->
        activity.enableEdgeToEdge()
        activity.setContent {
          AegonTheme(darkTheme = look.dark, reducedMotion = true) { content() }
        }
      }
      open()
      assertDialog()
      val roots = rule.onAllNodes(isRoot(), useUnmergedTree = true).fetchSemanticsNodes()
      for (root in roots) {
        val density = root.layoutInfo.density.density
        walkSemantics(root) { node ->
          val b = node.boundsInRoot
          if (b.width <= 0f || b.height <= 0f) return@walkSemantics
          if (b.right > look.widthDp * density + 1f || b.left < -1f) {
            problems += "$tag: past the edge $b"
          }
          val layouts = mutableListOf<TextLayoutResult>()
          node.config.getOrNull(SemanticsActions.GetTextLayoutResult)?.action?.invoke(layouts)
          layouts.firstOrNull()?.let { layout ->
            val ellipsized = (0 until layout.lineCount).any { layout.isLineEllipsized(it) }
            val widest = (0 until layout.lineCount).maxOfOrNull { layout.getLineRight(it) - layout.getLineLeft(it) } ?: 0f
            val bottom = layout.getLineBottom(layout.lineCount - 1)
            if ((widest > layout.size.width + 2f || bottom > layout.size.height + 2f) && !ellipsized) {
              val label = node.config.getOrNull(SemanticsProperties.Text).orEmpty().joinToString(" ") { it.text }
              problems += "$tag: clipped text \"$label\""
            }
          }
        }
      }
    }
  }

  private fun walkSemantics(node: SemanticsNode, visit: (SemanticsNode) -> Unit) {
    visit(node)
    node.children.forEach { walkSemantics(it, visit) }
  }
}
