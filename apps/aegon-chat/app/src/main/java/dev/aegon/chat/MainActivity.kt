package dev.aegon.chat

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.engine.DownloadPackChoice
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.models.shortLabel
import dev.aegon.chat.settings.ThemeMode
import dev.aegon.chat.ui.AppShell
import dev.aegon.chat.ui.AppTab
import dev.aegon.chat.ui.BackendSheetContent
import dev.aegon.chat.ui.BenchActions
import dev.aegon.chat.ui.BenchRunningDialog
import dev.aegon.chat.ui.BenchScreen
import dev.aegon.chat.ui.ChatScreen
import dev.aegon.chat.ui.FirstRunPane
import dev.aegon.chat.ui.KeepScreenOn
import dev.aegon.chat.ui.ModelsActions
import dev.aegon.chat.ui.ModelsPage
import dev.aegon.chat.ui.ModelsScreen
import dev.aegon.chat.ui.TransferSection
import dev.aegon.chat.ui.SettingsActions
import dev.aegon.chat.ui.SettingsScreen
import dev.aegon.chat.ui.components.AegonSheet
import dev.aegon.chat.ui.theme.AegonTheme

class MainActivity : ComponentActivity() {
  private val chatApp: AegonChatApp
    get() = application as AegonChatApp

  /** The tab a notification or another intent asked for, until it has been opened. */
  private var requestedTab by mutableStateOf<AppTab?>(null)

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    enableEdgeToEdge()
    if (savedInstanceState == null) requestedTab = tabIn(intent)

    setContent {
      val settings by chatApp.settings.collectAsStateWithLifecycle()
      val darkTheme = settings.theme == ThemeMode.DARK
      LaunchedEffect(darkTheme) {
        enableEdgeToEdge(
          statusBarStyle = if (darkTheme) {
            SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
          } else {
            SystemBarStyle.light(android.graphics.Color.TRANSPARENT, android.graphics.Color.TRANSPARENT)
          },
          navigationBarStyle = if (darkTheme) {
            SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
          } else {
            SystemBarStyle.light(android.graphics.Color.TRANSPARENT, android.graphics.Color.TRANSPARENT)
          },
        )
      }

      AegonTheme(darkTheme = darkTheme) {
        val modelState by chatApp.modelManagerState.collectAsStateWithLifecycle()
        val messages by chatApp.chatController.messages.collectAsStateWithLifecycle()
        val engineStatus by chatApp.chatController.engineStatus.collectAsStateWithLifecycle()

        val bench by chatApp.bench.state.collectAsStateWithLifecycle()

        var tab by rememberSaveable { mutableStateOf(requestedTab ?: AppTab.BENCH) }
        var showBenchRunning by remember { mutableStateOf(false) }
        var modelsPage by rememberSaveable { mutableStateOf(ModelsPage.INSTALLED) }
        var showBackends by rememberSaveable { mutableStateOf(false) }
        var askedNotificationPermission by rememberSaveable { mutableStateOf(false) }
        var pendingTransferAction by remember { mutableStateOf<(() -> Unit)?>(null) }

        val notificationPermLauncher = rememberLauncherForActivityResult(
          contract = ActivityResultContracts.RequestPermission(),
        ) { _ ->
          val action = pendingTransferAction
          pendingTransferAction = null
          action?.invoke()
        }

        val runWithNotificationPermissionCheck: (() -> Unit) -> Unit = { action ->
          val needsRuntimePerm = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(
              this@MainActivity,
              Manifest.permission.POST_NOTIFICATIONS,
            ) != PackageManager.PERMISSION_GRANTED &&
            !askedNotificationPermission
          if (needsRuntimePerm) {
            askedNotificationPermission = true
            pendingTransferAction = action
            notificationPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
          } else {
            action()
          }
        }

        val importDocumentLauncher = rememberLauncherForActivityResult(
          contract = ActivityResultContracts.OpenDocument(),
        ) { uri ->
          if (uri != null) {
            chatApp.importFromDocumentUri(uri)
          }
        }

        val importFile = {
          runWithNotificationPermissionCheck { importDocumentLauncher.launch(arrayOf("*/*")) }
        }
        val openModels = { page: ModelsPage ->
          modelsPage = page
          tab = AppTab.MODELS
        }
        val modelsActions = ModelsActions(
          onStartChat = {
            chatApp.dismissBanner()
            tab = AppTab.CHAT
          },
          onSelectModel = { modelId ->
            chatApp.selectActiveModel(modelId)
            tab = AppTab.CHAT
          },
          onDeleteModel = { chatApp.deleteModel(it) },
          onOptimizeModel = { model ->
            runWithNotificationPermissionCheck { chatApp.optimizeExistingModel(model, settings.profile) }
          },
          onGetPreset = { preset ->
            runWithNotificationPermissionCheck {
              chatApp.startDownloadAndPack(preset.toDownloadSpec(), settings.downloadPackChoice)
            }
          },
          onGetLink = { spec ->
            runWithNotificationPermissionCheck {
              chatApp.startDownloadAndPack(spec, settings.downloadPackChoice)
            }
          },
          onImportFile = importFile,
          onPause = { chatApp.pauseActiveTransfer() },
          onCancel = { chatApp.cancelActiveTransfer() },
          onResumeOptimize = {
            runWithNotificationPermissionCheck { chatApp.resumePausedPack() }
          },
          onRetry = {
            runWithNotificationPermissionCheck { chatApp.retryFailedTransfer() }
          },
          onDiscard = { chatApp.discardTransfer() },
          onResumeDownload = { pending ->
            val spec = ModelCatalog.byUrl(pending.url)?.toDownloadSpec() ?: DownloadSpec(
              url = pending.url,
              fileName = pending.fileName,
              expectedBytes = pending.expectedBytes,
            )
            runWithNotificationPermissionCheck {
              chatApp.startDownloadAndPack(spec, settings.downloadPackChoice)
            }
          },
          onDiscardDownload = { chatApp.clearPendingDownload(it) },
          onProfileChange = { chatApp.updateDownloadPackChoice(DownloadPackChoice.of(it)) },
          onRescan = { chatApp.refreshModels(adoptExternal = true) },
          onDismissNotice = { chatApp.dismissBanner() },
        )

        LaunchedEffect(requestedTab) {
          requestedTab?.let { tab = it }
          requestedTab = null
        }
        BackHandler(enabled = tab != AppTab.BENCH) { tab = AppTab.BENCH }
        if (bench.live != null) KeepScreenOn()
        val chatHasEngine = {
          if (chatApp.bench.isRunning) showBenchRunning = true
          !chatApp.bench.isRunning
        }

        AppShell(tab = tab, onTabChange = { tab = it }) { shown ->
          when (shown) {
            AppTab.BENCH -> BenchScreen(
              state = bench,
              models = modelState,
              chatStatus = engineStatus,
              device = chatApp.device,
              actions = BenchActions(
                onRun = { model, processors -> chatApp.bench.start(model, processors) },
                onStop = { chatApp.bench.stop() },
                onSkipCooling = { chatApp.bench.skipCooling() },
                onDismissNotice = { chatApp.bench.dismissNotice() },
                onFreshRunShown = { chatApp.bench.onFreshRunShown() },
                onOpenModels = { openModels(if (modelState.installed.isEmpty()) ModelsPage.BROWSE else ModelsPage.INSTALLED) },
              ),
            )

            AppTab.MODELS -> ModelsScreen(
              state = modelState,
              device = chatApp.device,
              profile = settings.profile,
              page = modelsPage,
              onPageChange = { modelsPage = it },
              actions = modelsActions,
            )

            AppTab.SETTINGS -> SettingsScreen(
              settings = settings,
              models = modelState,
              deviceName = chatApp.device.name,
              actions = SettingsActions(
                onThemeChange = { chatApp.updateTheme(it) },
                onProfileChange = modelsActions.onProfileChange,
                onImportFile = {
                  importFile()
                  openModels(ModelsPage.INSTALLED)
                },
                onOpenBackends = { showBackends = true },
                onOpenModels = { openModels(ModelsPage.INSTALLED) },
                onSpeculativeChange = { chatApp.updateSpeculativeDecoding(it) },
                onContextSizeChange = { chatApp.updateContextSize(it) },
                onMaxOutputTokensChange = { chatApp.updateMaxOutputTokens(it) },
                onTemperatureChange = { chatApp.updateTemperature(it) },
                onChatTemplateChange = { chatApp.updateChatTemplate(it) },
                onSystemPromptChange = { chatApp.updateSystemPrompt(it) },
              ),
            )

            AppTab.CHAT -> ChatScreen(
              messages = messages,
              engineStatus = engineStatus,
              activeModel = modelState.activeModel,
              settings = settings,
              onSend = { chatApp.sendMessage(it) },
              onStop = { chatApp.stopGeneration() },
              onNewChat = { chatApp.newChat() },
              onRegenerate = { if (chatHasEngine()) chatApp.regenerateLast() },
              canSendNow = chatHasEngine,
              onOpenModels = { tab = AppTab.MODELS },
              onOpenBackends = { showBackends = true },
              noModelContent = if (modelState.hasScanned) {
                { modifier ->
                  FirstRunPane(
                    device = chatApp.device,
                    onBrowse = { openModels(ModelsPage.BROWSE) },
                    onImport = importFile,
                    modifier = modifier,
                    problem = modelState.errorMessage,
                    progress = if (modelState.transfer != null || modelState.pausedDownloads.isNotEmpty()) {
                      { TransferSection(modelState, settings.profile, modelsActions) }
                    } else {
                      null
                    },
                  )
                }
              } else {
                null
              },
            )
          }
        }

        if (showBenchRunning) {
          BenchRunningDialog(
            live = bench.live,
            onStop = { chatApp.bench.stop() },
            onDismiss = { showBenchRunning = false },
          )
        }

        if (showBackends) {
          AegonSheet(onDismiss = { showBackends = false }) {
            BackendSheetContent(
              selected = settings.backend,
              modelLabel = modelState.activeModel?.shortLabel,
              onSelect = {
                chatApp.updateBackend(it)
                showBackends = false
              },
            )
          }
        }
      }
    }
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    requestedTab = tabIn(intent)
  }

  override fun onResume() {
    super.onResume()
    chatApp.refreshModels(adoptExternal = true)
  }

  private fun tabIn(intent: Intent?): AppTab? =
    intent?.getStringExtra(EXTRA_TAB)?.let { name -> AppTab.entries.firstOrNull { it.name == name } }

  companion object {
    /** Name of the [AppTab] to open. */
    const val EXTRA_TAB = "dev.aegon.chat.extra.TAB"
  }
}
