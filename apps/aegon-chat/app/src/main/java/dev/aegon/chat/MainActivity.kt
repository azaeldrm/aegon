package dev.aegon.chat

import android.Manifest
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
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.ui.ChatScreen
import dev.aegon.chat.ui.ModelManagerScreen
import dev.aegon.chat.ui.SettingsSheet
import dev.aegon.chat.ui.theme.AegonTheme

private enum class AppRoute {
  CHAT,
  MODELS,
}

class MainActivity : ComponentActivity() {
  private val chatApp: AegonChatApp
    get() = application as AegonChatApp

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    enableEdgeToEdge()

    setContent {
      val darkTheme = isSystemInDarkTheme()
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
        val settings by chatApp.settings.collectAsStateWithLifecycle()
        val messages by chatApp.chatController.messages.collectAsStateWithLifecycle()
        val engineStatus by chatApp.chatController.engineStatus.collectAsStateWithLifecycle()

        var route by rememberSaveable {
          mutableStateOf(if (modelState.hasInstalledModels) AppRoute.CHAT else AppRoute.MODELS)
        }
        var showSettingsSheet by rememberSaveable { mutableStateOf(false) }
        var askedNotificationPermission by rememberSaveable { mutableStateOf(false) }
        var pendingTransferAction by remember { mutableStateOf<(() -> Unit)?>(null) }

        // Ensure first run with no models stays on Model Manager.
        LaunchedEffect(modelState.hasInstalledModels, modelState.isScanning) {
          if (!modelState.isScanning && !modelState.hasInstalledModels) {
            route = AppRoute.MODELS
          }
        }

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

        when {
          route == AppRoute.MODELS || !modelState.hasInstalledModels -> {
            if (modelState.hasInstalledModels) {
              BackHandler { route = AppRoute.CHAT }
            }
            ModelManagerScreen(
              state = modelState,
              selectedPackChoice = settings.downloadPackChoice,
              canNavigateBack = modelState.hasInstalledModels,
              onBack = { route = AppRoute.CHAT },
              onRescan = { chatApp.refreshModels(adoptExternal = true) },
              onOpenSettings = { showSettingsSheet = true },
              onSelectModel = { modelId ->
                chatApp.selectActiveModel(modelId)
                route = AppRoute.CHAT
              },
              onDeleteModel = { chatApp.deleteModel(it) },
              onPackChoiceChange = { chatApp.updateDownloadPackChoice(it) },
              onDownloadPreset = { preset, choice ->
                runWithNotificationPermissionCheck {
                  chatApp.startDownloadAndPack(preset.toDownloadSpec(), choice)
                }
              },
              onDownloadCustomUrl = { spec, choice ->
                runWithNotificationPermissionCheck {
                  chatApp.startDownloadAndPack(spec, choice)
                }
              },
              onResumePending = { pending, choice ->
                val preset = ModelCatalog.byUrl(pending.url)
                val spec = preset?.toDownloadSpec() ?: DownloadSpec(
                  url = pending.url,
                  fileName = pending.fileName,
                  expectedBytes = pending.expectedBytes,
                )
                runWithNotificationPermissionCheck {
                  chatApp.startDownloadAndPack(spec, choice)
                }
              },
              onDiscardPending = { chatApp.clearPendingDownload(it) },
              onImportFile = { importDocumentLauncher.launch(arrayOf("*/*")) },
              onPackExistingModel = { model, profile, deleteSource ->
                runWithNotificationPermissionCheck {
                  chatApp.startPackExistingModel(model, profile, deleteSource)
                }
              },
              onPauseTransfer = { chatApp.pauseActiveTransfer() },
              onCancelTransfer = { keepSource -> chatApp.cancelActiveTransfer(keepSource) },
              onResumePausedPack = {
                runWithNotificationPermissionCheck {
                  chatApp.resumePausedPack()
                }
              },
              onDiscardPausedPack = { deleteSource -> chatApp.discardPausedPack(deleteSource) },
              onRetryFailed = {
                val spec = modelState.failedSpec ?: return@ModelManagerScreen
                runWithNotificationPermissionCheck {
                  chatApp.startDownloadAndPack(spec, modelState.failedPackChoice)
                }
              },
              onDismissBanner = { chatApp.dismissBanner() },
            )
          }

          else -> {
            ChatScreen(
              messages = messages,
              engineStatus = engineStatus,
              activeModel = modelState.activeModel,
              settings = settings,
              onSend = { chatApp.sendMessage(it) },
              onStop = { chatApp.stopGeneration() },
              onNewChat = { chatApp.newChat() },
              onOpenModels = { route = AppRoute.MODELS },
              onOpenSettings = { showSettingsSheet = true },
            )
          }
        }

        if (showSettingsSheet) {
          SettingsSheet(
            settings = settings,
            onBackendChange = { chatApp.updateBackend(it) },
            onTemperatureChange = { chatApp.updateTemperature(it) },
            onMaxOutputTokensChange = { chatApp.updateMaxOutputTokens(it) },
            onContextSizeChange = { chatApp.updateContextSize(it) },
            onSpeculativeChange = { chatApp.updateSpeculativeDecoding(it) },
            onChatTemplateChange = { chatApp.updateChatTemplate(it) },
            onSystemPromptChange = { chatApp.updateSystemPrompt(it) },
            onDismiss = { showSettingsSheet = false },
          )
        }
      }
    }
  }

  override fun onResume() {
    super.onResume()
    chatApp.refreshModels(adoptExternal = true)
  }
}
