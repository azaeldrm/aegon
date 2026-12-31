package dev.aegon.chat.service

import android.app.PendingIntent
import android.content.Intent
import android.os.Build
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService
import android.widget.Toast
import dev.aegon.chat.AegonChatApp
import dev.aegon.chat.BuildConfig
import dev.aegon.chat.R
import dev.aegon.chat.ToggleLocalServerActivity
import dev.aegon.chat.server.LocalServerControlAction
import dev.aegon.chat.server.LocalServerTilePolicy
import dev.aegon.chat.server.LocalServerTilePresentation
import dev.aegon.chat.server.TileVisualState
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch

class LocalServerTileService : TileService() {
  private var listenJob: Job? = null

  override fun onStartListening() {
    super.onStartListening()
    val chatApp = application as? AegonChatApp ?: return
    val tileLabel = getString(R.string.local_server_tile_label)
    listenJob?.cancel()
    listenJob = chatApp.appScope.launch {
      combine(
        chatApp.localServerController.state,
        chatApp.modelManagerState,
      ) { serverState, models ->
        LocalServerTilePolicy.describe(
          serverState = serverState,
          hasInstalledModels = models.installed.isNotEmpty(),
          hasScanned = models.hasScanned,
          label = tileLabel,
        )
      }.distinctUntilChanged().collect { presentation ->
        applyPresentation(presentation)
      }
    }
  }

  override fun onStopListening() {
    listenJob?.cancel()
    listenJob = null
    super.onStopListening()
  }

  override fun onDestroy() {
    listenJob?.cancel()
    listenJob = null
    super.onDestroy()
  }

  override fun onClick() {
    super.onClick()
    val chatApp = application as? AegonChatApp ?: return
    if (chatApp.isLocalServerActive) {
      chatApp.appScope.launch {
        chatApp.executeLocalServerControl(LocalServerControlAction.STOP)
      }
      return
    }
    val startAction: () -> Unit = {
      if (LocalServerTilePolicy.shouldStartViaActivity(Build.VERSION.SDK_INT, chatApp.isAppInForeground)) {
        launchToggleActivityForStart(chatApp)
      } else {
        startServerDirectly(chatApp)
      }
    }
    if (LocalServerTilePolicy.shouldRequireUnlock(isLocked = isLocked, isDebugBuild = BuildConfig.DEBUG)) {
      unlockAndRun(startAction)
    } else {
      startAction()
    }
  }

  private fun launchToggleActivityForStart(chatApp: AegonChatApp) {
    if (Build.VERSION.SDK_INT >= 34) {
      val intent = Intent(this, ToggleLocalServerActivity::class.java).apply {
        action = ToggleLocalServerActivity.ACTION_START
        addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
      }
      val pendingIntent = PendingIntent.getActivity(
        this,
        REQ_START_LOCAL_SERVER,
        intent,
        PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
      )
      val launched = runCatching { startActivityAndCollapse(pendingIntent) }.isSuccess
      if (!launched) {
        startServerDirectly(chatApp)
      }
    } else {
      startServerDirectly(chatApp)
    }
  }

  private fun startServerDirectly(chatApp: AegonChatApp) {
    chatApp.appScope.launch {
      val result = chatApp.executeLocalServerControl(LocalServerControlAction.START)
      if (!result.started) {
        runCatching {
          Toast.makeText(applicationContext, result.message, Toast.LENGTH_SHORT).show()
        }
      }
    }
  }

  private fun applyPresentation(presentation: LocalServerTilePresentation) {
    val tile = qsTile ?: return
    tile.label = presentation.label
    tile.subtitle = presentation.subtitle
    tile.state = when (presentation.state) {
      TileVisualState.ACTIVE -> Tile.STATE_ACTIVE
      TileVisualState.INACTIVE -> Tile.STATE_INACTIVE
      TileVisualState.UNAVAILABLE -> Tile.STATE_UNAVAILABLE
    }
    tile.updateTile()
  }

  companion object {
    internal const val REQ_START_LOCAL_SERVER = 201
  }
}
