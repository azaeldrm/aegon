package dev.aegon.chat.server

import dev.aegon.chat.BuildConfig
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.LocalServerAccess

enum class LocalServerControlAction {
  TOGGLE,
  START,
  STOP,
}

data class LocalServerToggleResult(
  val action: LocalServerControlAction,
  val started: Boolean,
  val stopped: Boolean,
  val message: String,
  val errorMessage: String? = null,
)

internal object LocalServerToggle {
  const val ACTION_TOGGLE = "${BuildConfig.APPLICATION_ID}.action.TOGGLE_LOCAL_SERVER"
  const val ACTION_START = "${BuildConfig.APPLICATION_ID}.action.START_LOCAL_SERVER"
  const val ACTION_STOP = "${BuildConfig.APPLICATION_ID}.action.STOP_LOCAL_SERVER"

  const val NO_MODELS_MESSAGE = "Install a model in Aegon Bench first"
  const val ALREADY_RUNNING_MESSAGE = "Aegon server already running"
  const val ALREADY_STOPPED_MESSAGE = "Aegon server already stopped"
  const val STOPPED_MESSAGE = "Aegon server off"
  const val MISSING_TOKEN_MESSAGE = "Could not create an API key for network access."

  fun resolveAction(intentAction: String?): LocalServerControlAction = when (intentAction) {
    ACTION_START -> LocalServerControlAction.START
    ACTION_STOP -> LocalServerControlAction.STOP
    ACTION_TOGGLE, null -> LocalServerControlAction.TOGGLE
    else -> LocalServerControlAction.TOGGLE
  }

  fun startedMessage(port: Int, access: LocalServerAccess): String = when (access) {
    LocalServerAccess.TAILSCALE -> "Aegon server on · Tailscale · $port"
    LocalServerAccess.LAN -> "Aegon server on · Network · $port"
    LocalServerAccess.LOOPBACK -> "Aegon server on · 127.0.0.1:$port"
  }

  suspend fun execute(
    action: LocalServerControlAction,
    isRunningOrStarting: () -> Boolean,
    hasInstalledModels: () -> Boolean,
    readSettings: () -> AppSettings,
    ensureToken: suspend () -> String,
    startServer: (port: Int, access: LocalServerAccess) -> String?,
    stopServer: () -> Unit,
  ): LocalServerToggleResult = when (action) {
    LocalServerControlAction.STOP -> {
      if (!isRunningOrStarting()) {
        LocalServerToggleResult(
          action = action,
          started = false,
          stopped = false,
          message = ALREADY_STOPPED_MESSAGE,
        )
      } else {
        stopServer()
        LocalServerToggleResult(
          action = action,
          started = false,
          stopped = true,
          message = STOPPED_MESSAGE,
        )
      }
    }

    LocalServerControlAction.START -> {
      if (isRunningOrStarting()) {
        LocalServerToggleResult(
          action = action,
          started = false,
          stopped = false,
          message = ALREADY_RUNNING_MESSAGE,
        )
      } else {
        start(
          action = action,
          hasInstalledModels = hasInstalledModels,
          readSettings = readSettings,
          ensureToken = ensureToken,
          startServer = startServer,
        )
      }
    }

    LocalServerControlAction.TOGGLE -> {
      if (isRunningOrStarting()) {
        stopServer()
        LocalServerToggleResult(
          action = action,
          started = false,
          stopped = true,
          message = STOPPED_MESSAGE,
        )
      } else {
        start(
          action = action,
          hasInstalledModels = hasInstalledModels,
          readSettings = readSettings,
          ensureToken = ensureToken,
          startServer = startServer,
        )
      }
    }
  }

  private suspend fun start(
    action: LocalServerControlAction,
    hasInstalledModels: () -> Boolean,
    readSettings: () -> AppSettings,
    ensureToken: suspend () -> String,
    startServer: (port: Int, access: LocalServerAccess) -> String?,
  ): LocalServerToggleResult {
    if (!hasInstalledModels()) {
      return LocalServerToggleResult(
        action = action,
        started = false,
        stopped = false,
        message = NO_MODELS_MESSAGE,
      )
    }

    val settings = readSettings()
    val port = settings.localServerPort
      .takeIf { it in AppSettings.MIN_LOCAL_SERVER_PORT..AppSettings.MAX_LOCAL_SERVER_PORT }
      ?: AppSettings.DEFAULT_LOCAL_SERVER_PORT
    val access = settings.localServerAccess

    if (access != LocalServerAccess.LOOPBACK) {
      val token = ensureToken()
      if (token.isBlank()) {
        return LocalServerToggleResult(
          action = action,
          started = false,
          stopped = false,
          message = MISSING_TOKEN_MESSAGE,
          errorMessage = MISSING_TOKEN_MESSAGE,
        )
      }
    }

    val startError = startServer(port, access)
    if (startError != null) {
      return LocalServerToggleResult(
        action = action,
        started = false,
        stopped = false,
        message = startError,
        errorMessage = startError,
      )
    }

    return LocalServerToggleResult(
      action = action,
      started = true,
      stopped = false,
      message = startedMessage(port, access),
    )
  }
}
