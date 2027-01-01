package dev.aegon.chat.server

import dev.aegon.chat.settings.LocalServerAccess

internal enum class TileVisualState {
  ACTIVE,
  INACTIVE,
  UNAVAILABLE,
}

internal data class LocalServerTilePresentation(
  val state: TileVisualState,
  val label: String,
  val subtitle: String,
)

internal object LocalServerTilePolicy {
  const val LABEL = "Aegon server"

  fun shouldRequireUnlock(isLocked: Boolean, isDebugBuild: Boolean): Boolean =
    isLocked && !isDebugBuild

  fun shouldStartViaActivity(sdkInt: Int, isAppInForeground: Boolean): Boolean =
    sdkInt >= 34 && !isAppInForeground

  fun describe(
    serverState: LocalServerState,
    hasInstalledModels: Boolean,
    hasScanned: Boolean = true,
    label: String = LABEL,
  ): LocalServerTilePresentation = when (serverState) {
    LocalServerState.Starting -> LocalServerTilePresentation(
      state = TileVisualState.ACTIVE,
      label = label,
      subtitle = "Starting…",
    )

    is LocalServerState.Running -> {
      val subtitle = when (serverState.access) {
        LocalServerAccess.TAILSCALE -> "Tailscale · ${serverState.port}"
        LocalServerAccess.LAN -> "Network · ${serverState.port}"
        LocalServerAccess.LOOPBACK -> "127.0.0.1:${serverState.port}"
      }
      LocalServerTilePresentation(
        state = TileVisualState.ACTIVE,
        label = label,
        subtitle = subtitle,
      )
    }

    LocalServerState.Stopped,
    is LocalServerState.Failed,
    -> {
      if (hasInstalledModels || !hasScanned) {
        LocalServerTilePresentation(
          state = TileVisualState.INACTIVE,
          label = label,
          subtitle = "Off",
        )
      } else {
        LocalServerTilePresentation(
          state = TileVisualState.UNAVAILABLE,
          label = label,
          subtitle = "No model",
        )
      }
    }
  }
}
