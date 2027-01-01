package dev.aegon.chat.server

import dev.aegon.chat.settings.LocalServerAccess
import org.junit.Assert.assertEquals
import org.junit.Test

class LocalServerTilePolicyTest {

  @Test
  fun startingIsActiveWithStartingSubtitle() {
    val presentation = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Starting,
      hasInstalledModels = true,
    )
    assertEquals(TileVisualState.ACTIVE, presentation.state)
    assertEquals(LocalServerTilePolicy.LABEL, presentation.label)
    assertEquals("Starting…", presentation.subtitle)
  }

  @Test
  fun runningFormatsSubtitleForEachAccessMode() {
    val loopback = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Running(
        port = 8080,
        activity = ServerActivity.Idle(),
        access = LocalServerAccess.LOOPBACK,
      ),
      hasInstalledModels = true,
    )
    assertEquals(TileVisualState.ACTIVE, loopback.state)
    assertEquals(LocalServerTilePolicy.LABEL, loopback.label)
    assertEquals("127.0.0.1:8080", loopback.subtitle)

    val tailscale = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Running(
        port = 8080,
        activity = ServerActivity.Generating("m", "Demo", "Hexagon NPU", tokens = 4),
        access = LocalServerAccess.TAILSCALE,
      ),
      hasInstalledModels = true,
    )
    assertEquals(TileVisualState.ACTIVE, tailscale.state)
    assertEquals(LocalServerTilePolicy.LABEL, tailscale.label)
    assertEquals("Tailscale · 8080", tailscale.subtitle)

    val lan = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Running(
        port = 9090,
        activity = ServerActivity.Idle(),
        access = LocalServerAccess.LAN,
      ),
      hasInstalledModels = true,
    )
    assertEquals(TileVisualState.ACTIVE, lan.state)
    assertEquals(LocalServerTilePolicy.LABEL, lan.label)
    assertEquals("Network · 9090", lan.subtitle)
  }

  @Test
  fun stoppedAndFailedWithModelsAreInactiveOff() {
    val stopped = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Stopped,
      hasInstalledModels = true,
      hasScanned = true,
    )
    assertEquals(TileVisualState.INACTIVE, stopped.state)
    assertEquals(LocalServerTilePolicy.LABEL, stopped.label)
    assertEquals("Off", stopped.subtitle)

    val failed = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Failed("Port in use"),
      hasInstalledModels = true,
      hasScanned = true,
    )
    assertEquals(TileVisualState.INACTIVE, failed.state)
    assertEquals(LocalServerTilePolicy.LABEL, failed.label)
    assertEquals("Off", failed.subtitle)
  }

  @Test
  fun stoppedAndFailedWithoutModelsAfterScanAreUnavailable() {
    val stopped = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Stopped,
      hasInstalledModels = false,
      hasScanned = true,
    )
    assertEquals(TileVisualState.UNAVAILABLE, stopped.state)
    assertEquals(LocalServerTilePolicy.LABEL, stopped.label)
    assertEquals("No model", stopped.subtitle)

    val failed = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Failed("Failed"),
      hasInstalledModels = false,
      hasScanned = true,
    )
    assertEquals(TileVisualState.UNAVAILABLE, failed.state)
    assertEquals(LocalServerTilePolicy.LABEL, failed.label)
    assertEquals("No model", failed.subtitle)
  }

  @Test
  fun stoppedBeforeInitialScanIsInactiveOff() {
    val presentation = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Stopped,
      hasInstalledModels = false,
      hasScanned = false,
    )
    assertEquals(TileVisualState.INACTIVE, presentation.state)
    assertEquals(LocalServerTilePolicy.LABEL, presentation.label)
    assertEquals("Off", presentation.subtitle)
  }

  @Test
  fun describeUsesCustomLabelWhenProvided() {
    val presentation = LocalServerTilePolicy.describe(
      serverState = LocalServerState.Stopped,
      hasInstalledModels = true,
      hasScanned = true,
      label = "Custom server",
    )
    assertEquals("Custom server", presentation.label)
  }

  @Test
  fun shouldRequireUnlockOnlyWhenLockedInReleaseBuilds() {
    assertEquals(false, LocalServerTilePolicy.shouldRequireUnlock(isLocked = true, isDebugBuild = true))
    assertEquals(true, LocalServerTilePolicy.shouldRequireUnlock(isLocked = true, isDebugBuild = false))
    assertEquals(false, LocalServerTilePolicy.shouldRequireUnlock(isLocked = false, isDebugBuild = false))
    assertEquals(false, LocalServerTilePolicy.shouldRequireUnlock(isLocked = false, isDebugBuild = true))
  }

  @Test
  fun shouldStartViaActivityOnlyOnApi34PlusWhileInBackground() {
    assertEquals(true, LocalServerTilePolicy.shouldStartViaActivity(sdkInt = 34, isAppInForeground = false))
    assertEquals(true, LocalServerTilePolicy.shouldStartViaActivity(sdkInt = 36, isAppInForeground = false))
    assertEquals(false, LocalServerTilePolicy.shouldStartViaActivity(sdkInt = 34, isAppInForeground = true))
    assertEquals(false, LocalServerTilePolicy.shouldStartViaActivity(sdkInt = 33, isAppInForeground = false))
    assertEquals(false, LocalServerTilePolicy.shouldStartViaActivity(sdkInt = 33, isAppInForeground = true))
  }
}
