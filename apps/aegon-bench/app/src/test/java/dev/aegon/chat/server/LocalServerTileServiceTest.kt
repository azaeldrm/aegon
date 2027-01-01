package dev.aegon.chat.server

import android.os.Looper
import android.service.quicksettings.Tile
import androidx.test.core.app.ApplicationProvider
import dev.aegon.chat.AegonChatApp
import dev.aegon.chat.R
import dev.aegon.chat.service.LocalServerService
import dev.aegon.chat.service.LocalServerTileService
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.LocalServerAccess
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowToast
import java.io.File
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = AegonChatApp::class)
class LocalServerTileServiceTest {

  private val createdFiles = mutableListOf<File>()

  @After
  fun tearDown() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    app.localServerController.stop()
    createdFiles.forEach { it.delete() }
    createdFiles.clear()
    ShadowToast.reset()
  }

  private fun freePort(): Int = ServerSocket().use { ss ->
    ss.reuseAddress = true
    ss.bind(InetSocketAddress(InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1)), 0))
    ss.localPort
  }

  private fun installDummyModel(app: AegonChatApp, name: String = "tile-dummy.aegon"): File {
    val file = File(app.modelsDir, name).apply { writeBytes(ByteArray(16)) }
    createdFiles.add(file)
    return file
  }

  private fun waitForCondition(timeoutMs: Long = 5_000L, predicate: () -> Boolean) {
    runBlocking {
      val deadline = System.currentTimeMillis() + timeoutMs
      while (!predicate() && System.currentTimeMillis() < deadline) {
        shadowOf(Looper.getMainLooper()).idle()
        delay(20)
      }
    }
    shadowOf(Looper.getMainLooper()).idle()
  }

  @Test
  fun startListeningUpdatesTileAndStopsUpdatingAfterStopListening() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    val expectedLabel = app.getString(R.string.local_server_tile_label)
    waitForCondition { app.modelManagerState.value.hasScanned }

    val controller = Robolectric.buildService(LocalServerTileService::class.java).create()
    val service = controller.get()
    val tile = service.qsTile
    assertNotNull(tile)

    service.onStartListening()
    shadowOf(Looper.getMainLooper()).idle()
    assertEquals(Tile.STATE_UNAVAILABLE, tile.state)
    assertEquals(expectedLabel, tile.label.toString())
    assertEquals("No model", tile.subtitle.toString())

    installDummyModel(app)
    app.refreshModels(adoptExternal = false)
    waitForCondition { app.modelManagerState.value.installed.isNotEmpty() }
    shadowOf(Looper.getMainLooper()).idle()
    assertEquals(Tile.STATE_INACTIVE, tile.state)
    assertEquals(expectedLabel, tile.label.toString())
    assertEquals("Off", tile.subtitle.toString())

    val port = freePort()
    app.localServerController.start(port, LocalServerAccess.TAILSCALE)
    waitForCondition { app.localServerController.isRunning }
    shadowOf(Looper.getMainLooper()).idle()
    assertEquals(Tile.STATE_ACTIVE, tile.state)
    assertEquals("Tailscale · $port", tile.subtitle.toString())

    app.localServerController.start(port, LocalServerAccess.LAN)
    waitForCondition {
      val running = app.localServerController.state.value as? LocalServerState.Running
      running?.access == LocalServerAccess.LAN
    }
    shadowOf(Looper.getMainLooper()).idle()
    assertEquals(Tile.STATE_ACTIVE, tile.state)
    assertEquals("Network · $port", tile.subtitle.toString())

    app.localServerController.start(port, LocalServerAccess.LOOPBACK)
    waitForCondition {
      val running = app.localServerController.state.value as? LocalServerState.Running
      running?.access == LocalServerAccess.LOOPBACK
    }
    shadowOf(Looper.getMainLooper()).idle()
    assertEquals(Tile.STATE_ACTIVE, tile.state)
    assertEquals("127.0.0.1:$port", tile.subtitle.toString())

    service.onStopListening()
    app.localServerController.stop()
    shadowOf(Looper.getMainLooper()).idle()
    assertEquals(Tile.STATE_ACTIVE, tile.state)
    assertEquals("127.0.0.1:$port", tile.subtitle.toString())
  }

  @Test
  fun onClickStopsImmediatelyWhenServerIsActive() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    val port = freePort()
    app.localServerController.start(port, LocalServerAccess.LOOPBACK)
    waitForCondition { app.localServerController.isRunning }
    val shadowApp = shadowOf(app)
    shadowApp.clearStartedServices()

    val controller = Robolectric.buildService(LocalServerTileService::class.java).create()
    val service = controller.get()
    service.onClick()
    shadowOf(Looper.getMainLooper()).idle()

    assertFalse(app.isLocalServerActive)
    assertEquals(LocalServerState.Stopped, app.localServerController.state.value)
    val stopIntent = shadowApp.nextStartedService
    assertNotNull(stopIntent)
    assertEquals(LocalServerService.ACTION_STOP, stopIntent.action)
    assertNull(shadowApp.nextStartedService)
    shadowOf(Looper.getMainLooper()).idle()
  }

  @Test
  @Config(sdk = [33], application = AegonChatApp::class)
  fun onClickStartsDirectlyOnApi33WhenStopped() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    installDummyModel(app)
    val port = freePort()
    runBlocking {
      app.settingsStore.updateAll(
        AppSettings(
          localServerPort = port,
          localServerAccess = LocalServerAccess.LOOPBACK,
        ),
      )
    }
    app.refreshModels(adoptExternal = false)
    waitForCondition { app.modelManagerState.value.hasScanned && app.modelManagerState.value.installed.isNotEmpty() }
    val shadowApp = shadowOf(app)
    shadowApp.clearStartedServices()

    val controller = Robolectric.buildService(LocalServerTileService::class.java).create()
    val service = controller.get()
    service.onClick()
    waitForCondition { app.isLocalServerActive }

    val startIntent = shadowApp.nextStartedService
    assertNotNull(startIntent)
    assertEquals(LocalServerService.ACTION_START, startIntent.action)
    assertEquals(port, startIntent.getIntExtra(LocalServerService.EXTRA_PORT, -1))
    assertTrue(app.isLocalServerActive)
  }

  @Test
  fun onClickOnApi35HandlesStoppedStartWithoutCrashing() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    installDummyModel(app)
    val port = freePort()
    runBlocking {
      app.settingsStore.updateAll(
        AppSettings(
          localServerPort = port,
          localServerAccess = LocalServerAccess.LOOPBACK,
        ),
      )
    }
    app.refreshModels(adoptExternal = false)
    waitForCondition { app.modelManagerState.value.hasScanned && app.modelManagerState.value.installed.isNotEmpty() }
    val shadowApp = shadowOf(app)
    shadowApp.clearStartedServices()

    val controller = Robolectric.buildService(LocalServerTileService::class.java).create()
    val service = controller.get()
    shadowOf(service).setLocked(true)
    service.onClick()
    waitForCondition { app.isLocalServerActive }

    val startIntent = shadowApp.nextStartedService
    assertNotNull(startIntent)
    assertEquals(LocalServerService.ACTION_START, startIntent.action)
    assertEquals(port, startIntent.getIntExtra(LocalServerService.EXTRA_PORT, -1))
  }
}
