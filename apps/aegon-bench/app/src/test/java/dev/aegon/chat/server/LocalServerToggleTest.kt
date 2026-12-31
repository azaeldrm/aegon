package dev.aegon.chat.server

import android.content.Intent
import android.os.Looper
import androidx.test.core.app.ApplicationProvider
import dev.aegon.chat.AegonChatApp
import dev.aegon.chat.ToggleLocalServerActivity
import dev.aegon.chat.service.LocalServerService
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.LocalServerAccess
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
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
class LocalServerToggleTest {

  private val createdFiles = mutableListOf<File>()

  @After
  fun tearDown() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    app.serverStartPromotionTimeoutMs = 1_500L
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

  private fun installDummyModel(app: AegonChatApp, name: String = "dummy-q4.aegon"): File {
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

  private fun launchToggleActivity(intent: Intent): ToggleLocalServerActivity {
    val activity = Robolectric.buildActivity(ToggleLocalServerActivity::class.java, intent)
      .create()
      .get()
    waitForCondition { activity.isFinishing }
    return activity
  }

  @Test
  fun resolveActionMapsKnownActionsAndDefaultsToToggle() {
    assertEquals(LocalServerControlAction.TOGGLE, LocalServerToggle.resolveAction(LocalServerToggle.ACTION_TOGGLE))
    assertEquals(LocalServerControlAction.START, LocalServerToggle.resolveAction(LocalServerToggle.ACTION_START))
    assertEquals(LocalServerControlAction.STOP, LocalServerToggle.resolveAction(LocalServerToggle.ACTION_STOP))
    assertEquals(LocalServerControlAction.TOGGLE, LocalServerToggle.resolveAction(null))
    assertEquals(LocalServerControlAction.TOGGLE, LocalServerToggle.resolveAction("com.example.UNKNOWN"))
  }

  @Test
  fun toggleStartsForAllAccessModesAndStopsWhenRunning() = runBlocking {
    val loopbackEvents = mutableListOf<String>()
    val loopbackResult = LocalServerToggle.execute(
      action = LocalServerControlAction.TOGGLE,
      isRunningOrStarting = { false },
      hasInstalledModels = { true },
      readSettings = { AppSettings(localServerPort = 8081, localServerAccess = LocalServerAccess.LOOPBACK) },
      ensureToken = {
        loopbackEvents.add("ensureToken")
        "aegon_unused"
      },
      startServer = { port, access ->
        loopbackEvents.add("start:$port:$access")
        null
      },
      stopServer = { loopbackEvents.add("stop") },
    )
    assertTrue(loopbackResult.started)
    assertFalse(loopbackResult.stopped)
    assertNull(loopbackResult.errorMessage)
    assertEquals("Aegon server on · 127.0.0.1:8081", loopbackResult.message)
    assertEquals(listOf("start:8081:LOOPBACK"), loopbackEvents)

    val tailscaleEvents = mutableListOf<String>()
    val tailscaleResult = LocalServerToggle.execute(
      action = LocalServerControlAction.TOGGLE,
      isRunningOrStarting = { false },
      hasInstalledModels = { true },
      readSettings = { AppSettings(localServerPort = 8082, localServerAccess = LocalServerAccess.TAILSCALE) },
      ensureToken = {
        tailscaleEvents.add("ensureToken")
        "aegon_ts"
      },
      startServer = { port, access ->
        tailscaleEvents.add("start:$port:$access")
        null
      },
      stopServer = { tailscaleEvents.add("stop") },
    )
    assertTrue(tailscaleResult.started)
    assertEquals("Aegon server on · Tailscale · 8082", tailscaleResult.message)
    assertEquals(listOf("ensureToken", "start:8082:TAILSCALE"), tailscaleEvents)

    val lanEvents = mutableListOf<String>()
    val lanResult = LocalServerToggle.execute(
      action = LocalServerControlAction.TOGGLE,
      isRunningOrStarting = { false },
      hasInstalledModels = { true },
      readSettings = { AppSettings(localServerPort = 9090, localServerAccess = LocalServerAccess.LAN) },
      ensureToken = {
        lanEvents.add("ensureToken")
        "aegon_lan"
      },
      startServer = { port, access ->
        lanEvents.add("start:$port:$access")
        null
      },
      stopServer = { lanEvents.add("stop") },
    )
    assertTrue(lanResult.started)
    assertEquals("Aegon server on · Network · 9090", lanResult.message)
    assertEquals(listOf("ensureToken", "start:9090:LAN"), lanEvents)

    var stopCount = 0
    val stopResult = LocalServerToggle.execute(
      action = LocalServerControlAction.TOGGLE,
      isRunningOrStarting = { true },
      hasInstalledModels = { true },
      readSettings = { AppSettings() },
      ensureToken = { error("must not ensure token on stop") },
      startServer = { _, _ -> error("must not start on stop") },
      stopServer = { stopCount += 1 },
    )
    assertFalse(stopResult.started)
    assertTrue(stopResult.stopped)
    assertEquals(LocalServerToggle.STOPPED_MESSAGE, stopResult.message)
    assertEquals(1, stopCount)
  }

  @Test
  fun startHandlesIdempotencyMissingModelsTokenErrorsAndStartErrors() = runBlocking {
    var startCalls = 0
    val alreadyRunning = LocalServerToggle.execute(
      action = LocalServerControlAction.START,
      isRunningOrStarting = { true },
      hasInstalledModels = { true },
      readSettings = { AppSettings() },
      ensureToken = { error("must not ensure token when already running") },
      startServer = { _, _ ->
        startCalls += 1
        null
      },
      stopServer = { error("must not stop on start") },
    )
    assertFalse(alreadyRunning.started)
    assertFalse(alreadyRunning.stopped)
    assertEquals(LocalServerToggle.ALREADY_RUNNING_MESSAGE, alreadyRunning.message)
    assertEquals(0, startCalls)

    var tokenCalls = 0
    val noModels = LocalServerToggle.execute(
      action = LocalServerControlAction.START,
      isRunningOrStarting = { false },
      hasInstalledModels = { false },
      readSettings = { AppSettings(localServerAccess = LocalServerAccess.LAN) },
      ensureToken = {
        tokenCalls += 1
        "aegon_x"
      },
      startServer = { _, _ ->
        startCalls += 1
        null
      },
      stopServer = {},
    )
    assertFalse(noModels.started)
    assertFalse(noModels.stopped)
    assertEquals(LocalServerToggle.NO_MODELS_MESSAGE, noModels.message)
    assertEquals(0, tokenCalls)
    assertEquals(0, startCalls)

    val blankToken = LocalServerToggle.execute(
      action = LocalServerControlAction.START,
      isRunningOrStarting = { false },
      hasInstalledModels = { true },
      readSettings = { AppSettings(localServerAccess = LocalServerAccess.TAILSCALE) },
      ensureToken = { "   " },
      startServer = { _, _ ->
        startCalls += 1
        null
      },
      stopServer = {},
    )
    assertFalse(blankToken.started)
    assertFalse(blankToken.stopped)
    assertEquals(LocalServerToggle.MISSING_TOKEN_MESSAGE, blankToken.message)
    assertEquals(LocalServerToggle.MISSING_TOKEN_MESSAGE, blankToken.errorMessage)
    assertEquals(0, startCalls)

    val failedStart = LocalServerToggle.execute(
      action = LocalServerControlAction.START,
      isRunningOrStarting = { false },
      hasInstalledModels = { true },
      readSettings = { AppSettings(localServerPort = 80, localServerAccess = LocalServerAccess.LOOPBACK) },
      ensureToken = { error("loopback must not ensure token") },
      startServer = { port, _ ->
        assertEquals(AppSettings.DEFAULT_LOCAL_SERVER_PORT, port)
        "Could not start"
      },
      stopServer = {},
    )
    assertFalse(failedStart.started)
    assertFalse(failedStart.stopped)
    assertEquals("Could not start", failedStart.message)
    assertEquals("Could not start", failedStart.errorMessage)
  }

  @Test
  fun stopIsIdempotentWhenStoppedAndStopsWhenRunning() = runBlocking {
    var stopCalls = 0
    val alreadyStopped = LocalServerToggle.execute(
      action = LocalServerControlAction.STOP,
      isRunningOrStarting = { false },
      hasInstalledModels = { true },
      readSettings = { AppSettings() },
      ensureToken = { "" },
      startServer = { _, _ -> null },
      stopServer = { stopCalls += 1 },
    )
    assertFalse(alreadyStopped.started)
    assertFalse(alreadyStopped.stopped)
    assertEquals(LocalServerToggle.ALREADY_STOPPED_MESSAGE, alreadyStopped.message)
    assertEquals(0, stopCalls)

    val stopped = LocalServerToggle.execute(
      action = LocalServerControlAction.STOP,
      isRunningOrStarting = { true },
      hasInstalledModels = { true },
      readSettings = { AppSettings() },
      ensureToken = { "" },
      startServer = { _, _ -> null },
      stopServer = { stopCalls += 1 },
    )
    assertFalse(stopped.started)
    assertTrue(stopped.stopped)
    assertEquals(LocalServerToggle.STOPPED_MESSAGE, stopped.message)
    assertEquals(1, stopCalls)
  }

  @Test
  fun activityIgnoresRogueExtrasAndUsesPersistedSettingsWithGeneratedToken() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    app.serverStartPromotionTimeoutMs = 0L
    installDummyModel(app)
    runBlocking {
      app.settingsStore.updateAll(
        AppSettings(
          localServerPort = 8123,
          localServerAccess = LocalServerAccess.TAILSCALE,
          localServerToken = "",
        ),
      )
    }
    app.refreshModels(adoptExternal = false)
    waitForCondition { app.modelManagerState.value.hasScanned && app.modelManagerState.value.installed.isNotEmpty() }
    val shadowApp = shadowOf(app)
    shadowApp.clearStartedServices()

    val intent = Intent(app, ToggleLocalServerActivity::class.java).apply {
      action = ToggleLocalServerActivity.ACTION_START
      putExtra("extra_port", 9999)
      putExtra("port", 9998)
      putExtra("extra_access", LocalServerAccess.LAN.name)
      putExtra("access", LocalServerAccess.LOOPBACK.name)
      putExtra("token", "rogue-token")
      putExtra("api_key", "rogue-api-key")
    }

    val activity = launchToggleActivity(intent)
    assertTrue(activity.isFinishing)

    val startedIntent = shadowApp.nextStartedService
    assertNotNull(startedIntent)
    assertEquals(LocalServerService.ACTION_START, startedIntent.action)
    assertEquals(8123, startedIntent.getIntExtra(LocalServerService.EXTRA_PORT, -1))
    assertEquals(LocalServerAccess.TAILSCALE.name, startedIntent.getStringExtra(LocalServerService.EXTRA_ACCESS))

    val persistedToken = runBlocking { app.settingsStore.settings.first().localServerToken }
    assertTrue(persistedToken.isNotBlank())
    assertNotEquals("rogue-token", persistedToken)
    assertNotEquals("rogue-api-key", persistedToken)
    assertEquals("Aegon server on · Tailscale · 8123", ShadowToast.getTextOfLatestToast())
  }

  @Test
  fun activityColdStartAwaitsDataStoreAndModelScanWithoutModelsShowsToast() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    app.serverStartPromotionTimeoutMs = 0L
    val shadowApp = shadowOf(app)
    shadowApp.clearStartedServices()

    val activity = launchToggleActivity(
      Intent(app, ToggleLocalServerActivity::class.java).setAction(ToggleLocalServerActivity.ACTION_TOGGLE),
    )

    assertTrue(activity.isFinishing)
    assertTrue(app.modelManagerState.value.hasScanned)
    assertNull(shadowApp.nextStartedService)
    assertEquals(LocalServerToggle.NO_MODELS_MESSAGE, ShadowToast.getTextOfLatestToast())
  }

  @Test
  fun activitySupportsStartStopToggleAndNullActions() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    app.serverStartPromotionTimeoutMs = 0L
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

    val nullActionActivity = launchToggleActivity(Intent(app, ToggleLocalServerActivity::class.java))
    assertTrue(nullActionActivity.isFinishing)
    val nullStartIntent = shadowApp.nextStartedService
    assertNotNull(nullStartIntent)
    assertEquals(LocalServerService.ACTION_START, nullStartIntent.action)
    assertEquals(port, nullStartIntent.getIntExtra(LocalServerService.EXTRA_PORT, -1))
    assertEquals("Aegon server on · 127.0.0.1:$port", ShadowToast.getTextOfLatestToast())

    app.localServerController.start(port, LocalServerAccess.LOOPBACK)
    waitForCondition { app.localServerController.isRunning }
    shadowApp.clearStartedServices()

    val alreadyRunningActivity = launchToggleActivity(
      Intent(app, ToggleLocalServerActivity::class.java).setAction(ToggleLocalServerActivity.ACTION_START),
    )
    assertTrue(alreadyRunningActivity.isFinishing)
    assertNull(shadowApp.nextStartedService)
    assertEquals(LocalServerToggle.ALREADY_RUNNING_MESSAGE, ShadowToast.getTextOfLatestToast())
    assertTrue(app.localServerController.isRunning)

    val stopActivity = launchToggleActivity(
      Intent(app, ToggleLocalServerActivity::class.java).setAction(ToggleLocalServerActivity.ACTION_STOP),
    )
    assertTrue(stopActivity.isFinishing)
    val stopIntent = shadowApp.nextStartedService
    assertNotNull(stopIntent)
    assertEquals(LocalServerService.ACTION_STOP, stopIntent.action)
    assertEquals(LocalServerState.Stopped, app.localServerController.state.value)
    assertEquals(LocalServerToggle.STOPPED_MESSAGE, ShadowToast.getTextOfLatestToast())

    shadowApp.clearStartedServices()
    val alreadyStoppedActivity = launchToggleActivity(
      Intent(app, ToggleLocalServerActivity::class.java).setAction(ToggleLocalServerActivity.ACTION_STOP),
    )
    assertTrue(alreadyStoppedActivity.isFinishing)
    assertNull(shadowApp.nextStartedService)
    assertEquals(LocalServerToggle.ALREADY_STOPPED_MESSAGE, ShadowToast.getTextOfLatestToast())
  }

  @Test
  fun activityOnNewIntentQueuesSecondActionBeforeFinish() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    app.serverStartPromotionTimeoutMs = 0L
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

    val controller = Robolectric.buildActivity(
      ToggleLocalServerActivity::class.java,
      Intent(app, ToggleLocalServerActivity::class.java).setAction(ToggleLocalServerActivity.ACTION_START),
    )
    val activity = controller.create().get()
    controller.newIntent(
      Intent(app, ToggleLocalServerActivity::class.java).setAction(ToggleLocalServerActivity.ACTION_STOP),
    )
    waitForCondition { activity.isFinishing }

    val firstIntent = shadowApp.nextStartedService
    assertNotNull(firstIntent)
    assertEquals(LocalServerService.ACTION_START, firstIntent.action)
    assertEquals(port, firstIntent.getIntExtra(LocalServerService.EXTRA_PORT, -1))
    val secondIntent = shadowApp.nextStartedService
    assertNotNull(secondIntent)
    assertEquals(LocalServerService.ACTION_STOP, secondIntent.action)
    assertNull(shadowApp.nextStartedService)
    assertFalse(app.isLocalServerActive)
    assertEquals(LocalServerToggle.STOPPED_MESSAGE, ShadowToast.getTextOfLatestToast())
  }

  @Test
  fun activitySurfacesPromotionFailureWhenServiceFailsBeforeTimeout() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    app.serverStartPromotionTimeoutMs = 1_500L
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

    val activity = Robolectric.buildActivity(
      ToggleLocalServerActivity::class.java,
      Intent(app, ToggleLocalServerActivity::class.java).setAction(ToggleLocalServerActivity.ACTION_START),
    ).create().get()

    waitForCondition { app.isLocalServerActive }
    app.localServerController.markFailed(LocalServerService.START_NOT_ALLOWED_MESSAGE)
    waitForCondition { activity.isFinishing }

    assertEquals(LocalServerService.START_NOT_ALLOWED_MESSAGE, ShadowToast.getTextOfLatestToast())
    assertFalse(app.isLocalServerActive)
  }

  @Test
  fun serverStartPendingBlocksDuplicateStartAndStopFastPathWorks() {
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

    val idleStop = runBlocking { app.executeLocalServerControl(LocalServerControlAction.STOP) }
    assertFalse(idleStop.started)
    assertFalse(idleStop.stopped)
    assertEquals(LocalServerToggle.ALREADY_STOPPED_MESSAGE, idleStop.message)

    val firstStart = runBlocking { app.executeLocalServerControl(LocalServerControlAction.START) }
    assertTrue(firstStart.started)
    assertEquals(LocalServerState.Stopped, app.localServerController.state.value)
    assertTrue(app.isLocalServerActive)

    val secondStart = runBlocking { app.executeLocalServerControl(LocalServerControlAction.START) }
    assertFalse(secondStart.started)
    assertEquals(LocalServerToggle.ALREADY_RUNNING_MESSAGE, secondStart.message)

    val stopPending = runBlocking { app.executeLocalServerControl(LocalServerControlAction.STOP) }
    assertFalse(stopPending.started)
    assertTrue(stopPending.stopped)
    assertEquals(LocalServerToggle.STOPPED_MESSAGE, stopPending.message)
    assertFalse(app.isLocalServerActive)

    val startIntent = shadowApp.nextStartedService
    assertNotNull(startIntent)
    assertEquals(LocalServerService.ACTION_START, startIntent.action)
    val stopIntent = shadowApp.nextStartedService
    assertNotNull(stopIntent)
    assertEquals(LocalServerService.ACTION_STOP, stopIntent.action)
    assertNull(shadowApp.nextStartedService)
  }
}
