package dev.aegon.chat.server

import android.app.Notification
import android.app.NotificationManager
import android.content.Context
import android.content.Intent
import android.os.PowerManager
import androidx.test.core.app.ApplicationProvider
import dev.aegon.chat.AegonChatApp
import dev.aegon.chat.service.LocalServerService
import dev.aegon.chat.settings.LocalServerAccess
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowPowerManager
import java.io.File
import java.io.OutputStreamWriter
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = AegonChatApp::class)
class LocalServerServiceTest {

  private fun freePort(): Int = ServerSocket().use { ss ->
    ss.reuseAddress = true
    ss.bind(InetSocketAddress(InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1)), 0))
    ss.localPort
  }

  @After
  fun tearDown() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    app.localServerController.stop()
    ShadowPowerManager.reset()
  }

  @Test
  fun startCommandPromotesToForegroundWithStopActionAndIdleHasNoWakeLock() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    val port = freePort()
    val startIntent = Intent(app, LocalServerService::class.java).apply {
      action = LocalServerService.ACTION_START
      putExtra(LocalServerService.EXTRA_PORT, port)
    }

    val controller = Robolectric.buildService(LocalServerService::class.java, startIntent).create()
    val service = controller.get()
    val result = service.onStartCommand(startIntent, 0, 1)

    assertEquals(android.app.Service.START_NOT_STICKY, result)
    val shadowService = shadowOf(service)
    val fgNotification = shadowService.lastForegroundNotification
    assertNotNull("Service must call startForeground immediately", fgNotification)
    assertEquals(LocalServerService.NOTIFICATION_ID, shadowService.lastForegroundNotificationId)
    assertEquals(
      LocalServerNotificationPolicy.TITLE,
      fgNotification.extras.getCharSequence(Notification.EXTRA_TITLE)?.toString(),
    )
    assertTrue("Notification must be ongoing", (fgNotification.flags and Notification.FLAG_ONGOING_EVENT) != 0)
    assertTrue(
      "Notification must have a Stop action",
      fgNotification.actions.orEmpty().any { it.title?.toString() == "Stop" },
    )

    runBlocking {
      val deadline = System.currentTimeMillis() + 3_000L
      while (!app.localServerController.isRunning && System.currentTimeMillis() < deadline) {
        shadowOf(android.os.Looper.getMainLooper()).idle()
        delay(20)
      }
    }
    shadowOf(android.os.Looper.getMainLooper()).idle()
    assertTrue("Server should reach Running state", app.localServerController.isRunning)

    val latestWakeLock = ShadowPowerManager.getLatestWakeLock()
    assertTrue("Wake lock must not be held while idle", latestWakeLock == null || !latestWakeLock.isHeld)

    val nm = app.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
    val channel = nm.getNotificationChannel(LocalServerService.CHANNEL_ID)
    assertNotNull(channel)
    assertEquals(NotificationManager.IMPORTANCE_LOW, channel.importance)

    val stopIntent = Intent(app, LocalServerService::class.java).setAction(LocalServerService.ACTION_STOP)
    service.onStartCommand(stopIntent, 0, 2)
    shadowOf(android.os.Looper.getMainLooper()).idle()

    assertEquals(LocalServerState.Stopped, app.localServerController.state.value)
    assertTrue("Service should stop itself on Stop action", shadowService.isStoppedBySelf)
    assertTrue("Foreground notification should be removed", shadowService.isForegroundStopped)
  }

  @Test
  @Config(sdk = [33], application = AegonChatApp::class)
  fun startForegroundWorksOnApi33WithoutSpecialUseConstant() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    val port = freePort()
    val startIntent = Intent(app, LocalServerService::class.java).apply {
      action = LocalServerService.ACTION_START
      putExtra(LocalServerService.EXTRA_PORT, port)
    }

    val service = Robolectric.buildService(LocalServerService::class.java, startIntent).create().get()
    service.onStartCommand(startIntent, 0, 1)

    val shadowService = shadowOf(service)
    assertNotNull(shadowService.lastForegroundNotification)

    val stopIntent = Intent(app, LocalServerService::class.java).setAction(LocalServerService.ACTION_STOP)
    service.onStartCommand(stopIntent, 0, 2)
    assertEquals(LocalServerState.Stopped, app.localServerController.state.value)
  }

  @Test
  fun wakeLockHeldOnlyWhileBusyAndReleasedOnIdleAndDestroy() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    val port = freePort()
    val startIntent = Intent(app, LocalServerService::class.java).apply {
      action = LocalServerService.ACTION_START
      putExtra(LocalServerService.EXTRA_PORT, port)
    }

    val controller = Robolectric.buildService(LocalServerService::class.java, startIntent).create()
    val service = controller.get()
    service.onStartCommand(startIntent, 0, 1)

    runBlocking {
      val deadline = System.currentTimeMillis() + 3_000L
      while (!app.localServerController.isRunning && System.currentTimeMillis() < deadline) {
        shadowOf(android.os.Looper.getMainLooper()).idle()
        delay(20)
      }
    }
    shadowOf(android.os.Looper.getMainLooper()).idle()

    val pm = app.getSystemService(Context.POWER_SERVICE) as PowerManager
    assertNotNull(pm)
    assertTrue(ShadowPowerManager.getLatestWakeLock()?.isHeld != true)

    val dummyModel = File(app.modelsDir, "dummy-q4.aegon").apply { writeBytes(ByteArray(16)) }
    try {
      app.refreshModels(adoptExternal = false)
      runBlocking {
        val scanDeadline = System.currentTimeMillis() + 3_000L
        while (app.modelManagerState.value.installed.isEmpty() && System.currentTimeMillis() < scanDeadline) {
          shadowOf(android.os.Looper.getMainLooper()).idle()
          delay(20)
        }
        val gateEntered = CompletableDeferred<Unit>()
        val gateRelease = CompletableDeferred<Unit>()
        val chatHolder = launch(Dispatchers.IO) {
          app.engineGate.withEngine(EngineOwner.CHAT) {
            gateEntered.complete(Unit)
            gateRelease.await()
          }
        }
        gateEntered.await()

        val clientSocket = Socket("127.0.0.1", port)
        try {
          val body = """{"model":"dummy-q4","messages":[{"role":"user","content":"hi"}]}"""
          val req = "POST /v1/chat/completions HTTP/1.1\r\n" +
            "Host: 127.0.0.1:$port\r\n" +
            "Content-Type: application/json\r\n" +
            "Content-Length: ${body.toByteArray().size}\r\n" +
            "Connection: close\r\n\r\n$body"
          val writer = OutputStreamWriter(clientSocket.getOutputStream(), Charsets.UTF_8)
          writer.write(req)
          writer.flush()

          val deadline = System.currentTimeMillis() + 3_000L
          while (
            ((app.localServerController.state.value as? LocalServerState.Running)?.activity?.waiting ?: 0) == 0 &&
            System.currentTimeMillis() < deadline
          ) {
            shadowOf(android.os.Looper.getMainLooper()).idle()
            delay(20)
          }
          shadowOf(android.os.Looper.getMainLooper()).idle()
          assertEquals(
            1,
            (app.localServerController.state.value as LocalServerState.Running).activity.waiting,
          )
          assertTrue(
            "Partial wake lock must be held while a request is waiting",
            ShadowPowerManager.getLatestWakeLock()?.isHeld == true,
          )
        } finally {
          runCatching { clientSocket.close() }
        }

        val idleDeadline = System.currentTimeMillis() + 3_000L
        while (
          ((app.localServerController.state.value as? LocalServerState.Running)?.activity?.waiting ?: 1) > 0 &&
          System.currentTimeMillis() < idleDeadline
        ) {
          shadowOf(android.os.Looper.getMainLooper()).idle()
          delay(20)
        }
        shadowOf(android.os.Looper.getMainLooper()).idle()
        assertFalse(
          "Wake lock must be released once the server returns to Idle",
          ShadowPowerManager.getLatestWakeLock()?.isHeld == true,
        )

        gateRelease.complete(Unit)
        chatHolder.join()
      }
    } finally {
      dummyModel.delete()
    }

    controller.destroy()
    assertEquals(LocalServerState.Stopped, app.localServerController.state.value)
    assertFalse(ShadowPowerManager.getLatestWakeLock()?.isHeld == true)
  }

  @Test
  fun startCommandHonorsExtraAccessMode() {
    val app = ApplicationProvider.getApplicationContext<AegonChatApp>()
    val port = freePort()
    val startIntent = Intent(app, LocalServerService::class.java).apply {
      action = LocalServerService.ACTION_START
      putExtra(LocalServerService.EXTRA_PORT, port)
      putExtra(LocalServerService.EXTRA_ACCESS, LocalServerAccess.TAILSCALE.name)
    }

    val controller = Robolectric.buildService(LocalServerService::class.java, startIntent).create()
    val service = controller.get()
    service.onStartCommand(startIntent, 0, 1)

    runBlocking {
      val deadline = System.currentTimeMillis() + 3_000L
      while (!app.localServerController.isRunning && System.currentTimeMillis() < deadline) {
        shadowOf(android.os.Looper.getMainLooper()).idle()
        delay(20)
      }
    }
    shadowOf(android.os.Looper.getMainLooper()).idle()

    val running = app.localServerController.state.value as LocalServerState.Running
    assertEquals(LocalServerAccess.TAILSCALE, running.access)
    assertEquals(port, running.port)

    val stopIntent = Intent(app, LocalServerService::class.java).setAction(LocalServerService.ACTION_STOP)
    service.onStartCommand(stopIntent, 0, 2)
    shadowOf(android.os.Looper.getMainLooper()).idle()
    assertEquals(LocalServerState.Stopped, app.localServerController.state.value)
  }
}
