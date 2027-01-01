package dev.aegon.chat.service

import android.app.ForegroundServiceStartNotAllowedException
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import dev.aegon.chat.AegonChatApp
import dev.aegon.chat.BuildConfig
import dev.aegon.chat.MainActivity
import dev.aegon.chat.R
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.ModelNaming
import dev.aegon.chat.models.shortLabel
import dev.aegon.chat.server.LocalServerNotificationPolicy
import dev.aegon.chat.server.LocalServerState
import dev.aegon.chat.server.NetworkAddresses
import dev.aegon.chat.server.ReachableAddress
import dev.aegon.chat.settings.LocalServerAccess
import dev.aegon.chat.ui.AppTab
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.launch

class LocalServerService : Service() {
  private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
  private var observerJob: Job? = null
  private var pendingNotifJob: Job? = null
  private var wakeLock: PowerManager.WakeLock? = null
  private var activePort: Int = 0
  private var activeAccess: LocalServerAccess = LocalServerAccess.LOOPBACK
  private var lastNotifText: String? = null
  private var pendingNotifText: String? = null
  private var lastNotifAtMs: Long = 0L
  private var stoppedByUserOrState: Boolean = false

  private val chatApp: AegonChatApp
    get() = application as AegonChatApp

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onCreate() {
    super.onCreate()
    ensureNotificationChannel()
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    when (intent?.action) {
      ACTION_STOP -> {
        stopServerAndService(startId)
        return START_NOT_STICKY
      }

      ACTION_START -> {
        val port = intent.getIntExtra(EXTRA_PORT, chatApp.settings.value.localServerPort)
        val rawAccess = intent.getStringExtra(EXTRA_ACCESS)
        val access = LocalServerAccess.entries
          .firstOrNull { it.name.equals(rawAccess, ignoreCase = true) }
          ?: chatApp.settings.value.localServerAccess
        activePort = port
        activeAccess = access
        stoppedByUserOrState = false

        val initialText = LocalServerNotificationPolicy.formatText(
          state = LocalServerState.Starting,
          configuredPort = port,
          loadedModelName = null,
          loadedBackend = null,
          fallbackModelName = null,
          fallbackBackend = chatApp.settings.value.backend.badgeLabel,
          access = access,
          displayHost = resolveDisplayHost(access, chatApp.reachableAddresses.value),
        )
        if (!promoteToForeground(initialText)) {
          chatApp.localServerController.markFailed(START_NOT_ALLOWED_MESSAGE)
          stopSelf(startId)
          return START_NOT_STICKY
        }
        lastNotifText = initialText
        lastNotifAtMs = SystemClock.elapsedRealtime()

        chatApp.localServerController.start(port, access)
        startObservingState()
        return START_NOT_STICKY
      }

      else -> {
        stopSelf(startId)
        return START_NOT_STICKY
      }
    }
  }

  override fun onTaskRemoved(rootIntent: Intent?) {
  }

  override fun onDestroy() {
    pendingNotifJob?.cancel()
    observerJob?.cancel()
    releaseWakeLock()
    if (!stoppedByUserOrState && chatApp.localServerController.isRunningOrStarting) {
      chatApp.localServerController.stop()
      chatApp.onLocalServerStopped()
    }
    serviceScope.cancel()
    super.onDestroy()
  }

  private fun startObservingState() {
    observerJob?.cancel()
    observerJob = serviceScope.launch {
      combine(
        chatApp.localServerController.state,
        chatApp.engine.state,
        chatApp.modelManagerState,
        chatApp.settings,
        chatApp.reachableAddresses,
      ) { serverState, engineState, models, settings, addresses ->
        val loadedName = engineState.loadedModelPath?.let { path ->
          models.installed.firstOrNull { it.file.absolutePath == path }?.shortLabel
            ?: ModelNaming.transferNameForFile(path)
        }
        val fallbackModel = models.activeModel
        val fallbackBackend = if (fallbackModel != null) {
          DeviceFit.resolveChatBackend(fallbackModel.vulkanOnly, settings.backend).badgeLabel
        } else {
          settings.backend.badgeLabel
        }
        val displayAccess = (serverState as? LocalServerState.Running)?.access ?: activeAccess
        val text = LocalServerNotificationPolicy.formatText(
          state = serverState,
          configuredPort = activePort,
          loadedModelName = loadedName,
          loadedBackend = engineState.activeBackend?.badgeLabel,
          fallbackModelName = fallbackModel?.shortLabel,
          fallbackBackend = fallbackBackend,
          access = displayAccess,
          displayHost = resolveDisplayHost(displayAccess, addresses),
        )
        serverState to text
      }.collect { (serverState, text) ->
        if (LocalServerNotificationPolicy.needsWakeLock(serverState)) {
          acquireWakeLockIfNeeded()
        } else {
          releaseWakeLock()
        }

        when (serverState) {
          LocalServerState.Stopped,
          is LocalServerState.Failed,
          -> {
            stoppedByUserOrState = true
            pendingNotifJob?.cancel()
            releaseWakeLock()
            ServiceCompat.stopForeground(this@LocalServerService, ServiceCompat.STOP_FOREGROUND_REMOVE)
            stopSelf()
          }

          LocalServerState.Starting,
          is LocalServerState.Running,
          -> scheduleNotificationUpdate(text)
        }
      }
    }
  }

  private fun stopServerAndService(startId: Int) {
    stoppedByUserOrState = true
    pendingNotifJob?.cancel()
    observerJob?.cancel()
    chatApp.localServerController.stop()
    releaseWakeLock()
    ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
    stopSelf(startId)
    chatApp.onLocalServerStopped()
  }

  private fun promoteToForeground(text: String): Boolean {
    val fgsType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
      ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
    } else {
      0
    }
    return try {
      ServiceCompat.startForeground(
        this,
        NOTIFICATION_ID,
        buildNotification(text),
        fgsType,
      )
      true
    } catch (_: ForegroundServiceStartNotAllowedException) {
      false
    } catch (_: SecurityException) {
      false
    }
  }

  private fun scheduleNotificationUpdate(text: String) {
    if (text == lastNotifText && pendingNotifJob?.isActive != true) return
    pendingNotifText = text
    val nowMs = SystemClock.elapsedRealtime()
    val elapsedMs = nowMs - lastNotifAtMs
    if (elapsedMs >= LocalServerNotificationPolicy.UPDATE_MIN_INTERVAL_MS) {
      pendingNotifJob?.cancel()
      pendingNotifJob = null
      postNotificationNow(text, nowMs)
      return
    }
    if (pendingNotifJob?.isActive == true) return
    val waitMs = (LocalServerNotificationPolicy.UPDATE_MIN_INTERVAL_MS - elapsedMs).coerceAtLeast(1L)
    pendingNotifJob = serviceScope.launch {
      delay(waitMs)
      val latest = pendingNotifText ?: return@launch
      if (latest != lastNotifText) {
        postNotificationNow(latest, SystemClock.elapsedRealtime())
      }
    }
  }

  private fun postNotificationNow(text: String, nowMs: Long) {
    lastNotifText = text
    lastNotifAtMs = nowMs
    val nm = getSystemService(NotificationManager::class.java) ?: return
    nm.notify(NOTIFICATION_ID, buildNotification(text))
  }

  private fun acquireWakeLockIfNeeded() {
    val existing = wakeLock
    if (existing != null && existing.isHeld) return
    val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
    val wl = existing ?: pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_LOCK_TAG).apply {
      setReferenceCounted(false)
    }
    wl.acquire(WAKE_LOCK_TIMEOUT_MS)
    wakeLock = wl
  }

  private fun releaseWakeLock() {
    val wl = wakeLock
    wakeLock = null
    if (wl != null && wl.isHeld) {
      runCatching { wl.release() }
    }
  }

  private fun ensureNotificationChannel() {
    val nm = getSystemService(NotificationManager::class.java) ?: return
    val channel = NotificationChannel(
      CHANNEL_ID,
      LocalServerNotificationPolicy.TITLE,
      NotificationManager.IMPORTANCE_LOW,
    ).apply {
      description = "Shows while the local API server is running"
      setShowBadge(false)
    }
    nm.createNotificationChannel(channel)
  }

  private fun buildNotification(text: String): Notification {
    val openIntent = Intent(this, MainActivity::class.java).apply {
      flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
      putExtra(MainActivity.EXTRA_TAB, AppTab.SETTINGS.name)
      putExtra(MainActivity.EXTRA_OPEN_LOCAL_SERVER, true)
    }
    val openPending = PendingIntent.getActivity(
      this,
      REQ_OPEN,
      openIntent,
      PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
    )

    val stopPending = PendingIntent.getService(
      this,
      REQ_STOP,
      Intent(this, LocalServerService::class.java).setAction(ACTION_STOP),
      PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
    )

    return NotificationCompat.Builder(this, CHANNEL_ID)
      .setSmallIcon(R.drawable.ic_stat_aegon)
      .setContentTitle(LocalServerNotificationPolicy.TITLE)
      .setContentText(text)
      .setStyle(NotificationCompat.BigTextStyle().bigText(text))
      .setContentIntent(openPending)
      .setOngoing(true)
      .setOnlyAlertOnce(true)
      .setSilent(true)
      .setCategory(NotificationCompat.CATEGORY_SERVICE)
      .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
      .addAction(0, "Stop", stopPending)
      .build()
  }

  private fun resolveDisplayHost(
    access: LocalServerAccess,
    addresses: List<ReachableAddress>,
  ): String? = NetworkAddresses.primaryHostFor(access, addresses)

  companion object {
    const val CHANNEL_ID = "aegon_local_server"
    const val NOTIFICATION_ID = 1002

    const val ACTION_START = "${BuildConfig.APPLICATION_ID}.action.LOCAL_SERVER_START"
    const val ACTION_STOP = "${BuildConfig.APPLICATION_ID}.action.LOCAL_SERVER_STOP"
    const val EXTRA_PORT = "extra_port"
    const val EXTRA_ACCESS = "extra_access"

    internal const val START_NOT_ALLOWED_MESSAGE =
      "Android did not allow the local server to start right now. Open Aegon Bench and try again."

    private const val REQ_OPEN = 101
    private const val REQ_STOP = 102
    private const val WAKE_LOCK_TAG = "AegonChat:LocalServer"
    private const val WAKE_LOCK_TIMEOUT_MS = 10L * 60L * 1000L

    fun start(
      context: Context,
      port: Int,
      access: LocalServerAccess = LocalServerAccess.LOOPBACK,
    ): String? {
      val intent = Intent(context, LocalServerService::class.java).apply {
        action = ACTION_START
        putExtra(EXTRA_PORT, port)
        putExtra(EXTRA_ACCESS, access.name)
      }
      return try {
        ContextCompat.startForegroundService(context, intent)
        null
      } catch (_: ForegroundServiceStartNotAllowedException) {
        START_NOT_ALLOWED_MESSAGE
      } catch (_: SecurityException) {
        START_NOT_ALLOWED_MESSAGE
      } catch (_: IllegalStateException) {
        START_NOT_ALLOWED_MESSAGE
      }
    }

    fun stop(context: Context) {
      val intent = Intent(context, LocalServerService::class.java).setAction(ACTION_STOP)
      runCatching { context.startService(intent) }
    }
  }
}
