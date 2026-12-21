package dev.aegon.chat.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import dev.aegon.chat.AegonChatApp
import dev.aegon.chat.BuildConfig
import dev.aegon.chat.MainActivity
import dev.aegon.chat.R
import dev.aegon.chat.models.DownloadPhase
import dev.aegon.chat.models.DownloadProgress
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.DrafterFormat
import dev.aegon.chat.models.DrafterSpec
import dev.aegon.chat.models.PipelineControl
import dev.aegon.chat.models.PipelineProgress
import dev.aegon.chat.models.PipelineResult
import dev.aegon.chat.models.PipelineStage
import dev.aegon.chat.models.TransferView
import dev.aegon.chat.ui.AppTab
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * Data-sync foreground service running prebuilt `.aegon` model downloads (and optional companion
 * drafter downloads) with live progress notifications.
 */
class ModelTransferService : Service() {
  private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private var transferJob: Job? = null
  @Volatile private var activeControl: PipelineControl? = null
  @Volatile private var activeStartId: Int = 0
  @Volatile private var currentProgress: PipelineProgress? = null
  private var wakeLock: PowerManager.WakeLock? = null
  private var lastNotifUpdateNs: Long = 0L
  private var lastNotifStage: PipelineStage? = null

  private val chatApp: AegonChatApp
    get() = application as AegonChatApp

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onCreate() {
    super.onCreate()
    ensureNotificationChannel()
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    when (intent?.action) {
      ACTION_PAUSE -> {
        val control = activeControl
        if (control != null) {
          activeStartId = startId
          control.pause()
        } else {
          stopSelf(startId)
        }
        return START_NOT_STICKY
      }

      ACTION_CANCEL -> {
        val control = activeControl
        if (control != null) {
          activeStartId = startId
          control.cancel()
        } else {
          val fileName = intent.getStringExtra(EXTRA_FILE_NAME)
          if (!fileName.isNullOrBlank()) {
            chatApp.downloader.clearCompanionDownload(fileName)
          }
          chatApp.onTransferFinished(PipelineResult.Cancelled)
          stopSelf(startId)
        }
        return START_NOT_STICKY
      }

      ACTION_DOWNLOAD -> {
        val url = intent.getStringExtra(EXTRA_URL).orEmpty()
        val fileName = intent.getStringExtra(EXTRA_FILE_NAME).orEmpty()
        val expectedBytes = intent.getLongExtra(EXTRA_EXPECTED_BYTES, -1L).takeIf { it > 0L }
        val expectedSha256 = intent.getStringExtra(EXTRA_EXPECTED_SHA256)?.takeIf { it.isNotBlank() }

        val drafterId = intent.getStringExtra(EXTRA_DRAFTER_ID)?.takeIf { it.isNotBlank() }
        val drafterFormat = intent.getStringExtra(EXTRA_DRAFTER_FORMAT)?.let { name ->
          DrafterFormat.entries.firstOrNull { it.name == name }
        }
        val drafterRepoBaseUrl = intent.getStringExtra(EXTRA_DRAFTER_REPO_BASE_URL)?.takeIf { it.isNotBlank() }
        val drafterConfigUrl = intent.getStringExtra(EXTRA_DRAFTER_CONFIG_URL)?.takeIf { it.isNotBlank() }
        val drafterConfigExpectedBytes = intent.getLongExtra(EXTRA_DRAFTER_CONFIG_EXPECTED_BYTES, -1L).takeIf { it > 0L }
        val drafterConfigExpectedSha256 = intent.getStringExtra(EXTRA_DRAFTER_CONFIG_EXPECTED_SHA256)?.takeIf { it.isNotBlank() }
        val drafterWeightsUrl = intent.getStringExtra(EXTRA_DRAFTER_WEIGHTS_URL)?.takeIf { it.isNotBlank() }
        val drafterWeightsExpectedBytes = intent.getLongExtra(EXTRA_DRAFTER_WEIGHTS_EXPECTED_BYTES, -1L).takeIf { it > 0L }
        val drafterWeightsExpectedSha256 = intent.getStringExtra(EXTRA_DRAFTER_WEIGHTS_EXPECTED_SHA256)?.takeIf { it.isNotBlank() }
        val drafterIndexExpectedBytes = intent.getLongExtra(EXTRA_DRAFTER_INDEX_EXPECTED_BYTES, -1L).takeIf { it > 0L }
        val drafterIndexExpectedSha256 = intent.getStringExtra(EXTRA_DRAFTER_INDEX_EXPECTED_SHA256)?.takeIf { it.isNotBlank() }
        val drafterSpec = if (
          drafterId != null &&
          drafterFormat != null &&
          drafterRepoBaseUrl != null &&
          drafterConfigUrl != null &&
          drafterConfigExpectedBytes != null &&
          drafterConfigExpectedSha256 != null &&
          drafterWeightsUrl != null &&
          drafterWeightsExpectedBytes != null &&
          drafterWeightsExpectedSha256 != null
        ) {
          DrafterSpec(
            id = drafterId,
            format = drafterFormat,
            repoBaseUrl = drafterRepoBaseUrl,
            configUrl = drafterConfigUrl,
            configExpectedBytes = drafterConfigExpectedBytes,
            configExpectedSha256 = drafterConfigExpectedSha256,
            weightsUrl = drafterWeightsUrl,
            weightsExpectedBytes = drafterWeightsExpectedBytes,
            weightsExpectedSha256 = drafterWeightsExpectedSha256,
            indexExpectedBytes = drafterIndexExpectedBytes,
            indexExpectedSha256 = drafterIndexExpectedSha256,
          )
        } else {
          null
        }

        if (url.isBlank() || fileName.isBlank()) {
          stopSelf(startId)
          return START_NOT_STICKY
        }

        val spec = DownloadSpec(
          url = url,
          fileName = fileName,
          expectedBytes = expectedBytes,
          expectedSha256 = expectedSha256,
          drafter = drafterSpec,
        )
        val initialProgress = PipelineProgress(
          stage = PipelineStage.DOWNLOADING,
          sourceFileName = fileName,
          spec = spec,
          downloadProgress = DownloadProgress(
            phase = DownloadPhase.DOWNLOADING,
            bytesDone = 0L,
            totalBytes = spec.totalExpectedBytes,
            bytesPerSec = 0L,
          ),
        )
        if (transferJob?.isActive == true) {
          activeStartId = startId
          startForegroundNotification(currentProgress ?: initialProgress)
          return START_NOT_STICKY
        }

        startForegroundNotification(initialProgress)

        val control = PipelineControl()
        activeControl = control
        activeStartId = startId
        currentProgress = initialProgress
        lastNotifUpdateNs = 0L
        lastNotifStage = null
        chatApp.onTransferStarted(control, initialProgress)

        transferJob = serviceScope.launch {
          acquireWakeLock()
          var result: PipelineResult = PipelineResult.Cancelled
          try {
            result = chatApp.pipeline.runDownload(
              spec = spec,
              control = control,
              onProgress = { progress ->
                currentProgress = progress
                chatApp.onTransferProgress(progress)
                updateNotificationThrottled(progress)
              },
            )
          } catch (ce: CancellationException) {
            result = if (control.isCancelRequested) {
              PipelineResult.Cancelled
            } else {
              val dp = currentProgress?.downloadProgress
              PipelineResult.PausedDownload(
                spec = spec,
                bytesDownloaded = dp?.bytesDone ?: 0L,
                totalBytes = dp?.totalBytes ?: spec.totalExpectedBytes,
              )
            }
            throw ce
          } catch (t: Throwable) {
            val msg = t.message ?: t.javaClass.simpleName
            result = PipelineResult.Failed(
              stage = currentProgress?.stage ?: PipelineStage.DOWNLOADING,
              message = "Transfer failed: $msg",
              canResumeDownload = false,
              failedSpec = spec,
            )
          } finally {
            releaseWakeLock()
            val isCurrent = activeControl === control
            val idToStop = if (isCurrent) activeStartId else startId
            if (isCurrent) {
              activeControl = null
              currentProgress = null
              chatApp.onTransferFinished(result)
              ServiceCompat.stopForeground(this@ModelTransferService, ServiceCompat.STOP_FOREGROUND_REMOVE)
            }
            stopSelf(idToStop)
          }
        }
        return START_NOT_STICKY
      }

      else -> {
        stopSelf(startId)
        return START_NOT_STICKY
      }
    }
  }

  override fun onTimeout(startId: Int, fgsType: Int) {
    activeControl?.pause()
    stopSelf(startId)
  }

  override fun onDestroy() {
    activeControl?.pause()
    releaseWakeLock()
    serviceScope.cancel()
    super.onDestroy()
  }

  private fun startForegroundNotification(initialProgress: PipelineProgress) {
    ServiceCompat.startForeground(
      this,
      NOTIFICATION_ID,
      buildNotification(initialProgress),
      ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
    )
  }

  private fun acquireWakeLock() {
    val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
    val wl = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_LOCK_TAG).apply {
      setReferenceCounted(false)
      acquire(WAKE_LOCK_TIMEOUT_MS)
    }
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
      "Getting models ready",
      NotificationManager.IMPORTANCE_LOW,
    ).apply {
      description = "Progress while a model is downloaded for this device"
      setShowBadge(false)
    }
    nm.createNotificationChannel(channel)
  }

  private fun updateNotificationThrottled(progress: PipelineProgress) {
    val nowNs = System.nanoTime()
    val stageChanged = lastNotifStage != progress.stage
    if (!stageChanged && nowNs - lastNotifUpdateNs < NOTIF_MIN_INTERVAL_NANOS) return
    lastNotifUpdateNs = nowNs
    lastNotifStage = progress.stage
    val nm = getSystemService(NotificationManager::class.java) ?: return
    nm.notify(NOTIFICATION_ID, buildNotification(progress))
  }

  private fun buildNotification(progress: PipelineProgress): Notification {
    val openIntent = Intent(this, MainActivity::class.java).apply {
      flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
      putExtra(MainActivity.EXTRA_TAB, AppTab.MODELS.name)
    }
    val openPending = PendingIntent.getActivity(
      this,
      REQ_OPEN,
      openIntent,
      PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
    )

    val pausePending = PendingIntent.getService(
      this,
      REQ_PAUSE,
      Intent(this, ModelTransferService::class.java).setAction(ACTION_PAUSE),
      PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
    )
    val cancelPending = PendingIntent.getService(
      this,
      REQ_CANCEL,
      Intent(this, ModelTransferService::class.java).setAction(ACTION_CANCEL),
      PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
    )

    val view = TransferView.ofProgress(progress, chatApp.modelManagerState.value.transferOrigin)
    val builder = NotificationCompat.Builder(this, CHANNEL_ID)
      .setSmallIcon(R.drawable.ic_stat_aegon)
      .setContentTitle(view.notificationTitle)
      .setContentText(view.notificationText)
      .setContentIntent(openPending)
      .setOngoing(true)
      .setOnlyAlertOnce(true)
      .setSilent(true)
      .setCategory(NotificationCompat.CATEGORY_PROGRESS)
      .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)

    val fraction = view.fraction
    if (fraction != null) {
      builder.setProgress(1000, (fraction * 1000f).toInt().coerceIn(0, 1000), false)
    } else {
      builder.setProgress(0, 0, true)
    }

    if (progress.stage == PipelineStage.DOWNLOADING) {
      builder.addAction(0, "Pause", pausePending)
    }
    builder.addAction(0, "Cancel", cancelPending)
    return builder.build()
  }

  companion object {
    const val CHANNEL_ID = "aegon_model_transfer"
    const val NOTIFICATION_ID = 1001

    const val ACTION_DOWNLOAD = "${BuildConfig.APPLICATION_ID}.action.DOWNLOAD"
    const val ACTION_PAUSE = "${BuildConfig.APPLICATION_ID}.action.TRANSFER_PAUSE"
    const val ACTION_CANCEL = "${BuildConfig.APPLICATION_ID}.action.TRANSFER_CANCEL"

    const val EXTRA_URL = "extra_url"
    const val EXTRA_FILE_NAME = "extra_file_name"
    const val EXTRA_EXPECTED_BYTES = "extra_expected_bytes"
    const val EXTRA_EXPECTED_SHA256 = "extra_expected_sha256"
    const val EXTRA_DRAFTER_ID = "extra_drafter_id"
    const val EXTRA_DRAFTER_FORMAT = "extra_drafter_format"
    const val EXTRA_DRAFTER_REPO_BASE_URL = "extra_drafter_repo_base_url"
    const val EXTRA_DRAFTER_CONFIG_URL = "extra_drafter_config_url"
    const val EXTRA_DRAFTER_CONFIG_EXPECTED_BYTES = "extra_drafter_config_expected_bytes"
    const val EXTRA_DRAFTER_CONFIG_EXPECTED_SHA256 = "extra_drafter_config_expected_sha256"
    const val EXTRA_DRAFTER_WEIGHTS_URL = "extra_drafter_weights_url"
    const val EXTRA_DRAFTER_WEIGHTS_EXPECTED_BYTES = "extra_drafter_weights_expected_bytes"
    const val EXTRA_DRAFTER_WEIGHTS_EXPECTED_SHA256 = "extra_drafter_weights_expected_sha256"
    const val EXTRA_DRAFTER_INDEX_EXPECTED_BYTES = "extra_drafter_index_expected_bytes"
    const val EXTRA_DRAFTER_INDEX_EXPECTED_SHA256 = "extra_drafter_index_expected_sha256"

    private const val REQ_OPEN = 1
    private const val REQ_PAUSE = 2
    private const val REQ_CANCEL = 3
    private const val WAKE_LOCK_TAG = "AegonChat:ModelTransfer"
    private const val WAKE_LOCK_TIMEOUT_MS = 2L * 60L * 60L * 1000L
    private const val NOTIF_MIN_INTERVAL_NANOS = 400_000_000L

    fun startDownload(
      context: Context,
      spec: DownloadSpec,
    ) {
      val intent = Intent(context, ModelTransferService::class.java).apply {
        action = ACTION_DOWNLOAD
        putExtra(EXTRA_URL, spec.url)
        putExtra(EXTRA_FILE_NAME, spec.fileName)
        spec.expectedBytes?.let { putExtra(EXTRA_EXPECTED_BYTES, it) }
        spec.expectedSha256?.let { putExtra(EXTRA_EXPECTED_SHA256, it) }
        spec.drafter?.let { drafter ->
          putExtra(EXTRA_DRAFTER_ID, drafter.id)
          putExtra(EXTRA_DRAFTER_FORMAT, drafter.format.name)
          putExtra(EXTRA_DRAFTER_REPO_BASE_URL, drafter.repoBaseUrl)
          putExtra(EXTRA_DRAFTER_CONFIG_URL, drafter.configUrl)
          putExtra(EXTRA_DRAFTER_CONFIG_EXPECTED_BYTES, drafter.configExpectedBytes)
          putExtra(EXTRA_DRAFTER_CONFIG_EXPECTED_SHA256, drafter.configExpectedSha256)
          putExtra(EXTRA_DRAFTER_WEIGHTS_URL, drafter.weightsUrl)
          putExtra(EXTRA_DRAFTER_WEIGHTS_EXPECTED_BYTES, drafter.weightsExpectedBytes)
          putExtra(EXTRA_DRAFTER_WEIGHTS_EXPECTED_SHA256, drafter.weightsExpectedSha256)
          drafter.indexExpectedBytes?.let { putExtra(EXTRA_DRAFTER_INDEX_EXPECTED_BYTES, it) }
          drafter.indexExpectedSha256?.let { putExtra(EXTRA_DRAFTER_INDEX_EXPECTED_SHA256, it) }
        }
      }
      ContextCompat.startForegroundService(context, intent)
    }

    fun pauseTransfer(context: Context) {
      val intent = Intent(context, ModelTransferService::class.java).setAction(ACTION_PAUSE)
      runCatching { context.startService(intent) }
    }

    fun cancelTransfer(
      context: Context,
      fileName: String? = null,
    ) {
      val intent = Intent(context, ModelTransferService::class.java).apply {
        action = ACTION_CANCEL
        if (!fileName.isNullOrBlank()) {
          putExtra(EXTRA_FILE_NAME, fileName)
        }
      }
      runCatching { context.startService(intent) }
    }
  }
}
