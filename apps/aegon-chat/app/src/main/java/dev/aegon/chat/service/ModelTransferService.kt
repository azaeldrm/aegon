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
import dev.aegon.chat.MainActivity
import dev.aegon.chat.R
import dev.aegon.chat.engine.DownloadPackChoice
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.engine.PackProgress
import dev.aegon.chat.models.DownloadPhase
import dev.aegon.chat.models.DownloadProgress
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.DrafterFormat
import dev.aegon.chat.models.DrafterSpec
import dev.aegon.chat.models.ModelFormat
import dev.aegon.chat.models.ModelUrlValidator
import dev.aegon.chat.models.PipelineControl
import dev.aegon.chat.models.PipelineProgress
import dev.aegon.chat.models.PipelineResult
import dev.aegon.chat.models.PipelineStage
import dev.aegon.chat.models.TransferView
import dev.aegon.chat.models.VisionFileSpec
import dev.aegon.chat.settings.HfAuth
import dev.aegon.chat.ui.AppTab
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import java.io.File

/**
 * Data-sync foreground service running model downloads and on-device `.gguf` -> `.aegon` packing
 * sequentially inside one service lifecycle with live progress notifications for both stages.
 */
class ModelTransferService : Service() {
  private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private var transferJob: Job? = null
  @Volatile private var activeControl: PipelineControl? = null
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
          control.pause()
        } else {
          stopSelf(startId)
        }
        return START_NOT_STICKY
      }

      ACTION_CANCEL -> {
        val keepSource = intent.getBooleanExtra(EXTRA_KEEP_SOURCE_GGUF, false)
        val control = activeControl
        if (control != null) {
          control.cancel(keepSourceGguf = keepSource)
        } else {
          val fileName = intent.getStringExtra(EXTRA_FILE_NAME)
          if (!fileName.isNullOrBlank()) {
            chatApp.downloader.clearCompanionDownload(fileName)
          }
          chatApp.onTransferFinished(PipelineResult.Cancelled())
          stopSelf(startId)
        }
        return START_NOT_STICKY
      }

      ACTION_DOWNLOAD_AND_PACK -> {
        val url = intent.getStringExtra(EXTRA_URL).orEmpty()
        val fileName = intent.getStringExtra(EXTRA_FILE_NAME).orEmpty()
        val expectedBytes = intent.getLongExtra(EXTRA_EXPECTED_BYTES, -1L).takeIf { it > 0L }
        val expectedSha256 = intent.getStringExtra(EXTRA_EXPECTED_SHA256)?.takeIf { it.isNotBlank() }
        val packChoice = DownloadPackChoice.fromStored(intent.getStringExtra(EXTRA_PACK_CHOICE))

        val visionUrl = intent.getStringExtra(EXTRA_VISION_URL)?.takeIf { it.isNotBlank() }
        val visionFileName = intent.getStringExtra(EXTRA_VISION_FILE_NAME)?.takeIf { it.isNotBlank() }
        val visionExpectedBytes = intent.getLongExtra(EXTRA_VISION_EXPECTED_BYTES, -1L).takeIf { it > 0L }
        val visionExpectedSha256 = intent.getStringExtra(EXTRA_VISION_EXPECTED_SHA256)?.takeIf { it.isNotBlank() }
        val visionSpec = if (
          visionUrl != null &&
          visionFileName != null &&
          visionExpectedBytes != null &&
          visionExpectedSha256 != null
        ) {
          VisionFileSpec(
            url = visionUrl,
            fileName = visionFileName,
            expectedBytes = visionExpectedBytes,
            expectedSha256 = visionExpectedSha256,
          )
        } else {
          null
        }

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
          vision = visionSpec,
          drafter = drafterSpec,
        )
        val effectiveProfile = if (ModelUrlValidator.formatForFileName(fileName) == ModelFormat.GGUF) {
          packChoice.profile
        } else {
          null
        }
        val initialProgress = PipelineProgress(
          stage = PipelineStage.DOWNLOADING,
          sourceFileName = fileName,
          spec = spec,
          packProfile = effectiveProfile,
          downloadProgress = DownloadProgress(
            phase = DownloadPhase.DOWNLOADING,
            bytesDone = 0L,
            totalBytes = spec.totalExpectedBytes,
            bytesPerSec = 0L,
          ),
        )
        startForegroundNotification(initialProgress)

        if (transferJob?.isActive == true) {
          return START_NOT_STICKY
        }

        val control = PipelineControl()
        activeControl = control
        currentProgress = initialProgress
        lastNotifUpdateNs = 0L
        lastNotifStage = null
        chatApp.onTransferStarted(control, initialProgress)

        transferJob = serviceScope.launch {
          acquireWakeLock()
          var result: PipelineResult = PipelineResult.Cancelled()
          try {
            result = chatApp.pipeline.runDownloadAndPack(
              spec = spec,
              packChoice = packChoice,
              control = control,
              onProgress = { progress ->
                currentProgress = progress
                chatApp.onTransferProgress(progress)
                updateNotificationThrottled(progress)
              },
            )
          } catch (t: Throwable) {
            val safeMsg = HfAuth.redact(t.message ?: t.javaClass.simpleName)
            result = PipelineResult.Failed(
              stage = currentProgress?.stage ?: PipelineStage.DOWNLOADING,
              message = "Transfer failed: $safeMsg",
              canResumeDownload = false,
              failedSpec = spec,
              packChoice = packChoice,
            )
          } finally {
            releaseWakeLock()
            if (activeControl === control) {
              activeControl = null
            }
            currentProgress = null
            chatApp.onTransferFinished(result)
            ServiceCompat.stopForeground(this@ModelTransferService, ServiceCompat.STOP_FOREGROUND_REMOVE)
            stopSelf()
          }
        }
        return START_NOT_STICKY
      }

      ACTION_PACK_LOCAL -> {
        val sourcePath = intent.getStringExtra(EXTRA_SOURCE_PATH).orEmpty()
        val visionPath = intent.getStringExtra(EXTRA_VISION_PATH)?.takeIf { it.isNotBlank() }
        val profile = PackProfile.fromTag(intent.getStringExtra(EXTRA_PACK_PROFILE)) ?: PackProfile.DEFAULT
        val deleteSource = intent.getBooleanExtra(EXTRA_DELETE_SOURCE, false)
        val useStagedDrafter = intent.getBooleanExtra(EXTRA_USE_STAGED_DRAFTER, true)

        if (sourcePath.isBlank()) {
          stopSelf(startId)
          return START_NOT_STICKY
        }

        val sourceFile = File(sourcePath)
        val visionFile = visionPath?.let { File(it) }
        val initialProgress = PipelineProgress(
          stage = PipelineStage.PACKING,
          sourceFileName = sourceFile.name,
          spec = null,
          packProfile = profile,
          packProgress = PackProgress(fraction = 0f, stage = "Starting…"),
        )
        startForegroundNotification(initialProgress)

        if (transferJob?.isActive == true) {
          return START_NOT_STICKY
        }

        val control = PipelineControl()
        activeControl = control
        currentProgress = initialProgress
        lastNotifUpdateNs = 0L
        lastNotifStage = null
        chatApp.onTransferStarted(control, initialProgress)

        transferJob = serviceScope.launch {
          acquireWakeLock()
          var result: PipelineResult = PipelineResult.Cancelled()
          try {
            result = chatApp.pipeline.runPackOnly(
              sourceGgufFile = sourceFile,
              profile = profile,
              deleteSourceOnComplete = deleteSource,
              visionGgufFile = visionFile,
              useStagedDrafter = useStagedDrafter,
              control = control,
              onProgress = { progress ->
                currentProgress = progress
                chatApp.onTransferProgress(progress)
                updateNotificationThrottled(progress)
              },
            )
          } catch (t: Throwable) {
            result = PipelineResult.Failed(
              stage = PipelineStage.PACKING,
              message = "Optimizing failed: ${t.message ?: t.javaClass.simpleName}",
              keptSourceFile = sourceFile.takeIf { it.exists() },
              keptVisionFile = visionFile?.takeIf { it.exists() },
            )
          } finally {
            releaseWakeLock()
            if (activeControl === control) {
              activeControl = null
            }
            currentProgress = null
            chatApp.onTransferFinished(result)
            ServiceCompat.stopForeground(this@ModelTransferService, ServiceCompat.STOP_FOREGROUND_REMOVE)
            stopSelf()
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
      description = "Progress while a model is downloaded and optimized for this device"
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
    // Cancelling from notification during pack keeps the downloaded model (shown as paused) so
    // an accidental swipe-action tap never discards a multi-GB download.
    val cancelPending = PendingIntent.getService(
      this,
      REQ_CANCEL,
      Intent(this, ModelTransferService::class.java)
        .setAction(ACTION_CANCEL)
        .putExtra(EXTRA_KEEP_SOURCE_GGUF, progress.stage == PipelineStage.PACKING),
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

    if (progress.stage == PipelineStage.DOWNLOADING || progress.stage == PipelineStage.PACKING) {
      builder.addAction(0, "Pause", pausePending)
    }
    builder.addAction(0, "Cancel", cancelPending)
    return builder.build()
  }

  companion object {
    const val CHANNEL_ID = "aegon_model_transfer"
    const val NOTIFICATION_ID = 1001

    const val ACTION_DOWNLOAD_AND_PACK = "dev.aegon.chat.action.DOWNLOAD_AND_PACK"
    const val ACTION_PACK_LOCAL = "dev.aegon.chat.action.PACK_LOCAL"
    const val ACTION_PAUSE = "dev.aegon.chat.action.TRANSFER_PAUSE"
    const val ACTION_CANCEL = "dev.aegon.chat.action.TRANSFER_CANCEL"

    const val EXTRA_URL = "extra_url"
    const val EXTRA_FILE_NAME = "extra_file_name"
    const val EXTRA_EXPECTED_BYTES = "extra_expected_bytes"
    const val EXTRA_EXPECTED_SHA256 = "extra_expected_sha256"
    const val EXTRA_VISION_URL = "extra_vision_url"
    const val EXTRA_VISION_FILE_NAME = "extra_vision_file_name"
    const val EXTRA_VISION_EXPECTED_BYTES = "extra_vision_expected_bytes"
    const val EXTRA_VISION_EXPECTED_SHA256 = "extra_vision_expected_sha256"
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
    const val EXTRA_PACK_CHOICE = "extra_pack_choice"
    const val EXTRA_SOURCE_PATH = "extra_source_path"
    const val EXTRA_VISION_PATH = "extra_vision_path"
    const val EXTRA_PACK_PROFILE = "extra_pack_profile"
    const val EXTRA_DELETE_SOURCE = "extra_delete_source"
    const val EXTRA_USE_STAGED_DRAFTER = "extra_use_staged_drafter"
    const val EXTRA_KEEP_SOURCE_GGUF = "extra_keep_source_gguf"

    private const val REQ_OPEN = 1
    private const val REQ_PAUSE = 2
    private const val REQ_CANCEL = 3
    private const val WAKE_LOCK_TAG = "AegonChat:ModelTransfer"
    private const val WAKE_LOCK_TIMEOUT_MS = 2L * 60L * 60L * 1000L
    private const val NOTIF_MIN_INTERVAL_NANOS = 400_000_000L

    fun startDownloadAndPack(
      context: Context,
      spec: DownloadSpec,
      packChoice: DownloadPackChoice,
    ) {
      val intent = Intent(context, ModelTransferService::class.java).apply {
        action = ACTION_DOWNLOAD_AND_PACK
        putExtra(EXTRA_URL, spec.url)
        putExtra(EXTRA_FILE_NAME, spec.fileName)
        spec.expectedBytes?.let { putExtra(EXTRA_EXPECTED_BYTES, it) }
        spec.expectedSha256?.let { putExtra(EXTRA_EXPECTED_SHA256, it) }
        spec.vision?.let { vision ->
          putExtra(EXTRA_VISION_URL, vision.url)
          putExtra(EXTRA_VISION_FILE_NAME, vision.fileName)
          putExtra(EXTRA_VISION_EXPECTED_BYTES, vision.expectedBytes)
          putExtra(EXTRA_VISION_EXPECTED_SHA256, vision.expectedSha256)
        }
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
        putExtra(EXTRA_PACK_CHOICE, packChoice.name)
      }
      ContextCompat.startForegroundService(context, intent)
    }

    fun startPackLocal(
      context: Context,
      sourceFile: File,
      profile: PackProfile,
      deleteSource: Boolean,
      visionFile: File? = null,
      useStagedDrafter: Boolean = true,
    ) {
      val intent = Intent(context, ModelTransferService::class.java).apply {
        action = ACTION_PACK_LOCAL
        putExtra(EXTRA_SOURCE_PATH, sourceFile.absolutePath)
        visionFile?.let { putExtra(EXTRA_VISION_PATH, it.absolutePath) }
        putExtra(EXTRA_PACK_PROFILE, profile.tag)
        putExtra(EXTRA_DELETE_SOURCE, deleteSource)
        putExtra(EXTRA_USE_STAGED_DRAFTER, useStagedDrafter)
      }
      ContextCompat.startForegroundService(context, intent)
    }

    fun pauseTransfer(context: Context) {
      val intent = Intent(context, ModelTransferService::class.java).setAction(ACTION_PAUSE)
      runCatching { context.startService(intent) }
    }

    fun cancelTransfer(
      context: Context,
      keepSourceGguf: Boolean = false,
      fileName: String? = null,
    ) {
      val intent = Intent(context, ModelTransferService::class.java).apply {
        action = ACTION_CANCEL
        putExtra(EXTRA_KEEP_SOURCE_GGUF, keepSourceGguf)
        if (!fileName.isNullOrBlank()) {
          putExtra(EXTRA_FILE_NAME, fileName)
        }
      }
      runCatching { context.startService(intent) }
    }
  }
}
