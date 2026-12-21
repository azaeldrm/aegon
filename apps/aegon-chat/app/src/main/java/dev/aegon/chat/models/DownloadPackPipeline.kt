package dev.aegon.chat.models

import android.util.Log
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException

fun interface ModelDownloadRunner {
  fun download(
    spec: DownloadSpec,
    control: DownloadControl,
    onProgress: (DownloadProgress) -> Unit,
  ): DownloadResult
}

enum class PipelineStage {
  DOWNLOADING,
  VERIFYING,
}

data class PipelineProgress(
  val stage: PipelineStage,
  val sourceFileName: String,
  val spec: DownloadSpec? = null,
  val downloadProgress: DownloadProgress? = null,
) {
  val fraction: Float?
    get() = downloadProgress?.fraction

  val percent: Int?
    get() = downloadProgress?.percent
}

class PipelineControl {
  val downloadControl = DownloadControl()

  private val pauseRequested = AtomicBoolean(false)
  private val cancelRequested = AtomicBoolean(false)

  val isPauseRequested: Boolean
    get() = pauseRequested.get()

  val isCancelRequested: Boolean
    get() = cancelRequested.get()

  fun pause() {
    pauseRequested.set(true)
    downloadControl.pause()
  }

  fun cancel() {
    cancelRequested.set(true)
    downloadControl.cancel()
  }
}

sealed interface PipelineResult {
  data class Installed(
    val modelFile: File,
    val format: ModelFormat = ModelFormat.AEGON,
  ) : PipelineResult

  data class PausedDownload(
    val spec: DownloadSpec,
    val bytesDownloaded: Long,
    val totalBytes: Long?,
  ) : PipelineResult

  data object Cancelled : PipelineResult

  data class Failed(
    val stage: PipelineStage,
    val message: String,
    val canResumeDownload: Boolean = false,
    val failedSpec: DownloadSpec? = null,
  ) : PipelineResult
}

/**
 * Coordinates direct prebuilt `.aegon` model acquisition:
 * Download (optional companion drafter + `.aegon`, resumable HTTP Range) -> Verify SHA-256 -> Installed.
 */
class DownloadPackPipeline(
  private val modelsDir: File,
  private val downloadRunner: ModelDownloadRunner,
  private val freeSpaceProvider: () -> Long = {
    modelsDir.mkdirs()
    modelsDir.usableSpace
  },
  private val pendingBytesProvider: (String) -> Long = { 0L },
  private val headroomBytes: Long = ByteFormat.DEFAULT_FREE_HEADROOM_BYTES,
  private val catalog: List<ModelPreset> = ModelCatalog.presets,
  private val drafterRunner: DrafterDownloadRunner? = null,
  private val warnLog: (String) -> Unit = { msg -> runCatching { Log.w(TAG, msg) } },
  private val urlValidator: (String) -> String? = DownloadSource::validateRequestUrl,
) {
  constructor(
    modelsDir: File,
    downloader: ModelDownloader,
    freeSpaceProvider: () -> Long = {
      modelsDir.mkdirs()
      modelsDir.usableSpace
    },
    headroomBytes: Long = ByteFormat.DEFAULT_FREE_HEADROOM_BYTES,
    catalog: List<ModelPreset> = ModelCatalog.presets,
    drafterRunner: DrafterDownloadRunner = DrafterDownloader(
      modelsDir = modelsDir,
      httpClient = downloader.fetchClient,
      freeSpaceProvider = freeSpaceProvider,
      headroomBytes = headroomBytes,
      // Pipeline handles shared-staging-aware cleanup on cancel/failure.
      cleanupStaging = {},
    ),
    warnLog: (String) -> Unit = { msg -> runCatching { Log.w(TAG, msg) } },
  ) : this(
    modelsDir = modelsDir,
    downloadRunner = ModelDownloadRunner { spec, control, onProgress ->
      downloader.download(spec, control, onProgress)
    },
    freeSpaceProvider = freeSpaceProvider,
    pendingBytesProvider = { fileName -> downloader.readPendingDownload(fileName)?.partBytes ?: 0L },
    headroomBytes = headroomBytes,
    catalog = catalog,
    drafterRunner = drafterRunner,
    warnLog = warnLog,
  )

  /**
   * Downloads a prebuilt `.aegon` model (plus optional companion drafter) and installs it atomically.
   */
  suspend fun runDownload(
    spec: DownloadSpec,
    control: PipelineControl = PipelineControl(),
    onProgress: (PipelineProgress) -> Unit = {},
  ): PipelineResult {
    urlValidator(spec.url)?.let { reason ->
      return PipelineResult.Failed(
        stage = PipelineStage.DOWNLOADING,
        message = reason,
        canResumeDownload = false,
        failedSpec = spec,
      )
    }
    if (ModelUrlValidator.isGgufFileName(spec.fileName)) {
      return PipelineResult.Failed(
        stage = PipelineStage.DOWNLOADING,
        message = ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE,
        canResumeDownload = false,
        failedSpec = spec,
      )
    }
    val fileFormat = ModelUrlValidator.formatForFileName(spec.fileName)
    if (fileFormat != ModelFormat.AEGON) {
      return PipelineResult.Failed(
        stage = PipelineStage.DOWNLOADING,
        message = "This link does not point to a supported model file.",
        canResumeDownload = false,
        failedSpec = spec,
      )
    }

    val drafterSpec: DrafterSpec? = if (drafterRunner != null) spec.drafter else null
    val expectedBytes = spec.expectedBytes
    val drafterExpectedBytes = drafterSpec?.expectedBytes ?: 0L
    val combinedTotalBytes = expectedBytes?.let { it + drafterExpectedBytes }

    // Pre-flight free-space check: remaining bytes of `.aegon` (+ companion drafter) + headroom.
    if (expectedBytes != null && expectedBytes > 0L) {
      val mainPending = pendingBytesProvider(spec.fileName).coerceAtLeast(0L)
      val drafterAlready = if (drafterSpec != null) {
        DrafterStorage.stagedBytes(modelsDir, drafterSpec)
      } else {
        0L
      }
      val totalDownload = expectedBytes + drafterExpectedBytes
      val alreadyDownloaded = (mainPending + drafterAlready).coerceIn(0L, totalDownload)
      val needed = (totalDownload - alreadyDownloaded).coerceAtLeast(0L) + headroomBytes
      val available = freeSpaceProvider()
      if (available < needed) {
        return PipelineResult.Failed(
          stage = PipelineStage.DOWNLOADING,
          message = "Not enough free storage to download this model. " +
            "Need ${ByteFormat.formatBytes(needed)}, ${ByteFormat.formatBytes(available)} available.",
          canResumeDownload = false,
          failedSpec = spec,
        )
      }
    }

    var maxReportedBytesDone = 0L
    fun emitDownloadProgress(
      phase: DownloadPhase,
      rawBytesDone: Long,
      totalBytes: Long?,
      bytesPerSec: Long,
    ) {
      val clamped = if (totalBytes != null && totalBytes > 0L) {
        rawBytesDone.coerceIn(0L, totalBytes)
      } else {
        rawBytesDone.coerceAtLeast(0L)
      }
      val monotonicDone = clamped.coerceAtLeast(maxReportedBytesDone)
      maxReportedBytesDone = monotonicDone
      val stage = when (phase) {
        DownloadPhase.DOWNLOADING -> PipelineStage.DOWNLOADING
        DownloadPhase.VERIFYING -> PipelineStage.VERIFYING
      }
      onProgress(
        PipelineProgress(
          stage = stage,
          sourceFileName = spec.fileName,
          spec = spec,
          downloadProgress = DownloadProgress(
            phase = phase,
            bytesDone = monotonicDone,
            totalBytes = totalBytes,
            bytesPerSec = bytesPerSec,
          ),
        ),
      )
    }

    var drafterBytesDone = 0L
    var drafterCompleted = false
    var drafterSkipped = false

    if (drafterSpec != null && drafterRunner != null) {
      val stageDir = DrafterStorage.stagingDir(modelsDir, drafterSpec.id)
      if (DrafterStorage.isCompleteStagingDir(stageDir, drafterSpec)) {
        drafterBytesDone = drafterExpectedBytes
        drafterCompleted = true
        emitDownloadProgress(
          phase = DownloadPhase.DOWNLOADING,
          rawBytesDone = drafterBytesDone,
          totalBytes = combinedTotalBytes,
          bytesPerSec = 0L,
        )
      } else {
        val drafterResult = try {
          drafterRunner.download(
            spec = drafterSpec,
            control = control.downloadControl,
            onProgress = { dp ->
              emitDownloadProgress(
                phase = DownloadPhase.DOWNLOADING,
                rawBytesDone = dp.bytesDone,
                totalBytes = combinedTotalBytes ?: dp.totalBytes,
                bytesPerSec = dp.bytesPerSec,
              )
            },
          )
        } catch (ce: CancellationException) {
          throw ce
        } catch (t: Throwable) {
          DrafterDownloadResult.Failed(
            kind = DownloadFailureKind.IO_ERROR,
            message = t.message ?: t.javaClass.simpleName,
          )
        }

        when (drafterResult) {
          is DrafterDownloadResult.Success -> {
            drafterBytesDone = drafterResult.bytesTotal.takeIf { it > 0L } ?: drafterExpectedBytes
            drafterCompleted = true
          }
          is DrafterDownloadResult.Paused -> {
            return PipelineResult.PausedDownload(
              spec = spec,
              bytesDownloaded = drafterResult.bytesDownloaded.coerceAtLeast(maxReportedBytesDone),
              totalBytes = combinedTotalBytes ?: drafterResult.totalBytes,
            )
          }
          DrafterDownloadResult.Cancelled -> {
            cleanupDownloadArtifacts(spec.fileName, drafterSpec)
            return PipelineResult.Cancelled
          }
          is DrafterDownloadResult.Failed -> {
            // Drafter failures are non-fatal: log a warning, clean up staging, and continue.
            warnLog("Drafter download failed for ${spec.fileName} (${drafterResult.kind}): ${drafterResult.message}")
            DrafterStorage.deleteStagingIfUnshared(
              modelsDir = modelsDir,
              drafterId = drafterSpec.id,
              excludingFileName = spec.fileName,
              catalog = catalog,
            )
            drafterSkipped = true
          }
        }
      }
    }

    val mainProgressBase = maxReportedBytesDone
    val mainSpec = if (spec.drafter != null) spec.copy(drafter = null) else spec
    val downloadResult = downloadRunner.download(
      spec = mainSpec,
      control = control.downloadControl,
      onProgress = { dp ->
        val rawDone = if (drafterSkipped && combinedTotalBytes != null && expectedBytes > 0L) {
          val mainFrac = (dp.bytesDone.toDouble() / expectedBytes.toDouble()).coerceIn(0.0, 1.0)
          mainProgressBase + ((combinedTotalBytes - mainProgressBase).toDouble() * mainFrac).toLong()
        } else if (drafterSpec != null) {
          drafterBytesDone + dp.bytesDone
        } else {
          dp.bytesDone
        }
        val total = if (drafterSpec != null) {
          combinedTotalBytes ?: dp.totalBytes?.let { drafterBytesDone + it }
        } else {
          dp.totalBytes
        }
        emitDownloadProgress(
          phase = dp.phase,
          rawBytesDone = rawDone,
          totalBytes = total,
          bytesPerSec = dp.bytesPerSec,
        )
      },
    )

    val downloadedFile = when (downloadResult) {
      is DownloadResult.Success -> downloadResult.modelFile
      is DownloadResult.Paused -> {
        return PipelineResult.PausedDownload(
          spec = spec,
          bytesDownloaded = (drafterBytesDone + downloadResult.bytesDownloaded)
            .coerceAtLeast(maxReportedBytesDone),
          totalBytes = combinedTotalBytes
            ?: downloadResult.totalBytes?.let { drafterBytesDone + it },
        )
      }
      DownloadResult.Cancelled -> {
        cleanupDownloadArtifacts(spec.fileName, drafterSpec)
        return PipelineResult.Cancelled
      }
      is DownloadResult.Failed -> {
        if (!downloadResult.canResume) {
          cleanupDownloadArtifacts(spec.fileName, drafterSpec)
        }
        return PipelineResult.Failed(
          stage = PipelineStage.DOWNLOADING,
          message = downloadResult.message,
          canResumeDownload = downloadResult.canResume,
          failedSpec = spec,
        )
      }
    }

    var drafterPromoted = false
    if (drafterSpec != null && drafterCompleted) {
      val stageDir = DrafterStorage.stagingDir(modelsDir, drafterSpec.id)
      if (DrafterStorage.isCompleteStagingDir(stageDir, drafterSpec)) {
        drafterPromoted = DrafterStorage.promoteStagingToModel(
          modelsDir = modelsDir,
          spec = drafterSpec,
          targetAegonFile = downloadedFile,
          sourceFileName = spec.fileName,
          catalog = catalog,
        )
        if (!drafterPromoted) {
          warnLog("Could not move staged drafter ${drafterSpec.id} into place for ${downloadedFile.name}")
        }
      }
    }
    if (!drafterPromoted) {
      DrafterStorage.deleteDrafterForModel(downloadedFile)
    }
    return PipelineResult.Installed(
      modelFile = downloadedFile,
      format = ModelFormat.AEGON,
    )
  }

  private fun cleanupDownloadArtifacts(
    mainFileName: String,
    drafterSpec: DrafterSpec? = null,
  ) {
    File(modelsDir, "$mainFileName${ModelDownloader.PART_SUFFIX}").delete()
    File(modelsDir, "$mainFileName${ModelDownloader.META_SUFFIX}").delete()
    if (drafterSpec != null) {
      DrafterStorage.deleteStagingIfUnshared(
        modelsDir = modelsDir,
        drafterId = drafterSpec.id,
        excludingFileName = mainFileName,
        catalog = catalog,
      )
    }
  }

  private companion object {
    const val TAG = "DownloadPackPipeline"
  }
}
