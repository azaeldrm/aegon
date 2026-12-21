package dev.aegon.chat.models

import android.util.Log
import dev.aegon.chat.engine.DownloadPackChoice
import dev.aegon.chat.engine.ModelPacker
import dev.aegon.chat.engine.PackControl
import dev.aegon.chat.engine.PackNaming
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.engine.PackProgress
import dev.aegon.chat.engine.PackResult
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
  PACKING,
}

data class PipelineProgress(
  val stage: PipelineStage,
  val sourceFileName: String,
  val spec: DownloadSpec? = null,
  val packProfile: PackProfile? = null,
  val downloadProgress: DownloadProgress? = null,
  val packProgress: PackProgress? = null,
) {
  val fraction: Float?
    get() = when (stage) {
      PipelineStage.DOWNLOADING, PipelineStage.VERIFYING -> downloadProgress?.fraction
      PipelineStage.PACKING -> packProgress?.fraction
    }

  val percent: Int?
    get() = when (stage) {
      PipelineStage.DOWNLOADING, PipelineStage.VERIFYING -> downloadProgress?.percent
      PipelineStage.PACKING -> packProgress?.percent
    }
}

class PipelineControl {
  val downloadControl = DownloadControl()
  val packControl = PackControl()

  private val pauseRequested = AtomicBoolean(false)
  private val cancelRequested = AtomicBoolean(false)
  private val keepSourceOnCancel = AtomicBoolean(false)

  val isPauseRequested: Boolean
    get() = pauseRequested.get()

  val isCancelRequested: Boolean
    get() = cancelRequested.get()

  val shouldKeepSourceOnCancel: Boolean
    get() = keepSourceOnCancel.get()

  fun pause() {
    pauseRequested.set(true)
    downloadControl.pause()
    // Native packing does not support mid-file checkpointing; cancelling packing cleanly
    // deletes the partial .aegon.tmp while preserving the downloaded .gguf so Resume restarts pack.
    packControl.cancel()
  }

  fun cancel(keepSourceGguf: Boolean = false) {
    keepSourceOnCancel.set(keepSourceGguf)
    cancelRequested.set(true)
    downloadControl.cancel()
    packControl.cancel()
  }
}

sealed interface PipelineResult {
  data class Installed(
    val modelFile: File,
    val format: ModelFormat,
    val packedFromGguf: Boolean,
    val deletedSourceGguf: Boolean,
  ) : PipelineResult

  data class PausedDownload(
    val spec: DownloadSpec,
    val bytesDownloaded: Long,
    val totalBytes: Long?,
    val packChoice: DownloadPackChoice,
  ) : PipelineResult

  data class PausedPack(
    val sourceGgufFile: File,
    val profile: PackProfile,
    val deleteSourceOnComplete: Boolean,
    val visionGgufFile: File? = null,
  ) : PipelineResult

  data class Cancelled(
    val keptSourceFile: File? = null,
    val keptVisionFile: File? = null,
  ) : PipelineResult

  data class Failed(
    val stage: PipelineStage,
    val message: String,
    val canResumeDownload: Boolean = false,
    val keptSourceFile: File? = null,
    val keptVisionFile: File? = null,
    val failedSpec: DownloadSpec? = null,
    val packChoice: DownloadPackChoice = DownloadPackChoice.DEFAULT,
  ) : PipelineResult
}

/**
 * Coordinates the multi-stage model acquisition pipeline:
 * 1. Download (resumable HTTP Range) -> Verify -> On-device Pack (`.gguf` -> `.aegon`) -> Delete temp `.gguf` -> Installed.
 * 2. Or keep raw `.gguf` / direct `.aegon` download (skips packing).
 * 3. Or standalone pack of an existing imported / auto-discovered `.gguf` (keep or delete source).
 */
class DownloadPackPipeline(
  private val modelsDir: File,
  private val downloadRunner: ModelDownloadRunner,
  private val packer: ModelPacker,
  private val freeSpaceProvider: () -> Long = {
    modelsDir.mkdirs()
    modelsDir.usableSpace
  },
  private val pendingBytesProvider: (String) -> Long = { 0L },
  private val headroomBytes: Long = ByteFormat.DEFAULT_FREE_HEADROOM_BYTES,
  private val catalog: List<ModelPreset> = ModelCatalog.presets,
  private val drafterRunner: DrafterDownloadRunner? = null,
  private val warnLog: (String) -> Unit = { msg -> runCatching { Log.w(TAG, msg) } },
) {
  constructor(
    modelsDir: File,
    downloader: ModelDownloader,
    packer: ModelPacker,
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
    packer = packer,
    freeSpaceProvider = freeSpaceProvider,
    pendingBytesProvider = { fileName -> downloader.readPendingDownload(fileName)?.partBytes ?: 0L },
    headroomBytes = headroomBytes,
    catalog = catalog,
    drafterRunner = drafterRunner,
    warnLog = warnLog,
  )

  /**
   * Executes Download -> (optional) Pack -> Installed.
   */
  suspend fun runDownloadAndPack(
    spec: DownloadSpec,
    packChoice: DownloadPackChoice = DownloadPackChoice.DEFAULT,
    control: PipelineControl = PipelineControl(),
    onProgress: (PipelineProgress) -> Unit = {},
  ): PipelineResult {
    val fileFormat = ModelUrlValidator.formatForFileName(spec.fileName) ?: ModelFormat.GGUF
    val effectiveProfile: PackProfile? = if (fileFormat == ModelFormat.GGUF) packChoice.profile else null
    val visionSpec: VisionFileSpec? = if (effectiveProfile != null) spec.vision else null
    val drafterSpec: DrafterSpec? =
      if ((fileFormat == ModelFormat.AEGON || effectiveProfile != null) && drafterRunner != null) {
        spec.drafter
      } else {
        null
      }

    // Combined free-space check:
    // - For GGUF + pack: remaining download of all files + packed .aegon output + headroom.
    // - For direct .aegon: remaining download of .aegon (+ drafter if any) + headroom.
    val expectedBytes = spec.expectedBytes
    val visionExpectedBytes = visionSpec?.expectedBytes ?: 0L
    val drafterExpectedBytes = drafterSpec?.expectedBytes ?: 0L
    val combinedTotalBytes = expectedBytes?.let { it + visionExpectedBytes + drafterExpectedBytes }
    if (expectedBytes != null && expectedBytes > 0L && (effectiveProfile != null || fileFormat == ModelFormat.AEGON)) {
      val mainPending = pendingBytesProvider(spec.fileName).coerceAtLeast(0L)
      val visionAlready = if (visionSpec != null) {
        val existingVision = File(modelsDir, visionSpec.fileName)
        if (existingVision.isFile && existingVision.length() == visionSpec.expectedBytes) {
          visionSpec.expectedBytes
        } else {
          pendingBytesProvider(visionSpec.fileName).coerceAtLeast(0L)
        }
      } else {
        0L
      }
      val drafterAlready = if (drafterSpec != null) {
        DrafterStorage.stagedBytes(modelsDir, drafterSpec)
      } else {
        0L
      }
      val totalDownload = expectedBytes + visionExpectedBytes + drafterExpectedBytes
      val alreadyDownloaded = (mainPending + visionAlready + drafterAlready).coerceIn(0L, totalDownload)
      val needed = if (effectiveProfile != null) {
        PackNaming.requiredFreeBytesForDownloadAndPack(
          ggufTotalBytes = expectedBytes,
          alreadyDownloadedBytes = alreadyDownloaded,
          profile = effectiveProfile,
          headroomBytes = headroomBytes,
          visionTotalBytes = visionExpectedBytes,
          drafterTotalBytes = drafterExpectedBytes,
        )
      } else {
        (totalDownload - alreadyDownloaded).coerceAtLeast(0L) + headroomBytes
      }
      val available = freeSpaceProvider()
      if (available < needed) {
        val actionText = if (effectiveProfile != null) "download and optimize" else "download"
        return PipelineResult.Failed(
          stage = PipelineStage.DOWNLOADING,
          message = "Not enough free storage to $actionText this model. " +
            "Need ${ByteFormat.formatBytes(needed)}, ${ByteFormat.formatBytes(available)} available.",
          canResumeDownload = false,
          failedSpec = spec,
          packChoice = packChoice,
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
          packProfile = effectiveProfile,
          downloadProgress = DownloadProgress(
            phase = phase,
            bytesDone = monotonicDone,
            totalBytes = totalBytes,
            bytesPerSec = bytesPerSec,
          ),
        ),
      )
    }

    var visionFile: File? = null
    var visionBytesDone = 0L

    if (visionSpec != null) {
      val existingVision = File(modelsDir, visionSpec.fileName)
      if (existingVision.isFile && existingVision.length() == visionSpec.expectedBytes) {
        // Vision file finished and passed hash verification before a pause.
        visionFile = existingVision
        visionBytesDone = visionSpec.expectedBytes
      } else {
        if (existingVision.exists()) {
          existingVision.delete()
        }
        val visionResult = downloadRunner.download(
          spec = visionSpec.toDownloadSpec(),
          control = control.downloadControl,
          onProgress = { dp ->
            emitDownloadProgress(
              phase = dp.phase,
              rawBytesDone = dp.bytesDone,
              totalBytes = combinedTotalBytes ?: dp.totalBytes,
              bytesPerSec = dp.bytesPerSec,
            )
          },
        )
        when (visionResult) {
          is DownloadResult.Success -> {
            visionFile = visionResult.modelFile
            visionBytesDone = visionResult.sizeBytes.takeIf { it > 0L } ?: visionSpec.expectedBytes
          }
          is DownloadResult.Paused -> {
            return PipelineResult.PausedDownload(
              spec = spec,
              bytesDownloaded = visionResult.bytesDownloaded.coerceAtLeast(maxReportedBytesDone),
              totalBytes = combinedTotalBytes ?: visionResult.totalBytes,
              packChoice = packChoice,
            )
          }
          DownloadResult.Cancelled -> {
            cleanupDownloadArtifacts(spec.fileName, visionSpec.fileName, drafterSpec)
            return PipelineResult.Cancelled()
          }
          is DownloadResult.Failed -> {
            if (!visionResult.canResume) {
              cleanupDownloadArtifacts(spec.fileName, visionSpec.fileName, drafterSpec)
            }
            return PipelineResult.Failed(
              stage = PipelineStage.DOWNLOADING,
              message = visionResult.message,
              canResumeDownload = visionResult.canResume,
              failedSpec = spec,
              packChoice = packChoice,
            )
          }
        }
      }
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
          rawBytesDone = visionBytesDone + drafterBytesDone,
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
                rawBytesDone = visionBytesDone + dp.bytesDone,
                totalBytes = combinedTotalBytes ?: dp.totalBytes?.let { visionBytesDone + it },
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
              bytesDownloaded = (visionBytesDone + drafterResult.bytesDownloaded).coerceAtLeast(maxReportedBytesDone),
              totalBytes = combinedTotalBytes ?: (visionBytesDone + drafterResult.totalBytes),
              packChoice = packChoice,
            )
          }
          DrafterDownloadResult.Cancelled -> {
            visionFile?.delete()
            cleanupDownloadArtifacts(spec.fileName, visionSpec?.fileName, drafterSpec)
            return PipelineResult.Cancelled()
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
    val mainSpec = if (spec.vision != null || spec.drafter != null) spec.copy(vision = null, drafter = null) else spec
    val downloadResult = downloadRunner.download(
      spec = mainSpec,
      control = control.downloadControl,
      onProgress = { dp ->
        val rawDone = if (drafterSkipped && combinedTotalBytes != null && expectedBytes > 0L) {
          val mainFrac = (dp.bytesDone.toDouble() / expectedBytes.toDouble()).coerceIn(0.0, 1.0)
          mainProgressBase + ((combinedTotalBytes - mainProgressBase).toDouble() * mainFrac).toLong()
        } else if (visionSpec != null || drafterSpec != null) {
          visionBytesDone + drafterBytesDone + dp.bytesDone
        } else {
          dp.bytesDone
        }
        val total = if (visionSpec != null || drafterSpec != null) {
          combinedTotalBytes ?: dp.totalBytes?.let { visionBytesDone + drafterBytesDone + it }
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
          bytesDownloaded = (visionBytesDone + drafterBytesDone + downloadResult.bytesDownloaded)
            .coerceAtLeast(maxReportedBytesDone),
          totalBytes = combinedTotalBytes
            ?: downloadResult.totalBytes?.let { visionBytesDone + drafterBytesDone + it },
          packChoice = packChoice,
        )
      }
      DownloadResult.Cancelled -> {
        visionFile?.delete()
        cleanupDownloadArtifacts(spec.fileName, visionSpec?.fileName, drafterSpec)
        return PipelineResult.Cancelled()
      }
      is DownloadResult.Failed -> {
        if (!downloadResult.canResume) {
          visionFile?.delete()
          cleanupDownloadArtifacts(spec.fileName, visionSpec?.fileName, drafterSpec)
        }
        return PipelineResult.Failed(
          stage = PipelineStage.DOWNLOADING,
          message = downloadResult.message,
          canResumeDownload = downloadResult.canResume,
          failedSpec = spec,
          packChoice = packChoice,
        )
      }
    }

    if (effectiveProfile == null) {
      if (fileFormat == ModelFormat.AEGON) {
        var drafterPromoted = false
        if (drafterSpec != null && drafterCompleted) {
          val stageDir = DrafterStorage.stagingDir(modelsDir, drafterSpec.id)
          if (DrafterStorage.isCompleteStagingDir(stageDir, drafterSpec)) {
            drafterPromoted = DrafterStorage.promoteStagingToModel(
              modelsDir = modelsDir,
              spec = drafterSpec,
              targetAegonFile = downloadedFile,
              sourceGgufFileName = spec.fileName,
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
      }
      return PipelineResult.Installed(
        modelFile = downloadedFile,
        format = fileFormat,
        packedFromGguf = false,
        deletedSourceGguf = false,
      )
    }

    return runPackOnly(
      sourceGgufFile = downloadedFile,
      profile = effectiveProfile,
      deleteSourceOnComplete = true,
      spec = spec,
      visionGgufFile = visionFile,
      drafterSpec = drafterSpec.takeIf { drafterCompleted },
      control = control,
      onProgress = onProgress,
    )
  }

  /**
   * Executes standalone packing of an existing local `.gguf` file into `.aegon`.
   * On pack failure, the source `.gguf` is ALWAYS preserved.
   * On cancel during pack, partial `.aegon.tmp` is deleted and the source `.gguf` is kept or
   * deleted according to [PipelineControl.shouldKeepSourceOnCancel] (for downloads) or always
   * kept when [deleteSourceOnComplete] is false.
   */
  suspend fun runPackOnly(
    sourceGgufFile: File,
    profile: PackProfile,
    deleteSourceOnComplete: Boolean,
    spec: DownloadSpec? = null,
    visionGgufFile: File? = null,
    drafterSpec: DrafterSpec? = null,
    useStagedDrafter: Boolean = true,
    control: PipelineControl = PipelineControl(),
    onProgress: (PipelineProgress) -> Unit = {},
  ): PipelineResult {
    val effectiveVisionFile = visionGgufFile ?: ModelCatalog.companionVisionFile(
      modelsDir = sourceGgufFile.parentFile ?: modelsDir,
      fileName = sourceGgufFile.name,
      catalog = catalog,
    )
    val effectiveDrafterSpec = if (useStagedDrafter) {
      drafterSpec ?: spec?.drafter ?: ModelCatalog.drafterSpecForFileName(
        fileName = sourceGgufFile.name,
        catalog = catalog,
      )
    } else {
      null
    }
    if (!sourceGgufFile.isFile) {
      if (deleteSourceOnComplete) {
        effectiveVisionFile?.delete()
        if (effectiveDrafterSpec != null) {
          DrafterStorage.deleteStagingIfUnshared(
            modelsDir = modelsDir,
            drafterId = effectiveDrafterSpec.id,
            excludingFileName = sourceGgufFile.name,
            catalog = catalog,
          )
        }
      }
      return PipelineResult.Failed(
        stage = PipelineStage.PACKING,
        message = "The downloaded model is no longer on this device.",
        failedSpec = spec,
      )
    }
    if (effectiveVisionFile != null && !effectiveVisionFile.isFile) {
      return PipelineResult.Failed(
        stage = PipelineStage.PACKING,
        message = "Image support data is no longer on this device.",
        keptSourceFile = sourceGgufFile,
        failedSpec = spec,
      )
    }

    val visionLen = effectiveVisionFile?.length() ?: 0L
    val estimatedOutput = PackNaming.estimatePackedBytes(sourceGgufFile.length(), profile) + visionLen
    val neededForPack = estimatedOutput + headroomBytes
    val available = freeSpaceProvider()
    if (available < neededForPack) {
      return PipelineResult.Failed(
        stage = PipelineStage.PACKING,
        message = "Not enough free storage to optimize this model " +
          "(need ${ByteFormat.formatBytes(neededForPack)}, ${ByteFormat.formatBytes(available)} available). " +
          "The model you have was kept.",
        keptSourceFile = sourceGgufFile,
        keptVisionFile = effectiveVisionFile,
        failedSpec = spec,
      )
    }

    modelsDir.mkdirs()
    val desiredOutputName = PackNaming.packedOutputFileName(sourceGgufFile.name, profile)
    val outputFile = uniqueOutputFile(desiredOutputName)
    val tmpFile = File(outputFile.parentFile, "${outputFile.name}.tmp")

    onProgress(
      PipelineProgress(
        stage = PipelineStage.PACKING,
        sourceFileName = sourceGgufFile.name,
        spec = spec,
        packProfile = profile,
        packProgress = PackProgress(fraction = 0f, stage = "Starting…"),
      ),
    )

    val packResult = packer.pack(
      inputFile = sourceGgufFile,
      outputFile = outputFile,
      profile = profile,
      control = control.packControl,
      visionFile = effectiveVisionFile,
      onProgress = { pp ->
        onProgress(
          PipelineProgress(
            stage = PipelineStage.PACKING,
            sourceFileName = sourceGgufFile.name,
            spec = spec,
            packProfile = profile,
            packProgress = pp,
          ),
        )
      },
    )

    return when (packResult) {
      is PackResult.Success -> {
        var deletedSource = false
        if (deleteSourceOnComplete) {
          deletedSource = sourceGgufFile.delete()
        }
        // Vision sidecar is now embedded in the packed .aegon and is no longer needed on disk.
        effectiveVisionFile?.delete()
        var drafterPromoted = false
        if (effectiveDrafterSpec != null) {
          val stageDir = DrafterStorage.stagingDir(modelsDir, effectiveDrafterSpec.id)
          if (DrafterStorage.isCompleteStagingDir(stageDir, effectiveDrafterSpec)) {
            drafterPromoted = DrafterStorage.promoteStagingToModel(
              modelsDir = modelsDir,
              spec = effectiveDrafterSpec,
              targetAegonFile = packResult.outputFile,
              sourceGgufFileName = sourceGgufFile.name,
              catalog = catalog,
            )
            if (!drafterPromoted) {
              warnLog("Could not move staged drafter ${effectiveDrafterSpec.id} into place for ${packResult.outputFile.name}")
            }
          }
        }
        if (!drafterPromoted) {
          // Never leave an orphaned drafter attached to a freshly packed model without one.
          DrafterStorage.deleteDrafterForModel(packResult.outputFile)
        }
        PipelineResult.Installed(
          modelFile = packResult.outputFile,
          format = ModelFormat.AEGON,
          packedFromGguf = true,
          deletedSourceGguf = deletedSource,
        )
      }

      PackResult.Cancelled -> {
        tmpFile.delete()
        if (outputFile.exists()) outputFile.delete()

        if (control.isPauseRequested && !control.isCancelRequested) {
          PipelineResult.PausedPack(
            sourceGgufFile = sourceGgufFile,
            profile = profile,
            deleteSourceOnComplete = deleteSourceOnComplete,
            visionGgufFile = effectiveVisionFile,
          )
        } else {
          val keepSource = !deleteSourceOnComplete || control.shouldKeepSourceOnCancel
          if (!keepSource) {
            sourceGgufFile.delete()
            effectiveVisionFile?.delete()
            if (effectiveDrafterSpec != null) {
              DrafterStorage.deleteStagingIfUnshared(
                modelsDir = modelsDir,
                drafterId = effectiveDrafterSpec.id,
                excludingFileName = sourceGgufFile.name,
                catalog = catalog,
              )
            }
          }
          PipelineResult.Cancelled(
            keptSourceFile = if (keepSource && sourceGgufFile.exists()) sourceGgufFile else null,
            keptVisionFile = if (keepSource && effectiveVisionFile?.exists() == true) effectiveVisionFile else null,
          )
        }
      }

      is PackResult.Failed -> {
        tmpFile.delete()
        if (outputFile.exists()) outputFile.delete()
        // Always keep the source files and any staged drafter on packing failure so retry reuses them.
        PipelineResult.Failed(
          stage = PipelineStage.PACKING,
          message = "${packResult.message.trimEnd('.')}. The model you have was kept.",
          keptSourceFile = sourceGgufFile.takeIf { it.exists() },
          keptVisionFile = effectiveVisionFile?.takeIf { it.exists() },
          failedSpec = spec,
        )
      }
    }
  }

  private fun cleanupDownloadArtifacts(
    mainFileName: String,
    visionFileName: String?,
    drafterSpec: DrafterSpec? = null,
  ) {
    fun deletePartAndMeta(name: String) {
      File(modelsDir, "$name${ModelDownloader.PART_SUFFIX}").delete()
      File(modelsDir, "$name${ModelDownloader.META_SUFFIX}").delete()
    }
    deletePartAndMeta(mainFileName)
    if (visionFileName != null) {
      File(modelsDir, visionFileName).delete()
      deletePartAndMeta(visionFileName)
    }
    if (drafterSpec != null) {
      DrafterStorage.deleteStagingIfUnshared(
        modelsDir = modelsDir,
        drafterId = drafterSpec.id,
        excludingFileName = mainFileName,
        catalog = catalog,
      )
    }
  }

  private fun uniqueOutputFile(desiredName: String): File {
    val base = File(modelsDir, desiredName)
    if (!base.exists()) return base
    val ext = ModelFormat.AEGON.extension
    val stem = desiredName.dropLast(ext.length)
    var idx = 2
    while (true) {
      val candidate = File(modelsDir, "$stem-$idx$ext")
      if (!candidate.exists()) return candidate
      idx++
    }
  }

  private companion object {
    const val TAG = "DownloadPackPipeline"
  }
}
