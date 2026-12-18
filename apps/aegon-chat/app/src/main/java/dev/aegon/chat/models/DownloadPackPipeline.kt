package dev.aegon.chat.models

import dev.aegon.chat.engine.DownloadPackChoice
import dev.aegon.chat.engine.ModelPacker
import dev.aegon.chat.engine.PackControl
import dev.aegon.chat.engine.PackNaming
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.engine.PackProgress
import dev.aegon.chat.engine.PackResult
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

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

  fun statusHeadline(): String = when (stage) {
    PipelineStage.DOWNLOADING -> {
      val pct = downloadProgress?.percent
      val speed = downloadProgress?.let { ByteFormat.formatSpeed(it.bytesPerSec) }.orEmpty()
      val base = if (pct != null) "Downloading $pct%" else "Downloading…"
      if (speed.isNotEmpty()) "$base · $speed" else base
    }

    PipelineStage.VERIFYING -> {
      val pct = downloadProgress?.percent
      if (pct != null) "Verifying $pct%" else "Verifying…"
    }

    PipelineStage.PACKING -> {
      val tag = packProfile?.tag ?: "aegon"
      val pct = packProgress?.percent ?: 0
      "Packing $tag $pct%"
    }
  }

  fun detailLine(): String = when (stage) {
    PipelineStage.DOWNLOADING -> {
      val dp = downloadProgress ?: return sourceFileName
      val size = ByteFormat.formatProgressMb(dp.bytesDone, dp.totalBytes)
      val speed = ByteFormat.formatSpeed(dp.bytesPerSec)
      if (speed.isNotEmpty()) "$size · $speed" else size
    }

    PipelineStage.VERIFYING -> {
      val dp = downloadProgress ?: return "Checking SHA-256…"
      "Checking SHA-256 · ${ByteFormat.formatProgressMb(dp.bytesDone, dp.totalBytes)}"
    }

    PipelineStage.PACKING -> {
      val stg = packProgress?.stage?.takeIf { it.isNotBlank() }
      stg ?: "Quantizing tensors to .aegon…"
    }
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
  ) : PipelineResult

  data class Cancelled(
    val keptSourceFile: File? = null,
  ) : PipelineResult

  data class Failed(
    val stage: PipelineStage,
    val message: String,
    val canResumeDownload: Boolean = false,
    val keptSourceFile: File? = null,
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
  ) : this(
    modelsDir = modelsDir,
    downloadRunner = ModelDownloadRunner { spec, control, onProgress ->
      downloader.download(spec, control, onProgress)
    },
    packer = packer,
    freeSpaceProvider = freeSpaceProvider,
    pendingBytesProvider = { fileName -> downloader.readPendingDownload(fileName)?.partBytes ?: 0L },
    headroomBytes = headroomBytes,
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

    // Combined free-space check: downloaded .gguf + packed .aegon output + headroom.
    val expectedBytes = spec.expectedBytes
    if (expectedBytes != null && expectedBytes > 0L && effectiveProfile != null) {
      val alreadyDownloaded = pendingBytesProvider(spec.fileName).coerceIn(0L, expectedBytes)
      val needed = PackNaming.requiredFreeBytesForDownloadAndPack(
        ggufTotalBytes = expectedBytes,
        alreadyDownloadedBytes = alreadyDownloaded,
        profile = effectiveProfile,
        headroomBytes = headroomBytes,
      )
      val available = freeSpaceProvider()
      if (available < needed) {
        return PipelineResult.Failed(
          stage = PipelineStage.DOWNLOADING,
          message = "Not enough free storage to download and pack to ${effectiveProfile.tag}. " +
            "Need ${ByteFormat.formatBytes(needed)}, ${ByteFormat.formatBytes(available)} available.",
          canResumeDownload = false,
          failedSpec = spec,
          packChoice = packChoice,
        )
      }
    }

    val downloadResult = downloadRunner.download(
      spec = spec,
      control = control.downloadControl,
      onProgress = { dp ->
        val stage = when (dp.phase) {
          DownloadPhase.DOWNLOADING -> PipelineStage.DOWNLOADING
          DownloadPhase.VERIFYING -> PipelineStage.VERIFYING
        }
        onProgress(
          PipelineProgress(
            stage = stage,
            sourceFileName = spec.fileName,
            spec = spec,
            packProfile = effectiveProfile,
            downloadProgress = dp,
          ),
        )
      },
    )

    val downloadedFile = when (downloadResult) {
      is DownloadResult.Success -> downloadResult.modelFile
      is DownloadResult.Paused -> {
        return PipelineResult.PausedDownload(
          spec = spec,
          bytesDownloaded = downloadResult.bytesDownloaded,
          totalBytes = downloadResult.totalBytes,
          packChoice = packChoice,
        )
      }
      DownloadResult.Cancelled -> return PipelineResult.Cancelled()
      is DownloadResult.Failed -> {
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
    control: PipelineControl = PipelineControl(),
    onProgress: (PipelineProgress) -> Unit = {},
  ): PipelineResult {
    if (!sourceGgufFile.isFile) {
      return PipelineResult.Failed(
        stage = PipelineStage.PACKING,
        message = "Source GGUF file not found: ${sourceGgufFile.name}",
        failedSpec = spec,
      )
    }

    val estimatedOutput = PackNaming.estimatePackedBytes(sourceGgufFile.length(), profile)
    val neededForPack = estimatedOutput + headroomBytes
    val available = freeSpaceProvider()
    if (available < neededForPack) {
      return PipelineResult.Failed(
        stage = PipelineStage.PACKING,
        message = "Not enough free storage to pack to ${profile.tag} " +
          "(need ${ByteFormat.formatBytes(neededForPack)}, ${ByteFormat.formatBytes(available)} available). " +
          "Kept ${sourceGgufFile.name}.",
        keptSourceFile = sourceGgufFile,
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
        packProgress = PackProgress(fraction = 0f, stage = "Starting ${profile.tag} packer…"),
      ),
    )

    val packResult = packer.pack(
      inputFile = sourceGgufFile,
      outputFile = outputFile,
      profile = profile,
      control = control.packControl,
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
          )
        } else {
          val keepSource = !deleteSourceOnComplete || control.shouldKeepSourceOnCancel
          if (!keepSource) {
            sourceGgufFile.delete()
          }
          PipelineResult.Cancelled(
            keptSourceFile = if (keepSource && sourceGgufFile.exists()) sourceGgufFile else null,
          )
        }
      }

      is PackResult.Failed -> {
        tmpFile.delete()
        if (outputFile.exists()) outputFile.delete()
        // Always keep the source .gguf on packing failure so the user doesn't lose a multi-GB download.
        PipelineResult.Failed(
          stage = PipelineStage.PACKING,
          message = "Packing failed (${packResult.message}). Kept ${sourceGgufFile.name}.",
          keptSourceFile = sourceGgufFile.takeIf { it.exists() },
          failedSpec = spec,
        )
      }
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
}
