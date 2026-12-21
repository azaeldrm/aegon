package dev.aegon.chat.models

import dev.aegon.chat.engine.PackProfile

/** Where the model being prepared came from; it decides what Cancel may remove. */
enum class TransferOrigin {
  DOWNLOAD,
  IMPORT,

  /** A model that was already installed. Its file is only removed after it was optimized successfully. */
  EXISTING,
}

/** What asking for a download should do when a file with its name may already be on the device. */
enum class DownloadStart {
  DOWNLOAD,

  /** The same model is already here, not optimized: use it instead of fetching it again. */
  OPTIMIZE_EXISTING,

  /** Some other model has this file name. Downloading would replace it. */
  NAME_TAKEN,
  ;

  companion object {
    fun of(
      spec: DownloadSpec,
      targetExists: Boolean,
      unfinishedSourceName: String?,
      allowReplace: Boolean = false,
    ): DownloadStart = when {
      !targetExists || allowReplace -> DOWNLOAD
      ModelUrlValidator.formatForFileName(spec.fileName) == ModelFormat.GGUF && (
        spec.fileName == unfinishedSourceName ||
          ModelCatalog.byUrl(spec.url)?.fileName == spec.fileName
        ) -> OPTIMIZE_EXISTING
      else -> NAME_TAKEN
    }
  }
}

enum class TransferStatus { RUNNING, PAUSED, FAILED }

/**
 * One model on its way to being ready, as a single progress. The first stage (download or copy) fills
 * the bar to 60 %, optimizing fills the rest; a model with only one stage uses the whole bar.
 */
data class TransferView(
  val name: String,
  val status: TransferStatus,
  val firstStage: String?,
  val optimizing: Boolean,
  val profile: PackProfile?,
  val fraction: Float?,
  val headline: String,
  val detail: String? = null,
  val source: String? = null,
  val canPause: Boolean = false,
) {
  val percent: Int?
    get() = fraction?.let { (it * 100f).toInt().coerceIn(0, 100) }

  /** One progress in the notification too: the same percentage as in the app. */
  val notificationTitle: String
    get() = listOfNotNull(name, percent?.let { "$it %" }).joinToString(" · ")

  val notificationText: String
    get() = listOfNotNull(headline, detail, profile?.tag.takeIf { optimizing }).joinToString(" · ")

  companion object {
    private const val FIRST_STAGE_SHARE = 0.6f

    fun combined(fraction: Float?, optimizing: Boolean, hasFirstStage: Boolean, hasOptimize: Boolean): Float? {
      val f = fraction?.coerceIn(0f, 1f) ?: return null
      return when {
        !hasFirstStage || !hasOptimize -> f
        optimizing -> FIRST_STAGE_SHARE + (1f - FIRST_STAGE_SHARE) * f
        else -> FIRST_STAGE_SHARE * f
      }
    }

    fun ofProgress(progress: PipelineProgress, origin: TransferOrigin): TransferView {
      val optimizing = progress.stage == PipelineStage.PACKING
      val firstStage = firstStageName(origin)
      return TransferView(
        name = ModelNaming.shortNameForFile(progress.sourceFileName),
        status = TransferStatus.RUNNING,
        firstStage = firstStage,
        optimizing = optimizing,
        profile = progress.packProfile,
        fraction = combined(progress.fraction, optimizing, firstStage != null, progress.packProfile != null),
        headline = when (progress.stage) {
          PipelineStage.DOWNLOADING -> "Downloading"
          PipelineStage.VERIFYING -> "Checking the download"
          PipelineStage.PACKING -> "Optimizing for device"
        },
        detail = progress.downloadProgress?.takeIf { !optimizing }?.let { dp ->
          listOf(ByteFormat.formatProgressMb(dp.bytesDone, dp.totalBytes), ByteFormat.formatSpeed(dp.bytesPerSec))
            .filter { it.isNotEmpty() }
            .joinToString(" · ")
        },
        source = progress.spec?.let { sourceOf(it.url) },
        canPause = progress.stage != PipelineStage.VERIFYING,
      )
    }

    fun ofCopy(fileName: String, fraction: Float?, bytesCopied: Long, totalBytes: Long?, bytesPerSec: Long): TransferView {
      val profile = PackProfile.DEFAULT.takeIf { needsOptimize(fileName) }
      return TransferView(
        name = ModelNaming.shortNameForFile(fileName),
        status = TransferStatus.RUNNING,
        firstStage = firstStageName(TransferOrigin.IMPORT),
        optimizing = false,
        profile = profile,
        fraction = combined(fraction, optimizing = false, hasFirstStage = true, hasOptimize = profile != null),
        headline = "Copying from your files",
        detail = listOf(ByteFormat.formatProgressMb(bytesCopied, totalBytes), ByteFormat.formatSpeed(bytesPerSec))
          .filter { it.isNotEmpty() }
          .joinToString(" · "),
      )
    }

    fun ofPausedDownload(pending: PendingDownload, profile: PackProfile): TransferView {
      val total = pending.expectedBytes
      val target = profile.takeIf { needsOptimize(pending.fileName) }
      return TransferView(
        name = ModelNaming.shortNameForFile(pending.fileName),
        status = TransferStatus.PAUSED,
        firstStage = firstStageName(TransferOrigin.DOWNLOAD),
        optimizing = false,
        profile = target,
        fraction = combined(
          fraction = if (total != null && total > 0L) (pending.partBytes.toDouble() / total).toFloat() else 0f,
          optimizing = false,
          hasFirstStage = true,
          hasOptimize = target != null,
        ),
        headline = "Paused",
        detail = ByteFormat.formatProgressMb(pending.partBytes, total),
        source = sourceOf(pending.url),
      )
    }

    fun ofPausedOptimize(paused: PipelineResult.PausedPack, origin: TransferOrigin): TransferView {
      val firstStage = firstStageName(origin)
      return TransferView(
        name = ModelNaming.shortNameForFile(paused.sourceGgufFile.name),
        status = TransferStatus.PAUSED,
        firstStage = firstStage,
        optimizing = true,
        profile = paused.profile,
        fraction = combined(0f, optimizing = true, hasFirstStage = firstStage != null, hasOptimize = true),
        headline = "Paused",
        detail = "Optimizing starts over when you resume.",
      )
    }

    fun ofFailure(
      fileName: String,
      message: String,
      optimizing: Boolean,
      profile: PackProfile?,
      origin: TransferOrigin,
    ): TransferView = TransferView(
      name = ModelNaming.shortNameForFile(fileName),
      status = TransferStatus.FAILED,
      firstStage = firstStageName(origin),
      optimizing = optimizing,
      profile = profile.takeIf { needsOptimize(fileName) },
      fraction = null,
      headline = if (optimizing) "Optimizing failed" else "Download failed",
      detail = UserText.plain(message),
    )

    private fun firstStageName(origin: TransferOrigin): String? = when (origin) {
      TransferOrigin.DOWNLOAD -> "Downloading"
      TransferOrigin.IMPORT -> "Copying"
      TransferOrigin.EXISTING -> null
    }

    fun needsOptimize(fileName: String): Boolean =
      ModelUrlValidator.formatForFileName(fileName) == ModelFormat.GGUF &&
        ModelLabelParser.parseShardInfo(fileName) == null

    /** "unsloth" for a Hugging Face link, otherwise the host name. */
    fun sourceOf(url: String): String? {
      val uri = runCatching { java.net.URI(url) }.getOrNull() ?: return null
      val host = uri.host?.removePrefix("www.") ?: return null
      val owner = uri.path?.trim('/')?.substringBefore('/')?.takeIf { it.isNotBlank() }
      return if (host == "huggingface.co" && owner != null) owner else host
    }
  }
}
