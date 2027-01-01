package dev.aegon.chat.models

enum class TransferOrigin {
  DOWNLOAD,
  IMPORT,
}

enum class DownloadStart {
  DOWNLOAD,

  NAME_TAKEN,
  ;

  companion object {
    fun of(
      targetExists: Boolean,
      allowReplace: Boolean = false,
    ): DownloadStart = if (!targetExists || allowReplace) DOWNLOAD else NAME_TAKEN
  }
}

enum class TransferStatus { RUNNING, PAUSED, FAILED }

data class TransferView(
  val name: String,
  val status: TransferStatus,
  val firstStage: String,
  val fraction: Float?,
  val headline: String,
  val detail: String? = null,
  val source: String? = null,
  val canPause: Boolean = false,
) {
  val percent: Int?
    get() = fraction?.let { (it * 100f).toInt().coerceIn(0, 100) }

  val notificationTitle: String
    get() = listOfNotNull(name, percent?.let { "$it %" }).joinToString(" · ")

  val notificationText: String
    get() = listOfNotNull(headline, detail).joinToString(" · ")

  companion object {
    fun ofProgress(progress: PipelineProgress, origin: TransferOrigin): TransferView = TransferView(
      name = ModelNaming.transferNameForFile(progress.sourceFileName),
      status = TransferStatus.RUNNING,
      firstStage = firstStageName(origin),
      fraction = progress.fraction?.coerceIn(0f, 1f),
      headline = when (progress.stage) {
        PipelineStage.DOWNLOADING -> "Downloading"
        PipelineStage.VERIFYING -> "Checking the download"
      },
      detail = progress.downloadProgress?.let { dp ->
        listOf(ByteFormat.formatProgressMb(dp.bytesDone, dp.totalBytes), ByteFormat.formatSpeed(dp.bytesPerSec))
          .filter { it.isNotEmpty() }
          .joinToString(" · ")
      },
      source = progress.spec?.let { sourceOf(it.url) },
      canPause = progress.stage != PipelineStage.VERIFYING,
    )

    fun ofCopy(fileName: String, fraction: Float?, bytesCopied: Long, totalBytes: Long?, bytesPerSec: Long): TransferView =
      TransferView(
        name = ModelNaming.transferNameForFile(fileName),
        status = TransferStatus.RUNNING,
        firstStage = firstStageName(TransferOrigin.IMPORT),
        fraction = fraction?.coerceIn(0f, 1f),
        headline = "Copying from your files",
        detail = listOf(ByteFormat.formatProgressMb(bytesCopied, totalBytes), ByteFormat.formatSpeed(bytesPerSec))
          .filter { it.isNotEmpty() }
          .joinToString(" · "),
      )

    fun ofPausedDownload(pending: PendingDownload): TransferView {
      val total = pending.expectedBytes
      val frac = if (total != null && total > 0L) {
        (pending.partBytes.toDouble() / total).toFloat().coerceIn(0f, 1f)
      } else {
        0f
      }
      return TransferView(
        name = ModelNaming.transferNameForFile(pending.fileName),
        status = TransferStatus.PAUSED,
        firstStage = firstStageName(TransferOrigin.DOWNLOAD),
        fraction = frac,
        headline = "Paused",
        detail = ByteFormat.formatProgressMb(pending.partBytes, total),
        source = sourceOf(pending.url),
      )
    }

    fun ofFailure(
      fileName: String,
      message: String,
      origin: TransferOrigin,
    ): TransferView = TransferView(
      name = ModelNaming.transferNameForFile(fileName),
      status = TransferStatus.FAILED,
      firstStage = firstStageName(origin),
      fraction = null,
      headline = "Download failed",
      detail = UserText.plain(message),
    )

    private fun firstStageName(origin: TransferOrigin): String = when (origin) {
      TransferOrigin.DOWNLOAD -> "Downloading"
      TransferOrigin.IMPORT -> "Copying"
    }

    fun sourceOf(url: String): String? {
      val uri = runCatching { java.net.URI(url) }.getOrNull() ?: return null
      val host = uri.host?.removePrefix("www.") ?: return null
      val owner = uri.path?.trim('/')?.substringBefore('/')?.takeIf { it.isNotBlank() }
      return if (host == "huggingface.co" && owner != null) owner else host
    }
  }
}
