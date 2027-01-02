package dev.aegon.chat.models

import dev.aegon.chat.ModelManagerUiState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TransferViewTest {
  private val preset = ModelCatalog.QWEN_35_2B

  private fun download(done: Long, total: Long) = PipelineProgress(
    stage = PipelineStage.DOWNLOADING,
    sourceFileName = preset.fileName,
    spec = preset.toDownloadSpec(),
    downloadProgress = DownloadProgress(DownloadPhase.DOWNLOADING, done, total, 0L),
  )

  @Test
  fun singleStageDownloadAndCopyUseTheWholeBar() {
    assertEquals(50, TransferView.ofProgress(download(50, 100), TransferOrigin.DOWNLOAD).percent)
    assertEquals(100, TransferView.ofProgress(download(100, 100), TransferOrigin.DOWNLOAD).percent)
    val copy = TransferView.ofCopy("x-2B-q4.aegon", 0.4f, 40, 100, 0)
    assertEquals(40, copy.percent)
    assertEquals("x-2b", copy.name)
  }

  @Test
  fun unknownSizeGivesNoPercentage() {
    val view = TransferView.ofCopy("a.aegon", fraction = null, bytesCopied = 10, totalBytes = null, bytesPerSec = 0)
    assertNull(view.percent)
  }

  @Test
  fun nothingShownNamesAFileFormatDuringNormalTransfers() {
    val views = listOf(
      TransferView.ofProgress(download(1, 2), TransferOrigin.DOWNLOAD),
      TransferView.ofCopy(preset.fileName, 0.1f, 1, 10, 1),
      TransferView.ofPausedDownload(PendingDownload(preset.url, preset.fileName, 1, 2)),
      TransferView.ofFailure(
        preset.fileName,
        "Download failed for ${preset.fileName}: connection reset",
        TransferOrigin.DOWNLOAD,
      ),
    )
    val banned = Regex("gguf|\\.aegon|\\bpack", RegexOption.IGNORE_CASE)
    views.forEach { v ->
      val text = listOfNotNull(
        v.name,
        v.firstStage,
        v.headline,
        v.detail,
        v.source,
        v.notificationTitle,
        v.notificationText,
      ).joinToString("\n")
      assertFalse(text, banned.containsMatchIn(text))
      assertEquals("XS · qwen3.5-2b", v.name)
    }
  }

  @Test
  fun theNotificationShowsTheSameProgressAsTheApp() {
    val view = TransferView.ofProgress(download(50_000_000L, 100_000_000L), TransferOrigin.DOWNLOAD)
    assertEquals("XS · qwen3.5-2b · 50 %", view.notificationTitle)
    assertEquals("Downloading · 50 / 100 MB", view.notificationText)
  }

  @Test
  fun xsTransferViewUsesTierFirstName() {
    val copy = TransferView.ofCopy("Gemma-4-E2B-XS.aegon", 0.5f, 50, 100, 0)
    assertEquals("XS · gemma-4-e2b", copy.name)
    assertEquals("XS · gemma-4-e2b · 50 %", copy.notificationTitle)
  }

  @Test
  fun aFailedDownloadIsNotListedTwice() {
    val pending = PendingDownload(preset.url, preset.fileName, 10, 100)
    val state = ModelManagerUiState(
      pendingDownloads = listOf(pending),
      transferError = "Connection closed early.",
      failedSpec = preset.toDownloadSpec(),
      failedCanResume = true,
    )
    assertEquals(TransferStatus.FAILED, state.transfer?.status)
    assertTrue(state.pausedDownloads.isEmpty())
    assertEquals(listOf(pending), state.copy(transferError = null, failedSpec = null).pausedDownloads)
  }

  @Test
  fun anInstalledModelIsNeverReplacedByADownloadUnlessAllowed() {
    assertEquals(DownloadStart.DOWNLOAD, DownloadStart.of(targetExists = false))
    assertEquals(DownloadStart.NAME_TAKEN, DownloadStart.of(targetExists = true))
    assertEquals(DownloadStart.DOWNLOAD, DownloadStart.of(targetExists = true, allowReplace = true))
  }

  @Test
  fun sourceIsTheOwnerOrTheHost() {
    assertEquals("AegonInfer", TransferView.sourceOf(preset.url))
    assertEquals("example.com", TransferView.sourceOf("https://www.example.com/m/a.aegon"))
  }
}
