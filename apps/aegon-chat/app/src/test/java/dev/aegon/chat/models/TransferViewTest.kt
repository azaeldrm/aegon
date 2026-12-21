package dev.aegon.chat.models

import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.ui.SampleData
import dev.aegon.chat.engine.PackProgress
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class TransferViewTest {
  private val preset = ModelCatalog.QWEN_35_2B
  private val source = File("/m/${preset.fileName}")

  private fun download(done: Long, total: Long) = PipelineProgress(
    stage = PipelineStage.DOWNLOADING,
    sourceFileName = preset.fileName,
    spec = preset.toDownloadSpec(),
    packProfile = PackProfile.Q3_M,
    downloadProgress = DownloadProgress(DownloadPhase.DOWNLOADING, done, total, 0L),
  )

  private fun optimize(fraction: Float) = PipelineProgress(
    stage = PipelineStage.PACKING,
    sourceFileName = preset.fileName,
    packProfile = PackProfile.Q3_M,
    packProgress = PackProgress(fraction, "native stage text"),
  )

  @Test
  fun bothStagesShareOneBar() {
    assertEquals(30, TransferView.ofProgress(download(50, 100), TransferOrigin.DOWNLOAD).percent)
    assertEquals(60, TransferView.ofProgress(optimize(0f), TransferOrigin.DOWNLOAD).percent)
    assertEquals(80, TransferView.ofProgress(optimize(0.5f), TransferOrigin.IMPORT).percent)
    assertEquals(100, TransferView.ofProgress(optimize(1f), TransferOrigin.DOWNLOAD).percent)
  }

  @Test
  fun aSingleStageUsesTheWholeBar() {
    assertEquals(50, TransferView.ofProgress(optimize(0.5f), TransferOrigin.EXISTING).percent)
    val ready = download(50, 100).copy(sourceFileName = "x-2B-q3_m.aegon", packProfile = null)
    assertEquals(50, TransferView.ofProgress(ready, TransferOrigin.DOWNLOAD).percent)
  }

  @Test
  fun unknownSizeGivesNoPercentage() {
    val view = TransferView.ofCopy("a.gguf", fraction = null, bytesCopied = 10, totalBytes = null, bytesPerSec = 0)
    assertNull(view.percent)
  }

  @Test
  fun nothingShownNamesAFileFormat() {
    val views = listOf(
      TransferView.ofProgress(download(1, 2), TransferOrigin.DOWNLOAD),
      TransferView.ofProgress(optimize(0.1f), TransferOrigin.EXISTING),
      TransferView.ofCopy(preset.fileName, 0.1f, 1, 10, 1),
      TransferView.ofPausedDownload(PendingDownload(preset.url, preset.fileName, 1, 2), PackProfile.Q4),
      TransferView.ofPausedOptimize(PipelineResult.PausedPack(source, PackProfile.Q3_M, true), TransferOrigin.IMPORT),
      TransferView.ofFailure(
        preset.fileName,
        "Packing failed for ${preset.fileName}: bad GGUF",
        true,
        PackProfile.Q3_M,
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
      assertEquals("qwen3.5-2b", v.name)
    }
  }

  @Test
  fun theNotificationShowsTheSameProgressAsTheApp() {
    val view = TransferView.ofProgress(optimize(0.5f), TransferOrigin.DOWNLOAD)
    assertEquals("qwen3.5-2b · 80 %", view.notificationTitle)
    assertEquals("Optimizing for device · q3_m", view.notificationText)
  }

  @Test
  fun anUnfinishedSourceIsHiddenUnlessItWasAlreadyInstalled() {
    val paused = PipelineResult.PausedPack(source, PackProfile.Q3_M, true)
    val imported = ModelManagerUiState(pausedPack = paused, transferOrigin = TransferOrigin.IMPORT)
    assertEquals(source.name, imported.unfinishedSourceName)
    assertNull(imported.copy(transferOrigin = TransferOrigin.EXISTING).unfinishedSourceName)
    assertNull(ModelManagerUiState().unfinishedSourceName)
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
    val aegonSpec = preset.toDownloadSpec()
    val ggufSpec = DownloadSpec(
      url = "https://example.com/custom-Q4_K_M.gguf",
      fileName = "custom-Q4_K_M.gguf",
    )
    assertEquals(DownloadStart.DOWNLOAD, DownloadStart.of(aegonSpec, targetExists = false, unfinishedSourceName = null))
    assertEquals(DownloadStart.NAME_TAKEN, DownloadStart.of(aegonSpec, targetExists = true, unfinishedSourceName = null))
    assertEquals(
      DownloadStart.DOWNLOAD,
      DownloadStart.of(aegonSpec, targetExists = true, unfinishedSourceName = null, allowReplace = true),
    )
    assertEquals(DownloadStart.NAME_TAKEN, DownloadStart.of(ggufSpec, targetExists = true, unfinishedSourceName = null))
    assertEquals(
      DownloadStart.OPTIMIZE_EXISTING,
      DownloadStart.of(ggufSpec, targetExists = true, unfinishedSourceName = ggufSpec.fileName),
    )
  }

  @Test
  fun aDownloadThatNeedsNoOptimizingIsListedWhenItFinishes() {
    val model = SampleData.qwen
    val state = ModelManagerUiState(activeTransfer = optimize(0f).copy(sourceFileName = model.file.name))
    assertTrue(state.finishedModels(listOf(model)).isEmpty())
    assertEquals(listOf(model), state.finishedModels(listOf(model), justFinished = model.file.name))
  }

  @Test
  fun sourceIsTheOwnerOrTheHost() {
    assertEquals("AegonInfer", TransferView.sourceOf(preset.url))
    assertEquals("example.com", TransferView.sourceOf("https://www.example.com/m/a.gguf"))
  }
}
