package dev.aegon.chat.models

import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.File
import java.io.InputStream
import java.security.MessageDigest

class DownloadPackPipelineTest {

  @get:Rule
  val tempFolder = TemporaryFolder()

  private fun writeDummyFile(file: File, size: Int = 1024): File {
    file.parentFile?.mkdirs()
    file.writeBytes(ByteArray(size) { (it % 251).toByte() })
    return file
  }

  private fun sha256Hex(bytes: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

  private fun inMemoryHttpClient(files: Map<String, ByteArray>): HttpFetchClient = HttpFetchClient { url, rangeStart, _ ->
    val data = files[url] ?: error("Unexpected URL: $url")
    val start = (rangeStart ?: 0L).toInt().coerceIn(0, data.size)
    val slice = data.copyOfRange(start, data.size)
    object : HttpResponse {
      override val statusCode: Int = if (start > 0) 206 else 200
      override val contentLength: Long = slice.size.toLong()
      override val contentRange: ContentRange? = if (start > 0) {
        ContentRange.ByteRange(start.toLong(), (data.size - 1).toLong(), data.size.toLong())
      } else {
        null
      }
      override val etag: String = "\"v1\""
      override val body: InputStream = ByteArrayInputStream(slice)
      override fun close() {}
    }
  }

  private fun fakeDrafterSpec(
    id: String = "test-drafter",
    configBytes: Long = 1_000L,
    weightsBytes: Long = 19_000L,
    format: DrafterFormat = DrafterFormat.QWEN_MTP,
  ): DrafterSpec = DrafterSpec(
    id = id,
    format = format,
    repoBaseUrl = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter",
    configUrl = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json",
    configExpectedBytes = configBytes,
    configExpectedSha256 = "a".repeat(64),
    weightsUrl = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/${format.weightsFileName}",
    weightsExpectedBytes = weightsBytes,
    weightsExpectedSha256 = "b".repeat(64),
  )

  private fun populateCompleteStaging(modelsDir: File, spec: DrafterSpec): File {
    val stage = DrafterStorage.stagingDir(modelsDir, spec.id).apply { mkdirs() }
    writeDummyFile(File(stage, DrafterStorage.CONFIG_FILE_NAME), spec.configExpectedBytes.toInt())
    writeDummyFile(File(stage, spec.weightsFileName), spec.weightsExpectedBytes.toInt())
    DrafterStorage.writeCompleteMarker(stage)
    return stage
  }

  @Test
  fun catalogAegonDownloadInstallsDirectlyAndPromotesDrafterWithoutPacking() = runTest {
    val modelsDir = tempFolder.newFolder("direct_aegon_ok")
    val aegonBytes = ByteArray(120_000) { (it * 17 + 3).toByte() }
    val drafter = fakeDrafterSpec(
      id = "qwen35-2b-mtp",
      configBytes = 2_000L,
      weightsBytes = 28_000L,
      format = DrafterFormat.QWEN_MTP,
    )
    val spec = DownloadSpec(
      url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-q3_m.aegon",
      fileName = "Qwen3.5-2B-q3_m.aegon",
      expectedBytes = aegonBytes.size.toLong(),
      expectedSha256 = sha256Hex(aegonBytes),
      drafter = drafter,
    )

    var drafterCalled = false
    val stages = mutableListOf<PipelineStage>()

    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = inMemoryHttpClient(mapOf(spec.url to aegonBytes)),
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      progressIntervalNanos = 0L,
    )
    val fakeDrafterRunner = DrafterDownloadRunner { dSpec, _, onProgress ->
      drafterCalled = true
      val stage = populateCompleteStaging(modelsDir, dSpec)
      onProgress(DownloadProgress(DownloadPhase.DOWNLOADING, dSpec.expectedBytes, dSpec.expectedBytes, 1_000_000L))
      DrafterDownloadResult.Success(stage, dSpec.expectedBytes)
    }

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      drafterRunner = fakeDrafterRunner,
    )

    val result = pipeline.runDownload(spec) { stages += it.stage }

    assertTrue("Companion drafter must be downloaded for catalog preset", drafterCalled)
    assertTrue("Expected Installed, got $result", result is PipelineResult.Installed)
    val installed = result as PipelineResult.Installed
    assertEquals(ModelFormat.AEGON, installed.format)
    assertEquals("Qwen3.5-2B-q3_m.aegon", installed.modelFile.name)
    assertEquals(aegonBytes.size.toLong(), installed.modelFile.length())
    assertTrue(PipelineStage.DOWNLOADING in stages)
    assertTrue(PipelineStage.VERIFYING in stages)

    val promotedDrafter = DrafterStorage.resolveCompleteDrafterDir(installed.modelFile)
    assertNotNull("Drafter must be promoted to .drafters/Qwen3.5-2B-q3_m/", promotedDrafter)
    assertEquals("Qwen3.5-2B-q3_m", promotedDrafter!!.name)
    assertFalse("Staging dir should be moved away", DrafterStorage.stagingDir(modelsDir, drafter.id).exists())
  }

  @Test
  fun customAegonUrlDownloadSucceedsAndRemovesAnyOrphanedDrafter() = runTest {
    val modelsDir = tempFolder.newFolder("custom_aegon_ok")
    val aegonBytes = ByteArray(64_000) { (it * 11).toByte() }
    val spec = DownloadSpec(
      url = "https://huggingface.co/AegonInfer/custom-repo/resolve/main/custom-q4.aegon",
      fileName = "custom-q4.aegon",
      expectedBytes = null,
      expectedSha256 = null,
    )

    // Pre-existing orphaned drafter matching stem must be cleaned up when no drafter is installed.
    val orphan = File(DrafterStorage.draftersRoot(modelsDir), "custom-q4").apply { mkdirs() }
    File(orphan, DrafterStorage.CONFIG_FILE_NAME).writeText("{}")
    File(orphan, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).writeBytes(ByteArray(16))
    DrafterStorage.writeCompleteMarker(orphan)

    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = inMemoryHttpClient(mapOf(spec.url to aegonBytes)),
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      progressIntervalNanos = 0L,
    )
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
    )

    val result = pipeline.runDownload(spec)
    assertTrue("Expected Installed, got $result", result is PipelineResult.Installed)
    val installed = result as PipelineResult.Installed
    assertEquals("custom-q4.aegon", installed.modelFile.name)
    assertEquals(aegonBytes.size.toLong(), installed.modelFile.length())
    assertFalse("Orphaned drafter must be removed", orphan.exists())
  }

  @Test
  fun ggufSpecIsRejectedImmediatelyBeforeNetworkOrDrafter() = runTest {
    val modelsDir = tempFolder.newFolder("reject_gguf")
    var httpCalled = false
    var drafterCalled = false

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = ModelDownloadRunner { _, _, _ ->
        httpCalled = true
        DownloadResult.Cancelled
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      drafterRunner = DrafterDownloadRunner { _, _, _ ->
        drafterCalled = true
        DrafterDownloadResult.Cancelled
      },
    )

    val spec = DownloadSpec(
      url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
      fileName = "Qwen3.5-2B-Q4_K_M.gguf",
      expectedBytes = 10_000L,
      drafter = fakeDrafterSpec(),
    )

    val result = pipeline.runDownload(spec)
    assertFalse(httpCalled)
    assertFalse(drafterCalled)
    assertTrue("Expected Failed, got $result", result is PipelineResult.Failed)
    val failed = result as PipelineResult.Failed
    assertEquals(ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE, failed.message)
    assertFalse(failed.canResumeDownload)

    // Non-AegonInfer source is also rejected before drafter or model download runs.
    val thirdPartySpec = DownloadSpec(
      url = "https://example.org/models/custom-q4.aegon",
      fileName = "custom-q4.aegon",
      expectedBytes = 10_000L,
      drafter = fakeDrafterSpec(),
    )
    val thirdPartyResult = pipeline.runDownload(thirdPartySpec)
    assertFalse(httpCalled)
    assertFalse(drafterCalled)
    assertTrue("Expected Failed, got $thirdPartyResult", thirdPartyResult is PipelineResult.Failed)
    assertEquals(
      DownloadSource.DISALLOWED_SOURCE_MESSAGE,
      (thirdPartyResult as PipelineResult.Failed).message,
    )
  }

  @Test
  fun cancelDuringDownloadCleansUpPartMetaAndUnsharedStaging() = runTest {
    val modelsDir = tempFolder.newFolder("cancel_aegon")
    val aegonBytes = ByteArray(300_000) { it.toByte() }
    val drafter = fakeDrafterSpec(id = "cancel-drafter", configBytes = 1_000L, weightsBytes = 9_000L)
    val spec = DownloadSpec(
      url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-q3_m.aegon",
      fileName = "Qwen3.5-2B-q3_m.aegon",
      expectedBytes = aegonBytes.size.toLong(),
      expectedSha256 = sha256Hex(aegonBytes),
      drafter = drafter,
    )

    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = inMemoryHttpClient(mapOf(spec.url to aegonBytes)),
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      progressIntervalNanos = 0L,
    )
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      drafterRunner = DrafterDownloadRunner { dSpec, _, _ ->
        DrafterDownloadResult.Success(populateCompleteStaging(modelsDir, dSpec), dSpec.expectedBytes)
      },
    )

    val control = PipelineControl()
    val result = pipeline.runDownload(spec, control) { p ->
      if ((p.downloadProgress?.bytesDone ?: 0L) >= 128_000L) control.cancel()
    }
    assertEquals(PipelineResult.Cancelled, result)
    assertFalse(downloader.partFileFor(spec.fileName).exists())
    assertFalse(downloader.metaFileFor(spec.fileName).exists())
    assertFalse(DrafterStorage.stagingDir(modelsDir, drafter.id).exists())
  }

  @Test
  fun sharedDrafterStagingSurvivesCancelOfOneProfileArtifact() = runTest {
    val modelsDir = tempFolder.newFolder("shared_drafter_cancel")
    val drafter = fakeDrafterSpec(id = "shared-drafter", configBytes = 1_000L, weightsBytes = 9_000L)
    val q3mArt = PrebuiltArtifact(
      profile = dev.aegon.chat.engine.PackProfile.Q3_M,
      fileName = "Qwen3.5-2B-q3_m.aegon",
      url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-q3_m.aegon",
      sizeBytes = 40_000L,
      sha256 = "c".repeat(64),
    )
    val q4Art = PrebuiltArtifact(
      profile = dev.aegon.chat.engine.PackProfile.Q4,
      fileName = "Qwen3.5-2B-q4.aegon",
      url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-q4.aegon",
      sizeBytes = 45_000L,
      sha256 = "d".repeat(64),
    )
    val preset = ModelPreset(
      id = "qwen35-2b-test",
      displayName = "Qwen3.5-2B",
      family = dev.aegon.chat.chat.ChatTemplateFamily.QWEN35,
      quant = "q3_m",
      fileName = q3mArt.fileName,
      url = q3mArt.url,
      sizeBytes = q3mArt.sizeBytes,
      sha256 = q3mArt.sha256,
      drafter = drafter,
      artifacts = mapOf(
        dev.aegon.chat.engine.PackProfile.Q3_M to q3mArt,
        dev.aegon.chat.engine.PackProfile.Q4 to q4Art,
      ),
    )
    val q3mSpec = preset.toDownloadSpec(dev.aegon.chat.engine.PackProfile.Q3_M)
    val q4Spec = preset.toDownloadSpec(dev.aegon.chat.engine.PackProfile.Q4)

    val stage = populateCompleteStaging(modelsDir, drafter)
    // Sibling profile (q4) has an active/paused .part download sharing the same drafter.
    File(modelsDir, "${q4Spec.fileName}${ModelDownloader.PART_SUFFIX}").writeBytes(ByteArray(32))

    val control = PipelineControl()
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = ModelDownloadRunner { _, dlControl, _ ->
        control.cancel()
        assertTrue(dlControl.isCancelled)
        DownloadResult.Cancelled
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      catalog = listOf(preset),
      drafterRunner = DrafterDownloadRunner { dSpec, _, _ ->
        DrafterDownloadResult.Success(stage, dSpec.expectedBytes)
      },
    )

    val cancelRes = pipeline.runDownload(q3mSpec, control)
    assertEquals(PipelineResult.Cancelled, cancelRes)
    assertTrue("Shared staging must survive while sibling q4 .part exists", DrafterStorage.isCompleteStagingDir(stage, drafter))
  }

  @Test
  fun drafterFailureIsNonFatalCleansUpStagingKeepsProgressMonotonicAndInstallsAegon() = runTest {
    val modelsDir = tempFolder.newFolder("drafter_nonfatal")
    val drafter = fakeDrafterSpec(id = "nonfatal-drafter", configBytes = 2_000L, weightsBytes = 18_000L)
    val aegonBytes = ByteArray(100_000) { 2 }
    val spec = DownloadSpec(
      url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-q3_m.aegon",
      fileName = "Qwen3.5-2B-q3_m.aegon",
      expectedBytes = aegonBytes.size.toLong(),
      expectedSha256 = sha256Hex(aegonBytes),
      drafter = drafter,
    )

    val warnings = mutableListOf<String>()
    val failingDrafterRunner = DrafterDownloadRunner { dSpec, _, onProgress ->
      val stage = DrafterStorage.stagingDir(modelsDir, dSpec.id).apply { mkdirs() }
      File(stage, "partial.part").writeBytes(ByteArray(5_000))
      onProgress(DownloadProgress(DownloadPhase.DOWNLOADING, 10_000L, dSpec.expectedBytes, 1_000_000L))
      DrafterDownloadResult.Failed(DownloadFailureKind.HTTP_ERROR, "HTTP 503")
    }
    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = inMemoryHttpClient(mapOf(spec.url to aegonBytes)),
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      progressIntervalNanos = 0L,
    )
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      drafterRunner = failingDrafterRunner,
      warnLog = { warnings += it },
    )

    val downloadDone = mutableListOf<Long>()
    val downloadFractions = mutableListOf<Float>()
    val res = pipeline.runDownload(spec) { p ->
      p.downloadProgress?.let { dp ->
        downloadDone += dp.bytesDone
        dp.fraction?.let { downloadFractions += it }
      }
    }

    assertTrue("Expected Installed despite drafter failure, got $res", res is PipelineResult.Installed)
    val installed = res as PipelineResult.Installed
    assertTrue(installed.modelFile.isFile)
    assertEquals(1, warnings.size)
    assertFalse("Failed drafter staging must be cleaned up", DrafterStorage.stagingDir(modelsDir, drafter.id).exists())
    assertNull("No drafter dir should be installed on failure", DrafterStorage.resolveCompleteDrafterDir(installed.modelFile))

    for (i in 1 until downloadDone.size) {
      assertTrue(
        "bytesDone went backwards at $i: ${downloadDone[i - 1]} -> ${downloadDone[i]}",
        downloadDone[i] >= downloadDone[i - 1],
      )
    }
    for (i in 1 until downloadFractions.size) {
      assertTrue(
        "fraction went backwards at $i: ${downloadFractions[i - 1]} -> ${downloadFractions[i]}",
        downloadFractions[i] >= downloadFractions[i - 1],
      )
    }
    assertEquals(120_000L, downloadDone.last())
  }

  @Test
  fun directAegonShaMismatchFailsDeletesPartialAndCleansUpStaging() = runTest {
    val modelsDir = tempFolder.newFolder("direct_aegon_bad_sha")
    val aegonBytes = ByteArray(80_000) { (it * 5).toByte() }
    val drafter = fakeDrafterSpec(id = "bad-sha-drafter", configBytes = 1_000L, weightsBytes = 9_000L)
    val spec = DownloadSpec(
      url = "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      fileName = "LFM3-1.7B-q4.aegon",
      expectedBytes = aegonBytes.size.toLong(),
      expectedSha256 = "0".repeat(64),
      drafter = drafter,
    )

    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = inMemoryHttpClient(mapOf(spec.url to aegonBytes)),
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
    )
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      drafterRunner = DrafterDownloadRunner { dSpec, _, _ ->
        DrafterDownloadResult.Success(populateCompleteStaging(modelsDir, dSpec), dSpec.expectedBytes)
      },
    )

    val result = pipeline.runDownload(spec)
    assertTrue("Expected Failed, got $result", result is PipelineResult.Failed)
    val failed = result as PipelineResult.Failed
    assertEquals(PipelineStage.DOWNLOADING, failed.stage)
    assertFalse(failed.canResumeDownload)
    assertTrue(failed.message.contains("SHA-256", ignoreCase = true))
    assertFalse(File(modelsDir, spec.fileName).exists())
    assertFalse(downloader.partFileFor(spec.fileName).exists())
    assertFalse(downloader.metaFileFor(spec.fileName).exists())
    assertFalse(DrafterStorage.stagingDir(modelsDir, drafter.id).exists())
  }

  @Test
  fun directAegonFreeSpaceCheckUsesActualSizesWithoutPackOverhead() = runTest {
    val modelsDir = tempFolder.newFolder("direct_aegon_space")
    val aegonBytes = ByteArray(100_000) { 1 }
    val drafter = fakeDrafterSpec(id = "space-drafter", configBytes = 5_000L, weightsBytes = 15_000L)
    val spec = DownloadSpec(
      url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-q3_m.aegon",
      fileName = "Qwen3.5-2B-q3_m.aegon",
      expectedBytes = aegonBytes.size.toLong(),
      expectedSha256 = sha256Hex(aegonBytes),
      drafter = drafter,
    )

    // Needs 100k + 20k + 1k = 121k (NOT 2x pack overhead).
    // 110k should fail before HTTP; 130k should succeed!
    var httpCalled = false
    val tooTight = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = ModelDownloader(
        modelsDir = modelsDir,
        httpClient = HttpFetchClient { _, _, _ ->
          httpCalled = true
          error("should not hit network")
        },
        freeSpaceProvider = { 110_000L },
        headroomBytes = 1_000L,
      ),
      freeSpaceProvider = { 110_000L },
      headroomBytes = 1_000L,
      drafterRunner = DrafterDownloadRunner { _, _, _ -> error("should not run drafter") },
    )
    val failRes = tooTight.runDownload(spec)
    assertFalse(httpCalled)
    assertTrue(failRes is PipelineResult.Failed)
    assertTrue((failRes as PipelineResult.Failed).message.contains("Not enough free storage"))

    val justEnough = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = ModelDownloader(
        modelsDir = modelsDir,
        httpClient = inMemoryHttpClient(mapOf(spec.url to aegonBytes)),
        freeSpaceProvider = { 130_000L },
        headroomBytes = 1_000L,
      ),
      freeSpaceProvider = { 130_000L },
      headroomBytes = 1_000L,
      drafterRunner = DrafterDownloadRunner { dSpec, _, _ ->
        DrafterDownloadResult.Success(populateCompleteStaging(modelsDir, dSpec), dSpec.expectedBytes)
      },
    )
    val okRes = justEnough.runDownload(spec)
    assertTrue("Expected Installed with 130k free (no pack overhead), got $okRes", okRes is PipelineResult.Installed)
  }

  @Test
  fun pauseAndResumeReusesStagedDrafterAndCompletesAegonDownload() = runTest {
    val modelsDir = tempFolder.newFolder("pause_resume_aegon")
    val aegonBytes = ByteArray(400_000) { (it * 7).toByte() }
    val drafter = fakeDrafterSpec(id = "resume-drafter", configBytes = 2_000L, weightsBytes = 18_000L)
    val spec = DownloadSpec(
      url = "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-q3_m.aegon",
      fileName = "Qwen3.5-2B-q3_m.aegon",
      expectedBytes = aegonBytes.size.toLong(),
      expectedSha256 = sha256Hex(aegonBytes),
      drafter = drafter,
    )

    var drafterDownloadCalls = 0
    val requestLog = mutableListOf<Long?>()
    val client = HttpFetchClient { url, rangeStart, _ ->
      requestLog += rangeStart
      inMemoryHttpClient(mapOf(spec.url to aegonBytes)).open(url, rangeStart, null)
    }
    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = client,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      progressIntervalNanos = 0L,
    )
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      drafterRunner = DrafterDownloadRunner { dSpec, _, _ ->
        drafterDownloadCalls++
        DrafterDownloadResult.Success(populateCompleteStaging(modelsDir, dSpec), dSpec.expectedBytes)
      },
    )

    val pauseControl = PipelineControl()
    val paused = pipeline.runDownload(spec, pauseControl) { p ->
      if ((p.downloadProgress?.bytesDone ?: 0L) >= 180_000L) pauseControl.pause()
    }
    assertTrue("Expected PausedDownload, got $paused", paused is PipelineResult.PausedDownload)
    assertEquals(1, drafterDownloadCalls)

    val resumed = pipeline.runDownload(spec)
    assertTrue("Expected Installed on resume, got $resumed", resumed is PipelineResult.Installed)
    assertEquals("Completed staged drafter must be reused on resume", 1, drafterDownloadCalls)
    assertTrue("Resumed HTTP request should send Range offset", (requestLog.last() ?: 0L) > 0L)
    assertNotNull(DrafterStorage.resolveCompleteDrafterDir((resumed as PipelineResult.Installed).modelFile))
  }
}
