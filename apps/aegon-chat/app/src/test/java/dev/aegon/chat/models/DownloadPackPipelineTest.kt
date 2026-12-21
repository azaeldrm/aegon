package dev.aegon.chat.models

import dev.aegon.chat.engine.DownloadPackChoice
import dev.aegon.chat.engine.ModelPacker
import dev.aegon.chat.engine.PackControl
import dev.aegon.chat.engine.PackNaming
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.engine.PackProgress
import dev.aegon.chat.engine.PackResult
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

  private fun ggufSpec(
    fileName: String = "Qwen3.5-2B-Q4_K_M.gguf",
    expectedBytes: Long = 10_000L,
  ): DownloadSpec = DownloadSpec(
    url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/$fileName",
    fileName = fileName,
    expectedBytes = expectedBytes,
  )

  private fun writeDummyFile(file: File, size: Int = 1024): File {
    file.parentFile?.mkdirs()
    file.writeBytes(ByteArray(size) { (it % 251).toByte() })
    return file
  }

  @Test
  fun downloadThenPackInstallsAegonAndDeletesTempGguf() = runTest {
    val modelsDir = tempFolder.newFolder("models")
    val stages = mutableListOf<PipelineStage>()
    var packerCalled = false

    val fakeDownloader = ModelDownloadRunner { spec, _, onProgress ->
      onProgress(DownloadProgress(DownloadPhase.DOWNLOADING, 5_000L, 10_000L, 2_000_000L))
      onProgress(DownloadProgress(DownloadPhase.VERIFYING, 10_000L, 10_000L, 0L))
      val file = writeDummyFile(File(modelsDir, spec.fileName), 10_000)
      DownloadResult.Success(file, file.length(), "abc123")
    }

    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        packerCalled = true
        assertEquals(PackProfile.Q3_M, profile)
        assertNull(visionFile)
        onProgress(PackProgress(0.5f, "packing layer 12/24"))
        onProgress(PackProgress(1.0f, "finalizing"))
        writeDummyFile(outputFile, 7_000)
        return PackResult.Success(outputFile, outputFile.length())
      }
    }

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = fakeDownloader,
      packer = fakePacker,
      freeSpaceProvider = { 10L * 1024L * 1024L * 1024L },
      headroomBytes = 1_000L,
    )

    val result = pipeline.runDownloadAndPack(
      spec = ggufSpec(),
      packChoice = DownloadPackChoice.Q3_M,
      onProgress = { stages += it.stage },
    )

    assertTrue(packerCalled)
    assertTrue(result is PipelineResult.Installed)
    val installed = result as PipelineResult.Installed
    assertEquals(ModelFormat.AEGON, installed.format)
    assertEquals("Qwen3.5-2B-q3_m.aegon", installed.modelFile.name)
    assertTrue(installed.modelFile.exists())
    assertTrue(installed.packedFromGguf)
    assertTrue(installed.deletedSourceGguf)
    assertFalse(File(modelsDir, "Qwen3.5-2B-Q4_K_M.gguf").exists())

    assertTrue(PipelineStage.DOWNLOADING in stages)
    assertTrue(PipelineStage.VERIFYING in stages)
    assertTrue(PipelineStage.PACKING in stages)
  }

  @Test
  fun keepRawSkipsPackerAndInstallsGguf() = runTest {
    val modelsDir = tempFolder.newFolder("models")
    var packerCalled = false

    val fakeDownloader = ModelDownloadRunner { spec, _, _ ->
      val file = writeDummyFile(File(modelsDir, spec.fileName), 10_000)
      DownloadResult.Success(file, file.length(), null)
    }
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        packerCalled = true
        return PackResult.Failed("should not be called")
      }
    }

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = fakeDownloader,
      packer = fakePacker,
      freeSpaceProvider = { 10L * 1024L * 1024L * 1024L },
      headroomBytes = 1_000L,
    )

    val result = pipeline.runDownloadAndPack(
      spec = ggufSpec(),
      packChoice = DownloadPackChoice.KEEP_RAW,
    )

    assertFalse(packerCalled)
    assertTrue(result is PipelineResult.Installed)
    val installed = result as PipelineResult.Installed
    assertEquals(ModelFormat.GGUF, installed.format)
    assertFalse(installed.packedFromGguf)
    assertTrue(installed.modelFile.exists())
  }

  @Test
  fun cancelDuringDownloadNeverInvokesPacker() = runTest {
    val modelsDir = tempFolder.newFolder("models")
    var packerCalled = false
    val control = PipelineControl()

    val fakeDownloader = ModelDownloadRunner { _, dlControl, _ ->
      control.cancel()
      assertTrue(dlControl.isCancelled)
      DownloadResult.Cancelled
    }
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        packerCalled = true
        return PackResult.Failed("should not be called")
      }
    }

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = fakeDownloader,
      packer = fakePacker,
      freeSpaceProvider = { 10L * 1024L * 1024L * 1024L },
      headroomBytes = 1_000L,
    )

    val result = pipeline.runDownloadAndPack(
      spec = ggufSpec(),
      packChoice = DownloadPackChoice.Q3_M,
      control = control,
    )

    assertFalse(packerCalled)
    assertTrue(result is PipelineResult.Cancelled)
  }

  @Test
  fun cancelDuringPackDeletesPartialAegonAndRespectsKeepSourceChoice() = runTest {
    val modelsDir = tempFolder.newFolder("models")
    val controlKeep = PipelineControl()

    val fakeDownloader = ModelDownloadRunner { spec, _, _ ->
      val file = writeDummyFile(File(modelsDir, spec.fileName), 4_000)
      DownloadResult.Success(file, file.length(), null)
    }

    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        // Simulate partial output written before cancel
        writeDummyFile(File(outputFile.parentFile, "${outputFile.name}.tmp"), 512)
        controlKeep.cancel(keepSourceGguf = true)
        assertTrue(control.isCancelled)
        return PackResult.Cancelled
      }
    }

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = fakeDownloader,
      packer = fakePacker,
      freeSpaceProvider = { 10L * 1024L * 1024L * 1024L },
      headroomBytes = 500L,
    )

    val resKeep = pipeline.runDownloadAndPack(
      spec = ggufSpec("model-keep-Q4_K_M.gguf", 4_000L),
      packChoice = DownloadPackChoice.Q3_M,
      control = controlKeep,
    )
    assertTrue(resKeep is PipelineResult.Cancelled)
    assertNotNull((resKeep as PipelineResult.Cancelled).keptSourceFile)
    assertTrue(File(modelsDir, "model-keep-Q4_K_M.gguf").exists())
    assertFalse(File(modelsDir, "model-keep-q3_m.aegon.tmp").exists())

    // Now test cancel with keepSourceGguf = false
    val controlDelete = PipelineControl()
    val fakePackerDelete = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        writeDummyFile(File(outputFile.parentFile, "${outputFile.name}.tmp"), 512)
        controlDelete.cancel(keepSourceGguf = false)
        return PackResult.Cancelled
      }
    }
    val pipelineDelete = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = fakeDownloader,
      packer = fakePackerDelete,
      freeSpaceProvider = { 10L * 1024L * 1024L * 1024L },
      headroomBytes = 500L,
    )
    val resDelete = pipelineDelete.runDownloadAndPack(
      spec = ggufSpec("model-del-Q4_K_M.gguf", 4_000L),
      packChoice = DownloadPackChoice.Q3_M,
      control = controlDelete,
    )
    assertTrue(resDelete is PipelineResult.Cancelled)
    assertNull((resDelete as PipelineResult.Cancelled).keptSourceFile)
    assertFalse(File(modelsDir, "model-del-Q4_K_M.gguf").exists())
    assertFalse(File(modelsDir, "model-del-q3_m.aegon.tmp").exists())
  }

  @Test
  fun pauseDuringPackPreservesGgufAndReturnsPausedPack() = runTest {
    val modelsDir = tempFolder.newFolder("models")
    val pipelineControl = PipelineControl()

    val fakeDownloader = ModelDownloadRunner { spec, _, _ ->
      val file = writeDummyFile(File(modelsDir, spec.fileName), 4_000)
      DownloadResult.Success(file, file.length(), null)
    }
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        writeDummyFile(File(outputFile.parentFile, "${outputFile.name}.tmp"), 512)
        pipelineControl.pause()
        assertTrue(control.isCancelled)
        return PackResult.Cancelled
      }
    }

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = fakeDownloader,
      packer = fakePacker,
      freeSpaceProvider = { 10L * 1024L * 1024L * 1024L },
      headroomBytes = 500L,
    )

    val result = pipeline.runDownloadAndPack(
      spec = ggufSpec("gemma-4-E2B-it-Q4_K_M.gguf", 4_000L),
      packChoice = DownloadPackChoice.Q4,
      control = pipelineControl,
    )
    assertTrue(result is PipelineResult.PausedPack)
    val paused = result as PipelineResult.PausedPack
    assertTrue(paused.sourceGgufFile.exists())
    assertEquals(PackProfile.Q4, paused.profile)
    assertFalse(File(modelsDir, "gemma-4-E2B-it-q4.aegon.tmp").exists())
  }

  @Test
  fun packFailureKeepsGgufAndReportsError() = runTest {
    val modelsDir = tempFolder.newFolder("models")
    val fakeDownloader = ModelDownloadRunner { spec, _, _ ->
      val file = writeDummyFile(File(modelsDir, spec.fileName), 4_000)
      DownloadResult.Success(file, file.length(), null)
    }
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        writeDummyFile(File(outputFile.parentFile, "${outputFile.name}.tmp"), 256)
        return PackResult.Failed("Unsupported architecture")
      }
    }

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = fakeDownloader,
      packer = fakePacker,
      freeSpaceProvider = { 10L * 1024L * 1024L * 1024L },
      headroomBytes = 500L,
    )

    val result = pipeline.runDownloadAndPack(
      spec = ggufSpec("custom-Q4_K_M.gguf", 4_000L),
      packChoice = DownloadPackChoice.Q3_M,
    )

    assertTrue(result is PipelineResult.Failed)
    val failed = result as PipelineResult.Failed
    assertEquals(PipelineStage.PACKING, failed.stage)
    assertTrue(failed.message.contains("Unsupported architecture"))
    assertNotNull(failed.keptSourceFile)
    assertTrue(failed.keptSourceFile!!.exists())
    assertFalse(File(modelsDir, "custom-q3_m.aegon.tmp").exists())
  }

  @Test
  fun freeSpaceCheckAccountsForGgufPlusPackedOutput() = runTest {
    val modelsDir = tempFolder.newFolder("models")
    var downloadCalled = false
    val fakeDownloader = ModelDownloadRunner { spec, _, _ ->
      downloadCalled = true
      val file = writeDummyFile(File(modelsDir, spec.fileName), 10_000)
      DownloadResult.Success(file, file.length(), null)
    }
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult = PackResult.Failed("should not reach pack")
    }

    // GGUF = 10_000, q3_m estimated output = 8_500, headroom = 1_000 => needs 19_500.
    // Give 12_000 free (enough for raw GGUF, NOT enough for GGUF + packed output).
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = fakeDownloader,
      packer = fakePacker,
      freeSpaceProvider = { 12_000L },
      headroomBytes = 1_000L,
    )

    val result = pipeline.runDownloadAndPack(
      spec = ggufSpec(expectedBytes = 10_000L),
      packChoice = DownloadPackChoice.Q3_M,
    )

    assertFalse(downloadCalled)
    assertTrue(result is PipelineResult.Failed)
    assertTrue((result as PipelineResult.Failed).message.contains("Not enough free storage"))
  }

  @Test
  fun packNamingProducesCleanAegonLabelParsedByModelLabelParser() {
    val packedName = PackNaming.packedOutputFileName("Qwen3.5-2B-Q4_K_M.gguf", PackProfile.Q3_M)
    assertEquals("Qwen3.5-2B-q3_m.aegon", packedName)

    val parsed = ModelLabelParser.parse(packedName)
    assertEquals("Qwen3.5-2B", parsed.familyLabel)
    assertEquals("q3_m", parsed.quantTag)
    assertEquals(ModelFormat.AEGON, parsed.format)

    val gemmaPacked = PackNaming.packedOutputFileName("gemma-4-E2B-it-Q4_K_M.gguf", PackProfile.Q4)
    assertEquals("gemma-4-E2B-it-q4.aegon", gemmaPacked)
    val parsedGemma = ModelLabelParser.parse(gemmaPacked)
    assertEquals("Gemma 4 E2B", parsedGemma.familyLabel)
    assertEquals("q4", parsedGemma.quantTag)
    assertEquals(ModelFormat.AEGON, parsedGemma.format)
  }

  @Test
  fun standalonePackOnlySupportsKeepAndDeleteSource() = runTest {
    val modelsDir = tempFolder.newFolder("models")
    val sourceKeep = writeDummyFile(File(modelsDir, "local-model-Q4_K_M.gguf"), 5_000)
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        writeDummyFile(outputFile, 3_500)
        return PackResult.Success(outputFile, outputFile.length())
      }
    }
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = ModelDownloadRunner { _, _, _ -> DownloadResult.Cancelled },
      packer = fakePacker,
      freeSpaceProvider = { 10L * 1024L * 1024L * 1024L },
      headroomBytes = 500L,
    )

    val keptRes = pipeline.runPackOnly(
      sourceGgufFile = sourceKeep,
      profile = PackProfile.Q3_S,
      deleteSourceOnComplete = false,
    )
    assertTrue(keptRes is PipelineResult.Installed)
    val keptInstalled = keptRes as PipelineResult.Installed
    assertFalse(keptInstalled.deletedSourceGguf)
    assertTrue(sourceKeep.exists())
    assertTrue(keptInstalled.modelFile.exists())
    assertEquals("local-model-q3_s.aegon", keptInstalled.modelFile.name)

    val delRes = pipeline.runPackOnly(
      sourceGgufFile = sourceKeep,
      profile = PackProfile.Q4,
      deleteSourceOnComplete = true,
    )
    assertTrue(delRes is PipelineResult.Installed)
    assertTrue((delRes as PipelineResult.Installed).deletedSourceGguf)
    assertFalse(sourceKeep.exists())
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

  private fun twoFileSpec(
    mainBytes: ByteArray,
    visionBytes: ByteArray,
    mainSha: String = sha256Hex(mainBytes),
    visionSha: String = sha256Hex(visionBytes),
  ): DownloadSpec = DownloadSpec(
    url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
    fileName = "Qwen3.5-2B-Q4_K_M.gguf",
    expectedBytes = mainBytes.size.toLong(),
    expectedSha256 = mainSha,
    vision = VisionFileSpec(
      url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf",
      fileName = "Qwen3.5-2B-mmproj-F16.gguf",
      expectedBytes = visionBytes.size.toLong(),
      expectedSha256 = visionSha,
    ),
  )

  @Test
  fun twoFileDownloadAndPackUsesCombinedProgressPassesBothAndCleansUpBoth() = runTest {
    val modelsDir = tempFolder.newFolder("two_file_ok")
    val visionBytes = ByteArray(40_000) { (it * 7).toByte() }
    val mainBytes = ByteArray(100_000) { (it * 13).toByte() }
    val spec = twoFileSpec(mainBytes, visionBytes)

    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = inMemoryHttpClient(mapOf(spec.url to mainBytes, spec.vision!!.url to visionBytes)),
      freeSpaceProvider = { 10_000_000L },
      headroomBytes = 1_000L,
      progressIntervalNanos = 0L,
    )
    var receivedVision: File? = null
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        receivedVision = visionFile
        assertTrue(inputFile.isFile)
        assertTrue(visionFile != null && visionFile.isFile)
        writeDummyFile(outputFile, 80_000)
        return PackResult.Success(outputFile, outputFile.length())
      }
    }
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      packer = fakePacker,
      freeSpaceProvider = { 10_000_000L },
      headroomBytes = 1_000L,
    )

    val progressTotals = mutableListOf<Long?>()
    val progressDone = mutableListOf<Long>()
    val result = pipeline.runDownloadAndPack(spec, DownloadPackChoice.Q3_M) { p ->
      p.downloadProgress?.let {
        progressTotals += it.totalBytes
        progressDone += it.bytesDone
      }
    }

    assertTrue("Expected Installed, got $result", result is PipelineResult.Installed)
    assertNotNull(receivedVision)
    assertTrue(progressTotals.all { it == 140_000L })
    assertEquals(140_000L, progressDone.last())
    // Only the final packed .aegon remains; both temporary GGUF files were deleted.
    assertEquals(listOf("Qwen3.5-2B-q3_m.aegon"), modelsDir.listFiles()?.map { it.name })
  }

  @Test
  fun twoFileDownloadChecksCombinedFreeSpace() = runTest {
    val modelsDir = tempFolder.newFolder("two_file_space")
    val visionBytes = ByteArray(40_000)
    val mainBytes = ByteArray(100_000)
    val spec = twoFileSpec(mainBytes, visionBytes)
    var httpCalled = false
    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = HttpFetchClient { _, _, _ ->
        httpCalled = true
        error("should not be called")
      },
      freeSpaceProvider = { 200_000L },
      headroomBytes = 1_000L,
    )
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult = PackResult.Failed("should not reach pack")
    }
    // Needs: (100k + 40k) download + (85k + 40k) packed + 1k headroom = 266k. 200k is enough for main-only, not both.
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      packer = fakePacker,
      freeSpaceProvider = { 200_000L },
      headroomBytes = 1_000L,
    )
    val res = pipeline.runDownloadAndPack(spec, DownloadPackChoice.Q3_M)
    assertFalse(httpCalled)
    assertTrue(res is PipelineResult.Failed)
    assertTrue((res as PipelineResult.Failed).message.contains("Not enough free storage"))
  }

  @Test
  fun twoFilePauseAndResumeDuringEachFileCompletesCleanly() = runTest {
    val modelsDir = tempFolder.newFolder("two_file_resume")
    val visionBytes = ByteArray(300_000) { (it * 3).toByte() }
    val mainBytes = ByteArray(400_000) { (it * 5).toByte() }
    val spec = twoFileSpec(mainBytes, visionBytes)
    val requestLog = mutableListOf<Pair<String, Long?>>()
    val client = HttpFetchClient { url, rangeStart, _ ->
      requestLog += url to rangeStart
      inMemoryHttpClient(mapOf(spec.url to mainBytes, spec.vision!!.url to visionBytes)).open(url, rangeStart, null)
    }
    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = client,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      progressIntervalNanos = 0L,
    )
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        assertEquals(mainBytes.size.toLong(), inputFile.length())
        assertEquals(visionBytes.size.toLong(), visionFile?.length())
        writeDummyFile(outputFile, 250_000)
        return PackResult.Success(outputFile, outputFile.length())
      }
    }
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      packer = fakePacker,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
    )

    // Pause during file 1 (vision).
    val pause1 = PipelineControl()
    val res1 = pipeline.runDownloadAndPack(spec, DownloadPackChoice.Q3_M, pause1) { p ->
      if ((p.downloadProgress?.bytesDone ?: 0L) >= 128_000L) {
        pause1.pause()
      }
    }
    assertTrue("Expected PausedDownload on file 1, got $res1", res1 is PipelineResult.PausedDownload)
    assertEquals(700_000L, (res1 as PipelineResult.PausedDownload).totalBytes)

    // Resume, finish file 1, then pause during file 2 (main).
    val pause2 = PipelineControl()
    val res2 = pipeline.runDownloadAndPack(spec, DownloadPackChoice.Q3_M, pause2) { p ->
      if ((p.downloadProgress?.bytesDone ?: 0L) >= 428_000L) {
        pause2.pause()
      }
    }
    assertTrue("Expected PausedDownload on file 2, got $res2", res2 is PipelineResult.PausedDownload)
    assertTrue(File(modelsDir, spec.vision!!.fileName).isFile)

    // Resume again: must NOT re-download vision file; resumes main file and finishes cleanly.
    val beforeFinalRequests = requestLog.size
    val res3 = pipeline.runDownloadAndPack(spec, DownloadPackChoice.Q3_M)
    assertTrue("Expected Installed after second resume, got $res3", res3 is PipelineResult.Installed)
    val finalRequests = requestLog.drop(beforeFinalRequests)
    assertEquals(1, finalRequests.size)
    assertEquals(spec.url, finalRequests.single().first)
    assertTrue((finalRequests.single().second ?: 0L) > 0L)
    assertEquals(listOf("Qwen3.5-2B-q3_m.aegon"), modelsDir.listFiles()?.map { it.name })
  }

  @Test
  fun twoFileCancelAtEachStageLeavesNoOrphanFiles() = runTest {
    val visionBytes = ByteArray(300_000) { it.toByte() }
    val mainBytes = ByteArray(400_000) { (it * 2).toByte() }
    val spec = twoFileSpec(mainBytes, visionBytes)

    // 1) Cancel during file 1 (vision)
    val dir1 = tempFolder.newFolder("cancel_f1")
    val pipe1 = DownloadPackPipeline(
      modelsDir = dir1,
      downloader = ModelDownloader(
        modelsDir = dir1,
        httpClient = inMemoryHttpClient(mapOf(spec.url to mainBytes, spec.vision!!.url to visionBytes)),
        freeSpaceProvider = { 50_000_000L },
        headroomBytes = 1_000L,
        progressIntervalNanos = 0L,
      ),
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult = PackResult.Failed("should not pack")
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
    )
    val c1 = PipelineControl()
    val r1 = pipe1.runDownloadAndPack(spec, DownloadPackChoice.Q3_M, c1) { p ->
      if ((p.downloadProgress?.bytesDone ?: 0L) >= 128_000L) c1.cancel()
    }
    assertTrue(r1 is PipelineResult.Cancelled)
    assertTrue("Orphans after cancel on file 1: ${dir1.listFiles()?.map { it.name }}", dir1.listFiles().isNullOrEmpty())

    // 2) Cancel during file 2 (main) — completed vision file MUST also be removed
    val dir2 = tempFolder.newFolder("cancel_f2")
    val visionUrl = requireNotNull(spec.vision).url
    val pipe2 = DownloadPackPipeline(
      modelsDir = dir2,
      downloader = ModelDownloader(
        modelsDir = dir2,
        httpClient = inMemoryHttpClient(mapOf(spec.url to mainBytes, visionUrl to visionBytes)),
        freeSpaceProvider = { 50_000_000L },
        headroomBytes = 1_000L,
        progressIntervalNanos = 0L,
      ),
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult = PackResult.Failed("should not pack")
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
    )
    val c2 = PipelineControl()
    val r2 = pipe2.runDownloadAndPack(spec, DownloadPackChoice.Q3_M, c2) { p ->
      if ((p.downloadProgress?.bytesDone ?: 0L) >= 428_000L) c2.cancel()
    }
    assertTrue(r2 is PipelineResult.Cancelled)
    assertTrue("Orphans after cancel on file 2: ${dir2.listFiles()?.map { it.name }}", dir2.listFiles().isNullOrEmpty())

    // 3) Cancel during packing (keepSourceGguf = false) — both GGUFs and .aegon.tmp removed
    val dir3 = tempFolder.newFolder("cancel_pack")
    val c3 = PipelineControl()
    val pipe3 = DownloadPackPipeline(
      modelsDir = dir3,
      downloader = ModelDownloader(
        modelsDir = dir3,
        httpClient = inMemoryHttpClient(mapOf(spec.url to mainBytes, visionUrl to visionBytes)),
        freeSpaceProvider = { 50_000_000L },
        headroomBytes = 1_000L,
        progressIntervalNanos = 0L,
      ),
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult {
          writeDummyFile(File(outputFile.parentFile, "${outputFile.name}.tmp"), 512)
          c3.cancel(keepSourceGguf = false)
          return PackResult.Cancelled
        }
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
    )
    val r3 = pipe3.runDownloadAndPack(spec, DownloadPackChoice.Q3_M, c3)
    assertTrue(r3 is PipelineResult.Cancelled)
    assertTrue("Orphans after cancel on pack: ${dir3.listFiles()?.map { it.name }}", dir3.listFiles().isNullOrEmpty())
  }

  @Test
  fun twoFileHashFailureOnEitherFileLeavesNoOrphanFiles() = runTest {
    val visionBytes = ByteArray(64_000) { (it * 11).toByte() }
    val mainBytes = ByteArray(80_000) { (it * 19).toByte() }
    val badSha = "0".repeat(64)

    // 1) Hash failure on vision file (file 1)
    val dir1 = tempFolder.newFolder("hash_fail_vision")
    val specBadVision = twoFileSpec(mainBytes, visionBytes, visionSha = badSha)
    val pipe1 = DownloadPackPipeline(
      modelsDir = dir1,
      downloader = ModelDownloader(
        modelsDir = dir1,
        httpClient = inMemoryHttpClient(mapOf(specBadVision.url to mainBytes, specBadVision.vision!!.url to visionBytes)),
        freeSpaceProvider = { 50_000_000L },
        headroomBytes = 1_000L,
      ),
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult = PackResult.Failed("should not pack")
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
    )
    val res1 = pipe1.runDownloadAndPack(specBadVision, DownloadPackChoice.Q3_M)
    assertTrue(res1 is PipelineResult.Failed)
    assertFalse((res1 as PipelineResult.Failed).canResumeDownload)
    assertTrue("Orphans after vision hash fail: ${dir1.listFiles()?.map { it.name }}", dir1.listFiles().isNullOrEmpty())

    // 2) Hash failure on main file (file 2) — completed vision file must also be removed
    val dir2 = tempFolder.newFolder("hash_fail_main")
    val specBadMain = twoFileSpec(mainBytes, visionBytes, mainSha = badSha)
    val pipe2 = DownloadPackPipeline(
      modelsDir = dir2,
      downloader = ModelDownloader(
        modelsDir = dir2,
        httpClient = inMemoryHttpClient(mapOf(specBadMain.url to mainBytes, specBadMain.vision!!.url to visionBytes)),
        freeSpaceProvider = { 50_000_000L },
        headroomBytes = 1_000L,
      ),
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult = PackResult.Failed("should not pack")
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
    )
    val res2 = pipe2.runDownloadAndPack(specBadMain, DownloadPackChoice.Q3_M)
    assertTrue(res2 is PipelineResult.Failed)
    assertFalse((res2 as PipelineResult.Failed).canResumeDownload)
    assertTrue("Orphans after main hash fail: ${dir2.listFiles()?.map { it.name }}", dir2.listFiles().isNullOrEmpty())
  }

  @Test
  fun runPackOnlyAutoUsesFullSizeCompanionVisionFileAndCleansItWithoutDeletingKeptMainGguf() = runTest {
    val modelsDir = tempFolder.newFolder("optimize_existing_vision")
    val visionSpec = VisionFileSpec(
      url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf",
      fileName = "Qwen3.5-2B-mmproj-F16.gguf",
      expectedBytes = 4_000L,
      expectedSha256 = "a".repeat(64),
    )
    val testPreset = ModelPreset(
      id = "qwen35-2b-gguf-test",
      displayName = "Qwen3.5-2B",
      family = dev.aegon.chat.chat.ChatTemplateFamily.QWEN35,
      quant = "Q4_K_M",
      fileName = "Qwen3.5-2B-Q4_K_M.gguf",
      url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
      sizeBytes = 10_000L,
      format = ModelFormat.GGUF,
      vision = visionSpec,
    )
    val mainGguf = writeDummyFile(File(modelsDir, testPreset.fileName), 10_000)
    val visionGguf = writeDummyFile(File(modelsDir, visionSpec.fileName), 4_000)

    val seenVisionFiles = mutableListOf<File?>()
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        seenVisionFiles += visionFile
        writeDummyFile(outputFile, 8_000)
        return PackResult.Success(outputFile, outputFile.length())
      }
    }
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = ModelDownloadRunner { _, _, _ -> DownloadResult.Cancelled },
      packer = fakePacker,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 500L,
      catalog = listOf(testPreset),
    )

    // 1) Truncated vision file must NOT be passed to packer.
    val partialVision = writeDummyFile(File(modelsDir, visionSpec.fileName), 1_234)
    val partialRes = pipeline.runPackOnly(
      sourceGgufFile = mainGguf,
      profile = PackProfile.Q3_S,
      deleteSourceOnComplete = false,
    )
    assertTrue(partialRes is PipelineResult.Installed)
    assertNull(seenVisionFiles.last())
    assertTrue(mainGguf.exists())
    assertTrue(partialVision.exists())

    // 2) Full-size vision file with deleteSourceOnComplete = false:
    // passes vision to packer, removes vision after success, keeps user's main .gguf.
    writeDummyFile(visionGguf, 4_000)
    val keepMainRes = pipeline.runPackOnly(
      sourceGgufFile = mainGguf,
      profile = PackProfile.Q3_M,
      deleteSourceOnComplete = false,
    )
    assertTrue(keepMainRes is PipelineResult.Installed)
    assertEquals(visionGguf.absolutePath, seenVisionFiles.last()?.absolutePath)
    assertFalse("Vision file must be deleted after pack succeeds", visionGguf.exists())
    assertTrue("User's own main .gguf must be kept when deleteSourceOnComplete=false", mainGguf.exists())

    // 3) Full-size vision file with deleteSourceOnComplete = true (optimizeExistingModel):
    // passes vision to packer and removes both temporary files on success.
    writeDummyFile(visionGguf, 4_000)
    val deleteBothRes = pipeline.runPackOnly(
      sourceGgufFile = mainGguf,
      profile = PackProfile.Q4,
      deleteSourceOnComplete = true,
    )
    assertTrue(deleteBothRes is PipelineResult.Installed)
    assertEquals(visionGguf.absolutePath, seenVisionFiles.last()?.absolutePath)
    assertFalse(visionGguf.exists())
    assertFalse(mainGguf.exists())
  }

  private fun fakeDrafterSpec(
    id: String = "test-drafter",
    configBytes: Long = 1_000L,
    weightsBytes: Long = 19_000L,
    format: DrafterFormat = DrafterFormat.GEMMA_ASSISTANT,
  ): DrafterSpec = DrafterSpec(
    id = id,
    format = format,
    repoBaseUrl = "https://huggingface.co/google/gemma-4-E2B-it-assistant/resolve/deadbeef",
    configUrl = "https://huggingface.co/google/gemma-4-E2B-it-assistant/resolve/deadbeef/config.json",
    configExpectedBytes = configBytes,
    configExpectedSha256 = "a".repeat(64),
    weightsUrl = "https://huggingface.co/google/gemma-4-E2B-it-assistant/resolve/deadbeef/${format.weightsFileName}",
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
  fun drafterFailureIsNonFatalCleansUpStagingKeepsProgressMonotonicAndInstallsModel() = runTest {
    val modelsDir = tempFolder.newFolder("drafter_nonfatal")
    val drafter = fakeDrafterSpec(id = "nonfatal-drafter", configBytes = 2_000L, weightsBytes = 18_000L)
    val visionBytes = ByteArray(40_000) { 1 }
    val mainBytes = ByteArray(100_000) { 2 }
    val spec = twoFileSpec(mainBytes, visionBytes).copy(drafter = drafter)

    val warnings = mutableListOf<String>()
    val failingDrafterRunner = DrafterDownloadRunner { dSpec, _, onProgress ->
      val stage = DrafterStorage.stagingDir(modelsDir, dSpec.id).apply { mkdirs() }
      File(stage, "partial.part").writeBytes(ByteArray(5_000))
      onProgress(DownloadProgress(DownloadPhase.DOWNLOADING, 10_000L, dSpec.expectedBytes, 1_000_000L))
      DrafterDownloadResult.Failed(DownloadFailureKind.HTTP_ERROR, "HTTP 503")
    }
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        writeDummyFile(outputFile, 70_000)
        return PackResult.Success(outputFile, outputFile.length())
      }
    }
    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = inMemoryHttpClient(mapOf(spec.url to mainBytes, spec.vision!!.url to visionBytes)),
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      progressIntervalNanos = 0L,
    )
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      packer = fakePacker,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      drafterRunner = failingDrafterRunner,
      warnLog = { warnings += it },
    )

    val downloadDone = mutableListOf<Long>()
    val downloadFractions = mutableListOf<Float>()
    val res = pipeline.runDownloadAndPack(spec, DownloadPackChoice.Q3_M) { p ->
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

    // Progress must NEVER go backwards even when drafter fails halfway through.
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
    assertEquals(160_000L, downloadDone.last())
  }

  @Test
  fun stagedDrafterSurvivesFailedPackingAndIsPromotedOnRetryIncludingRenamedDashTwoOutput() = runTest {
    val modelsDir = tempFolder.newFolder("drafter_retry_dash2")
    val drafter = fakeDrafterSpec(id = "qwen-retry-drafter", configBytes = 1_000L, weightsBytes = 9_000L)
    val mainBytes = ByteArray(50_000) { 3 }
    val testPreset = ModelPreset(
      id = "qwen35-2b-gguf-retry",
      displayName = "Qwen3.5-2B",
      family = dev.aegon.chat.chat.ChatTemplateFamily.QWEN35,
      quant = "Q4_K_M",
      fileName = "Qwen3.5-2B-Q4_K_M.gguf",
      url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
      sizeBytes = mainBytes.size.toLong(),
      sha256 = sha256Hex(mainBytes),
      format = ModelFormat.GGUF,
      vision = null,
      drafter = drafter,
    )
    val spec = testPreset.toDownloadSpec()

    // Pre-existing installed model + its own drafter so uniqueOutputFile picks `-2`.
    val existingAegon = writeDummyFile(File(modelsDir, "Qwen3.5-2B-q3_m.aegon"), 10_000)
    val existingDrafterDir = File(DrafterStorage.draftersRoot(modelsDir), "Qwen3.5-2B-q3_m").apply { mkdirs() }
    File(existingDrafterDir, DrafterStorage.CONFIG_FILE_NAME).writeText("existing")
    File(existingDrafterDir, DrafterStorage.GEMMA_WEIGHTS_FILE_NAME).writeBytes(ByteArray(16) { 9 })
    DrafterStorage.writeCompleteMarker(existingDrafterDir)

    val okDrafterRunner = DrafterDownloadRunner { dSpec, _, onProgress ->
      val stage = populateCompleteStaging(modelsDir, dSpec)
      onProgress(DownloadProgress(DownloadPhase.DOWNLOADING, dSpec.expectedBytes, dSpec.expectedBytes, 1_000_000L))
      DrafterDownloadResult.Success(stage, dSpec.expectedBytes)
    }
    val failingPacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult = PackResult.Failed("transient OOM")
    }
    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = inMemoryHttpClient(mapOf(spec.url to mainBytes)),
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      progressIntervalNanos = 0L,
    )
    val pipeline1 = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      packer = failingPacker,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      catalog = listOf(testPreset),
      drafterRunner = okDrafterRunner,
    )

    val failRes = pipeline1.runDownloadAndPack(spec, DownloadPackChoice.Q3_M)
    assertTrue("Expected Failed at PACKING, got $failRes", failRes is PipelineResult.Failed)
    val keptSource = requireNotNull((failRes as PipelineResult.Failed).keptSourceFile)
    val stageDir = DrafterStorage.stagingDir(modelsDir, drafter.id)
    assertTrue("Staged drafter must survive failed packing", DrafterStorage.isCompleteStagingDir(stageDir, drafter))

    // Simulate app restart: construct a brand-new pipeline and call runPackOnly without passing spec/drafterSpec!
    val succeedingPacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        writeDummyFile(outputFile, 30_000)
        return PackResult.Success(outputFile, outputFile.length())
      }
    }
    val restartedPipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = ModelDownloadRunner { _, _, _ -> error("must not re-download") },
      packer = succeedingPacker,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      catalog = listOf(testPreset),
    )

    val retryRes = restartedPipeline.runPackOnly(
      sourceGgufFile = keptSource,
      profile = PackProfile.Q3_M,
      deleteSourceOnComplete = true,
    )
    assertTrue("Expected Installed on retry, got $retryRes", retryRes is PipelineResult.Installed)
    val installed = retryRes as PipelineResult.Installed
    assertEquals("Qwen3.5-2B-q3_m-2.aegon", installed.modelFile.name)

    val promotedDir = DrafterStorage.resolveCompleteDrafterDir(installed.modelFile)
    assertNotNull("Promoted drafter must exist for -2 renamed output", promotedDir)
    assertEquals("Qwen3.5-2B-q3_m-2", promotedDir!!.name)
    assertFalse("Staging should be moved away after promote", stageDir.exists())
    // Original model's drafter must remain intact.
    assertTrue(existingAegon.isFile)
    assertEquals("existing", File(existingDrafterDir, DrafterStorage.CONFIG_FILE_NAME).readText())
  }

  @Test
  fun keepRawSkipsDrafterAndSharedStagingSurvivesCancelOfOneModel() = runTest {
    val modelsDir = tempFolder.newFolder("drafter_raw_and_shared")
    val sharedDrafter = fakeDrafterSpec(id = "shared-drafter", configBytes = 1_000L, weightsBytes = 9_000L)
    val mainBytes = ByteArray(40_000) { 4 }

    var drafterCalled = false
    val spyDrafterRunner = DrafterDownloadRunner { dSpec, _, _ ->
      drafterCalled = true
      DrafterDownloadResult.Success(populateCompleteStaging(modelsDir, dSpec), dSpec.expectedBytes)
    }
    val presetA = ModelPreset(
      id = "model-a",
      displayName = "Qwen3.5-2B",
      family = dev.aegon.chat.chat.ChatTemplateFamily.QWEN35,
      quant = "Q4_K_M",
      fileName = "model-a-Q4_K_M.gguf",
      url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/model-a-Q4_K_M.gguf",
      sizeBytes = mainBytes.size.toLong(),
      sha256 = sha256Hex(mainBytes),
      format = ModelFormat.GGUF,
      vision = null,
      drafter = sharedDrafter,
    )
    val presetB = ModelPreset(
      id = "model-b",
      displayName = "Qwen3.5-2B",
      family = dev.aegon.chat.chat.ChatTemplateFamily.QWEN35,
      quant = "Q4_K_M",
      fileName = "model-b-Q4_K_M.gguf",
      url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/model-b-Q4_K_M.gguf",
      sizeBytes = mainBytes.size.toLong(),
      sha256 = sha256Hex(mainBytes),
      format = ModelFormat.GGUF,
      vision = null,
      drafter = sharedDrafter,
    )

    // 1) KEEP_RAW must NOT fetch drafter.
    val pipelineRaw = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = ModelDownloader(
        modelsDir = modelsDir,
        httpClient = inMemoryHttpClient(mapOf(presetA.url to mainBytes)),
        freeSpaceProvider = { 50_000_000L },
        headroomBytes = 1_000L,
      ),
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult = error("should not pack")
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      catalog = listOf(presetA, presetB),
      drafterRunner = spyDrafterRunner,
    )
    val rawRes = pipelineRaw.runDownloadAndPack(presetA.toDownloadSpec(), DownloadPackChoice.KEEP_RAW)
    assertTrue(rawRes is PipelineResult.Installed)
    assertFalse("Drafter must NOT be fetched for KEEP_RAW", drafterCalled)

    // 2) Shared staging: presetA's source gguf is on disk and shares staging with presetB.
    // Cancelling presetB must NOT delete the shared staging directory.
    val stage = populateCompleteStaging(modelsDir, sharedDrafter)
    val control = PipelineControl()
    val cancelPipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = ModelDownloadRunner { _, dlControl, _ ->
        control.cancel()
        assertTrue(dlControl.isCancelled)
        DownloadResult.Cancelled
      },
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult = error("should not pack")
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      catalog = listOf(presetA, presetB),
      drafterRunner = spyDrafterRunner,
    )
    val cancelRes = cancelPipeline.runDownloadAndPack(presetB.toDownloadSpec(), DownloadPackChoice.Q3_M, control)
    assertTrue(cancelRes is PipelineResult.Cancelled)
    assertTrue("Shared staging must survive while presetA still needs it", DrafterStorage.isCompleteStagingDir(stage, sharedDrafter))
  }

  @Test
  fun packWithoutDrafterRemovesOrphanedDrafterOfSameStem() = runTest {
    val modelsDir = tempFolder.newFolder("orphan_drafter_pack")
    val sourceGguf = writeDummyFile(File(modelsDir, "Qwen3.5-2B-Q4_K_M.gguf"), 10_000)

    // Pre-existing orphaned drafter directory matching the output stem Qwen3.5-2B-q3_m
    val orphanDrafter = File(DrafterStorage.draftersRoot(modelsDir), "Qwen3.5-2B-q3_m").apply { mkdirs() }
    File(orphanDrafter, DrafterStorage.CONFIG_FILE_NAME).writeText("{}")
    File(orphanDrafter, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).writeBytes(ByteArray(32))
    DrafterStorage.writeCompleteMarker(orphanDrafter)

    // Also place a staged drafter and verify useStagedDrafter = false (imported file) ignores it AND removes orphan.
    val preset = ModelCatalog.QWEN_35_2B
    populateCompleteStaging(modelsDir, requireNotNull(preset.drafter))

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloadRunner = ModelDownloadRunner { _, _, _ -> DownloadResult.Cancelled },
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult {
          writeDummyFile(outputFile, 7_000)
          return PackResult.Success(outputFile, outputFile.length())
        }
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 500L,
    )

    val res = pipeline.runPackOnly(
      sourceGgufFile = sourceGguf,
      profile = PackProfile.Q3_M,
      deleteSourceOnComplete = true,
      useStagedDrafter = false,
    )
    assertTrue(res is PipelineResult.Installed)
    assertFalse("Orphaned drafter must be removed when packing without drafter", orphanDrafter.exists())
  }

  @Test
  fun directAegonDownloadSkipsPackerPromotesDrafterAndInstallsAtomically() = runTest {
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

    var packerCalled = false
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
    val fakePacker = object : ModelPacker {
      override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        packerCalled = true
        return PackResult.Failed("Packer MUST NOT be called for direct .aegon downloads")
      }
    }

    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      packer = fakePacker,
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      drafterRunner = fakeDrafterRunner,
    )

    val result = pipeline.runDownloadAndPack(spec, DownloadPackChoice.Q3_M) { stages += it.stage }

    assertFalse("Packer must never be invoked for direct .aegon download", packerCalled)
    assertTrue("Companion drafter must be downloaded for direct .aegon preset", drafterCalled)
    assertTrue("Expected Installed, got $result", result is PipelineResult.Installed)
    val installed = result as PipelineResult.Installed
    assertEquals(ModelFormat.AEGON, installed.format)
    assertFalse(installed.packedFromGguf)
    assertFalse(installed.deletedSourceGguf)
    assertEquals("Qwen3.5-2B-q3_m.aegon", installed.modelFile.name)
    assertEquals(aegonBytes.size.toLong(), installed.modelFile.length())
    assertFalse(PipelineStage.PACKING in stages)

    val promotedDrafter = DrafterStorage.resolveCompleteDrafterDir(installed.modelFile)
    assertNotNull("Drafter must be promoted to .drafters/Qwen3.5-2B-q3_m/", promotedDrafter)
    assertEquals("Qwen3.5-2B-q3_m", promotedDrafter!!.name)
    assertFalse("Staging dir should be moved away", DrafterStorage.stagingDir(modelsDir, drafter.id).exists())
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

    var packerCalled = false
    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = inMemoryHttpClient(mapOf(spec.url to aegonBytes)),
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
    )
    val pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult {
          packerCalled = true
          return PackResult.Failed("should not pack")
        }
      },
      freeSpaceProvider = { 50_000_000L },
      headroomBytes = 1_000L,
      drafterRunner = DrafterDownloadRunner { dSpec, _, _ ->
        DrafterDownloadResult.Success(populateCompleteStaging(modelsDir, dSpec), dSpec.expectedBytes)
      },
    )

    val result = pipeline.runDownloadAndPack(spec, DownloadPackChoice.Q4)
    assertFalse(packerCalled)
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
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult = error("should not pack")
      },
      freeSpaceProvider = { 110_000L },
      headroomBytes = 1_000L,
      drafterRunner = DrafterDownloadRunner { _, _, _ -> error("should not run drafter") },
    )
    val failRes = tooTight.runDownloadAndPack(spec, DownloadPackChoice.Q3_M)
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
      packer = object : ModelPacker {
        override suspend fun pack(
          inputFile: File,
          outputFile: File,
          profile: PackProfile,
          control: PackControl,
          visionFile: File?,
          onProgress: (PackProgress) -> Unit,
        ): PackResult = error("should not pack")
      },
      freeSpaceProvider = { 130_000L },
      headroomBytes = 1_000L,
      drafterRunner = DrafterDownloadRunner { dSpec, _, _ ->
        DrafterDownloadResult.Success(populateCompleteStaging(modelsDir, dSpec), dSpec.expectedBytes)
      },
    )
    val okRes = justEnough.runDownloadAndPack(spec, DownloadPackChoice.Q3_M)
    assertTrue("Expected Installed with 130k free (no pack overhead), got $okRes", okRes is PipelineResult.Installed)
  }
}
