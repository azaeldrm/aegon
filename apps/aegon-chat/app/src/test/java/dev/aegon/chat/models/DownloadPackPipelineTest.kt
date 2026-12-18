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
import java.io.File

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
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        packerCalled = true
        assertEquals(PackProfile.Q3_M, profile)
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

    val q2mPacked = PackNaming.packedOutputFileName("Qwen3.5-4B-Q4_K_M.gguf", PackProfile.Q2_M)
    assertEquals("Qwen3.5-4B-q2_m.aegon", q2mPacked)
    val parsedQ2m = ModelLabelParser.parse(q2mPacked)
    assertEquals("Qwen3.5-4B", parsedQ2m.familyLabel)
    assertEquals("q2_m", parsedQ2m.quantTag)
    assertEquals(ModelFormat.AEGON, parsedQ2m.format)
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

  @Test
  fun downloadThenPackWithQ2MProfileInstallsCompactAegon() = runTest {
    val modelsDir = tempFolder.newFolder("models")
    var observedProfile: PackProfile? = null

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
        onProgress: (PackProgress) -> Unit,
      ): PackResult {
        observedProfile = profile
        writeDummyFile(outputFile, 5_500)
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
      spec = ggufSpec("gemma-4-E4B-it-Q4_K_M.gguf", 10_000L),
      packChoice = DownloadPackChoice.Q2_M,
    )

    assertEquals(PackProfile.Q2_M, observedProfile)
    assertTrue(result is PipelineResult.Installed)
    val installed = result as PipelineResult.Installed
    assertEquals(ModelFormat.AEGON, installed.format)
    assertEquals("gemma-4-E4B-it-q2_m.aegon", installed.modelFile.name)
    assertTrue(installed.packedFromGguf)
    assertTrue(installed.deletedSourceGguf)
  }
}
