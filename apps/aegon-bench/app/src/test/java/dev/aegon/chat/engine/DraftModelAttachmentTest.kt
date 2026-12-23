package dev.aegon.chat.engine

import dev.aegon.chat.models.DrafterStorage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class DraftModelAttachmentTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  private fun createCompleteDrafterDir(modelsDir: File, stem: String, weightsName: String): File {
    val dir = File(DrafterStorage.draftersRoot(modelsDir), stem).apply { mkdirs() }
    File(dir, DrafterStorage.CONFIG_FILE_NAME).writeText("""{"hidden_size":16}""")
    File(dir, weightsName).writeBytes(ByteArray(32) { 1 })
    DrafterStorage.writeCompleteMarker(dir)
    return dir
  }

  @Test
  fun attachesWhenCompleteAndSkipsWhenAbsentPartialOrSpecOff() {
    val modelsDir = tempFolder.newFolder("models")
    val aegonFile = File(modelsDir, "Qwen3.5-2B-q3_m.aegon").apply { writeBytes(ByteArray(16)) }
    val ggufFile = File(modelsDir, "Qwen3.5-2B-Q4_K_M.gguf").apply { writeBytes(ByteArray(16)) }
    val attached = mutableListOf<Pair<Long, String>>()
    val warnings = mutableListOf<String>()

    // 1) Absent drafter dir -> skips without calling native attacher.
    assertFalse(
      DraftModelAttachment.attachIfAvailable(
        sessionPtr = 101L,
        modelFile = aegonFile,
        speculative = true,
        attacher = { ptr, dir ->
          attached += ptr to dir
          AegonNative.STATUS_OK
        },
        warnLog = { warnings += it },
      ),
    )
    assertTrue(attached.isEmpty())
    assertTrue(warnings.isEmpty())

    // 2) Partial drafter dir (missing .complete marker) -> skips.
    val dir = File(DrafterStorage.draftersRoot(modelsDir), "Qwen3.5-2B-q3_m").apply { mkdirs() }
    File(dir, DrafterStorage.CONFIG_FILE_NAME).writeText("{}")
    File(dir, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).writeBytes(ByteArray(32) { 1 })
    assertNull(DraftModelAttachment.resolveCompleteDir(aegonFile))
    assertFalse(
      DraftModelAttachment.attachIfAvailable(
        sessionPtr = 101L,
        modelFile = aegonFile,
        speculative = true,
        attacher = { ptr, d ->
          attached += ptr to d
          AegonNative.STATUS_OK
        },
        warnLog = { warnings += it },
      ),
    )
    assertTrue(attached.isEmpty())

    // 3) Partial drafter dir (has .complete but leftover .part file) -> skips.
    DrafterStorage.writeCompleteMarker(dir)
    val leftoverPart = File(dir, "mtp.safetensors.part").apply { writeBytes(ByteArray(8)) }
    assertNull(DraftModelAttachment.resolveCompleteDir(aegonFile))
    assertTrue(leftoverPart.delete())

    // 4) Complete drafter dir + speculative=false -> skips.
    assertFalse(
      DraftModelAttachment.attachIfAvailable(
        sessionPtr = 101L,
        modelFile = aegonFile,
        speculative = false,
        attacher = { ptr, d ->
          attached += ptr to d
          AegonNative.STATUS_OK
        },
        warnLog = { warnings += it },
      ),
    )
    assertTrue(attached.isEmpty())

    // 5) Raw .gguf model -> skips.
    assertNull(DraftModelAttachment.resolveCompleteDir(ggufFile))

    // 6) Complete drafter dir + speculative=true -> attaches!
    assertTrue(
      DraftModelAttachment.attachIfAvailable(
        sessionPtr = 101L,
        modelFile = aegonFile,
        speculative = true,
        attacher = { ptr, d ->
          attached += ptr to d
          AegonNative.STATUS_OK
        },
        warnLog = { warnings += it },
      ),
    )
    assertEquals(listOf(101L to dir.absolutePath), attached)
    assertTrue(warnings.isEmpty())
  }

  @Test
  fun survivesNonOkStatusAndThrowableLoggingWarning() {
    val modelsDir = tempFolder.newFolder("models_err")
    val aegonFile = File(modelsDir, "gemma-4-E2B-it-q3_m.aegon").apply { writeBytes(ByteArray(16)) }
    createCompleteDrafterDir(modelsDir, "gemma-4-E2B-it-q3_m", DrafterStorage.GEMMA_WEIGHTS_FILE_NAME)

    val warnings = mutableListOf<String>()

    // Non-OK status code
    val statusOk = DraftModelAttachment.attachIfAvailable(
      sessionPtr = 202L,
      modelFile = aegonFile,
      speculative = true,
      attacher = { _, _ -> AegonNative.STATUS_ERR_FORMAT },
      lastErrorProvider = { "dimension mismatch" },
      warnLog = { warnings += it },
    )
    assertFalse(statusOk)
    assertEquals(1, warnings.size)
    assertTrue(warnings[0].contains("dimension mismatch"))

    // Throwable from native layer
    val throwOk = DraftModelAttachment.attachIfAvailable(
      sessionPtr = 203L,
      modelFile = aegonFile,
      speculative = true,
      attacher = { _, _ -> throw IllegalStateException("jni boom") },
      warnLog = { warnings += it },
    )
    assertFalse(throwOk)
    assertEquals(2, warnings.size)
    assertTrue(warnings[1].contains("jni boom"))
  }

  @Test
  fun lfm3DsparkAttachesOnlyOnVulkanAndSkipsHexagonHybridCpuCleanly() {
    val modelsDir = tempFolder.newFolder("models_lfm3")
    val lfm3File = File(modelsDir, "LFM3-1.7B-q4.aegon").apply { writeBytes(ByteArray(16)) }
    val lfm3Dir = File(DrafterStorage.draftersRoot(modelsDir), "LFM3-1.7B-q4").apply { mkdirs() }
    File(lfm3Dir, DrafterStorage.CONFIG_FILE_NAME).writeText(
      """{"architectures":["Lfm2DSparkDraftModel"],"hidden_size":2048,"block_size":9,"markov_rank":256}""",
    )
    File(lfm3Dir, DrafterStorage.DSPARK_WEIGHTS_FILE_NAME).writeBytes(ByteArray(32) { 1 })
    DrafterStorage.writeCompleteMarker(lfm3Dir)

    assertTrue(DrafterStorage.isDsparkDir(lfm3Dir))
    assertTrue(DraftModelAttachment.isVulkanOnlyDrafter(lfm3File, lfm3Dir))

    val attached = mutableListOf<Pair<Long, String>>()
    val warnings = mutableListOf<String>()

    // Non-Vulkan backends must skip DSpark cleanly without calling native attacher or logging warnings.
    for (backend in listOf(Backend.HEXAGON, Backend.HYBRID, Backend.CPU, Backend.AUTO)) {
      assertNull(
        "resolveCompleteDir must skip DSpark on $backend",
        DraftModelAttachment.resolveCompleteDir(lfm3File, backend),
      )
      assertFalse(
        "attachIfAvailable must skip DSpark on $backend",
        DraftModelAttachment.attachIfAvailable(
          sessionPtr = 301L,
          modelFile = lfm3File,
          speculative = true,
          backend = backend,
          attacher = { ptr, dir ->
            attached += ptr to dir
            AegonNative.STATUS_OK
          },
          warnLog = { warnings += it },
        ),
      )
    }
    // Unknown backend (null) also refuses to attach a Vulkan-only DSpark drafter.
    assertFalse(
      DraftModelAttachment.attachIfAvailable(
        sessionPtr = 301L,
        modelFile = lfm3File,
        speculative = true,
        backend = null,
        attacher = { ptr, dir ->
          attached += ptr to dir
          AegonNative.STATUS_OK
        },
        warnLog = { warnings += it },
      ),
    )
    assertTrue(attached.isEmpty())
    assertTrue(warnings.isEmpty())

    // Vulkan attaches cleanly!
    assertEquals(lfm3Dir, DraftModelAttachment.resolveCompleteDir(lfm3File, Backend.VULKAN))
    assertTrue(
      DraftModelAttachment.attachIfAvailable(
        sessionPtr = 302L,
        modelFile = lfm3File,
        speculative = true,
        backend = Backend.VULKAN,
        attacher = { ptr, dir ->
          attached += ptr to dir
          AegonNative.STATUS_OK
        },
        warnLog = { warnings += it },
      ),
    )
    assertEquals(listOf(302L to lfm3Dir.absolutePath), attached)
    assertTrue(warnings.isEmpty())

    // Side-loaded/renamed .aegon with a DSpark config.json is also guarded on Hexagon/Hybrid.
    val renamedFile = File(modelsDir, "my-custom-lfm3.aegon").apply { writeBytes(ByteArray(16)) }
    val renamedDir = File(DrafterStorage.draftersRoot(modelsDir), "my-custom-lfm3").apply { mkdirs() }
    File(renamedDir, DrafterStorage.CONFIG_FILE_NAME).writeText(
      """{"architectures":["Lfm2DSparkDraftModel"],"block_size":9,"markov_rank":256}""",
    )
    File(renamedDir, DrafterStorage.DSPARK_WEIGHTS_FILE_NAME).writeBytes(ByteArray(32) { 2 })
    DrafterStorage.writeCompleteMarker(renamedDir)
    assertTrue(DraftModelAttachment.isVulkanOnlyDrafter(renamedFile, renamedDir))
    assertNull(DraftModelAttachment.resolveCompleteDir(renamedFile, Backend.HEXAGON))
    assertNull(DraftModelAttachment.resolveCompleteDir(renamedFile, Backend.HYBRID))
    assertEquals(renamedDir, DraftModelAttachment.resolveCompleteDir(renamedFile, Backend.VULKAN))

    // Non-DSpark drafters (e.g. Qwen3.5 MTP) continue to attach on Hexagon and Hybrid.
    val qwenFile = File(modelsDir, "Qwen3.5-2B-q3_m.aegon").apply { writeBytes(ByteArray(16)) }
    val qwenDir = createCompleteDrafterDir(modelsDir, "Qwen3.5-2B-q3_m", DrafterStorage.QWEN_WEIGHTS_FILE_NAME)
    assertFalse(DrafterStorage.isDsparkDir(qwenDir))
    assertFalse(DraftModelAttachment.isVulkanOnlyDrafter(qwenFile, qwenDir))
    assertEquals(qwenDir, DraftModelAttachment.resolveCompleteDir(qwenFile, Backend.HEXAGON))
    assertEquals(qwenDir, DraftModelAttachment.resolveCompleteDir(qwenFile, Backend.HYBRID))
  }
}
