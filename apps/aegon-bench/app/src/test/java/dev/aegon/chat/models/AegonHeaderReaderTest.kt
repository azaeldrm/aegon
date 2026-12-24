package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplate
import dev.aegon.chat.chat.ChatTemplateFamily
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

class AegonHeaderReaderTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  private fun writeAegonFile(
    file: File,
    configJson: String,
    archId: Int = AegonHeaderReader.ARCH_GEMMA4_TEXT,
    magic: ByteArray = byteArrayOf('A'.code.toByte(), 'E'.code.toByte(), 'G'.code.toByte(), 'O'.code.toByte(), 'N'.code.toByte(), 0, 1, 0),
    version: Int = 1,
    configOffsetOverride: Long? = null,
    configLenOverride: Long? = null,
  ): File {
    val configBytes = configJson.toByteArray(StandardCharsets.UTF_8)
    val configOffset = configOffsetOverride ?: AegonHeaderReader.HEADER_SIZE
    val configLen = configLenOverride ?: configBytes.size.toLong()
    val header = ByteArray(AegonHeaderReader.HEADER_SIZE.toInt())
    System.arraycopy(magic, 0, header, 0, minOf(magic.size, 8))
    val bb = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
    bb.putInt(8, version)
    bb.putInt(12, archId)
    bb.putLong(16, configOffset)
    bb.putLong(24, configLen)
    file.outputStream().use { out ->
      out.write(header)
      out.write(configBytes)
    }
    return file
  }

  @Test
  fun detectsVisionKeyInAegonConfigJsonRegardlessOfFileName() {
    val withVision = writeAegonFile(
      File(tempFolder.root, "plain-name-q3_m.aegon"),
      """{"arch":"gemma4","hidden_size":1536,"vision":{"projector":"gemma4v","max_tokens":280}}""",
    )
    val withoutVision = writeAegonFile(
      File(tempFolder.root, "gemma-4-E2B-vision-fake-q3_m.aegon"),
      """{"arch":"gemma4","hidden_size":1536,"notes":"no \"vision\" field here"}""",
    )
    val nullVision = writeAegonFile(
      File(tempFolder.root, "null-vision.aegon"),
      """{"arch":"qwen35","vision":null}""",
    )
    val nestedOnly = writeAegonFile(
      File(tempFolder.root, "nested-only.aegon"),
      """{"arch":"qwen35","meta":{"vision":{"projector":"qwen3vl_merger"}}}""",
    )

    assertTrue(AegonHeaderReader.hasVision(withVision))
    assertFalse(AegonHeaderReader.hasVision(withoutVision))
    assertFalse(AegonHeaderReader.hasVision(nullVision))
    assertFalse(AegonHeaderReader.hasVision(nestedOnly))
  }

  @Test
  fun rejectsBadMagicVersionTruncatedAndOutOfBoundsHeadersSafely() {
    val badMagic = writeAegonFile(
      File(tempFolder.root, "bad-magic.aegon"),
      """{"vision":{}}""",
      magic = "GGUF\u0003\u0000\u0000\u0000".toByteArray(StandardCharsets.US_ASCII),
    )
    val badVersion = writeAegonFile(
      File(tempFolder.root, "bad-ver.aegon"),
      """{"vision":{}}""",
      version = 99,
    )
    val truncated = File(tempFolder.root, "short.aegon").apply { writeBytes(ByteArray(128)) }
    val outOfBounds = writeAegonFile(
      File(tempFolder.root, "oob.aegon"),
      """{"vision":{}}""",
      configLenOverride = 999_999L,
    )
    val badOffset = writeAegonFile(
      File(tempFolder.root, "bad-off.aegon"),
      """{"vision":{}}""",
      configOffsetOverride = 128L,
    )

    assertFalse(AegonHeaderReader.hasVision(badMagic))
    assertFalse(AegonHeaderReader.hasVision(badVersion))
    assertFalse(AegonHeaderReader.hasVision(truncated))
    assertFalse(AegonHeaderReader.hasVision(outOfBounds))
    assertFalse(AegonHeaderReader.hasVision(badOffset))
    assertFalse(AegonHeaderReader.hasVision(File(tempFolder.root, "missing.aegon")))
  }

  @Test
  fun modelStorePopulatesHasVisionFromHeaderAndIgnoresMmprojSidecars() {
    val modelsDir = tempFolder.newFolder("models")
    writeAegonFile(
      File(modelsDir, "gemma-4-E2B-it-q3_m.aegon"),
      """{"hidden_size":1536,"vision":{"projector":"gemma4v"}}""",
    )
    writeAegonFile(
      File(modelsDir, "Qwen3.5-2B-q3_m.aegon"),
      """{"hidden_size":2048}""",
    )
    File(modelsDir, "gemma-4-E2B-it-mmproj-F16.gguf").writeBytes(ByteArray(512))

    val store = ModelStore(modelsDir)
    val installed = store.listInstalled().associateBy { it.fileName }
    assertEquals(2, installed.size)
    assertTrue(installed["gemma-4-E2B-it-q3_m.aegon"]!!.hasVision)
    assertFalse(installed["Qwen3.5-2B-q3_m.aegon"]!!.hasVision)
  }

  @Test
  fun detectsChatTemplateFromAegonHeaderRegardlessOfFileName() {
    val renamedGemma = writeAegonFile(
      File(tempFolder.root, "ask-q4-clipped.aegon"),
      """{"model_type":"gemma4"}""",
      archId = AegonHeaderReader.ARCH_GEMMA4_TEXT,
    )
    val misleadingNameGemma = writeAegonFile(
      File(tempFolder.root, "qwen-renamed.aegon"),
      """{"model_type":"gemma4"}""",
      archId = AegonHeaderReader.ARCH_GEMMA4_TEXT,
    )
    val renamedQwen35 = writeAegonFile(
      File(tempFolder.root, "model-a.aegon"),
      """{"vocab_size":248320}""",
      archId = AegonHeaderReader.ARCH_QWEN_DENSE,
    )
    val renamedQwen4 = writeAegonFile(
      File(tempFolder.root, "model-b.aegon"),
      """{"vocab_size":248320,"num_experts":256}""",
      archId = AegonHeaderReader.ARCH_QWEN_MOE,
    )
    val renamedMiniCpmMoe = writeAegonFile(
      File(tempFolder.root, "model-c.aegon"),
      """{"vocab_size":130560,"num_experts":64}""",
      archId = AegonHeaderReader.ARCH_QWEN_MOE,
    )
    val renamedLfm3 = writeAegonFile(
      File(tempFolder.root, "model-d.aegon"),
      """{"vocab_size":128000,"conv_mix":{"kernel":3}}""",
      archId = AegonHeaderReader.ARCH_GQA_DENSE,
    )
    val renamedMiniCpm2B = writeAegonFile(
      File(tempFolder.root, "model-e.aegon"),
      """{"vocab_size":130560}""",
      archId = AegonHeaderReader.ARCH_GQA_DENSE,
    )
    val renamedGranite = writeAegonFile(
      File(tempFolder.root, "model-f.aegon"),
      """{"vocab_size":100352}""",
      archId = AegonHeaderReader.ARCH_GQA_DENSE,
    )
    val renamedDory2 = writeAegonFile(
      File(tempFolder.root, "model-g.aegon"),
      """{"vocab_size":131072}""",
      archId = AegonHeaderReader.ARCH_DORY2,
    )
    val genericGqa = writeAegonFile(
      File(tempFolder.root, "custom-llama.aegon"),
      """{"vocab_size":32000}""",
      archId = AegonHeaderReader.ARCH_GQA_DENSE,
    )
    val nonAegonGemma = File(tempFolder.root, "gemma-4-E2B-it-Q4_K_M.gguf").apply { writeBytes(ByteArray(64)) }

    assertEquals(ChatTemplateFamily.GEMMA4, ChatTemplate.detect(renamedGemma))
    assertEquals(ChatTemplateFamily.GEMMA4, ChatTemplate.detect(misleadingNameGemma))
    assertEquals(ChatTemplateFamily.QWEN35, ChatTemplate.detect(renamedQwen35))
    assertEquals(ChatTemplateFamily.QWEN4, ChatTemplate.detect(renamedQwen4))
    assertEquals(ChatTemplateFamily.MINICPM5, ChatTemplate.detect(renamedMiniCpmMoe))
    assertEquals(ChatTemplateFamily.LFM3, ChatTemplate.detect(renamedLfm3))
    assertEquals(ChatTemplateFamily.MINICPM5, ChatTemplate.detect(renamedMiniCpm2B))
    assertEquals(ChatTemplateFamily.GRANITE4, ChatTemplate.detect(renamedGranite))
    assertEquals(ChatTemplateFamily.DORY2, ChatTemplate.detect(renamedDory2))
    assertNull(AegonHeaderReader.detectTemplateFamily(genericGqa))
    assertEquals(ChatTemplateFamily.CHATML, ChatTemplate.detect(genericGqa))
    assertEquals(ChatTemplateFamily.GEMMA4, ChatTemplate.detect(nonAegonGemma))
  }

  @Test
  fun modelStorePopulatesTemplateFamilyFromHeaderForRenamedPacks() {
    val modelsDir = tempFolder.newFolder("renamed-models")
    writeAegonFile(
      File(modelsDir, "ask-q4-clipped.aegon"),
      """{"model_type":"gemma4"}""",
      archId = AegonHeaderReader.ARCH_GEMMA4_TEXT,
    )
    val installed = ModelStore(modelsDir).listInstalled()
    assertEquals(1, installed.size)
    assertEquals(ChatTemplateFamily.GEMMA4, installed[0].templateFamily)
  }
}
