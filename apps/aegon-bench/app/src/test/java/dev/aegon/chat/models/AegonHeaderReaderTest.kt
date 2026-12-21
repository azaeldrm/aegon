package dev.aegon.chat.models

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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
    bb.putInt(12, 1) // ArchId::Gemma4Text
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
}
