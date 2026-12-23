package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

/**
 * Inspects a `.aegon` v1 archive header (layout in `crates/aegon-core/src/format.rs`)
 * without loading the model weights.
 *
 * Header layout (little-endian, 4096 bytes):
 * - [0..8)   magic: "AEGON\0\x01\0"
 * - [8..12)  version: u32 (1)
 * - [12..16) arch_id: u32
 * - [16..24) config_offset: u64
 * - [24..32) config_len: u64
 */
object AegonHeaderReader {
  private val AEGON_MAGIC = byteArrayOf(
    'A'.code.toByte(),
    'E'.code.toByte(),
    'G'.code.toByte(),
    'O'.code.toByte(),
    'N'.code.toByte(),
    0,
    1,
    0,
  )
  const val HEADER_SIZE = 4096L
  private const val MIN_HEADER_READ = 60
  private const val SUPPORTED_VERSION = 1
  private const val MAX_CONFIG_JSON_BYTES = 4L * 1024L * 1024L

  /** Matches `crates/aegon-core/src/format.rs` (`ArchId`). */
  const val ARCH_GEMMA4_TEXT = 1
  const val ARCH_QWEN_DENSE = 2
  const val ARCH_QWEN_MOE = 3
  const val ARCH_GQA_DENSE = 4

  private const val MINICPM5_VOCAB_SIZE = 130_560
  private const val GRANITE4_VOCAB_SIZE = 100_352

  data class HeaderInfo(
    val archId: Int,
    val configJson: String,
  )

  /**
   * Returns `true` if [file] is a valid `.aegon` v1 archive whose config JSON contains a
   * top-level `"vision"` key with a non-null value. Returns `false` for all other files.
   */
  fun hasVision(file: File): Boolean {
    val configJson = readConfigJson(file) ?: return false
    return hasTopLevelNonNullKey(configJson, "vision")
  }

  /**
   * Detects the chat template family from a `.aegon` v1 archive's binary header (`arch_id`) and
   * config JSON, regardless of the filename. Returns `null` if [file] is not a valid `.aegon` v1
   * file or if a generic `GqaDense` model cannot be identified from its config alone.
   */
  fun detectTemplateFamily(file: File): ChatTemplateFamily? {
    val info = readHeader(file) ?: return null
    return when (info.archId) {
      ARCH_GEMMA4_TEXT -> ChatTemplateFamily.GEMMA4
      ARCH_QWEN_DENSE -> ChatTemplateFamily.QWEN35
      ARCH_QWEN_MOE -> {
        if (readTopLevelInt(info.configJson, "vocab_size") == MINICPM5_VOCAB_SIZE) {
          ChatTemplateFamily.MINICPM5
        } else {
          ChatTemplateFamily.QWEN4
        }
      }
      ARCH_GQA_DENSE -> {
        when {
          hasTopLevelNonNullKey(info.configJson, "conv_mix") -> ChatTemplateFamily.LFM3
          readTopLevelInt(info.configJson, "vocab_size") == MINICPM5_VOCAB_SIZE -> ChatTemplateFamily.MINICPM5
          readTopLevelInt(info.configJson, "vocab_size") == GRANITE4_VOCAB_SIZE -> ChatTemplateFamily.GRANITE4
          else -> null
        }
      }
      else -> null
    }
  }

  /** Reads the UTF-8 config JSON blob from a `.aegon` v1 file, or returns `null` if invalid. */
  fun readConfigJson(file: File): String? = readHeader(file)?.configJson

  /** Reads `arch_id` and the UTF-8 config JSON blob from a `.aegon` v1 file, or `null` if invalid. */
  fun readHeader(file: File): HeaderInfo? {
    if (!file.isFile) return null
    val fileLen = file.length()
    if (fileLen < HEADER_SIZE) return null

    return try {
      RandomAccessFile(file, "r").use { raf ->
        val header = ByteArray(MIN_HEADER_READ)
        raf.readFully(header)
        for (i in AEGON_MAGIC.indices) {
          if (header[i] != AEGON_MAGIC[i]) return null
        }

        val bb = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
        val version = bb.getInt(8)
        if (version != SUPPORTED_VERSION) return null

        val archId = bb.getInt(12)
        val configOffset = bb.getLong(16)
        val configLen = bb.getLong(24)
        if (configOffset < HEADER_SIZE || configLen <= 0L || configLen > MAX_CONFIG_JSON_BYTES) {
          return null
        }
        if (configOffset > fileLen - configLen) return null

        val configBytes = ByteArray(configLen.toInt())
        raf.seek(configOffset)
        raf.readFully(configBytes)
        HeaderInfo(
          archId = archId,
          configJson = String(configBytes, StandardCharsets.UTF_8),
        )
      }
    } catch (_: Throwable) {
      null
    }
  }

  /**
   * Pure-Kotlin JSON scanner checking whether the top-level JSON object contains [targetKey]
   * mapped to a non-null value. Ignores occurrences inside string literals or nested objects.
   */
  internal fun hasTopLevelNonNullKey(json: String, targetKey: String): Boolean {
    val raw = readTopLevelRawValue(json, targetKey) ?: return false
    return raw != "null"
  }

  /** Reads a top-level integer value for [targetKey] from a JSON object, or returns `null`. */
  internal fun readTopLevelInt(json: String, targetKey: String): Int? =
    readTopLevelRawValue(json, targetKey)?.toIntOrNull()

  private fun readTopLevelRawValue(json: String, targetKey: String): String? {
    val scanner = JsonScanner(json)
    scanner.skipWhitespace()
    if (!scanner.consume('{')) return null
    scanner.skipWhitespace()
    if (scanner.peek() == '}') return null

    while (true) {
      scanner.skipWhitespace()
      val key = scanner.readString() ?: return null
      scanner.skipWhitespace()
      if (!scanner.consume(':')) return null
      scanner.skipWhitespace()
      if (key == targetKey) {
        val valueStart = scanner.pos
        if (!scanner.skipValue()) return null
        return json.substring(valueStart, scanner.pos).trim()
      } else {
        if (!scanner.skipValue()) return null
      }
      scanner.skipWhitespace()
      when {
        scanner.consume(',') -> continue
        scanner.consume('}') -> return null
        else -> return null
      }
    }
  }

  private class JsonScanner(private val s: String) {
    var pos: Int = 0
      private set

    fun peek(): Char? = if (pos < s.length) s[pos] else null

    fun skipWhitespace() {
      while (pos < s.length && s[pos].isJsonWhitespace()) {
        pos++
      }
    }

    fun consume(expected: Char): Boolean {
      if (pos < s.length && s[pos] == expected) {
        pos++
        return true
      }
      return false
    }

    fun readString(): String? {
      if (!consume('"')) return null
      val sb = StringBuilder()
      while (pos < s.length) {
        val c = s[pos++]
        when (c) {
          '"' -> return sb.toString()
          '\\' -> {
            if (pos >= s.length) return null
            val esc = s[pos++]
            when (esc) {
              '"', '\\', '/' -> sb.append(esc)
              'b' -> sb.append('\b')
              'f' -> sb.append('\u000C')
              'n' -> sb.append('\n')
              'r' -> sb.append('\r')
              't' -> sb.append('\t')
              'u' -> {
                if (pos + 4 > s.length) return null
                val hex = s.substring(pos, pos + 4)
                val code = hex.toIntOrNull(16) ?: return null
                sb.append(code.toChar())
                pos += 4
              }
              else -> return null
            }
          }
          else -> sb.append(c)
        }
      }
      return null
    }

    fun skipValue(): Boolean {
      skipWhitespace()
      val c = peek() ?: return false
      return when (c) {
        '"' -> readString() != null
        '{' -> skipObject()
        '[' -> skipArray()
        't' -> consumeLiteral("true")
        'f' -> consumeLiteral("false")
        'n' -> consumeLiteral("null")
        '-', in '0'..'9' -> skipNumber()
        else -> false
      }
    }

    private fun skipObject(): Boolean {
      if (!consume('{')) return false
      skipWhitespace()
      if (consume('}')) return true
      while (true) {
        skipWhitespace()
        if (readString() == null) return false
        skipWhitespace()
        if (!consume(':')) return false
        if (!skipValue()) return false
        skipWhitespace()
        when {
          consume(',') -> continue
          consume('}') -> return true
          else -> return false
        }
      }
    }

    private fun skipArray(): Boolean {
      if (!consume('[')) return false
      skipWhitespace()
      if (consume(']')) return true
      while (true) {
        if (!skipValue()) return false
        skipWhitespace()
        when {
          consume(',') -> continue
          consume(']') -> return true
          else -> return false
        }
      }
    }

    private fun consumeLiteral(lit: String): Boolean {
      if (!s.startsWith(lit, pos)) return false
      pos += lit.length
      return true
    }

    private fun skipNumber(): Boolean {
      val start = pos
      if (pos < s.length && s[pos] == '-') pos++
      if (pos >= s.length || s[pos] !in '0'..'9') return false
      while (pos < s.length && s[pos] in '0'..'9') pos++
      if (pos < s.length && s[pos] == '.') {
        pos++
        if (pos >= s.length || s[pos] !in '0'..'9') return false
        while (pos < s.length && s[pos] in '0'..'9') pos++
      }
      if (pos < s.length && (s[pos] == 'e' || s[pos] == 'E')) {
        pos++
        if (pos < s.length && (s[pos] == '+' || s[pos] == '-')) pos++
        if (pos >= s.length || s[pos] !in '0'..'9') return false
        while (pos < s.length && s[pos] in '0'..'9') pos++
      }
      return pos > start
    }

    private fun Char.isJsonWhitespace(): Boolean =
      this == ' ' || this == '\t' || this == '\n' || this == '\r'
  }
}
