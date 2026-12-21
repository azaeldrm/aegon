package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplate
import dev.aegon.chat.chat.ChatTemplateFamily
import java.util.Locale

data class ShardInfo(
  val baseName: String,
  val shardIndex: Int,
  val shardCount: Int,
)

data class ParsedModelLabel(
  val familyLabel: String,
  val quantTag: String?,
  val format: ModelFormat,
  val templateFamily: ChatTemplateFamily,
  val shardInfo: ShardInfo? = null,
) {
  val displayLabel: String
    get() = if (!quantTag.isNullOrBlank()) "$familyLabel · $quantTag" else familyLabel
}

/**
 * Parses human-readable family, quant/profile tag, format, and split-GGUF shard metadata
 * from any `.gguf` or `.aegon` filename (never assumes a fixed model list).
 */
object ModelLabelParser {
  private val SHARD_REGEX = Regex(
    pattern = """^(.+)-(\d{4,5})-of-(\d{4,5})\.gguf$""",
    option = RegexOption.IGNORE_CASE,
  )

  // Standard GGUF & Aegon group quant tags (normalized to uppercase).
  private val STANDARD_QUANT_REGEX = Regex(
    pattern = """(?<![A-Za-z0-9])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_K(?:_(?:XXS|XS|S|M|L|XL))?|Q[2-8]_G\d+|Q[2-8]_[01]|MXFP4|BF16|F16|F32|FP16|FP32))(?![A-Za-z0-9])""",
    option = RegexOption.IGNORE_CASE,
  )

  // Aegon packer profile tags: q4, q3_m, q3_s, q2_m, q2_s, q3, q2, etc. (normalized to lowercase).
  private val AEGON_PROFILE_REGEX = Regex(
    pattern = """(?<![A-Za-z0-9])(q[2-8](?:_?[a-z])?)(?![A-Za-z0-9])""",
    option = RegexOption.IGNORE_CASE,
  )

  private val GEMMA4_REGEX = Regex(
    pattern = """(?<![A-Za-z0-9])gemma[-_ .]?4(?:[-_ .]?(e\d+(?:\.\d+)?b|\d+(?:\.\d+)?b))?(?![A-Za-z0-9])""",
    option = RegexOption.IGNORE_CASE,
  )

  private val QWEN4_REGEX = Regex(
    pattern = """(?<![A-Za-z0-9])qwen[-_ .]?4(?:[-_ .]?(\d+(?:\.\d+)?b)(?:[-_ .]?(a\d+(?:\.\d+)?b))?)?(?![A-Za-z0-9])""",
    option = RegexOption.IGNORE_CASE,
  )

  private val QWEN35_REGEX = Regex(
    pattern = """(?<![A-Za-z0-9])qwen[-_ .]?3[._]5(?:[-_ .]?(\d+(?:\.\d+)?b)(?:[-_ .]?(a\d+(?:\.\d+)?b))?)?(?![A-Za-z0-9])""",
    option = RegexOption.IGNORE_CASE,
  )

  private val LFM3_REGEX = Regex(
    pattern = """(?<![A-Za-z0-9])lfm[-_ .]?3(?:[-_ .]?(\d+(?:\.\d+)?b))?(?![A-Za-z0-9])""",
    option = RegexOption.IGNORE_CASE,
  )

  private val MINICPM5_REGEX = Regex(
    pattern = """(?<![A-Za-z0-9])minicpm[-_ .]?5(?:[-_ .]?(\d+(?:\.\d+)?b)(?:[-_ .]?(a\d+(?:\.\d+)?b))?)?(?![A-Za-z0-9])""",
    option = RegexOption.IGNORE_CASE,
  )

  private val GRANITE42_REGEX = Regex(
    pattern = """(?<![A-Za-z0-9])granite[-_ .]?4[._]2(?:[-_ .]?(\d+(?:\.\d+)?b))?(?![A-Za-z0-9])""",
    option = RegexOption.IGNORE_CASE,
  )

  fun parseShardInfo(fileName: String): ShardInfo? {
    val match = SHARD_REGEX.matchEntire(fileName) ?: return null
    val base = match.groupValues[1]
    val index = match.groupValues[2].toIntOrNull() ?: return null
    val total = match.groupValues[3].toIntOrNull() ?: return null
    if (base.isBlank() || index < 1 || total < 2 || index > total) return null
    return ShardInfo(baseName = base, shardIndex = index, shardCount = total)
  }

  fun parse(fileName: String): ParsedModelLabel {
    val trimmed = fileName.trim()
    val format = ModelUrlValidator.formatForFileName(trimmed) ?: ModelFormat.GGUF
    val shardInfo = if (format == ModelFormat.GGUF) parseShardInfo(trimmed) else null

    val stem = when {
      shardInfo != null -> shardInfo.baseName
      trimmed.lowercase(Locale.US).endsWith(ModelFormat.GGUF.extension) ->
        trimmed.dropLast(ModelFormat.GGUF.extension.length)
      trimmed.lowercase(Locale.US).endsWith(ModelFormat.AEGON.extension) ->
        trimmed.dropLast(ModelFormat.AEGON.extension.length)
      else -> trimmed
    }

    val quantMatch = extractQuant(stem)
    val quantTag = quantMatch?.first
    val familyLabel = extractFamilyLabel(stem, quantMatch?.second)
    val templateFamily = ChatTemplate.detect(trimmed)

    return ParsedModelLabel(
      familyLabel = familyLabel,
      quantTag = quantTag,
      format = format,
      templateFamily = templateFamily,
      shardInfo = shardInfo,
    )
  }

  /** Returns `(normalizedQuantTag, matchRange)` or `null`. */
  private fun extractQuant(stem: String): Pair<String, IntRange>? {
    val standardMatches = STANDARD_QUANT_REGEX.findAll(stem).toList()
    if (standardMatches.isNotEmpty()) {
      val m = standardMatches.last()
      val group = m.groups[1]!!
      return group.value.uppercase(Locale.US) to group.range
    }
    val profileMatches = AEGON_PROFILE_REGEX.findAll(stem).toList()
    if (profileMatches.isNotEmpty()) {
      val m = profileMatches.last()
      val group = m.groups[1]!!
      // Normalize "q3m" / "q3s" / "q2m" to the packer's "q3_m" / "q3_s" / "q2_m" spelling.
      val tag = group.value.lowercase(Locale.US).replace(Regex("^(q[2-8])([a-z])$"), "$1_$2")
      return tag to group.range
    }
    return null
  }

  private fun extractFamilyLabel(stem: String, quantRange: IntRange?): String {
    GEMMA4_REGEX.find(stem)?.let { m ->
      val size = m.groupValues[1]
      return if (size.isNotEmpty()) {
        "Gemma 4 ${size.uppercase(Locale.US)}"
      } else {
        "Gemma 4"
      }
    }

    QWEN4_REGEX.find(stem)?.let { m ->
      val size = m.groupValues[1]
      val active = m.groupValues[2]
      return buildString {
        append("Qwen4")
        if (size.isNotEmpty()) {
          append('-')
          append(size.uppercase(Locale.US))
        }
        if (active.isNotEmpty()) {
          append('-')
          append(active.uppercase(Locale.US))
        }
      }
    }

    QWEN35_REGEX.find(stem)?.let { m ->
      val size = m.groupValues[1]
      val active = m.groupValues[2]
      return buildString {
        append("Qwen3.5")
        if (size.isNotEmpty()) {
          append('-')
          append(size.uppercase(Locale.US))
        }
        if (active.isNotEmpty()) {
          append('-')
          append(active.uppercase(Locale.US))
        }
      }
    }

    LFM3_REGEX.find(stem)?.let { m ->
      val size = m.groupValues[1]
      return if (size.isNotEmpty()) {
        "LFM3-${size.uppercase(Locale.US)}"
      } else {
        "LFM3"
      }
    }

    MINICPM5_REGEX.find(stem)?.let { m ->
      val size = m.groupValues[1]
      val active = m.groupValues[2]
      return buildString {
        append("MiniCPM5")
        if (size.isNotEmpty()) {
          append('-')
          append(size.uppercase(Locale.US))
        }
        if (active.isNotEmpty()) {
          append('-')
          append(active.uppercase(Locale.US))
        }
      }
    }

    GRANITE42_REGEX.find(stem)?.let { m ->
      val size = m.groupValues[1]
      return if (size.isNotEmpty()) {
        "Granite 4.2 ${size.uppercase(Locale.US)}"
      } else {
        "Granite 4.2"
      }
    }

    // Generic fallback for any custom GGUF/.aegon model: strip matched quant token & tidy separators.
    val withoutQuant = if (quantRange != null) {
      val before = stem.substring(0, quantRange.first)
      val after = stem.substring(quantRange.last + 1)
      when {
        before.isBlank() -> after
        after.isBlank() -> before
        else -> "${before.trimEnd('-', '_', '.', ' ')}-${after.trimStart('-', '_', '.', ' ')}"
      }
    } else {
      stem
    }

    val cleaned = withoutQuant
      .trim('-', '_', '.', ' ')
      .replace(Regex("[-_]{2,}"), "-")
    return cleaned.ifBlank { stem }
  }
}
