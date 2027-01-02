package dev.aegon.chat.models

import java.util.Locale

val InstalledModel.shortName: String
  get() = ModelNaming.shortName(familyLabel)

val InstalledModel.profileLabel: String
  get() = quantTag?.lowercase(Locale.US) ?: "default"

val InstalledModel.lineName: String
  get() = if (tier != null) shortName else "$shortName · $profileLabel"

val InstalledModel.shortLabel: String
  get() = if (tier != null) "${tier.code} · $shortName" else "$shortName · $profileLabel"

val ModelPreset.shortName: String
  get() = ModelNaming.shortName(displayName)

val ModelPreset.baseShortName: String
  get() = ModelNaming.baseShortName(displayName)

object ModelNaming {
  private val SIZE_REGEX = Regex("""(?<![a-z0-9.])(e?\d+(?:\.\d+)?b)(?![a-z0-9])""")
  private val ACTIVE_EXPERTS_REGEX = Regex("""-a\d+(?:\.\d+)?b(?![a-z0-9])""")
  private val DISPLAY_TIER_SUFFIX_REGEX = Regex("""\s+\((XS|S|M|L)\)$""")
  private val FILE_TIER_SUFFIX_REGEX = Regex("""-(XS|S|M|L)$""")

  fun shortName(label: String): String =
    label.trim().lowercase(Locale.US).replace(Regex("""[\s_]+"""), "-")

  fun baseShortName(displayName: String): String =
    shortName(displayName.trim().replace(DISPLAY_TIER_SUFFIX_REGEX, ""))

  fun shortNameForFile(fileName: String): String {
    val parsed = ModelLabelParser.parse(fileName.substringAfterLast('/'))
    return shortName(parsed.familyLabel)
  }

  fun tierOfFile(fileName: String): ModelTier? {
    val trimmed = fileName.substringAfterLast('/').trim()
    val lower = trimmed.lowercase(Locale.US)
    val stem = when {
      lower.endsWith(ModelFormat.AEGON.extension) -> trimmed.dropLast(ModelFormat.AEGON.extension.length)
      lower.endsWith(ModelUrlValidator.GGUF_EXTENSION) -> trimmed.dropLast(ModelUrlValidator.GGUF_EXTENSION.length)
      else -> trimmed
    }
    val code = FILE_TIER_SUFFIX_REGEX.find(stem)?.groupValues?.get(1)
    return ModelTier.fromCode(code)
  }

  fun transferNameForFile(fileName: String): String {
    val base = shortNameForFile(fileName)
    val tier = tierOfFile(fileName)
    return if (tier != null) "${tier.code} · $base" else base
  }

  fun badge(shortName: String): String? = when {
    ACTIVE_EXPERTS_REGEX.containsMatchIn(shortName) -> "MoE"
    else -> SIZE_REGEX.find(shortName)?.groupValues?.get(1)?.uppercase(Locale.US)?.takeIf { it.length <= 4 }
  }
}

object UserText {
  private val FILE_REGEX = Regex("""[^\s"'()<>]*\.aegon\b""", RegexOption.IGNORE_CASE)

  fun plain(message: String): String {
    if (message == ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE) return message
    return message.replace(FILE_REGEX) { m -> describeFile(m.value) }
  }

  private fun describeFile(path: String): String {
    val name = path.substringAfterLast('/').substringAfterLast('\\')
    if (name.startsWith('.')) return "model file"
    val parsed = ModelLabelParser.parse(name)
    val short = ModelNaming.shortName(parsed.familyLabel)
    val profile = parsed.quantTag?.lowercase(Locale.US)?.takeIf { it.startsWith("q") }
    return if (profile != null) "$short · $profile" else short
  }
}
