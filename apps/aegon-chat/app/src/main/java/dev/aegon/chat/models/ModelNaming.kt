package dev.aegon.chat.models

import dev.aegon.chat.engine.PackProfile
import java.util.Locale

/** Lower-case technical name shown in the UI, e.g. `gemma-4-e2b` or `qwen4-35b-a3b`. Never an extension. */
val InstalledModel.shortName: String
  get() = ModelNaming.shortName(familyLabel)

/** True once the model has been optimized for this device. */
val InstalledModel.isOptimized: Boolean
  get() = format == ModelFormat.AEGON

/** The optimization profile, or a plain note for an older model that was never optimized. */
val InstalledModel.profileLabel: String
  get() = if (isOptimized) quantTag?.lowercase(Locale.US) ?: "optimized" else "not optimized"

val InstalledModel.shortLabel: String
  get() = "$shortName · $profileLabel"

val ModelPreset.shortName: String
  get() = ModelNaming.shortName(displayName)

object ModelNaming {
  private val SIZE_REGEX = Regex("""(?<![a-z0-9.])(e?\d+(?:\.\d+)?b)(?![a-z0-9])""")
  private val ACTIVE_EXPERTS_REGEX = Regex("""-a\d+(?:\.\d+)?b(?![a-z0-9])""")

  fun shortName(label: String): String =
    label.trim().lowercase(Locale.US).replace(Regex("""[\s_]+"""), "-")

  /** Short name for any model file name, dropping its extension and quantization suffix. */
  fun shortNameForFile(fileName: String): String {
    val parsed = ModelLabelParser.parse(fileName.substringAfterLast('/'))
    return shortName(parsed.familyLabel)
  }

  /** Text for the hexagon badge (`2B`, `E4B`, `MoE`), or null when the name has no size in it. */
  fun badge(shortName: String): String? = when {
    ACTIVE_EXPERTS_REGEX.containsMatchIn(shortName) -> "MoE"
    else -> SIZE_REGEX.find(shortName)?.groupValues?.get(1)?.uppercase(Locale.US)?.takeIf { it.length <= 4 }
  }
}

/**
 * Cleans messages that come from the engine, the downloader or the optimizer before a person reads them:
 * file names become model names, and internal words for formats and packing become plain ones.
 */
object UserText {
  private val FILE_REGEX = Regex("""[^\s"'()<>]*\.(?:gguf|aegon)\b""", RegexOption.IGNORE_CASE)
  private val FORMAT_REGEX = Regex("""\b(?:gguf|mmproj)\b""", RegexOption.IGNORE_CASE)
  private val PACK_REGEX = Regex("""\b(pack)(ing|ed|er|s)?\b""", RegexOption.IGNORE_CASE)

  fun plain(message: String): String = message
    .replace(FILE_REGEX) { m -> describeFile(m.value) }
    .replace(FORMAT_REGEX, "model")
    .replace(PACK_REGEX) { m ->
      val word = when (m.groupValues[2].lowercase(Locale.US)) {
        "ing" -> "optimizing"
        "ed" -> "optimized"
        "er" -> "optimizer"
        "s" -> "optimizes"
        else -> "optimize"
      }
      if (m.value.first().isUpperCase()) word.replaceFirstChar { it.uppercase(Locale.US) } else word
    }

  private fun describeFile(path: String): String {
    val name = path.substringAfterLast('/').substringAfterLast('\\')
    if (name.startsWith('.')) return "model file"
    val parsed = ModelLabelParser.parse(name)
    val short = ModelNaming.shortName(parsed.familyLabel)
    val profile = PackProfile.fromTag(parsed.quantTag)?.tag
    return if (profile != null && parsed.format == ModelFormat.AEGON) "$short · $profile" else short
  }
}
