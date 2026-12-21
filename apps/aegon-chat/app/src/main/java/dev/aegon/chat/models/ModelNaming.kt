package dev.aegon.chat.models

import java.util.Locale

/** Lower-case technical name shown in the UI, e.g. `gemma-4-e2b` or `qwen4-35b-a3b`. Never an extension. */
val InstalledModel.shortName: String
  get() = ModelNaming.shortName(familyLabel)

/** The quantization profile tag for an installed model. */
val InstalledModel.profileLabel: String
  get() = quantTag?.lowercase(Locale.US) ?: "default"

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
 * Cleans messages that come from the engine or the downloader before a person reads them:
 * file paths become model names, and internal file-extension wording becomes plain text.
 * Explicit user-facing validation errors (such as [ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE])
 * are preserved verbatim.
 */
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
