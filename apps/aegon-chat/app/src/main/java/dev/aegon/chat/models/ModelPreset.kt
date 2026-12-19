package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import java.io.File
import java.net.URI
import java.net.URLDecoder
import java.util.Locale

enum class ModelFormat(val extension: String, val displayName: String) {
  GGUF(".gguf", "GGUF"),
  AEGON(".aegon", "AEGON"),
}

data class VisionFileSpec(
  val url: String,
  val fileName: String,
  val expectedBytes: Long,
  val expectedSha256: String,
) {
  fun toDownloadSpec(): DownloadSpec = DownloadSpec(
    url = url,
    fileName = fileName,
    expectedBytes = expectedBytes,
    expectedSha256 = expectedSha256,
  )
}

enum class DrafterFormat(val weightsFileName: String) {
  GEMMA_ASSISTANT(DrafterStorage.GEMMA_WEIGHTS_FILE_NAME),
  QWEN_MTP(DrafterStorage.QWEN_WEIGHTS_FILE_NAME),
}

data class DrafterSpec(
  val id: String,
  val format: DrafterFormat,
  val repoBaseUrl: String,
  val configUrl: String,
  val configExpectedBytes: Long,
  val configExpectedSha256: String,
  val weightsUrl: String,
  val weightsExpectedBytes: Long,
  val weightsExpectedSha256: String,
  val indexExpectedBytes: Long? = null,
  val indexExpectedSha256: String? = null,
) {
  val weightsFileName: String get() = format.weightsFileName
  val expectedBytes: Long get() = configExpectedBytes + weightsExpectedBytes
}

data class DownloadSpec(
  val url: String,
  val fileName: String,
  val expectedBytes: Long? = null,
  val expectedSha256: String? = null,
  val vision: VisionFileSpec? = null,
  val drafter: DrafterSpec? = null,
) {
  val totalExpectedBytes: Long?
    get() = expectedBytes?.let { it + (vision?.expectedBytes ?: 0L) + (drafter?.expectedBytes ?: 0L) }
}

data class ModelPreset(
  val id: String,
  val displayName: String,
  val family: ChatTemplateFamily,
  val quant: String,
  val fileName: String,
  val url: String,
  val sizeBytes: Long,
  val sha256: String? = null,
  val format: ModelFormat = ModelFormat.GGUF,
  val vision: VisionFileSpec? = null,
  val drafter: DrafterSpec? = null,
) {
  val totalDownloadBytes: Long
    get() = sizeBytes + (vision?.expectedBytes ?: 0L) + (drafter?.expectedBytes ?: 0L)

  fun toDownloadSpec(): DownloadSpec = DownloadSpec(
    url = url,
    fileName = fileName,
    expectedBytes = sizeBytes,
    expectedSha256 = sha256,
    vision = vision,
    drafter = drafter,
  )
}

/**
 * Curated public HuggingFace HTTPS `.gguf` presets for Aegon.
 * URLs, sizes (`x-linked-size` / `Content-Length`), and SHA-256 hashes (`x-linked-etag` / LFS oid)
 * were verified via HEAD requests against huggingface.co.
 */
object ModelCatalog {
  val GEMMA_4_E2B = ModelPreset(
    id = "gemma-4-e2b-q4_k_m",
    displayName = "Gemma 4 E2B",
    family = ChatTemplateFamily.GEMMA4,
    quant = "Q4_K_M",
    fileName = "gemma-4-E2B-it-Q4_K_M.gguf",
    url = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
    sizeBytes = 3_106_738_272L,
    sha256 = "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8",
    format = ModelFormat.GGUF,
    vision = VisionFileSpec(
      url = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf",
      fileName = "gemma-4-E2B-it-mmproj-F16.gguf",
      expectedBytes = 985_654_080L,
      expectedSha256 = "140be8d7849741f88c50757d529b84373ee8e27052cc2236855b537f4a8215fa",
    ),
    drafter = DrafterSpec(
      id = "gemma-4-e2b-it-assistant",
      format = DrafterFormat.GEMMA_ASSISTANT,
      repoBaseUrl = "https://huggingface.co/google/gemma-4-E2B-it-assistant/resolve/2d874ef7d29f9a30599a1e4b3c1cbc9595f005df",
      configUrl = "https://huggingface.co/google/gemma-4-E2B-it-assistant/resolve/2d874ef7d29f9a30599a1e4b3c1cbc9595f005df/config.json",
      configExpectedBytes = 2_315L,
      configExpectedSha256 = "7f42f559a6a69ffaeaf6b61a1ece3a562a2ed5ad00b8d30f16917ba5ab1bcbe9",
      weightsUrl = "https://huggingface.co/google/gemma-4-E2B-it-assistant/resolve/2d874ef7d29f9a30599a1e4b3c1cbc9595f005df/model.safetensors",
      weightsExpectedBytes = 157_565_344L,
      weightsExpectedSha256 = "93682eb1c97639d18f007704dc880bd74cbe530adaf7b1bb561213863fdad2a6",
    ),
  )

  val GEMMA_4_E4B = ModelPreset(
    id = "gemma-4-e4b-q4_k_m",
    displayName = "Gemma 4 E4B",
    family = ChatTemplateFamily.GEMMA4,
    quant = "Q4_K_M",
    fileName = "gemma-4-E4B-it-Q4_K_M.gguf",
    url = "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf",
    sizeBytes = 4_977_171_584L,
    sha256 = "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87",
    format = ModelFormat.GGUF,
    vision = VisionFileSpec(
      url = "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/mmproj-F16.gguf",
      fileName = "gemma-4-E4B-it-mmproj-F16.gguf",
      expectedBytes = 990_372_672L,
      expectedSha256 = "ddf46c21d7078e95338cfc22306b19b276a29a5ad089023449dd54d4b6170a51",
    ),
    drafter = DrafterSpec(
      id = "gemma-4-e4b-it-assistant",
      format = DrafterFormat.GEMMA_ASSISTANT,
      repoBaseUrl = "https://huggingface.co/google/gemma-4-E4B-it-assistant/resolve/8d0031ea8c2109e2b1e86bb9368a4539b537f80a",
      configUrl = "https://huggingface.co/google/gemma-4-E4B-it-assistant/resolve/8d0031ea8c2109e2b1e86bb9368a4539b537f80a/config.json",
      configExpectedBytes = 2_315L,
      configExpectedSha256 = "13cdf5418e5a89cf951717a953cd11cef4e5c2743c4767e9e5dd72802954f822",
      weightsUrl = "https://huggingface.co/google/gemma-4-E4B-it-assistant/resolve/8d0031ea8c2109e2b1e86bb9368a4539b537f80a/model.safetensors",
      weightsExpectedBytes = 159_138_208L,
      weightsExpectedSha256 = "12875062fc25c51e8fa9b62abd2de7ad48b7d63f8559d5d604fbd5a3d6bcff16",
    ),
  )

  val QWEN_35_2B = ModelPreset(
    id = "qwen35-2b-q4_k_m",
    displayName = "Qwen3.5-2B",
    family = ChatTemplateFamily.QWEN35,
    quant = "Q4_K_M",
    fileName = "Qwen3.5-2B-Q4_K_M.gguf",
    url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
    sizeBytes = 1_280_835_840L,
    sha256 = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
    format = ModelFormat.GGUF,
    vision = VisionFileSpec(
      url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf",
      fileName = "Qwen3.5-2B-mmproj-F16.gguf",
      expectedBytes = 668_227_264L,
      expectedSha256 = "7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7",
    ),
    drafter = DrafterSpec(
      id = "qwen35-2b-mtp",
      format = DrafterFormat.QWEN_MTP,
      repoBaseUrl = "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/15852e8c16360a2fea060d615a32b45270f8a8fc",
      configUrl = "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json",
      configExpectedBytes = 2_908L,
      configExpectedSha256 = "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
      weightsUrl = "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/15852e8c16360a2fea060d615a32b45270f8a8fc/model.safetensors.index.json",
      weightsExpectedBytes = 121_658_032L,
      weightsExpectedSha256 = "06feba6e547a72b1c40798be0c57e6156e89a860c3e2bb62ce2d54f104b8d017",
      indexExpectedBytes = 64_460L,
      indexExpectedSha256 = "aca8afed9da75b0f050b408d270766fd77627f1af401e240f61c3b47d0db02f9",
    ),
  )

  val QWEN_35_4B = ModelPreset(
    id = "qwen35-4b-q4_k_m",
    displayName = "Qwen3.5-4B",
    family = ChatTemplateFamily.QWEN35,
    quant = "Q4_K_M",
    fileName = "Qwen3.5-4B-Q4_K_M.gguf",
    url = "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf",
    sizeBytes = 2_740_937_888L,
    sha256 = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
    format = ModelFormat.GGUF,
    vision = VisionFileSpec(
      url = "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf",
      fileName = "Qwen3.5-4B-mmproj-F16.gguf",
      expectedBytes = 672_423_616L,
      expectedSha256 = "cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864",
    ),
    drafter = DrafterSpec(
      id = "qwen35-4b-mtp",
      format = DrafterFormat.QWEN_MTP,
      repoBaseUrl = "https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
      configUrl = "https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json",
      configExpectedBytes = 3_161L,
      configExpectedSha256 = "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
      weightsUrl = "https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/model.safetensors.index.json",
      weightsExpectedBytes = 241_200_832L,
      weightsExpectedSha256 = "7e42172e7451bc3a522d986eb15fac88780dc7f7c4c8832dd5844603b590ee35",
      indexExpectedBytes = 76_196L,
      indexExpectedSha256 = "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    ),
  )

  val presets: List<ModelPreset> = listOf(
    QWEN_35_2B,
    QWEN_35_4B,
    GEMMA_4_E2B,
    GEMMA_4_E4B,
  )

  fun byId(id: String): ModelPreset? = presets.firstOrNull { it.id == id }

  fun byFileName(fileName: String): ModelPreset? =
    presets.firstOrNull { it.fileName.equals(fileName, ignoreCase = true) }

  fun byVisionFileName(fileName: String): ModelPreset? =
    presets.firstOrNull { it.vision?.fileName?.equals(fileName, ignoreCase = true) == true }

  fun byAnyFileName(fileName: String): ModelPreset? =
    byFileName(fileName) ?: byVisionFileName(fileName)

  fun byUrl(url: String): ModelPreset? {
    val trimmed = url.trim()
    return presets.firstOrNull { it.url == trimmed }
  }

  fun byVisionUrl(url: String): ModelPreset? {
    val trimmed = url.trim()
    return presets.firstOrNull { it.vision?.url == trimmed }
  }

  fun byAnyUrl(url: String): ModelPreset? =
    byUrl(url) ?: byVisionUrl(url)

  /** Returns the matching vision-capable preset for an installed model, if any. */
  fun visionPresetFor(model: InstalledModel): ModelPreset? {
    val short = model.shortName
    return presets.firstOrNull { it.vision != null && it.shortName == short }
  }

  /**
   * Returns the preset's companion vision file in [modelsDir] if [fileName] is that preset's
   * main model file and the vision file is present at its full expected byte size.
   */
  fun companionVisionFile(
    modelsDir: File,
    fileName: String,
    catalog: List<ModelPreset> = presets,
  ): File? {
    val preset = catalog.firstOrNull { it.fileName.equals(fileName, ignoreCase = true) } ?: return null
    val vision = preset.vision ?: return null
    val candidate = File(modelsDir, vision.fileName)
    return candidate.takeIf { it.isFile && it.length() == vision.expectedBytes }
  }

  /** Returns the drafter spec associated with [fileName] in [catalog], if any. */
  fun drafterSpecForFileName(
    fileName: String,
    catalog: List<ModelPreset> = presets,
  ): DrafterSpec? =
    catalog.firstOrNull { it.fileName.equals(fileName, ignoreCase = true) }?.drafter
}

sealed interface UrlValidationResult {
  data class Valid(
    val normalizedUrl: String,
    val fileName: String,
    val format: ModelFormat,
  ) : UrlValidationResult

  data class Invalid(
    val reason: String,
  ) : UrlValidationResult
}

/**
 * Validates custom model download URLs:
 * - HTTPS only (rejects `http://` cleartext and non-HTTPS schemes)
 * - Valid host
 * - Path filename (ignoring query string and fragment) must end in `.gguf` or `.aegon`
 */
object ModelUrlValidator {
  fun validate(rawUrl: String): UrlValidationResult =
    validateInternal(rawUrl = rawUrl, allowHttp = false)

  internal fun validateInternal(rawUrl: String, allowHttp: Boolean): UrlValidationResult {
    val trimmed = rawUrl.trim()
    if (trimmed.isEmpty()) {
      return UrlValidationResult.Invalid("Enter a link to a model file.")
    }
    if (trimmed.any { it.isWhitespace() }) {
      return UrlValidationResult.Invalid("The link must not contain spaces.")
    }

    val uri = runCatching { URI(trimmed) }.getOrNull()
      ?: return UrlValidationResult.Invalid("This is not a valid link.")

    val scheme = uri.scheme?.lowercase(Locale.US)
    if (scheme == "http" && !allowHttp) {
      return UrlValidationResult.Invalid("Plain HTTP is not allowed. Use an https:// link.")
    }
    if (scheme != "https" && !(allowHttp && scheme == "http")) {
      return UrlValidationResult.Invalid("The link must start with https://.")
    }
    if (uri.host.isNullOrBlank()) {
      return UrlValidationResult.Invalid("The link has no website in it.")
    }

    val fileName = deriveFileName(trimmed)
      ?: return UrlValidationResult.Invalid("The link does not end with a file name.")

    val format = formatForFileName(fileName)
      ?: return UrlValidationResult.Invalid("This link does not point to a supported model file.")

    return UrlValidationResult.Valid(
      normalizedUrl = trimmed,
      fileName = fileName,
      format = format,
    )
  }

  /**
   * Derives the decoded filename from the URL path, ignoring query strings (`?`) and fragments (`#`).
   * Returns `null` if no safe filename segment exists.
   */
  fun deriveFileName(rawUrl: String): String? {
    val trimmed = rawUrl.trim()
    if (trimmed.isEmpty()) return null
    val path = runCatching { URI(trimmed).rawPath }.getOrNull()
      ?: trimmed.substringBefore('#').substringBefore('?')
    if (path.isNullOrEmpty()) return null
    val lastSegment = path.substringAfterLast('/').trim()
    if (lastSegment.isEmpty()) return null
    val decoded = runCatching { URLDecoder.decode(lastSegment, "UTF-8") }.getOrDefault(lastSegment)
    if (
      decoded.isEmpty() ||
      decoded == "." ||
      decoded == ".." ||
      decoded.contains('/') ||
      decoded.contains('\\') ||
      decoded.any { it.code < 0x20 || it.code == 0x7F }
    ) {
      return null
    }
    return decoded
  }

  fun formatForFileName(fileName: String): ModelFormat? {
    val lower = fileName.lowercase(Locale.US)
    return when {
      lower.endsWith(ModelFormat.GGUF.extension) -> ModelFormat.GGUF
      lower.endsWith(ModelFormat.AEGON.extension) -> ModelFormat.AEGON
      else -> null
    }
  }

  /**
   * Resolves a validated custom or preset URL into a [DownloadSpec].
   * Matches [ModelCatalog] presets to attach verified expected size and SHA-256 when available.
   */
  fun resolveDownloadSpec(rawUrl: String): DownloadSpec? {
    val valid = validate(rawUrl) as? UrlValidationResult.Valid ?: return null
    val preset = ModelCatalog.byUrl(valid.normalizedUrl)
    if (preset != null) {
      return preset.toDownloadSpec()
    }
    return DownloadSpec(
      url = valid.normalizedUrl,
      fileName = valid.fileName,
      expectedBytes = null,
      expectedSha256 = null,
    )
  }
}

object ByteFormat {
  const val DEFAULT_FREE_HEADROOM_BYTES: Long = 256L * 1024L * 1024L

  fun formatBytes(bytes: Long): String {
    if (bytes < 0L) return "0 B"
    val gb = 1_000_000_000.0
    val mb = 1_000_000.0
    val kb = 1_000.0
    return when {
      bytes >= gb -> String.format(Locale.US, "%.2f GB", bytes / gb)
      bytes >= mb -> String.format(Locale.US, "%.0f MB", bytes / mb)
      bytes >= kb -> String.format(Locale.US, "%.0f KB", bytes / kb)
      else -> "$bytes B"
    }
  }

  /** Model sizes always read in GB ("0.91 GB"), so they can be compared at a glance. */
  fun formatModelSize(bytes: Long): String =
    if (bytes >= 50_000_000L) String.format(Locale.US, "%.2f GB", bytes / 1_000_000_000.0) else formatBytes(bytes)

  fun formatProgressMb(bytesDone: Long, totalBytes: Long?): String {
    val doneMb = bytesDone.coerceAtLeast(0L) / 1_000_000.0
    return if (totalBytes != null && totalBytes > 0L) {
      val totalMb = totalBytes / 1_000_000.0
      String.format(Locale.US, "%.0f / %.0f MB", doneMb, totalMb)
    } else {
      String.format(Locale.US, "%.0f MB", doneMb)
    }
  }

  fun formatSpeed(bytesPerSec: Long): String {
    if (bytesPerSec <= 0L) return ""
    return when {
      bytesPerSec >= 1_000_000L -> String.format(Locale.US, "%.1f MB/s", bytesPerSec / 1_000_000.0)
      bytesPerSec >= 1_000L -> String.format(Locale.US, "%.0f KB/s", bytesPerSec / 1_000.0)
      else -> "$bytesPerSec B/s"
    }
  }
}
