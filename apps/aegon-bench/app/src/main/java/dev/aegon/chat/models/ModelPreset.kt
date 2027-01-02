package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackProfile
import java.net.URI
import java.net.URLDecoder
import java.util.Locale

enum class ModelFormat(val extension: String, val displayName: String) {
  AEGON(".aegon", "AEGON"),
}

enum class ModelTier(val code: String) {
  XS("XS"),
  S("S"),
  M("M"),
  L("L"),
  ;

  val spokenSize: String
    get() = when (this) {
      XS -> "extra small"
      S -> "small"
      M -> "medium"
      L -> "large"
    }

  companion object {
    fun fromCode(code: String?): ModelTier? =
      entries.firstOrNull { it.code.equals(code?.trim(), ignoreCase = true) }
  }
}

fun drafterFormatFromKind(kind: String): DrafterFormat? = when (kind.trim().lowercase(Locale.US)) {
  "gemma_assistant" -> DrafterFormat.GEMMA_ASSISTANT
  "qwen_mtp" -> DrafterFormat.QWEN_MTP
  "lfm3_dspark" -> DrafterFormat.LFM3_DSPARK
  "dflash" -> DrafterFormat.DFLASH
  else -> null
}

fun templateFamilyFromName(name: String): ChatTemplateFamily? = when (name.trim().lowercase(Locale.US)) {
  "gemma4" -> ChatTemplateFamily.GEMMA4
  "qwen35" -> ChatTemplateFamily.QWEN35
  "qwen4" -> ChatTemplateFamily.QWEN4
  "lfm3" -> ChatTemplateFamily.LFM3
  "minicpm5" -> ChatTemplateFamily.MINICPM5
  "granite4" -> ChatTemplateFamily.GRANITE4
  "dory2" -> ChatTemplateFamily.DORY2
  else -> null
}

enum class DrafterFormat(
  val weightsFileName: String,
  val vulkanOnly: Boolean = false,
) {
  GEMMA_ASSISTANT(DrafterStorage.GEMMA_WEIGHTS_FILE_NAME),
  QWEN_MTP(DrafterStorage.QWEN_WEIGHTS_FILE_NAME),
  LFM3_DSPARK(DrafterStorage.DSPARK_WEIGHTS_FILE_NAME, vulkanOnly = true),
  DFLASH(DrafterStorage.DSPARK_WEIGHTS_FILE_NAME),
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
  val runtimeBytes: Long? = null,
) {
  val weightsFileName: String get() = format.weightsFileName
  val vulkanOnly: Boolean get() = format.vulkanOnly
  val expectedBytes: Long get() = configExpectedBytes + weightsExpectedBytes
  val estimatedRuntimeBytes: Long get() = runtimeBytes ?: expectedBytes

  fun runtimeBytesForBackend(backend: Backend?): Long = when {
    !vulkanOnly -> estimatedRuntimeBytes
    backend == null || backend == Backend.VULKAN || backend == Backend.AUTO -> estimatedRuntimeBytes
    else -> 0L
  }

  val isDirectWeightsFile: Boolean
    get() = indexExpectedBytes == null &&
      indexExpectedSha256 == null &&
      !weightsUrl.lowercase(Locale.US).endsWith(".json")
}

data class PrebuiltArtifact(
  val profile: PackProfile,
  val fileName: String,
  val url: String,
  val sizeBytes: Long,
  val sha256: String,
)

data class DownloadSpec(
  val url: String,
  val fileName: String,
  val expectedBytes: Long? = null,
  val expectedSha256: String? = null,
  val drafter: DrafterSpec? = null,
) {
  val totalExpectedBytes: Long?
    get() = expectedBytes?.let { it + (drafter?.expectedBytes ?: 0L) }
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
  val format: ModelFormat = ModelFormat.AEGON,
  val hasEmbeddedVision: Boolean = false,
  val drafter: DrafterSpec? = null,
  val artifacts: Map<PackProfile, PrebuiltArtifact> = emptyMap(),
  val vulkanOnly: Boolean = false,
  val minFreeRamBytes: Long? = null,
  val kvBytesPerToken: Long = DeviceFit.DEFAULT_KV_BYTES_PER_TOKEN,
  val tier: ModelTier = ModelTier.M,
  val minRamGb: Int = 8,
  val isMoE: Boolean = false,
  val supportsLoops: Boolean = false,
  val repo: String = "",
  val activeRamBytes: Long? = null,
  val isSupportedFamily: Boolean = true,
  val formerFileNames: List<String> = emptyList(),
) {
  val supportsVision: Boolean
    get() = hasEmbeddedVision

  val availableProfiles: List<PackProfile>
    get() = artifacts.keys.toList()

  fun resolveProfile(requested: PackProfile): PackProfile = when {
    requested in artifacts -> requested
    PackProfile.DEFAULT in artifacts -> PackProfile.DEFAULT
    artifacts.isNotEmpty() -> artifacts.keys.first()
    else -> requested
  }

  fun artifactFor(requested: PackProfile): PrebuiltArtifact? =
    if (artifacts.isEmpty()) null else artifacts[resolveProfile(requested)]

  fun totalDownloadBytes(profile: PackProfile): Long {
    val mainBytes = artifactFor(profile)?.sizeBytes ?: sizeBytes
    return mainBytes + (drafter?.expectedBytes ?: 0L)
  }

  val totalDownloadBytes: Long
    get() = sizeBytes + (drafter?.expectedBytes ?: 0L)

  fun toDownloadSpec(profile: PackProfile = PackProfile.DEFAULT): DownloadSpec {
    val art = artifactFor(profile)
    return if (art != null) {
      DownloadSpec(
        url = art.url,
        fileName = art.fileName,
        expectedBytes = art.sizeBytes,
        expectedSha256 = art.sha256,
        drafter = drafter,
      )
    } else {
      DownloadSpec(
        url = url,
        fileName = fileName,
        expectedBytes = sizeBytes,
        expectedSha256 = sha256,
        drafter = drafter,
      )
    }
  }
}

object Wave1Artifacts {
  const val ORG_BASE_URL = "https://huggingface.co/AegonInfer"
  const val LFM3_1_7B_DRAFTER_RUNTIME_BYTES = 344L * 1024L * 1024L
  const val GRANITE_42_3B_DRAFTER_RUNTIME_BYTES = 276L * 1024L * 1024L

  fun artifact(model: CatalogModel): PrebuiltArtifact = PrebuiltArtifact(
    profile = PackProfile.fromTag(model.quant) ?: PackProfile.DEFAULT,
    fileName = model.file.name,
    url = model.file.url,
    sizeBytes = model.file.sizeBytes,
    sha256 = model.file.sha256,
  )

  fun directDrafter(
    id: String,
    format: DrafterFormat,
    model: CatalogModel,
    runtimeBytes: Long? = null,
  ): DrafterSpec {
    val drafter = requireNotNull(model.drafter) { "${model.name} has no drafter in the catalog" }
    require(drafter.weights.name == format.weightsFileName) { "${model.name} drafter is not $format" }
    return DrafterSpec(
      id = id,
      format = format,
      repoBaseUrl = drafter.config.url.removeSuffix("/${drafter.config.name}"),
      configUrl = drafter.config.url,
      configExpectedBytes = drafter.config.sizeBytes,
      configExpectedSha256 = drafter.config.sha256,
      weightsUrl = drafter.weights.url,
      weightsExpectedBytes = drafter.weights.sizeBytes,
      weightsExpectedSha256 = drafter.weights.sha256,
      runtimeBytes = runtimeBytes,
    )
  }
}

object ModelCatalog {
  private val KV_BYTES_PER_TOKEN: Map<String, Long> = mapOf(
    "lfm3-1.7b" to 12_288L,
    "minicpm5-2b" to 43_008L,
    "qwen3.5-2b" to 12_288L,
    "granite-4.2-3b" to 81_920L,
    "gemma-4-e2b" to 6_144L,
    "gemma-4-e2b-xs" to 6_144L,
    "qwen3.5-4b" to 32_768L,
    "qwen3.5-4b-xs" to 32_768L,
    "gemma-4-e4b" to 16_384L,
    "gemma-4-e4b-s" to 16_384L,
    "granite-4.2-8b" to 163_840L,
    "granite-4.2-8b-m" to 163_840L,
  )

  private val MIN_FREE_RAM_BYTES: Map<String, Long> = mapOf(
    "granite-4.2-8b" to 6_100_000_000L,
  )

  private val ACTIVE_RAM_BYTES: Map<String, Long> = mapOf(
    "qwen4-35b-a3b-m" to 5_720_000_000L,
    "qwen4-35b-a3b" to 6_900_000_000L,
  )

  private val DRAFTER_IDS: Map<String, String> = mapOf(
    "lfm3-1.7b" to "lfm3-1.7b-dspark",
    "qwen3.5-2b" to "qwen35-2b-mtp",
    "granite-4.2-3b" to "granite-4.2-3b-dflash",
    "gemma-4-e2b" to "gemma-4-e2b-it-assistant",
    "qwen3.5-4b" to "qwen35-4b-mtp",
    "gemma-4-e4b" to "gemma-4-e4b-it-assistant",
  )

  private val DRAFTER_RUNTIME_BYTES: Map<String, Long> = mapOf(
    "lfm3-1.7b" to Wave1Artifacts.LFM3_1_7B_DRAFTER_RUNTIME_BYTES,
    "granite-4.2-3b" to Wave1Artifacts.GRANITE_42_3B_DRAFTER_RUNTIME_BYTES,
  )

  private fun presetOf(model: CatalogModel): ModelPreset {
    val artifact = Wave1Artifacts.artifact(model)
    val family = requireNotNull(templateFamilyFromName(model.family)) {
      "Unknown template family: ${model.family}"
    }
    val drafter = model.drafter?.let { catDrafter ->
      val format = requireNotNull(drafterFormatFromKind(catDrafter.kind)) {
        "Unknown drafter kind: ${catDrafter.kind}"
      }
      Wave1Artifacts.directDrafter(
        id = DRAFTER_IDS[model.id] ?: "${model.id}-${catDrafter.kind}",
        format = format,
        model = model,
        runtimeBytes = DRAFTER_RUNTIME_BYTES[model.id],
      )
    }
    return ModelPreset(
      id = model.id,
      displayName = model.name,
      family = family,
      quant = model.quant,
      fileName = artifact.fileName,
      url = artifact.url,
      sizeBytes = artifact.sizeBytes,
      sha256 = artifact.sha256,
      format = ModelFormat.AEGON,
      hasEmbeddedVision = model.hasVision,
      drafter = drafter,
      artifacts = mapOf(artifact.profile to artifact),
      vulkanOnly = model.vulkanOnly,
      minFreeRamBytes = MIN_FREE_RAM_BYTES[model.id],
      kvBytesPerToken = KV_BYTES_PER_TOKEN[model.id] ?: DeviceFit.DEFAULT_KV_BYTES_PER_TOKEN,
      tier = ModelTier.fromCode(model.tier) ?: ModelTier.M,
      minRamGb = model.minRamGb,
      isMoE = model.isMoE,
      supportsLoops = model.supportsLoops,
      repo = model.repo,
      activeRamBytes = ACTIVE_RAM_BYTES[model.id],
      isSupportedFamily = true,
      formerFileNames = model.formerFileNames,
    )
  }

  val presets: List<ModelPreset> = CatalogData.ALL.map(::presetOf)

  val LFM3_1_7B: ModelPreset = byId("lfm3-1.7b")!!
  val MINICPM5_2B: ModelPreset = byId("minicpm5-2b")!!
  val NEMOTRON_DORY2_4B_XS: ModelPreset = byId("nemotron-dory2.0-4b-xs")!!
  val QWEN_35_2B: ModelPreset = byId("qwen3.5-2b")!!
  val QWEN_35_4B_XS: ModelPreset = byId("qwen3.5-4b-xs")!!
  val GEMMA_4_E2B_XS: ModelPreset = byId("gemma-4-e2b-xs")!!
  val GRANITE_42_3B: ModelPreset = byId("granite-4.2-3b")!!
  val GEMMA_4_E4B_S: ModelPreset = byId("gemma-4-e4b-s")!!
  val MINICPM5_15B_A2_5B_S: ModelPreset = byId("minicpm5-15b-a2.5b-s")!!
  val NEMOTRON_DORY2_4B: ModelPreset = byId("nemotron-dory2.0-4b")!!
  val GEMMA_4_E2B: ModelPreset = byId("gemma-4-e2b")!!
  val GRANITE_42_8B_M: ModelPreset = byId("granite-4.2-8b-m")!!
  val QWEN_35_4B: ModelPreset = byId("qwen3.5-4b")!!
  val MINICPM5_15B_A2_5B_M: ModelPreset = byId("minicpm5-15b-a2.5b-m")!!
  val QWEN4_35B_A3B_M: ModelPreset = byId("qwen4-35b-a3b-m")!!
  val GEMMA_4_E4B: ModelPreset = byId("gemma-4-e4b")!!
  val GRANITE_42_8B: ModelPreset = byId("granite-4.2-8b")!!
  val MINICPM5_15B_A2_5B_L: ModelPreset = byId("minicpm5-15b-a2.5b-l")!!
  val QWEN4_35B_A3B: ModelPreset = byId("qwen4-35b-a3b")!!

  fun byId(id: String): ModelPreset? = presets.firstOrNull { it.id == id }

  fun byRepo(repo: String, catalog: List<ModelPreset> = presets): ModelPreset? =
    catalog.firstOrNull { it.repo.equals(repo.trim(), ignoreCase = true) }

  private val ANY_CASE_TIER_SUFFIX_REGEX = Regex("""-(xs|s|m|l)$""", RegexOption.IGNORE_CASE)

  private fun hasAnyCaseTierSuffix(fileName: String): Boolean {
    val trimmed = fileName.substringAfterLast('/').trim()
    val lower = trimmed.lowercase(Locale.US)
    val stem = when {
      lower.endsWith(ModelFormat.AEGON.extension) -> trimmed.dropLast(ModelFormat.AEGON.extension.length)
      lower.endsWith(ModelUrlValidator.GGUF_EXTENSION) -> trimmed.dropLast(ModelUrlValidator.GGUF_EXTENSION.length)
      else -> trimmed
    }
    return ANY_CASE_TIER_SUFFIX_REGEX.containsMatchIn(stem)
  }

  fun isInstalled(preset: ModelPreset, installed: List<InstalledModel>): Boolean =
    installed.any { item ->
      item.fileName.equals(preset.fileName, ignoreCase = true) ||
        preset.artifacts.values.any { it.fileName.equals(item.fileName, ignoreCase = true) } ||
        preset.formerFileNames.any { it.equals(item.fileName, ignoreCase = true) } ||
        (
          item.tier == null &&
            ModelNaming.tierOfFile(item.fileName) == null &&
            !hasAnyCaseTierSuffix(item.fileName) &&
            item.shortName == preset.baseShortName &&
            item.quantTag.equals(preset.quant, ignoreCase = true)
          )
    }

  fun byFileName(
    fileName: String,
    catalog: List<ModelPreset> = presets,
    includeFormerFileNames: Boolean = true,
  ): ModelPreset? =
    catalog.firstOrNull { preset ->
      preset.fileName.equals(fileName, ignoreCase = true) ||
        preset.artifacts.values.any { it.fileName.equals(fileName, ignoreCase = true) }
    } ?: if (includeFormerFileNames) {
      catalog.firstOrNull { preset ->
        preset.formerFileNames.any { it.equals(fileName, ignoreCase = true) }
      }
    } else {
      null
    }

  fun byUrl(url: String, catalog: List<ModelPreset> = presets): ModelPreset? {
    val trimmed = url.trim()
    return catalog.firstOrNull { preset ->
      preset.url == trimmed || preset.artifacts.values.any { it.url == trimmed }
    }
  }

  fun artifactByUrl(url: String, catalog: List<ModelPreset> = presets): Pair<ModelPreset, PrebuiltArtifact>? {
    val trimmed = url.trim()
    for (preset in catalog) {
      val art = preset.artifacts.values.firstOrNull { it.url == trimmed }
      if (art != null) return preset to art
    }
    return null
  }

  fun artifactByFileName(fileName: String, catalog: List<ModelPreset> = presets): Pair<ModelPreset, PrebuiltArtifact>? {
    for (preset in catalog) {
      val art = preset.artifacts.values.firstOrNull { it.fileName.equals(fileName, ignoreCase = true) }
      if (art != null) return preset to art
    }
    return null
  }

  fun downloadSpecByUrl(url: String, catalog: List<ModelPreset> = presets): DownloadSpec? {
    val trimmed = url.trim()
    artifactByUrl(trimmed, catalog)?.let { (preset, art) ->
      return preset.toDownloadSpec(art.profile)
    }
    return byUrl(trimmed, catalog)?.toDownloadSpec()
  }

  fun downloadSpecByFileName(fileName: String, catalog: List<ModelPreset> = presets): DownloadSpec? {
    artifactByFileName(fileName, catalog)?.let { (preset, art) ->
      return preset.toDownloadSpec(art.profile)
    }
    return byFileName(fileName, catalog, includeFormerFileNames = false)?.toDownloadSpec()
  }

  fun isVulkanOnly(fileNameOrShortName: String, catalog: List<ModelPreset> = presets): Boolean {
    val trimmed = fileNameOrShortName.trim()
    if (trimmed.isEmpty()) return false
    byFileName(trimmed, catalog)?.let { return it.vulkanOnly }
    if (ModelNaming.tierOfFile(trimmed) != null) return false
    val normalizedShort = if (trimmed.lowercase(Locale.US).endsWith(ModelFormat.AEGON.extension)) {
      ModelNaming.shortNameForFile(trimmed)
    } else {
      ModelNaming.shortName(trimmed)
    }
    return catalog.any { it.vulkanOnly && it.baseShortName == normalizedShort }
  }

  fun drafterSpecForFileName(
    fileName: String,
    catalog: List<ModelPreset> = presets,
  ): DrafterSpec? = byFileName(fileName, catalog)?.drafter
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

object ModelUrlValidator {
  const val GGUF_EXTENSION = ".gguf"
  const val GGUF_NOT_SUPPORTED_MESSAGE =
    "Aegon Bench installs .aegon models only. Pack GGUF files on a PC with aegon-pack, then use the .aegon link or import the file."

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

    if (!allowHttp) {
      DownloadSource.validateRequestUrl(trimmed)?.let { reason ->
        return UrlValidationResult.Invalid(reason)
      }
      val segments = uri.rawPath.orEmpty().removePrefix("/").split('/')
      if (segments.size < 5) {
        return UrlValidationResult.Invalid(DownloadSource.DISALLOWED_SOURCE_MESSAGE)
      }
    } else {
      val scheme = uri.scheme?.lowercase(Locale.US)
      if (scheme != "https" && scheme != "http") {
        return UrlValidationResult.Invalid("The link must start with https://.")
      }
      val host = uri.host?.lowercase(Locale.US)
      if (host.isNullOrBlank() || (host != "127.0.0.1" && host != "localhost" && host != DownloadSource.ALLOWED_HOST)) {
        return UrlValidationResult.Invalid(DownloadSource.DISALLOWED_SOURCE_MESSAGE)
      }
    }

    val fileName = deriveFileName(trimmed)
      ?: return UrlValidationResult.Invalid("The link does not end with a file name.")

    if (isGgufFileName(fileName)) {
      return UrlValidationResult.Invalid(GGUF_NOT_SUPPORTED_MESSAGE)
    }

    val format = formatForFileName(fileName)
      ?: return UrlValidationResult.Invalid("This link does not point to a supported model file.")

    return UrlValidationResult.Valid(
      normalizedUrl = trimmed,
      fileName = fileName,
      format = format,
    )
  }

  fun validateLocalFileName(fileName: String): String? = when {
    isGgufFileName(fileName) -> GGUF_NOT_SUPPORTED_MESSAGE
    formatForFileName(fileName) == ModelFormat.AEGON -> null
    else -> "This file is not a model Aegon can run."
  }

  fun isGgufFileName(fileName: String): Boolean =
    fileName.trim().lowercase(Locale.US).endsWith(GGUF_EXTENSION)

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
    val lower = fileName.trim().lowercase(Locale.US)
    return if (lower.endsWith(ModelFormat.AEGON.extension)) ModelFormat.AEGON else null
  }

  fun resolveDownloadSpec(
    rawUrl: String,
    catalog: List<ModelPreset> = ModelCatalog.presets,
  ): DownloadSpec? {
    val valid = validate(rawUrl) as? UrlValidationResult.Valid ?: return null
    ModelCatalog.downloadSpecByUrl(valid.normalizedUrl, catalog)?.let { return it }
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
