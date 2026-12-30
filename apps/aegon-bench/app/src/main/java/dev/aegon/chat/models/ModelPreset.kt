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
    profile = PackProfile.entries.first { it.tag == model.quant },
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
  private fun presetOf(
    id: String,
    model: CatalogModel,
    family: ChatTemplateFamily,
    drafter: DrafterSpec? = null,
    minFreeRamBytes: Long? = null,
    kvBytesPerToken: Long = DeviceFit.DEFAULT_KV_BYTES_PER_TOKEN,
  ): ModelPreset {
    val artifact = Wave1Artifacts.artifact(model)
    return ModelPreset(
      id = id,
      displayName = model.name,
      family = family,
      quant = artifact.profile.tag,
      fileName = artifact.fileName,
      url = artifact.url,
      sizeBytes = artifact.sizeBytes,
      sha256 = artifact.sha256,
      format = ModelFormat.AEGON,
      hasEmbeddedVision = model.hasVision,
      drafter = drafter,
      artifacts = mapOf(artifact.profile to artifact),
      vulkanOnly = model.vulkanOnly,
      minFreeRamBytes = minFreeRamBytes,
      kvBytesPerToken = kvBytesPerToken,
    )
  }

  val LFM3_1_7B = presetOf(
    id = "lfm3-1.7b",
    model = CatalogData.LFM3_1_7B,
    family = ChatTemplateFamily.LFM3,
    kvBytesPerToken = 12_288L,
    drafter = Wave1Artifacts.directDrafter(
      id = "lfm3-1.7b-dspark",
      format = DrafterFormat.LFM3_DSPARK,
      model = CatalogData.LFM3_1_7B,
      runtimeBytes = Wave1Artifacts.LFM3_1_7B_DRAFTER_RUNTIME_BYTES,
    ),
  )

  val MINICPM5_2B = presetOf(
    id = "minicpm5-2b",
    model = CatalogData.MINICPM5_2B,
    family = ChatTemplateFamily.MINICPM5,
    kvBytesPerToken = 43_008L,
  )

  val QWEN_35_2B = presetOf(
    id = "qwen35-2b",
    model = CatalogData.QWEN3_5_2B,
    family = ChatTemplateFamily.QWEN35,
    kvBytesPerToken = 12_288L,
    drafter = Wave1Artifacts.directDrafter(
      id = "qwen35-2b-mtp",
      format = DrafterFormat.QWEN_MTP,
      model = CatalogData.QWEN3_5_2B,
    ),
  )

  val GRANITE_42_3B = presetOf(
    id = "granite-4.2-3b",
    model = CatalogData.GRANITE_4_2_3B,
    family = ChatTemplateFamily.GRANITE4,
    kvBytesPerToken = 81_920L,
    drafter = Wave1Artifacts.directDrafter(
      id = "granite-4.2-3b-dflash",
      format = DrafterFormat.DFLASH,
      model = CatalogData.GRANITE_4_2_3B,
      runtimeBytes = Wave1Artifacts.GRANITE_42_3B_DRAFTER_RUNTIME_BYTES,
    ),
  )

  val GEMMA_4_E2B = presetOf(
    id = "gemma-4-e2b",
    model = CatalogData.GEMMA_4_E2B,
    family = ChatTemplateFamily.GEMMA4,
    kvBytesPerToken = 6_144L,
    drafter = Wave1Artifacts.directDrafter(
      id = "gemma-4-e2b-it-assistant",
      format = DrafterFormat.GEMMA_ASSISTANT,
      model = CatalogData.GEMMA_4_E2B,
    ),
  )

  val QWEN_35_4B = presetOf(
    id = "qwen35-4b",
    model = CatalogData.QWEN3_5_4B,
    family = ChatTemplateFamily.QWEN35,
    kvBytesPerToken = 32_768L,
    drafter = Wave1Artifacts.directDrafter(
      id = "qwen35-4b-mtp",
      format = DrafterFormat.QWEN_MTP,
      model = CatalogData.QWEN3_5_4B,
    ),
  )

  val GEMMA_4_E4B = presetOf(
    id = "gemma-4-e4b",
    model = CatalogData.GEMMA_4_E4B,
    family = ChatTemplateFamily.GEMMA4,
    kvBytesPerToken = 16_384L,
    drafter = Wave1Artifacts.directDrafter(
      id = "gemma-4-e4b-it-assistant",
      format = DrafterFormat.GEMMA_ASSISTANT,
      model = CatalogData.GEMMA_4_E4B,
    ),
  )

  val GRANITE_42_8B = presetOf(
    id = "granite-4.2-8b",
    model = CatalogData.GRANITE_4_2_8B,
    family = ChatTemplateFamily.GRANITE4,
    minFreeRamBytes = 6_100_000_000L,
    kvBytesPerToken = 163_840L,
  )

  val presets: List<ModelPreset> = listOf(
    LFM3_1_7B,
    MINICPM5_2B,
    QWEN_35_2B,
    GRANITE_42_3B,
    GEMMA_4_E2B,
    QWEN_35_4B,
    GEMMA_4_E4B,
    GRANITE_42_8B,
  )

  fun byId(id: String): ModelPreset? = presets.firstOrNull { it.id == id }

  fun byFileName(fileName: String, catalog: List<ModelPreset> = presets): ModelPreset? =
    catalog.firstOrNull { preset ->
      preset.fileName.equals(fileName, ignoreCase = true) ||
        preset.artifacts.values.any { it.fileName.equals(fileName, ignoreCase = true) }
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
    return byFileName(fileName, catalog)?.toDownloadSpec()
  }

  fun isVulkanOnly(fileNameOrShortName: String, catalog: List<ModelPreset> = presets): Boolean {
    val trimmed = fileNameOrShortName.trim()
    if (trimmed.isEmpty()) return false
    byFileName(trimmed, catalog)?.let { return it.vulkanOnly }
    if (catalog === presets && CatalogData.GRANITE_4_2_8B_M.file.name.equals(trimmed, ignoreCase = true)) {
      return CatalogData.GRANITE_4_2_8B_M.vulkanOnly
    }
    val normalizedShort = if (trimmed.lowercase(Locale.US).endsWith(ModelFormat.AEGON.extension)) {
      ModelNaming.shortNameForFile(trimmed)
    } else {
      ModelNaming.shortName(trimmed)
    }
    return catalog.any { it.vulkanOnly && it.shortName == normalizedShort }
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

  fun resolveDownloadSpec(rawUrl: String): DownloadSpec? {
    val valid = validate(rawUrl) as? UrlValidationResult.Valid ?: return null
    ModelCatalog.downloadSpecByUrl(valid.normalizedUrl)?.let { return it }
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
