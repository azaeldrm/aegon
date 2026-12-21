package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.PackProfile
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

  /**
   * True when [weightsUrl] points directly to the assembled weights file (`model.safetensors` or
   * `mtp.safetensors`) rather than a multi-shard `model.safetensors.index.json`.
   */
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
  val format: ModelFormat = ModelFormat.AEGON,
  val vision: VisionFileSpec? = null,
  val hasEmbeddedVision: Boolean = false,
  val drafter: DrafterSpec? = null,
  val artifacts: Map<PackProfile, PrebuiltArtifact> = emptyMap(),
  val vulkanOnly: Boolean = false,
  val minFreeRamBytes: Long? = null,
) {
  val supportsVision: Boolean
    get() = hasEmbeddedVision || vision != null

  val availableProfiles: List<PackProfile>
    get() = artifacts.keys.toList()

  /**
   * Picks the best available prebuilt profile for [requested]:
   * exact match if present, else [PackProfile.DEFAULT] if present, else the first available profile.
   */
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
    return mainBytes + (vision?.expectedBytes ?: 0L) + (drafter?.expectedBytes ?: 0L)
  }

  val totalDownloadBytes: Long
    get() = sizeBytes + (vision?.expectedBytes ?: 0L) + (drafter?.expectedBytes ?: 0L)

  fun toDownloadSpec(profile: PackProfile = PackProfile.DEFAULT): DownloadSpec {
    val art = artifactFor(profile)
    return if (art != null) {
      DownloadSpec(
        url = art.url,
        fileName = art.fileName,
        expectedBytes = art.sizeBytes,
        expectedSha256 = art.sha256,
        vision = vision,
        drafter = drafter,
      )
    } else {
      DownloadSpec(
        url = url,
        fileName = fileName,
        expectedBytes = sizeBytes,
        expectedSha256 = sha256,
        vision = vision,
        drafter = drafter,
      )
    }
  }
}

/**
 * Single table of Wave 1 prebuilt `.aegon` artifact sizes and SHA-256 digests published under
 * `https://huggingface.co/AegonInfer/<repo>/resolve/main/<file>`.
 *
 * All 12 `.aegon` archives and 8 companion drafter files hold verified exact byte counts and
 * SHA-256 digests from `/srv/data/models/aegon/packs/hf-wave1/files.json`.
 */
object Wave1Artifacts {
  const val ORG_BASE_URL = "https://huggingface.co/AegonInfer"
  const val TODO_SHA = "TODO_SHA_FILL_FROM_HFP_PACK"

  data class FileDigest(val bytes: Long, val sha256: String)

  // --- 2026 Q4-only dense models (exact bytes & SHA-256 from BF16 packs) ---
  val LFM3_1_7B_Q4 = FileDigest(
    bytes = 979_953_792L,
    sha256 = "494325178fe38bf4fd8cca35749993b7624d3439a85f84d31f69b0051f8c731a",
  )
  val MINICPM5_2B_Q4 = FileDigest(
    bytes = 1_419_352_320L,
    sha256 = "79ac5ffee3036a2d9ec16f0f98fa892af35d0e5a85b717be6a71dbbb9caabb1f",
  )
  val GRANITE_42_3B_Q4 = FileDigest(
    bytes = 2_061_488_128L,
    sha256 = "05a55c130ce3abb01f176d330aa4423ca94a3aed683db0b6611ee267657d11b7",
  )
  val GRANITE_42_8B_Q4 = FileDigest(
    bytes = 4_948_584_448L,
    sha256 = "fb5409602a4e8d2906842f448a4682003b24f8d419e641d1b75902338179a2a8",
  )

  // --- Qwen3.5 & Gemma 4 BF16+mmproj `.aegon` packs (embedded vision, verified exact digests) ---
  val QWEN_35_2B_Q3_M = FileDigest(
    bytes = 1_635_290_368L,
    sha256 = "a735f6281805bb6ccd94c13b0a70ed24629ecbae1ce2616a3ca6979ca83f4351",
  )
  val QWEN_35_2B_Q4 = FileDigest(
    bytes = 1_734_380_800L,
    sha256 = "5f37f92c899ab59c807216784845875f320430aec74d256e7f113a4aead676ae",
  )
  val QWEN_35_4B_Q3_M = FileDigest(
    bytes = 2_800_104_448L,
    sha256 = "0115d7d0c345786d9222b92ef56dcfc92bb411eee5de70d0ecc2db8f4e42eba0",
  )
  val QWEN_35_4B_Q4 = FileDigest(
    bytes = 3_056_677_888L,
    sha256 = "16fe96c39b6869fe50547e9a3f61ea86dfa22dc7dde703a632128ab94c6432a9",
  )
  val GEMMA_4_E2B_Q3_M = FileDigest(
    bytes = 2_774_039_296L,
    sha256 = "80c5a42b1e908975634a0a46b2f27b289451171c0d2c2199f303b164f3ca5e9b",
  )
  val GEMMA_4_E2B_Q4 = FileDigest(
    bytes = 2_950_986_496L,
    sha256 = "2a6b516d6affc352c0fed3bfc77abc9ac23abeb3514c3ce635d1305cbcc5f4a1",
  )
  val GEMMA_4_E4B_Q3_M = FileDigest(
    bytes = 4_164_508_288L,
    sha256 = "69f6330f0a08c6c4d2319fc4ea99a81573b080743bcf9e3672c7ba4db674fbf2",
  )
  val GEMMA_4_E4B_Q4 = FileDigest(
    bytes = 4_547_893_888L,
    sha256 = "298e73ba19539396713af67d1385a42b42caa58f1810d63eceb45dcefeab8aa3",
  )

  // --- Direct-file companion drafters (exact bytes & SHA-256 verified via sha256sum) ---
  val QWEN_35_2B_DRAFTER_CONFIG = FileDigest(
    bytes = 2_908L,
    sha256 = "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
  )
  val QWEN_35_2B_DRAFTER_WEIGHTS = FileDigest(
    bytes = 121_658_032L,
    sha256 = "06feba6e547a72b1c40798be0c57e6156e89a860c3e2bb62ce2d54f104b8d017",
  )
  val QWEN_35_4B_DRAFTER_CONFIG = FileDigest(
    bytes = 3_161L,
    sha256 = "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
  )
  val QWEN_35_4B_DRAFTER_WEIGHTS = FileDigest(
    bytes = 241_200_832L,
    sha256 = "7e42172e7451bc3a522d986eb15fac88780dc7f7c4c8832dd5844603b590ee35",
  )
  val GEMMA_4_E2B_DRAFTER_CONFIG = FileDigest(
    bytes = 2_315L,
    sha256 = "7f42f559a6a69ffaeaf6b61a1ece3a562a2ed5ad00b8d30f16917ba5ab1bcbe9",
  )
  val GEMMA_4_E2B_DRAFTER_WEIGHTS = FileDigest(
    bytes = 157_565_344L,
    sha256 = "93682eb1c97639d18f007704dc880bd74cbe530adaf7b1bb561213863fdad2a6",
  )
  val GEMMA_4_E4B_DRAFTER_CONFIG = FileDigest(
    bytes = 2_315L,
    sha256 = "13cdf5418e5a89cf951717a953cd11cef4e5c2743c4767e9e5dd72802954f822",
  )
  val GEMMA_4_E4B_DRAFTER_WEIGHTS = FileDigest(
    bytes = 159_138_208L,
    sha256 = "12875062fc25c51e8fa9b62abd2de7ad48b7d63f8559d5d604fbd5a3d6bcff16",
  )

  fun fileUrl(repo: String, path: String): String = "$ORG_BASE_URL/$repo/resolve/main/$path"

  fun artifact(repo: String, profile: PackProfile, fileName: String, digest: FileDigest): PrebuiltArtifact =
    PrebuiltArtifact(
      profile = profile,
      fileName = fileName,
      url = fileUrl(repo, fileName),
      sizeBytes = digest.bytes,
      sha256 = digest.sha256,
    )

  fun directDrafter(
    id: String,
    repo: String,
    format: DrafterFormat,
    config: FileDigest,
    weights: FileDigest,
  ): DrafterSpec = DrafterSpec(
    id = id,
    format = format,
    repoBaseUrl = "$ORG_BASE_URL/$repo/resolve/main/drafter",
    configUrl = fileUrl(repo, "drafter/${DrafterStorage.CONFIG_FILE_NAME}"),
    configExpectedBytes = config.bytes,
    configExpectedSha256 = config.sha256,
    weightsUrl = fileUrl(repo, "drafter/${format.weightsFileName}"),
    weightsExpectedBytes = weights.bytes,
    weightsExpectedSha256 = weights.sha256,
  )
}

/**
 * Curated Wave 1 dense models published as prebuilt `.aegon` archives under `AegonInfer` on
 * Hugging Face. Qwen3.5 and Gemma 4 archives embed vision (`--mmproj`) and ship direct-file
 * speculative drafters (`drafter/config.json` + `drafter/mtp.safetensors` or `model.safetensors`).
 */
object ModelCatalog {
  private data class LegacyVisionCompanion(val fileName: String, val expectedBytes: Long)

  // Kept so existing GGUF + separate mmproj installs continue to optimize and clean up cleanly.
  private val legacyVisionCompanions: Map<String, LegacyVisionCompanion> = mapOf(
    "gemma-4-e2b-it-q4_k_m.gguf" to LegacyVisionCompanion("gemma-4-E2B-it-mmproj-F16.gguf", 985_654_080L),
    "gemma-4-e4b-it-q4_k_m.gguf" to LegacyVisionCompanion("gemma-4-E4B-it-mmproj-F16.gguf", 990_372_672L),
    "qwen3.5-2b-q4_k_m.gguf" to LegacyVisionCompanion("Qwen3.5-2B-mmproj-F16.gguf", 668_227_264L),
    "qwen3.5-4b-q4_k_m.gguf" to LegacyVisionCompanion("Qwen3.5-4B-mmproj-F16.gguf", 672_423_616L),
  )

  private fun presetOf(
    id: String,
    displayName: String,
    family: ChatTemplateFamily,
    artifacts: List<PrebuiltArtifact>,
    hasEmbeddedVision: Boolean = false,
    drafter: DrafterSpec? = null,
    vulkanOnly: Boolean = false,
    minFreeRamBytes: Long? = null,
  ): ModelPreset {
    val byProfile = linkedMapOf<PackProfile, PrebuiltArtifact>()
    for (art in artifacts) {
      byProfile[art.profile] = art
    }
    val defaultArt = byProfile[PackProfile.DEFAULT] ?: artifacts.first()
    return ModelPreset(
      id = id,
      displayName = displayName,
      family = family,
      quant = defaultArt.profile.tag,
      fileName = defaultArt.fileName,
      url = defaultArt.url,
      sizeBytes = defaultArt.sizeBytes,
      sha256 = defaultArt.sha256,
      format = ModelFormat.AEGON,
      vision = null,
      hasEmbeddedVision = hasEmbeddedVision,
      drafter = drafter,
      artifacts = byProfile,
      vulkanOnly = vulkanOnly,
      minFreeRamBytes = minFreeRamBytes,
    )
  }

  val LFM3_1_7B = presetOf(
    id = "lfm3-1.7b",
    displayName = "LFM3-1.7B",
    family = ChatTemplateFamily.LFM3,
    artifacts = listOf(
      Wave1Artifacts.artifact(
        repo = "LFM3-1.7B-aegon",
        profile = PackProfile.Q4,
        fileName = "LFM3-1.7B-q4.aegon",
        digest = Wave1Artifacts.LFM3_1_7B_Q4,
      ),
    ),
  )

  val MINICPM5_2B = presetOf(
    id = "minicpm5-2b",
    displayName = "MiniCPM5-2B",
    family = ChatTemplateFamily.MINICPM5,
    artifacts = listOf(
      Wave1Artifacts.artifact(
        repo = "MiniCPM5-2B-aegon",
        profile = PackProfile.Q4,
        fileName = "MiniCPM5-2B-q4.aegon",
        digest = Wave1Artifacts.MINICPM5_2B_Q4,
      ),
    ),
  )

  val QWEN_35_2B = presetOf(
    id = "qwen35-2b",
    displayName = "Qwen3.5-2B",
    family = ChatTemplateFamily.QWEN35,
    hasEmbeddedVision = true,
    artifacts = listOf(
      Wave1Artifacts.artifact(
        repo = "Qwen3.5-2B-aegon",
        profile = PackProfile.Q3_M,
        fileName = "Qwen3.5-2B-q3_m.aegon",
        digest = Wave1Artifacts.QWEN_35_2B_Q3_M,
      ),
      Wave1Artifacts.artifact(
        repo = "Qwen3.5-2B-aegon",
        profile = PackProfile.Q4,
        fileName = "Qwen3.5-2B-q4.aegon",
        digest = Wave1Artifacts.QWEN_35_2B_Q4,
      ),
    ),
    drafter = Wave1Artifacts.directDrafter(
      id = "qwen35-2b-mtp",
      repo = "Qwen3.5-2B-aegon",
      format = DrafterFormat.QWEN_MTP,
      config = Wave1Artifacts.QWEN_35_2B_DRAFTER_CONFIG,
      weights = Wave1Artifacts.QWEN_35_2B_DRAFTER_WEIGHTS,
    ),
  )

  val GRANITE_42_3B = presetOf(
    id = "granite-4.2-3b",
    displayName = "Granite 4.2 3B",
    family = ChatTemplateFamily.GRANITE4,
    artifacts = listOf(
      Wave1Artifacts.artifact(
        repo = "granite-4.2-3b-aegon",
        profile = PackProfile.Q4,
        fileName = "granite-4.2-3b-q4.aegon",
        digest = Wave1Artifacts.GRANITE_42_3B_Q4,
      ),
    ),
  )

  val GEMMA_4_E2B = presetOf(
    id = "gemma-4-e2b",
    displayName = "Gemma 4 E2B",
    family = ChatTemplateFamily.GEMMA4,
    hasEmbeddedVision = true,
    artifacts = listOf(
      Wave1Artifacts.artifact(
        repo = "gemma-4-E2B-it-aegon",
        profile = PackProfile.Q3_M,
        fileName = "gemma-4-E2B-it-q3_m.aegon",
        digest = Wave1Artifacts.GEMMA_4_E2B_Q3_M,
      ),
      Wave1Artifacts.artifact(
        repo = "gemma-4-E2B-it-aegon",
        profile = PackProfile.Q4,
        fileName = "gemma-4-E2B-it-q4.aegon",
        digest = Wave1Artifacts.GEMMA_4_E2B_Q4,
      ),
    ),
    drafter = Wave1Artifacts.directDrafter(
      id = "gemma-4-e2b-it-assistant",
      repo = "gemma-4-E2B-it-aegon",
      format = DrafterFormat.GEMMA_ASSISTANT,
      config = Wave1Artifacts.GEMMA_4_E2B_DRAFTER_CONFIG,
      weights = Wave1Artifacts.GEMMA_4_E2B_DRAFTER_WEIGHTS,
    ),
  )

  val QWEN_35_4B = presetOf(
    id = "qwen35-4b",
    displayName = "Qwen3.5-4B",
    family = ChatTemplateFamily.QWEN35,
    hasEmbeddedVision = true,
    artifacts = listOf(
      Wave1Artifacts.artifact(
        repo = "Qwen3.5-4B-aegon",
        profile = PackProfile.Q3_M,
        fileName = "Qwen3.5-4B-q3_m.aegon",
        digest = Wave1Artifacts.QWEN_35_4B_Q3_M,
      ),
      Wave1Artifacts.artifact(
        repo = "Qwen3.5-4B-aegon",
        profile = PackProfile.Q4,
        fileName = "Qwen3.5-4B-q4.aegon",
        digest = Wave1Artifacts.QWEN_35_4B_Q4,
      ),
    ),
    drafter = Wave1Artifacts.directDrafter(
      id = "qwen35-4b-mtp",
      repo = "Qwen3.5-4B-aegon",
      format = DrafterFormat.QWEN_MTP,
      config = Wave1Artifacts.QWEN_35_4B_DRAFTER_CONFIG,
      weights = Wave1Artifacts.QWEN_35_4B_DRAFTER_WEIGHTS,
    ),
  )

  val GEMMA_4_E4B = presetOf(
    id = "gemma-4-e4b",
    displayName = "Gemma 4 E4B",
    family = ChatTemplateFamily.GEMMA4,
    hasEmbeddedVision = true,
    artifacts = listOf(
      Wave1Artifacts.artifact(
        repo = "gemma-4-E4B-it-aegon",
        profile = PackProfile.Q3_M,
        fileName = "gemma-4-E4B-it-q3_m.aegon",
        digest = Wave1Artifacts.GEMMA_4_E4B_Q3_M,
      ),
      Wave1Artifacts.artifact(
        repo = "gemma-4-E4B-it-aegon",
        profile = PackProfile.Q4,
        fileName = "gemma-4-E4B-it-q4.aegon",
        digest = Wave1Artifacts.GEMMA_4_E4B_Q4,
      ),
    ),
    drafter = Wave1Artifacts.directDrafter(
      id = "gemma-4-e4b-it-assistant",
      repo = "gemma-4-E4B-it-aegon",
      format = DrafterFormat.GEMMA_ASSISTANT,
      config = Wave1Artifacts.GEMMA_4_E4B_DRAFTER_CONFIG,
      weights = Wave1Artifacts.GEMMA_4_E4B_DRAFTER_WEIGHTS,
    ),
  )

  /**
   * Granite 4.2 8B Q4: Vulkan GPU only (weights exceed the Hexagon 32-bit address window;
   * BENCHMARKS.md §O1) and needs at least 6.1 GB free RAM to load (§O4).
   */
  val GRANITE_42_8B = presetOf(
    id = "granite-4.2-8b",
    displayName = "Granite 4.2 8B",
    family = ChatTemplateFamily.GRANITE4,
    vulkanOnly = true,
    minFreeRamBytes = 6_100_000_000L,
    artifacts = listOf(
      Wave1Artifacts.artifact(
        repo = "granite-4.2-8b-aegon",
        profile = PackProfile.Q4,
        fileName = "granite-4.2-8b-q4.aegon",
        digest = Wave1Artifacts.GRANITE_42_8B_Q4,
      ),
    ),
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

  fun byVisionFileName(fileName: String, catalog: List<ModelPreset> = presets): ModelPreset? =
    catalog.firstOrNull { it.vision?.fileName?.equals(fileName, ignoreCase = true) == true }

  fun byAnyFileName(fileName: String, catalog: List<ModelPreset> = presets): ModelPreset? =
    byFileName(fileName, catalog) ?: byVisionFileName(fileName, catalog)

  fun byUrl(url: String, catalog: List<ModelPreset> = presets): ModelPreset? {
    val trimmed = url.trim()
    return catalog.firstOrNull { preset ->
      preset.url == trimmed || preset.artifacts.values.any { it.url == trimmed }
    }
  }

  fun byVisionUrl(url: String, catalog: List<ModelPreset> = presets): ModelPreset? {
    val trimmed = url.trim()
    return catalog.firstOrNull { it.vision?.url == trimmed }
  }

  fun byAnyUrl(url: String, catalog: List<ModelPreset> = presets): ModelPreset? =
    byUrl(url, catalog) ?: byVisionUrl(url, catalog)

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
    return byAnyUrl(trimmed, catalog)?.toDownloadSpec()
  }

  fun downloadSpecByFileName(fileName: String, catalog: List<ModelPreset> = presets): DownloadSpec? {
    artifactByFileName(fileName, catalog)?.let { (preset, art) ->
      return preset.toDownloadSpec(art.profile)
    }
    return byAnyFileName(fileName, catalog)?.toDownloadSpec()
  }

  /** Returns the matching vision-capable preset for an installed model, if any. */
  fun visionPresetFor(model: InstalledModel): ModelPreset? {
    val short = model.shortName
    return presets.firstOrNull { it.supportsVision && it.shortName == short }
  }

  /**
   * Returns `true` if [fileNameOrShortName] refers to a Vulkan-only model (e.g. Granite 4.2 8B,
   * whose weights do not fit the Hexagon 32-bit address window).
   */
  fun isVulkanOnly(fileNameOrShortName: String, catalog: List<ModelPreset> = presets): Boolean {
    val trimmed = fileNameOrShortName.trim()
    if (trimmed.isEmpty()) return false
    byFileName(trimmed, catalog)?.let { return it.vulkanOnly }
    val normalizedShort = if (
      trimmed.lowercase(Locale.US).endsWith(ModelFormat.AEGON.extension) ||
      trimmed.lowercase(Locale.US).endsWith(ModelFormat.GGUF.extension)
    ) {
      ModelNaming.shortNameForFile(trimmed)
    } else {
      ModelNaming.shortName(trimmed)
    }
    return catalog.any { it.vulkanOnly && it.shortName == normalizedShort }
  }

  /**
   * Returns a companion vision file in [modelsDir] for [fileName] if one exists at its full
   * expected byte size. Supports both explicit [ModelPreset.vision] specs and legacy pre-Wave-1
   * GGUF + separate `mmproj` installs.
   */
  fun companionVisionFile(
    modelsDir: File,
    fileName: String,
    catalog: List<ModelPreset> = presets,
  ): File? {
    val preset = byFileName(fileName, catalog)
    val vision = preset?.vision
    if (vision != null) {
      val candidate = File(modelsDir, vision.fileName)
      return candidate.takeIf { it.isFile && it.length() == vision.expectedBytes }
    }
    val legacy = legacyVisionCompanions[fileName.lowercase(Locale.US)] ?: return null
    val candidate = File(modelsDir, legacy.fileName)
    return candidate.takeIf { it.isFile && it.length() == legacy.expectedBytes }
  }

  /** Returns the companion vision filename for a legacy GGUF file (for cleanup on delete), if any. */
  internal fun legacyCompanionVisionFileName(fileName: String): String? =
    legacyVisionCompanions[fileName.lowercase(Locale.US)]?.fileName

  /** Returns the drafter spec associated with [fileName] in [catalog], if any. */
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
   * Matches [ModelCatalog] preset artifacts to attach verified expected size, SHA-256, and
   * companion drafter when available.
   */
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
