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
  /**
   * FP16 KV-cache growth per context token (`full_attn_layers * 2 * n_kv * head_dim * 2`).
   * Fixed-window sliding layers are excluded; defaults to the largest dense preset (163,840 B/tok)
   * for unknown or imported models.
   */
  val kvBytesPerToken: Long = DeviceFit.DEFAULT_KV_BYTES_PER_TOKEN,
) {
  val supportsVision: Boolean
    get() = hasEmbeddedVision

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

/**
 * Single table of Wave 1 prebuilt `.aegon` artifact sizes and SHA-256 digests published under
 * `https://huggingface.co/AegonInfer/<repo>/resolve/main/<file>`.
 *
 * All 12 `.aegon` archives and 10 companion drafter files hold verified exact byte counts and
 * SHA-256 digests from `/srv/data/models/aegon/packs/hf-wave1/`.
 */
object Wave1Artifacts {
  const val ORG_BASE_URL = "https://huggingface.co/AegonInfer"

  data class FileDigest(val bytes: Long, val sha256: String)

  // --- 2026 Q4-only dense models (exact bytes & SHA-256 from BF16 packs) ---
  val LFM3_1_7B_Q4 = FileDigest(
    bytes = 979_953_792L,
    sha256 = "494325178fe38bf4fd8cca35749993b7624d3439a85f84d31f69b0051f8c731a",
  )
  val MINICPM5_2B_Q4 = FileDigest(
    bytes = 1_419_352_320L,
    sha256 = "36fb101bea9e1f23b745bad35e9bb765928d84f6a0bd3a8acb0634eb7aa1cd1c",
  )
  val GRANITE_42_3B_Q4 = FileDigest(
    bytes = 2_061_488_128L,
    sha256 = "05a55c130ce3abb01f176d330aa4423ca94a3aed683db0b6611ee267657d11b7",
  )
  val GRANITE_42_8B_Q4 = FileDigest(
    bytes = 4_948_584_448L,
    sha256 = "fb5409602a4e8d2906842f448a4682003b24f8d419e641d1b75902338179a2a8",
  )

  // --- Qwen3.5 & Gemma 4 BF16 `.aegon` packs (embedded vision, verified exact digests) ---
  val QWEN_35_2B_Q3_M = FileDigest(
    bytes = 1_635_290_368L,
    sha256 = "a735f6281805bb6ccd94c13b0a70ed24629ecbae1ce2616a3ca6979ca83f4351",
  )
  val QWEN_35_2B_Q4 = FileDigest(
    bytes = 1_734_380_800L,
    sha256 = "1a9d491c99370848901b728df9f2d71c00ffec6a4cb3ffa90cd20a05bd35791d",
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
  val LFM3_1_7B_DRAFTER_CONFIG = FileDigest(
    bytes = 830L,
    sha256 = "b269559309577e43e5ee58ea03f7e53429cf56774615453a258b9331afc29320",
  )
  val LFM3_1_7B_DRAFTER_WEIGHTS = FileDigest(
    bytes = 655_422_810L,
    sha256 = "151e206e98a02544d33aa26771c7819042bb0800e18d97943de9fabcdf170f39",
  )
  /** Measured S24 Ultra Vulkan peak RSS delta for LFM3-1.7B-DSpark (1,187 -> 1,531 MiB; BENCHMARKS.md §T3). */
  const val LFM3_1_7B_DRAFTER_RUNTIME_BYTES = 344L * 1024L * 1024L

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
    runtimeBytes: Long? = null,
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
    runtimeBytes = runtimeBytes,
  )
}

/**
 * Curated Wave 1 dense models published as prebuilt `.aegon` archives under `AegonInfer` on
 * Hugging Face. Qwen3.5 and Gemma 4 archives embed vision and ship direct-file speculative
 * drafters (`drafter/config.json` + `drafter/mtp.safetensors` or `model.safetensors`);
 * LFM3-1.7B ships its Vulkan-only DSpark companion drafter (`drafter/config.json` +
 * `drafter/model.safetensors`).
 */
object ModelCatalog {
  private fun presetOf(
    id: String,
    displayName: String,
    family: ChatTemplateFamily,
    artifacts: List<PrebuiltArtifact>,
    hasEmbeddedVision: Boolean = false,
    drafter: DrafterSpec? = null,
    vulkanOnly: Boolean = false,
    minFreeRamBytes: Long? = null,
    kvBytesPerToken: Long = DeviceFit.DEFAULT_KV_BYTES_PER_TOKEN,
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
      hasEmbeddedVision = hasEmbeddedVision,
      drafter = drafter,
      artifacts = byProfile,
      vulkanOnly = vulkanOnly,
      minFreeRamBytes = minFreeRamBytes,
      kvBytesPerToken = kvBytesPerToken,
    )
  }

  val LFM3_1_7B = presetOf(
    id = "lfm3-1.7b",
    displayName = "LFM3-1.7B",
    family = ChatTemplateFamily.LFM3,
    kvBytesPerToken = 12_288L, // 6 full_attention layers * 2 * 4 kv * 128 hd * 2 B
    artifacts = listOf(
      Wave1Artifacts.artifact(
        repo = "LFM3-1.7B-aegon",
        profile = PackProfile.Q4,
        fileName = "LFM3-1.7B-q4.aegon",
        digest = Wave1Artifacts.LFM3_1_7B_Q4,
      ),
    ),
    drafter = Wave1Artifacts.directDrafter(
      id = "lfm3-1.7b-dspark",
      repo = "LFM3-1.7B-aegon",
      format = DrafterFormat.LFM3_DSPARK,
      config = Wave1Artifacts.LFM3_1_7B_DRAFTER_CONFIG,
      weights = Wave1Artifacts.LFM3_1_7B_DRAFTER_WEIGHTS,
      runtimeBytes = Wave1Artifacts.LFM3_1_7B_DRAFTER_RUNTIME_BYTES,
    ),
  )

  val MINICPM5_2B = presetOf(
    id = "minicpm5-2b",
    displayName = "MiniCPM5-2B",
    family = ChatTemplateFamily.MINICPM5,
    kvBytesPerToken = 43_008L, // 42 full layers * 2 * 2 kv * 128 hd * 2 B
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
    kvBytesPerToken = 12_288L, // 6 full layers (24L 3:1) * 2 * 2 kv * 256 hd * 2 B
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
    kvBytesPerToken = 81_920L, // 40 full layers * 2 * 8 kv * 64 hd * 2 B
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
    kvBytesPerToken = 6_144L, // 3 non-shared full layers * 2 * 1 kv * 512 global_hd * 2 B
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
    kvBytesPerToken = 32_768L, // 8 full layers (32L 3:1) * 2 * 4 kv * 256 hd * 2 B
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
    kvBytesPerToken = 16_384L, // 4 non-shared full layers * 2 * 2 kv * 512 global_hd * 2 B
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
    kvBytesPerToken = 163_840L, // 40 full layers * 2 * 8 kv * 128 hd * 2 B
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

  /**
   * Returns `true` if [fileNameOrShortName] refers to a Vulkan-only model (e.g. Granite 4.2 8B,
   * whose weights do not fit the Hexagon 32-bit address window).
   */
  fun isVulkanOnly(fileNameOrShortName: String, catalog: List<ModelPreset> = presets): Boolean {
    val trimmed = fileNameOrShortName.trim()
    if (trimmed.isEmpty()) return false
    byFileName(trimmed, catalog)?.let { return it.vulkanOnly }
    val normalizedShort = if (trimmed.lowercase(Locale.US).endsWith(ModelFormat.AEGON.extension)) {
      ModelNaming.shortNameForFile(trimmed)
    } else {
      ModelNaming.shortName(trimmed)
    }
    return catalog.any { it.vulkanOnly && it.shortName == normalizedShort }
  }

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
 * Validates custom model download URLs and local filenames:
 * - Remote downloads are strictly restricted by [DownloadSource.validateRequestUrl] to
 *   `https://huggingface.co/AegonInfer/<repo>/resolve/<rev>/<file.aegon>`
 * - Path filename (ignoring query string and fragment) must end in `.aegon`
 * - Rejects `.gguf` links/files with a clear message pointing users to `aegon-pack`
 */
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

  /**
   * Validates a local file selected for import. Returns `null` if the file is a supported
   * `.aegon` model, or an error message if it is a `.gguf` file or unsupported format.
   */
  fun validateLocalFileName(fileName: String): String? = when {
    isGgufFileName(fileName) -> GGUF_NOT_SUPPORTED_MESSAGE
    formatForFileName(fileName) == ModelFormat.AEGON -> null
    else -> "This file is not a model Aegon can run."
  }

  fun isGgufFileName(fileName: String): Boolean =
    fileName.trim().lowercase(Locale.US).endsWith(GGUF_EXTENSION)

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
    val lower = fileName.trim().lowercase(Locale.US)
    return if (lower.endsWith(ModelFormat.AEGON.extension)) ModelFormat.AEGON else null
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
