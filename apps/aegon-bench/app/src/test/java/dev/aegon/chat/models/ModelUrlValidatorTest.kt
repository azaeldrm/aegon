package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.PackProfile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ModelUrlValidatorTest {
  private val hexSha256Regex = Regex("^[0-9a-f]{64}$")

  @Test
  fun acceptsHttpsAegonUrlsIgnoringQueryStringAndFragment() {
    val aegon = ModelUrlValidator.validate(
      "https://huggingface.co/AegonInfer/gemma-4-E2B-it-aegon/resolve/main/gemma-4-E2B-it-q4.AEGON?download=true#top",
    )
    assertTrue("Expected Valid, got $aegon", aegon is UrlValidationResult.Valid)
    aegon as UrlValidationResult.Valid
    assertEquals("gemma-4-E2B-it-q4.AEGON", aegon.fileName)
    assertEquals(ModelFormat.AEGON, aegon.format)

    val resolved = ModelUrlValidator.resolveDownloadSpec(
      "https://huggingface.co/AegonInfer/custom-repo/resolve/main/custom-q4.aegon?download=true",
    )
    assertNotNull(resolved)
    assertEquals("custom-q4.aegon", resolved!!.fileName)
    assertEquals(
      "https://huggingface.co/AegonInfer/custom-repo/resolve/main/custom-q4.aegon?download=true",
      resolved.url,
    )
  }

  @Test
  fun rejectsGgufUrlsWithClearPackOnPcMessageAndThirdPartyUrlsWithSourcePolicyMessage() {
    val aegonInferGgufUrls = listOf(
      "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
      "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/Qwen3.5-2B-Q4_K_M.gguf?download=true#top",
      "https://huggingface.co/AegonInfer/test-repo/resolve/main/MODEL.GGUF",
    )
    for (url in aegonInferGgufUrls) {
      val res = ModelUrlValidator.validate(url)
      assertTrue("Expected Invalid for '$url', got $res", res is UrlValidationResult.Invalid)
      assertEquals(ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE, (res as UrlValidationResult.Invalid).reason)
      assertNull("resolveDownloadSpec must return null for .gguf URLs", ModelUrlValidator.resolveDownloadSpec(url))
    }

    val disallowedSourceUrls = listOf(
      "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
      "https://example.org/models/custom-q4.aegon",
    )
    for (url in disallowedSourceUrls) {
      val res = ModelUrlValidator.validate(url)
      assertTrue("Expected Invalid for '$url', got $res", res is UrlValidationResult.Invalid)
      assertEquals(DownloadSource.DISALLOWED_SOURCE_MESSAGE, (res as UrlValidationResult.Invalid).reason)
      assertNull(ModelUrlValidator.resolveDownloadSpec(url))
    }
  }

  @Test
  fun localFileValidationAcceptsAegonAndRejectsGgufWithClearMessage() {
    assertNull(ModelUrlValidator.validateLocalFileName("Qwen3.5-2B-q4.aegon"))
    assertNull(ModelUrlValidator.validateLocalFileName("CUSTOM.AEGON"))
    assertEquals(
      ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE,
      ModelUrlValidator.validateLocalFileName("Qwen3.5-2B-Q4_K_M.gguf"),
    )
    assertEquals(
      ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE,
      ModelUrlValidator.validateLocalFileName("model.GGUF"),
    )
    val other = ModelUrlValidator.validateLocalFileName("notes.txt")
    assertNotNull(other)
    assertFalse(other == ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE)
  }

  @Test
  fun rejectsCleartextHttpAndNonHttpsSchemes() {
    val http = ModelUrlValidator.validate("http://huggingface.co/AegonInfer/repo/resolve/main/model.aegon")
    assertTrue(http is UrlValidationResult.Invalid)
    assertTrue((http as UrlValidationResult.Invalid).reason.contains("HTTPS", ignoreCase = true))

    val ftp = ModelUrlValidator.validate("ftp://huggingface.co/AegonInfer/repo/resolve/main/model.aegon")
    assertTrue(ftp is UrlValidationResult.Invalid)

    val file = ModelUrlValidator.validate("file:///sdcard/model.aegon")
    assertTrue(file is UrlValidationResult.Invalid)
  }

  @Test
  fun rejectsInvalidExtensionsAndMalformedUrls() {
    val badUrls = listOf(
      "",
      "   ",
      "https://huggingface.co/AegonInfer/repo/resolve/main/model.bin",
      "https://huggingface.co/AegonInfer/repo/resolve/main/model.txt",
      "https://huggingface.co/AegonInfer/repo/resolve/main/model.aegon.part",
      "https://huggingface.co/AegonInfer/repo/resolve/main.aegon",
      "https://huggingface.co/AegonInfer/repo/resolve/",
      "https:///model.aegon",
      "https://huggingface.co/AegonInfer/repo/resolve/main/has space.aegon",
      "not a url",
    )
    for (url in badUrls) {
      val res = ModelUrlValidator.validate(url)
      assertTrue("Expected Invalid for '$url', got $res", res is UrlValidationResult.Invalid)
    }
  }

  @Test
  fun derivesUrlDecodedFileNameSafely() {
    assertEquals(
      "my model.aegon",
      ModelUrlValidator.deriveFileName("https://example.com/files/my%20model.aegon?v=1"),
    )
    assertNull(ModelUrlValidator.deriveFileName("https://example.com/files/.."))
    assertNull(ModelUrlValidator.deriveFileName("https://example.com/files/foo%2Fbar.aegon"))
  }

  @Test
  fun catalogInvariantsHoldForAllSixteenPresetsWithZeroGguf() {
    assertEquals(16, ModelCatalog.presets.size)
    assertEquals(7, ModelCatalog.presets.count { it.tier == ModelTier.S })
    assertEquals(6, ModelCatalog.presets.count { it.tier == ModelTier.M })
    assertEquals(3, ModelCatalog.presets.count { it.tier == ModelTier.L })

    val seenIds = mutableSetOf<String>()
    val seenFileNames = mutableSetOf<String>()
    val seenRepos = mutableSetOf<String>()

    for (preset in ModelCatalog.presets) {
      assertTrue("Duplicate preset id: ${preset.id}", seenIds.add(preset.id))
      assertTrue("Preset ${preset.id} repo must not be blank", preset.repo.isNotBlank())
      assertTrue("Duplicate preset repo: ${preset.repo}", seenRepos.add(preset.repo.lowercase()))
      assertEquals(preset.id, ModelCatalog.byRepo(preset.repo)?.id)
      assertEquals(preset.id, ModelCatalog.byRepo(preset.repo.lowercase())?.id)
      assertEquals("Preset ${preset.id} must be prebuilt AEGON", ModelFormat.AEGON, preset.format)
      assertFalse("Preset fileName must never be GGUF: ${preset.fileName}", preset.fileName.lowercase().endsWith(".gguf"))
      assertFalse("Preset URL must never reference GGUF: ${preset.url}", preset.url.lowercase().contains(".gguf"))
      assertTrue("Preset ${preset.id} must have at least one profile artifact", preset.artifacts.isNotEmpty())
      assertTrue("Preset ${preset.id} must be a supported family", preset.isSupportedFamily)

      for ((profile, art) in preset.artifacts) {
        assertEquals(profile, art.profile)
        assertTrue(
          "Artifact URL must point to AegonInfer org: ${art.url}",
          art.url.startsWith("${Wave1Artifacts.ORG_BASE_URL}/"),
        )
        assertTrue("Artifact URL must use /resolve/main/: ${art.url}", art.url.contains("/resolve/main/"))
        assertTrue("Artifact must be .aegon: ${art.fileName}", art.fileName.endsWith(".aegon"))
        assertFalse("Artifact must not be .gguf: ${art.fileName}", art.fileName.lowercase().endsWith(".gguf"))
        val validated = ModelUrlValidator.validate(art.url)
        assertTrue("Artifact ${art.fileName} URL must validate", validated is UrlValidationResult.Valid)
        validated as UrlValidationResult.Valid
        assertEquals(ModelFormat.AEGON, validated.format)
        assertEquals(art.fileName, validated.fileName)
        assertTrue("Duplicate artifact fileName: ${art.fileName}", seenFileNames.add(art.fileName.lowercase()))
        assertTrue("Artifact ${art.fileName} size must be > 0", art.sizeBytes > 0L)
        assertTrue(
          "Artifact ${art.fileName} sha256 must be 64-char hex, got '${art.sha256}'",
          hexSha256Regex.matches(art.sha256),
        )

        val resolved = ModelUrlValidator.resolveDownloadSpec(art.url)
        assertNotNull(resolved)
        assertEquals(art.fileName, resolved!!.fileName)
        assertEquals(art.sizeBytes, resolved.expectedBytes)
        assertEquals(art.sha256, resolved.expectedSha256)
        assertEquals(preset.drafter, resolved.drafter)
        assertEquals(
          art.sizeBytes + (preset.drafter?.expectedBytes ?: 0L),
          preset.totalDownloadBytes(profile),
        )
        assertEquals(preset.totalDownloadBytes(profile), resolved.totalExpectedBytes)
      }

      preset.drafter?.let { drafter ->
        assertTrue(
          "Drafter must be direct-file (no model.safetensors.index.json): ${drafter.id}",
          drafter.isDirectWeightsFile,
        )
        assertNull(drafter.indexExpectedBytes)
        assertNull(drafter.indexExpectedSha256)
        assertTrue(drafter.repoBaseUrl.startsWith("${Wave1Artifacts.ORG_BASE_URL}/"))
        assertTrue(drafter.configUrl.startsWith("${Wave1Artifacts.ORG_BASE_URL}/"))
        assertTrue(drafter.weightsUrl.startsWith("${Wave1Artifacts.ORG_BASE_URL}/"))
        assertNull("Drafter repoBaseUrl must validate", DrafterUrlValidator.validate(drafter.repoBaseUrl))
        assertNull("Drafter configUrl must validate", DrafterUrlValidator.validate(drafter.configUrl))
        assertNull("Drafter weightsUrl must validate", DrafterUrlValidator.validate(drafter.weightsUrl))
        assertTrue(drafter.configExpectedBytes > 0L)
        assertTrue(drafter.weightsExpectedBytes > 0L)
        assertTrue(hexSha256Regex.matches(drafter.configExpectedSha256))
        assertTrue(hexSha256Regex.matches(drafter.weightsExpectedSha256))
      }
    }

    for (preset in listOf(
      ModelCatalog.QWEN_35_2B,
      ModelCatalog.QWEN_35_4B,
      ModelCatalog.GEMMA_4_E2B,
      ModelCatalog.GEMMA_4_E4B,
    )) {
      assertEquals(setOf(PackProfile.Q4), preset.artifacts.keys)
      assertEquals(PackProfile.Q4, preset.resolveProfile(PackProfile.Q4))
      assertTrue("${preset.id} must have embedded vision", preset.hasEmbeddedVision)
      assertTrue("${preset.id} supportsVision", preset.supportsVision)
      assertNotNull("${preset.id} must have drafter", preset.drafter)
    }

    for (preset in listOf(
      ModelCatalog.LFM3_1_7B,
      ModelCatalog.MINICPM5_2B,
      ModelCatalog.GRANITE_42_3B,
      ModelCatalog.GRANITE_42_8B,
    )) {
      assertEquals(setOf(PackProfile.Q4), preset.artifacts.keys)
      assertEquals(PackProfile.Q4, preset.resolveProfile(PackProfile.Q4))
      assertFalse(preset.supportsVision)
      if (preset.id == ModelCatalog.LFM3_1_7B.id) {
        val drafter = requireNotNull(preset.drafter)
        assertEquals("lfm3-1.7b-dspark", drafter.id)
        assertEquals(DrafterFormat.LFM3_DSPARK, drafter.format)
        assertTrue(drafter.vulkanOnly)
        assertEquals(DrafterStorage.DSPARK_WEIGHTS_FILE_NAME, drafter.weightsFileName)
        assertEquals(830L, drafter.configExpectedBytes)
        assertEquals(655_422_810L, drafter.weightsExpectedBytes)
        assertEquals(Wave1Artifacts.LFM3_1_7B_DRAFTER_RUNTIME_BYTES, drafter.estimatedRuntimeBytes)
        assertEquals(
          "https://huggingface.co/AegonInfer/LFM3-1.7B-S-aegon/resolve/main/drafter/config.json",
          drafter.configUrl,
        )
        assertEquals(
          "https://huggingface.co/AegonInfer/LFM3-1.7B-S-aegon/resolve/main/drafter/model.safetensors",
          drafter.weightsUrl,
        )
      } else if (preset.id == ModelCatalog.GRANITE_42_3B.id) {
        val drafter = requireNotNull(preset.drafter)
        assertEquals("granite-4.2-3b-dflash", drafter.id)
        assertEquals(DrafterFormat.DFLASH, drafter.format)
        assertFalse(drafter.vulkanOnly)
        assertEquals(DrafterStorage.DSPARK_WEIGHTS_FILE_NAME, drafter.weightsFileName)
        assertEquals(1_789L, drafter.configExpectedBytes)
        assertEquals(1_503_821_448L, drafter.weightsExpectedBytes)
        assertEquals(Wave1Artifacts.GRANITE_42_3B_DRAFTER_RUNTIME_BYTES, drafter.estimatedRuntimeBytes)
        assertEquals(
          "https://huggingface.co/AegonInfer/Granite-4.2-3B-S-aegon/resolve/main/drafter/config.json",
          drafter.configUrl,
        )
        assertEquals(
          "https://huggingface.co/AegonInfer/Granite-4.2-3B-S-aegon/resolve/main/drafter/model.safetensors",
          drafter.weightsUrl,
        )
      } else {
        assertNull(preset.drafter)
      }
      val q4 = requireNotNull(preset.artifacts[PackProfile.Q4])
      assertTrue("${preset.id} must have verified SHA-256", hexSha256Regex.matches(q4.sha256))
    }

    assertEquals("fitq", ModelCatalog.QWEN_35_4B_S.quant)
    assertEquals("fitq", ModelCatalog.GEMMA_4_E2B_S.quant)
    assertEquals("fitq", ModelCatalog.NEMOTRON_DORY2_4B_S.quant)
    assertEquals("fitq", ModelCatalog.GRANITE_42_8B_M.quant)
    assertEquals("fitq", ModelCatalog.GEMMA_4_E4B_M.quant)
    assertEquals("fitq", ModelCatalog.QWEN4_35B_A3B_M.quant)
    assertEquals("fitq", ModelCatalog.QWEN4_35B_A3B.quant)
    assertEquals(5_720_000_000L, ModelCatalog.QWEN4_35B_A3B_M.activeRamBytes)
    assertEquals(6_900_000_000L, ModelCatalog.QWEN4_35B_A3B.activeRamBytes)
    assertTrue(ModelCatalog.QWEN4_35B_A3B_M.isMoE)
    assertTrue(ModelCatalog.QWEN4_35B_A3B.isMoE)
    assertTrue(ModelCatalog.NEMOTRON_DORY2_4B_S.supportsLoops)
    assertTrue(ModelCatalog.NEMOTRON_DORY2_4B.supportsLoops)

    assertEquals(979_953_792L, ModelCatalog.LFM3_1_7B.sizeBytes)
    assertEquals(1_419_352_320L, ModelCatalog.MINICPM5_2B.sizeBytes)
    assertEquals(2_061_488_128L, ModelCatalog.GRANITE_42_3B.sizeBytes)
    assertEquals(4_948_584_448L, ModelCatalog.GRANITE_42_8B.sizeBytes)

    assertTrue(ModelCatalog.GRANITE_42_8B.vulkanOnly)
    assertFalse(ModelCatalog.GRANITE_42_8B_M.vulkanOnly)
    assertEquals(6_100_000_000L, ModelCatalog.GRANITE_42_8B.minFreeRamBytes)
    assertEquals(1, ModelCatalog.presets.count { it.vulkanOnly })

    assertEquals(DrafterFormat.GEMMA_ASSISTANT, drafterFormatFromKind("gemma_assistant"))
    assertEquals(DrafterFormat.QWEN_MTP, drafterFormatFromKind("qwen_mtp"))
    assertEquals(DrafterFormat.LFM3_DSPARK, drafterFormatFromKind("lfm3_dspark"))
    assertEquals(DrafterFormat.DFLASH, drafterFormatFromKind("dflash"))
    assertNull(drafterFormatFromKind("unknown"))

    assertEquals(ChatTemplateFamily.GEMMA4, templateFamilyFromName("gemma4"))
    assertEquals(ChatTemplateFamily.QWEN35, templateFamilyFromName("qwen35"))
    assertEquals(ChatTemplateFamily.QWEN4, templateFamilyFromName("qwen4"))
    assertEquals(ChatTemplateFamily.LFM3, templateFamilyFromName("lfm3"))
    assertEquals(ChatTemplateFamily.MINICPM5, templateFamilyFromName("minicpm5"))
    assertEquals(ChatTemplateFamily.GRANITE4, templateFamilyFromName("granite4"))
    assertEquals(ChatTemplateFamily.DORY2, templateFamilyFromName("dory2"))
    assertNull(templateFamilyFromName("llama"))

    val customUrl = "https://huggingface.co/AegonInfer/custom-repo/resolve/main/custom-q4.aegon?sig=1"
    val custom = ModelUrlValidator.resolveDownloadSpec(customUrl)
    assertNotNull(custom)
    assertEquals("custom-q4.aegon", custom!!.fileName)
    assertNull(custom.expectedBytes)
    assertNull(custom.expectedSha256)
    assertNull(custom.drafter)

    val customPreset = ModelPreset(
      id = "custom-repo",
      displayName = "Custom",
      family = ChatTemplateFamily.CHATML,
      quant = "fitq",
      fileName = "custom-q4.aegon",
      url = "https://huggingface.co/AegonInfer/custom-repo/resolve/main/custom-q4.aegon",
      sizeBytes = 123_456L,
      sha256 = "a".repeat(64),
    )
    val resolvedFromDynamic = ModelUrlValidator.resolveDownloadSpec(
      customPreset.url,
      catalog = ModelCatalog.presets + customPreset,
    )
    assertNotNull(resolvedFromDynamic)
    assertEquals(123_456L, resolvedFromDynamic!!.expectedBytes)
    assertEquals("a".repeat(64), resolvedFromDynamic.expectedSha256)
  }

  @Test
  fun isInstalledMatchesTieredFilesWithoutCollisionsAndSupportsLegacyUntieredQ4() {
    fun installedItem(fileName: String, familyLabel: String, quantTag: String?, tier: ModelTier? = null) =
      InstalledModel(
        id = fileName,
        file = File(fileName),
        allFiles = listOf(File(fileName)),
        sizeBytes = 100L,
        familyLabel = familyLabel,
        quantTag = quantTag,
        templateFamily = ChatTemplateFamily.GEMMA4,
        tier = tier,
      )

    val e2bSInstalled = listOf(installedItem("Gemma-4-E2B-S.aegon", "Gemma 4 E2B", "fitq", ModelTier.S))
    assertTrue(ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B_S, e2bSInstalled))
    assertFalse(ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B, e2bSInstalled))

    val e2bMInstalled = listOf(installedItem("Gemma-4-E2B-M.aegon", "Gemma 4 E2B", "q4", ModelTier.M))
    assertTrue(ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B, e2bMInstalled))
    assertFalse(ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B_S, e2bMInstalled))

    val qwen4MInstalled = listOf(installedItem("Qwen4-35B-A3B-M.aegon", "Qwen4-35B-A3B", "fitq", ModelTier.M))
    assertTrue(ModelCatalog.isInstalled(ModelCatalog.QWEN4_35B_A3B_M, qwen4MInstalled))
    assertFalse(ModelCatalog.isInstalled(ModelCatalog.QWEN4_35B_A3B, qwen4MInstalled))

    val lowercaseQwen4M = listOf(installedItem("qwen4-35b-a3b-m.aegon", "Qwen4-35B-A3B", "fitq", tier = null))
    assertTrue(ModelCatalog.isInstalled(ModelCatalog.QWEN4_35B_A3B_M, lowercaseQwen4M))
    assertFalse(ModelCatalog.isInstalled(ModelCatalog.QWEN4_35B_A3B, lowercaseQwen4M))

    for (legacyFile in listOf("gemma-4-E2B-it-q4.aegon", "gemma-4-e2b-q4.aegon")) {
      val legacy = listOf(installedItem(legacyFile, "Gemma 4 E2B", "q4", tier = null))
      assertTrue("$legacyFile should match Gemma 4 E2B (M, q4)", ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B, legacy))
      assertFalse("$legacyFile must not match Gemma 4 E2B (S, fitq)", ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B_S, legacy))
    }

    val qwenXs = ModelCatalog.QWEN_35_4B_S.copy(
      id = "qwen3.5-4b-xs",
      displayName = "Qwen3.5-4B (XS)",
      fileName = "Qwen3.5-4B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/Qwen3.5-4B-XS-aegon/resolve/main/Qwen3.5-4B-XS.aegon",
      tier = ModelTier.XS,
      minRamGb = 6,
      repo = "AegonInfer/Qwen3.5-4B-XS-aegon",
      artifacts = emptyMap(),
      formerFileNames = listOf("Qwen3.5-4B-S.aegon"),
    )
    val gemmaXs = ModelCatalog.GEMMA_4_E2B_S.copy(
      id = "gemma-4-e2b-xs",
      displayName = "Gemma 4 E2B (XS)",
      fileName = "Gemma-4-E2B-XS.aegon",
      url = "https://huggingface.co/AegonInfer/Gemma-4-E2B-XS-aegon/resolve/main/Gemma-4-E2B-XS.aegon",
      tier = ModelTier.XS,
      minRamGb = 6,
      repo = "AegonInfer/Gemma-4-E2B-XS-aegon",
      artifacts = emptyMap(),
      formerFileNames = listOf("Gemma-4-E2B-S.aegon"),
    )
    val catalog = listOf(qwenXs, gemmaXs, ModelCatalog.GEMMA_4_E2B)

    val oldQwenS = listOf(installedItem("Qwen3.5-4B-S.aegon", "Qwen3.5-4B", "fitq", ModelTier.S))
    assertTrue(ModelCatalog.isInstalled(qwenXs, oldQwenS))
    assertEquals(qwenXs.id, ModelCatalog.byFileName("Qwen3.5-4B-S.aegon", catalog)?.id)
    assertNull(ModelCatalog.byFileName("Qwen3.5-4B-S.aegon", catalog, includeFormerFileNames = false))
    assertNull(ModelCatalog.downloadSpecByFileName("Qwen3.5-4B-S.aegon", catalog))

    assertTrue(ModelCatalog.isInstalled(gemmaXs, e2bSInstalled))
    assertEquals(gemmaXs.id, ModelCatalog.byFileName("Gemma-4-E2B-S.aegon", catalog)?.id)

    val matchedGemmaM = ModelCatalog.byFileName("Gemma-4-E2B-M.aegon", catalog)
    assertNotNull(matchedGemmaM)
    assertEquals("AegonInfer/Gemma-4-E2B-M-aegon", matchedGemmaM!!.repo)
    assertEquals(ModelTier.M, matchedGemmaM.tier)
    assertFalse(ModelCatalog.isInstalled(gemmaXs, e2bMInstalled))
    assertTrue(ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B, e2bMInstalled))

    val lowercaseGemmaXs = listOf(installedItem("gemma-4-e2b-xs.aegon", "Gemma 4 E2B", "fitq", tier = null))
    assertFalse(ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B_S, lowercaseGemmaXs))
    assertFalse(ModelCatalog.isInstalled(ModelCatalog.GEMMA_4_E2B, lowercaseGemmaXs))
  }

  @Test
  fun noPlaceholderChecksumsRemain() {
    val missing = mutableListOf<String>()
    for (preset in ModelCatalog.presets) {
      for ((profile, art) in preset.artifacts) {
        if (!hexSha256Regex.matches(art.sha256)) {
          missing += "${preset.id}/${profile.tag} (${art.fileName})"
        }
      }
    }
    assertTrue("Missing or invalid SHA-256s remain: $missing", missing.isEmpty())
  }
}
