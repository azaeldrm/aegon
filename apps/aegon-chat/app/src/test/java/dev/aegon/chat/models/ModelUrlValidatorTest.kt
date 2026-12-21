package dev.aegon.chat.models

import dev.aegon.chat.engine.PackProfile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelUrlValidatorTest {
  private val hexSha256Regex = Regex("^[0-9a-f]{64}$")

  @Test
  fun acceptsHttpsGgufAndAegonUrlsIgnoringQueryStringAndFragment() {
    val gguf = ModelUrlValidator.validate(
      "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf?download=true#top",
    )
    assertTrue("Expected Valid, got $gguf", gguf is UrlValidationResult.Valid)
    gguf as UrlValidationResult.Valid
    assertEquals("Qwen3.5-2B-Q4_K_M.gguf", gguf.fileName)
    assertEquals(ModelFormat.GGUF, gguf.format)

    val aegon = ModelUrlValidator.validate(
      "https://example.org/builds/gemma-4-E2B-it-q3_m.AEGON?token=abc123",
    )
    assertTrue("Expected Valid, got $aegon", aegon is UrlValidationResult.Valid)
    aegon as UrlValidationResult.Valid
    assertEquals("gemma-4-E2B-it-q3_m.AEGON", aegon.fileName)
    assertEquals(ModelFormat.AEGON, aegon.format)
  }

  @Test
  fun rejectsCleartextHttpAndNonHttpsSchemes() {
    val http = ModelUrlValidator.validate("http://example.com/model.gguf")
    assertTrue(http is UrlValidationResult.Invalid)
    assertTrue((http as UrlValidationResult.Invalid).reason.contains("HTTPS", ignoreCase = true))

    val ftp = ModelUrlValidator.validate("ftp://example.com/model.gguf")
    assertTrue(ftp is UrlValidationResult.Invalid)

    val file = ModelUrlValidator.validate("file:///sdcard/model.gguf")
    assertTrue(file is UrlValidationResult.Invalid)
  }

  @Test
  fun rejectsInvalidExtensionsAndMalformedUrls() {
    val badUrls = listOf(
      "",
      "   ",
      "https://example.com/model.bin",
      "https://example.com/model.txt",
      "https://example.com/model.gguf.part",
      "https://example.com/",
      "https:///model.gguf",
      "https://example.com/has space.gguf",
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
      "my model.gguf",
      ModelUrlValidator.deriveFileName("https://example.com/files/my%20model.gguf?v=1"),
    )
    assertNull(ModelUrlValidator.deriveFileName("https://example.com/files/.."))
    assertNull(ModelUrlValidator.deriveFileName("https://example.com/files/foo%2Fbar.gguf"))
  }

  @Test
  fun wave1CatalogInvariantsHoldForAllEightPresets() {
    assertEquals(8, ModelCatalog.presets.size)

    val seenIds = mutableSetOf<String>()
    val seenFileNames = mutableSetOf<String>()

    for (preset in ModelCatalog.presets) {
      assertTrue("Duplicate preset id: ${preset.id}", seenIds.add(preset.id))
      assertEquals("Preset ${preset.id} must be prebuilt AEGON", ModelFormat.AEGON, preset.format)
      assertNull("Wave 1 presets embed vision; no separate mmproj download", preset.vision)
      assertTrue("Preset ${preset.id} must have at least one profile artifact", preset.artifacts.isNotEmpty())

      for ((profile, art) in preset.artifacts) {
        assertEquals(profile, art.profile)
        assertTrue(
          "Artifact URL must point to AegonInfer org: ${art.url}",
          art.url.startsWith("${Wave1Artifacts.ORG_BASE_URL}/"),
        )
        assertTrue("Artifact URL must use /resolve/main/: ${art.url}", art.url.contains("/resolve/main/"))
        val validated = ModelUrlValidator.validate(art.url)
        assertTrue("Artifact ${art.fileName} URL must validate", validated is UrlValidationResult.Valid)
        validated as UrlValidationResult.Valid
        assertEquals(ModelFormat.AEGON, validated.format)
        assertEquals(art.fileName, validated.fileName)
        assertTrue("Duplicate artifact fileName: ${art.fileName}", seenFileNames.add(art.fileName.lowercase()))
        assertTrue("Artifact ${art.fileName} size must be > 0", art.sizeBytes > 0L)
        assertTrue(
          "Artifact ${art.fileName} sha256 must be TODO_SHA or 64-char hex, got '${art.sha256}'",
          art.sha256 == Wave1Artifacts.TODO_SHA || hexSha256Regex.matches(art.sha256),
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

    // Qwen & Gemma: Q3_M + Q4, embedded vision, direct drafter
    for (preset in listOf(
      ModelCatalog.QWEN_35_2B,
      ModelCatalog.QWEN_35_4B,
      ModelCatalog.GEMMA_4_E2B,
      ModelCatalog.GEMMA_4_E4B,
    )) {
      assertEquals(setOf(PackProfile.Q3_M, PackProfile.Q4), preset.artifacts.keys)
      assertTrue("${preset.id} must have embedded vision", preset.hasEmbeddedVision)
      assertTrue("${preset.id} supportsVision", preset.supportsVision)
      assertNotNull("${preset.id} must have drafter", preset.drafter)
    }

    // 2026 Q4-only dense models: Q4 only, exact known sizes & real SHAs
    for (preset in listOf(
      ModelCatalog.LFM3_1_7B,
      ModelCatalog.MINICPM5_2B,
      ModelCatalog.GRANITE_42_3B,
      ModelCatalog.GRANITE_42_8B,
    )) {
      assertEquals(setOf(PackProfile.Q4), preset.artifacts.keys)
      assertEquals(PackProfile.Q4, preset.resolveProfile(PackProfile.Q3_M))
      assertFalse(preset.supportsVision)
      assertNull(preset.drafter)
      val q4 = requireNotNull(preset.artifacts[PackProfile.Q4])
      assertTrue("${preset.id} must have verified SHA-256", hexSha256Regex.matches(q4.sha256))
    }

    // Exact byte sizes for the 4 already-packed models
    assertEquals(979_953_792L, ModelCatalog.LFM3_1_7B.sizeBytes)
    assertEquals(1_419_352_320L, ModelCatalog.MINICPM5_2B.sizeBytes)
    assertEquals(2_061_488_128L, ModelCatalog.GRANITE_42_3B.sizeBytes)
    assertEquals(4_948_584_448L, ModelCatalog.GRANITE_42_8B.sizeBytes)

    // Granite 4.2 8B is Vulkan-only and high-RAM
    assertTrue(ModelCatalog.GRANITE_42_8B.vulkanOnly)
    assertEquals(6_100_000_000L, ModelCatalog.GRANITE_42_8B.minFreeRamBytes)
    assertEquals(1, ModelCatalog.presets.count { it.vulkanOnly })

    // Custom URL fallback still resolves with null expectedBytes/sha256
    val custom = ModelUrlValidator.resolveDownloadSpec("https://example.com/custom-q3_m.aegon?sig=1")
    assertNotNull(custom)
    assertEquals("custom-q3_m.aegon", custom!!.fileName)
    assertNull(custom.expectedBytes)
    assertNull(custom.expectedSha256)
    assertNull(custom.vision)
    assertNull(custom.drafter)
  }

  @Test
  fun noPlaceholderChecksumsRemain() {
    val missing = mutableListOf<String>()
    for (preset in ModelCatalog.presets) {
      for ((profile, art) in preset.artifacts) {
        if (art.sha256 == Wave1Artifacts.TODO_SHA || !hexSha256Regex.matches(art.sha256)) {
          missing += "${preset.id}/${profile.tag} (${art.fileName})"
        }
      }
    }
    assertTrue("Placeholder SHA-256s remain: $missing", missing.isEmpty())
  }
}
