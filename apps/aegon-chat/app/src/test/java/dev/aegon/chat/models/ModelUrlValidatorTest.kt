package dev.aegon.chat.models

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelUrlValidatorTest {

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
  fun resolvesCatalogPresetWithVerifiedSizeAndSha256() {
    for (preset in ModelCatalog.presets) {
      val validated = ModelUrlValidator.validate(preset.url)
      assertTrue("Preset ${preset.id} must have valid HTTPS URL", validated is UrlValidationResult.Valid)
      assertEquals(preset.fileName, (validated as UrlValidationResult.Valid).fileName)
      assertTrue("Preset ${preset.id} size must be > 0", preset.sizeBytes > 0L)
      assertNotNull("Preset ${preset.id} should have sha256", preset.sha256)
      assertEquals(64, preset.sha256!!.length)

      val resolved = ModelUrlValidator.resolveDownloadSpec(preset.url)
      assertNotNull(resolved)
      assertEquals(preset.sizeBytes, resolved!!.expectedBytes)
      assertEquals(preset.sha256, resolved.expectedSha256)
      assertNotNull("Preset ${preset.id} must include vision spec", preset.vision)
      val vision = requireNotNull(preset.vision)
      assertEquals(vision, resolved.vision)
      val visionValidated = ModelUrlValidator.validate(vision.url)
      assertTrue("Preset ${preset.id} vision URL must be valid HTTPS", visionValidated is UrlValidationResult.Valid)
      assertTrue("Preset ${preset.id} vision size must be > 0", vision.expectedBytes > 0L)
      assertEquals(64, vision.expectedSha256.length)

      assertNotNull("Preset ${preset.id} must include drafter spec", preset.drafter)
      val drafter = requireNotNull(preset.drafter)
      assertEquals(drafter, resolved.drafter)
      assertNull("Drafter repoBaseUrl must validate", DrafterUrlValidator.validate(drafter.repoBaseUrl))
      assertNull("Drafter configUrl must validate", DrafterUrlValidator.validate(drafter.configUrl))
      assertNull("Drafter weightsUrl must validate", DrafterUrlValidator.validate(drafter.weightsUrl))
      assertTrue("Drafter URL must be pinned to a commit SHA, not main", !drafter.repoBaseUrl.contains("/resolve/main"))
      assertTrue("Drafter expectedBytes must be > 0", drafter.expectedBytes > 0L)
      assertEquals(64, drafter.configExpectedSha256.length)
      assertEquals(64, drafter.weightsExpectedSha256.length)
      assertEquals(
        preset.sizeBytes + vision.expectedBytes + drafter.expectedBytes,
        preset.totalDownloadBytes,
      )
      assertEquals(preset.totalDownloadBytes, resolved.totalExpectedBytes)
    }

    val visionLocalNames = ModelCatalog.presets.map { it.vision!!.fileName }
    assertEquals(
      "Each preset must use a distinct local filename for its vision file",
      visionLocalNames.size,
      visionLocalNames.toSet().size,
    )

    val custom = ModelUrlValidator.resolveDownloadSpec("https://example.com/custom-q3_m.aegon?sig=1")
    assertNotNull(custom)
    assertEquals("custom-q3_m.aegon", custom!!.fileName)
    assertNull(custom.expectedBytes)
    assertNull(custom.expectedSha256)
    assertNull(custom.vision)
  }
}
