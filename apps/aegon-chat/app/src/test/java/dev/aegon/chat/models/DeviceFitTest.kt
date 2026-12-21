package dev.aegon.chat.models

import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackProfile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceFitTest {
  // What the kernel reports on phones sold with 12, 8 and 6 GB.
  private val ram12 = 11_700_000_000L
  private val ram8 = 7_600_000_000L
  private val ram6 = 5_700_000_000L

  private fun size(preset: ModelPreset, profile: PackProfile = PackProfile.Q3_M) =
    OptimizedSizes.of(preset, profile).bytes

  @Test
  fun estimateCoversEveryMeasuredPeak() {
    val peaks = mapOf(
      ModelCatalog.LFM3_1_7B to 1_240_000_000L,
      ModelCatalog.MINICPM5_2B to 1_630_000_000L,
      ModelCatalog.GRANITE_42_3B to 2_110_000_000L,
      ModelCatalog.GRANITE_42_8B to 4_860_000_000L,
      ModelCatalog.GEMMA_4_E2B to 2_360_000_000L,
      ModelCatalog.QWEN_35_2B to 2_050_000_000L,
      ModelCatalog.GEMMA_4_E4B to 3_680_000_000L,
      ModelCatalog.QWEN_35_4B to 3_910_000_000L,
    )
    peaks.forEach { (preset, peak) ->
      assertTrue(preset.displayName, DeviceFit.estimatedRuntimeBytes(size(preset)) >= peak)
    }
  }

  @Test
  fun everyWave1CatalogueModelFitsTwelveGigabytesIncludingGranite8B() {
    ModelCatalog.presets.forEach { preset ->
      for (profile in preset.availableProfiles) {
        assertTrue(
          "${preset.displayName} (${profile.tag}) should fit 12 GB S24 Ultra",
          DeviceFit.fitsInRam(preset, profile, ram12),
        )
      }
    }

    // Explicit math check for Granite 4.2 8B Q4: 4.95 GB + 2.0 GB = 6.95 GB <= 7.02 GB (60% of 11.7 GB).
    val granite8bRuntime = DeviceFit.estimatedRuntimeBytes(ModelCatalog.GRANITE_42_8B.sizeBytes)
    assertEquals(6_948_584_448L, granite8bRuntime)
    assertTrue(granite8bRuntime >= requireNotNull(ModelCatalog.GRANITE_42_8B.minFreeRamBytes))
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram12))
  }

  @Test
  fun largeModelsDoNotFitSmallerPhonesWhileSmall2026ModelsDo() {
    // Granite 4.2 8B requires 12 GB phone (does not fit 8 GB or 6 GB).
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram8))
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram6))

    // Granite 4.2 3B fits 8 GB, not 6 GB.
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_3B, PackProfile.Q4, ram8))
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_3B, PackProfile.Q4, ram6))

    // LFM3-1.7B and MiniCPM5-2B fit even 6 GB phones.
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.LFM3_1_7B, PackProfile.Q4, ram6))
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.MINICPM5_2B, PackProfile.Q4, ram6))

    // Gemma 4 E4B does not fit 8 GB.
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GEMMA_4_E4B, PackProfile.Q3_M, ram8))
  }

  @Test
  fun limitIsInclusiveAndUnknownRamNeverFits() {
    assertTrue(DeviceFit.fitsInRam(4_000_000_000L, 10_000_000_000L))
    assertFalse(DeviceFit.fitsInRam(4_000_000_001L, 10_000_000_000L))
    assertFalse(DeviceFit.fitsInRam(1L, 0L))
  }

  @Test
  fun measuredAndEstimatedSizesAreFormattedClearly() {
    assertEquals("0.98 GB", OptimizedSizes.of(ModelCatalog.LFM3_1_7B, PackProfile.Q4).label)
    assertEquals("1.42 GB", OptimizedSizes.of(ModelCatalog.MINICPM5_2B, PackProfile.Q4).label)
    assertEquals("2.06 GB", OptimizedSizes.of(ModelCatalog.GRANITE_42_3B, PackProfile.Q4).label)
    assertEquals("4.95 GB", OptimizedSizes.of(ModelCatalog.GRANITE_42_8B, PackProfile.Q4).label)

    // Custom GGUF presets without prebuilt artifacts still show ~ estimate.
    val customGguf = ModelPreset(
      id = "custom-gguf",
      displayName = "Custom",
      family = dev.aegon.chat.chat.ChatTemplateFamily.CHATML,
      quant = "Q4_K_M",
      fileName = "custom-Q4_K_M.gguf",
      url = "https://example.com/custom-Q4_K_M.gguf",
      sizeBytes = 2_000_000_000L,
      format = ModelFormat.GGUF,
    )
    assertTrue(OptimizedSizes.of(customGguf, PackProfile.Q3_M).label.startsWith("~"))
  }

  @Test
  fun runtimeEstimateIncludesDrafterBytesWhenProvided() {
    val qwen2b = ModelCatalog.QWEN_35_2B
    val drafterBytes = requireNotNull(qwen2b.drafter).expectedBytes
    assertEquals(
      DeviceFit.estimatedRuntimeBytes(size(qwen2b)) + drafterBytes,
      DeviceFit.estimatedRuntimeBytes(size(qwen2b), drafterBytes),
    )
    ModelCatalog.presets.forEach { preset ->
      assertTrue(
        preset.displayName,
        DeviceFit.fitsInRam(size(preset), ram12, preset.drafter?.expectedBytes ?: 0L),
      )
    }
  }

  @Test
  fun granite8BIsVulkanOnlyAndDisallowsHexagonAndHybrid() {
    assertTrue(ModelCatalog.GRANITE_42_8B.vulkanOnly)
    assertTrue(ModelCatalog.isVulkanOnly("granite-4.2-8b-q4.aegon"))
    assertTrue(ModelCatalog.isVulkanOnly("granite-4.2-8b"))
    assertFalse(ModelCatalog.isVulkanOnly("granite-4.2-3b-q4.aegon"))
    assertFalse(ModelCatalog.isVulkanOnly("LFM3-1.7B-q4.aegon"))

    assertFalse(DeviceFit.supportsBackend(vulkanOnly = true, Backend.HEXAGON))
    assertFalse(DeviceFit.supportsBackend(vulkanOnly = true, Backend.HYBRID))
    assertTrue(DeviceFit.supportsBackend(vulkanOnly = true, Backend.VULKAN))
    assertTrue(DeviceFit.supportsBackend(vulkanOnly = true, Backend.CPU))
    assertTrue(DeviceFit.supportsBackend(vulkanOnly = true, Backend.AUTO))

    assertEquals(Backend.VULKAN, DeviceFit.resolveChatBackend(vulkanOnly = true, Backend.HEXAGON))
    assertEquals(Backend.VULKAN, DeviceFit.resolveChatBackend(vulkanOnly = true, Backend.HYBRID))
    assertEquals(Backend.VULKAN, DeviceFit.resolveChatBackend(vulkanOnly = true, Backend.AUTO))
    assertEquals(Backend.VULKAN, DeviceFit.resolveChatBackend(vulkanOnly = true, Backend.VULKAN))
    assertEquals(Backend.CPU, DeviceFit.resolveChatBackend(vulkanOnly = true, Backend.CPU))

    // Normal models keep all requested backends unchanged.
    for (backend in Backend.entries) {
      assertTrue(DeviceFit.supportsBackend(vulkanOnly = false, backend))
      assertEquals(backend, DeviceFit.resolveChatBackend(vulkanOnly = false, backend))
    }
  }
}
