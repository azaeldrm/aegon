package dev.aegon.chat.models

import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackProfile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceFitTest {
  private val ram12Conservative = 11_200_000_000L
  private val ram12Real = 11_618_000_000L
  private val ram12 = 11_700_000_000L
  private val ram8 = 7_600_000_000L
  private val ram8Real = 7_624_000_000L
  private val ram8High = 7_800_000_000L
  private val ram6Real = 5_626_000_000L
  private val ram6 = 5_700_000_000L

  private fun size(preset: ModelPreset, profile: PackProfile = PackProfile.Q4) =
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
  fun everyCatalogueModelFitsTwelveGigabytesS24UltraAt4kContext() {
    assertEquals(16, ModelCatalog.presets.size)
    for (ram in listOf(ram12Conservative, ram12Real, ram12)) {
      ModelCatalog.presets.forEach { preset ->
        for (profile in preset.availableProfiles) {
          assertTrue(
            "${preset.displayName} (${profile.tag}) should fit 12 GB S24 Ultra at $ram bytes",
            DeviceFit.fitsInRam(preset, profile, ram),
          )
        }
      }
    }

    val granite8bRuntime = DeviceFit.estimatedRuntimeBytes(ModelCatalog.GRANITE_42_8B.sizeBytes)
    assertEquals(6_948_584_448L, granite8bRuntime)
    assertTrue(granite8bRuntime >= requireNotNull(ModelCatalog.GRANITE_42_8B.minFreeRamBytes))
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram12))
  }

  @Test
  fun flip4AndS21FeShowExactExpectedModelCounts() {
    val expectedFlip4 = (ModelCatalog.presets.filter { it.tier == ModelTier.S } + ModelCatalog.GEMMA_4_E4B_M)
      .map { it.id }
      .toSet()
    assertEquals(8, expectedFlip4.size)
    for (ram in listOf(ram8Real, ram8High)) {
      val fitting = ModelCatalog.presets
        .filter { DeviceFit.fitsInRam(it, PackProfile.Q4, ram) }
        .map { it.id }
        .toSet()
      assertEquals("Flip 4 at $ram bytes", expectedFlip4, fitting)
      assertFalse(DeviceFit.fitsInRam(ModelCatalog.QWEN4_35B_A3B_M, PackProfile.Q4, ram))
      assertFalse(DeviceFit.fitsInRam(ModelCatalog.QWEN4_35B_A3B, PackProfile.Q4, ram))
    }

    val expectedS21Fe = setOf(
      ModelCatalog.LFM3_1_7B.id,
      ModelCatalog.NEMOTRON_DORY2_4B_S.id,
      ModelCatalog.QWEN_35_4B_S.id,
      ModelCatalog.GEMMA_4_E2B_S.id,
    )
    for (ram in listOf(ram6Real, ram6)) {
      val fitting = ModelCatalog.presets
        .filter { DeviceFit.fitsInRam(it, PackProfile.Q4, ram) }
        .map { it.id }
        .toSet()
      assertEquals("S21 FE at $ram bytes", expectedS21Fe, fitting)
      for (preset in ModelCatalog.presets.filter { it.minRamGb > 6 }) {
        assertFalse("${preset.displayName} must not fit S21 FE at $ram bytes", DeviceFit.fitsInRam(preset, PackProfile.Q4, ram))
      }
    }
  }

  @Test
  fun largeModelsDoNotFitSmallerPhonesWhileSmall2026ModelsDo() {
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram8))
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram6))

    assertTrue(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_3B, PackProfile.Q4, ram8))
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_3B, PackProfile.Q4, ram6))

    assertTrue(DeviceFit.fitsInRam(ModelCatalog.LFM3_1_7B, PackProfile.Q4, ram6))
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.LFM3_1_7B, PackProfile.Q4, ram6, backend = Backend.VULKAN))
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.LFM3_1_7B, PackProfile.Q4, ram6, backend = Backend.HEXAGON))
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.MINICPM5_2B, PackProfile.Q4, ram6))
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.MINICPM5_2B, PackProfile.Q4, ram8))

    val lfm3Drafter = requireNotNull(ModelCatalog.LFM3_1_7B.drafter)
    assertEquals(Wave1Artifacts.LFM3_1_7B_DRAFTER_RUNTIME_BYTES, lfm3Drafter.runtimeBytesForBackend(Backend.VULKAN))
    assertEquals(Wave1Artifacts.LFM3_1_7B_DRAFTER_RUNTIME_BYTES, lfm3Drafter.runtimeBytesForBackend(null))
    assertEquals(0L, lfm3Drafter.runtimeBytesForBackend(Backend.HEXAGON))

    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GEMMA_4_E4B, PackProfile.Q4, ram8))
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.GEMMA_4_E4B_M, PackProfile.Q4, ram8))
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.QWEN4_35B_A3B_M, PackProfile.Q4, ram8))
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.QWEN4_35B_A3B, PackProfile.Q4, ram8))
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.QWEN4_35B_A3B_M, PackProfile.Q4, ram12Conservative))
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.QWEN4_35B_A3B, PackProfile.Q4, ram12Conservative))
  }

  @Test
  fun maxFittingContextAndRequiredRamLabelReflectThresholds() {
    val contexts = listOf(4096, 8192, 16384, 32768)
    assertEquals(
      8192,
      DeviceFit.maxFittingContext(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram12Real, contexts),
    )
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram12Real, contextSize = 16384))
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram12, contextSize = 32768))
    assertEquals(
      null,
      DeviceFit.maxFittingContext(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram6Real, contexts),
    )

    assertEquals("Needs 12 GB RAM", DeviceFit.requiredRamLabel(ModelCatalog.QWEN4_35B_A3B_M, PackProfile.Q4))
    assertEquals("Needs 12 GB RAM", DeviceFit.requiredRamLabel(ModelCatalog.QWEN4_35B_A3B, PackProfile.Q4))
    assertEquals("Needs 8 GB RAM", DeviceFit.requiredRamLabel(ModelCatalog.MINICPM5_2B, PackProfile.Q4))
    assertEquals("Needs 6 GB RAM", DeviceFit.requiredRamLabel(ModelCatalog.LFM3_1_7B, PackProfile.Q4))
    assertEquals("Needs 6 GB RAM", DeviceFit.requiredRamLabel(ModelCatalog.GEMMA_4_E2B_S, PackProfile.Q4))
    assertEquals("Needs 12 GB RAM", DeviceFit.requiredRamLabel(ModelCatalog.GRANITE_42_8B, PackProfile.Q4))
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

    val customAegon = ModelPreset(
      id = "custom-aegon",
      displayName = "Custom",
      family = dev.aegon.chat.chat.ChatTemplateFamily.CHATML,
      quant = "q4",
      fileName = "custom-q4.aegon",
      url = "https://example.com/custom-q4.aegon",
      sizeBytes = 2_000_000_000L,
      format = ModelFormat.AEGON,
    )
    assertTrue(OptimizedSizes.of(customAegon, PackProfile.Q4).label.startsWith("~"))
  }

  @Test
  fun runtimeEstimateIncludesDrafterBytesWhenProvided() {
    val qwen2b = ModelCatalog.QWEN_35_2B
    val drafterBytes = requireNotNull(qwen2b.drafter).expectedBytes
    assertEquals(
      DeviceFit.estimatedRuntimeBytes(size(qwen2b)) + drafterBytes,
      DeviceFit.estimatedRuntimeBytes(size(qwen2b), drafterBytes),
    )
    ModelCatalog.presets.filterNot { it.isMoE }.forEach { preset ->
      assertTrue(
        preset.displayName,
        DeviceFit.fitsInRam(size(preset), ram12, preset.drafter?.expectedBytes ?: 0L),
      )
    }
  }

  @Test
  fun granite8BIsVulkanOnlyAndDisallowsHexagon() {
    assertTrue(ModelCatalog.GRANITE_42_8B.vulkanOnly)
    assertTrue(ModelCatalog.isVulkanOnly("Granite-4.2-8B-L.aegon"))
    assertTrue(ModelCatalog.isVulkanOnly("granite-4.2-8b-q4.aegon"))
    assertTrue(ModelCatalog.isVulkanOnly("granite-4.2-8b"))
    assertFalse(ModelCatalog.isVulkanOnly("Granite-4.2-8B-M.aegon"))
    assertFalse(ModelCatalog.isVulkanOnly("Granite-4.2-3B-S.aegon"))
    assertFalse(ModelCatalog.isVulkanOnly("LFM3-1.7B-S.aegon"))

    assertFalse(DeviceFit.supportsBackend(vulkanOnly = true, Backend.HEXAGON))
    assertTrue(DeviceFit.supportsBackend(vulkanOnly = true, Backend.VULKAN))
    assertTrue(DeviceFit.supportsBackend(vulkanOnly = true, Backend.CPU))
    assertTrue(DeviceFit.supportsBackend(vulkanOnly = true, Backend.AUTO))

    assertEquals(Backend.VULKAN, DeviceFit.resolveChatBackend(vulkanOnly = true, Backend.HEXAGON))
    assertEquals(Backend.VULKAN, DeviceFit.resolveChatBackend(vulkanOnly = true, Backend.AUTO))
    assertEquals(Backend.VULKAN, DeviceFit.resolveChatBackend(vulkanOnly = true, Backend.VULKAN))
    assertEquals(Backend.CPU, DeviceFit.resolveChatBackend(vulkanOnly = true, Backend.CPU))

    for (backend in Backend.entries) {
      assertTrue(DeviceFit.supportsBackend(vulkanOnly = false, backend))
      assertEquals(backend, DeviceFit.resolveChatBackend(vulkanOnly = false, backend))
    }
  }

  @Test
  fun default4096EstimateIsUnchangedForEveryCatalogPresetAndBackend() {
    val backends: List<Backend?> = listOf(null) + Backend.entries
    for (preset in ModelCatalog.presets) {
      val drafterBytes = preset.drafter?.expectedBytes ?: 0L
      for (profile in preset.availableProfiles) {
        val modelBytes = OptimizedSizes.of(preset, profile).bytes
        val baseline = modelBytes + drafterBytes + DeviceFit.RUNTIME_OVERHEAD_BYTES
        for (backend in backends) {
          assertEquals(
            "${preset.displayName} (${profile.tag}, $backend) at 4096 must have 0 extra context bytes",
            0L,
            DeviceFit.extraContextBytes(4096, preset.kvBytesPerToken, backend, preset.vulkanOnly),
          )
          assertEquals(
            "${preset.displayName} (${profile.tag}, $backend) at 4096 must keep baseline estimate",
            baseline,
            DeviceFit.estimatedRuntimeBytes(
              modelBytes = modelBytes,
              drafterBytes = drafterBytes,
              contextSize = 4096,
              kvBytesPerToken = preset.kvBytesPerToken,
              backend = backend,
              vulkanOnly = preset.vulkanOnly,
            ),
          )
          assertEquals(
            "${preset.displayName} (${profile.tag}, $backend) at 2048 must keep baseline estimate",
            baseline,
            DeviceFit.estimatedRuntimeBytes(
              modelBytes = modelBytes,
              drafterBytes = drafterBytes,
              contextSize = 2048,
              kvBytesPerToken = preset.kvBytesPerToken,
              backend = backend,
              vulkanOnly = preset.vulkanOnly,
            ),
          )
        }
      }
    }
  }

  @Test
  fun longContextEstimateUsesPerPresetKvBytesAndBackendMultiplier() {
    assertEquals(163_840L, ModelCatalog.GRANITE_42_8B.kvBytesPerToken)
    assertEquals(81_920L, ModelCatalog.GRANITE_42_3B.kvBytesPerToken)
    assertEquals(43_008L, ModelCatalog.MINICPM5_2B.kvBytesPerToken)
    assertEquals(32_768L, ModelCatalog.QWEN_35_4B.kvBytesPerToken)
    assertEquals(16_384L, ModelCatalog.GEMMA_4_E4B.kvBytesPerToken)
    assertEquals(12_288L, ModelCatalog.QWEN_35_2B.kvBytesPerToken)
    assertEquals(12_288L, ModelCatalog.LFM3_1_7B.kvBytesPerToken)
    assertEquals(6_144L, ModelCatalog.GEMMA_4_E2B.kvBytesPerToken)

    val g8bBase = DeviceFit.estimatedRuntimeBytes(
      modelBytes = size(ModelCatalog.GRANITE_42_8B, PackProfile.Q4),
      contextSize = 4096,
      kvBytesPerToken = ModelCatalog.GRANITE_42_8B.kvBytesPerToken,
      backend = null,
      vulkanOnly = ModelCatalog.GRANITE_42_8B.vulkanOnly,
    )
    val g8bAt32k = DeviceFit.estimatedRuntimeBytes(
      modelBytes = size(ModelCatalog.GRANITE_42_8B, PackProfile.Q4),
      contextSize = 32768,
      kvBytesPerToken = ModelCatalog.GRANITE_42_8B.kvBytesPerToken,
      backend = null,
      vulkanOnly = ModelCatalog.GRANITE_42_8B.vulkanOnly,
    )
    val g8bExtra = g8bAt32k - g8bBase
    assertTrue("Granite 8B at 32K must add at least 4.6 GB, got $g8bExtra", g8bExtra >= 4_600_000_000L)
    assertEquals((32768L - 4096L) * 163_840L, g8bExtra)
    assertTrue(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram12, contextSize = 4096))
    assertFalse(DeviceFit.fitsInRam(ModelCatalog.GRANITE_42_8B, PackProfile.Q4, ram12, contextSize = 32768))

    val q4bUnknown = DeviceFit.extraContextBytes(32768, ModelCatalog.QWEN_35_4B.kvBytesPerToken, backend = null, vulkanOnly = false)
    val q4bAuto = DeviceFit.extraContextBytes(32768, ModelCatalog.QWEN_35_4B.kvBytesPerToken, backend = Backend.AUTO, vulkanOnly = false)
    val q4bVulkan = DeviceFit.extraContextBytes(32768, ModelCatalog.QWEN_35_4B.kvBytesPerToken, backend = Backend.VULKAN, vulkanOnly = false)
    val q4bHexagon = DeviceFit.extraContextBytes(32768, ModelCatalog.QWEN_35_4B.kvBytesPerToken, backend = Backend.HEXAGON, vulkanOnly = false)
    assertEquals(q4bVulkan, q4bUnknown)
    assertEquals(q4bVulkan, q4bAuto)
    assertTrue("Vulkan must exceed Hexagon Q8", q4bVulkan > q4bHexagon)

    assertEquals(
      DeviceFit.extraContextBytes(32768, 163_840L, backend = Backend.VULKAN, vulkanOnly = false),
      DeviceFit.extraContextBytes(32768, backend = Backend.VULKAN),
    )

    assertTrue(DeviceFit.fitsInRam(ModelCatalog.QWEN_35_2B, PackProfile.Q4, ram12, contextSize = 32768, backend = Backend.AUTO))
  }
}
