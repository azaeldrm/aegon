package dev.aegon.chat.models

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

  private fun size(preset: ModelPreset) = OptimizedSizes.of(preset, PackProfile.Q3_M).bytes

  @Test
  fun estimateCoversEveryMeasuredPeak() {
    val peaks = mapOf(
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
  fun everyCatalogueModelFitsTwelveGigabytes() {
    ModelCatalog.presets.forEach { assertTrue(it.displayName, DeviceFit.fitsInRam(size(it), ram12)) }
  }

  @Test
  fun largeModelsDoNotFitSmallerPhones() {
    assertFalse(DeviceFit.fitsInRam(size(ModelCatalog.GEMMA_4_E4B), ram8))
    assertTrue(DeviceFit.fitsInRam(size(ModelCatalog.GEMMA_4_E2B), ram8))
    assertFalse(DeviceFit.fitsInRam(size(ModelCatalog.GEMMA_4_E2B), ram6))
    assertTrue(DeviceFit.fitsInRam(size(ModelCatalog.QWEN_35_2B), ram6))
  }

  @Test
  fun limitIsInclusiveAndUnknownRamNeverFits() {
    assertTrue(DeviceFit.fitsInRam(4_000_000_000L, 10_000_000_000L))
    assertFalse(DeviceFit.fitsInRam(4_000_000_001L, 10_000_000_000L))
    assertFalse(DeviceFit.fitsInRam(1L, 0L))
  }

  @Test
  fun estimatedSizesAreMarkedAsEstimates() {
    assertEquals("0.91 GB", OptimizedSizes.of(ModelCatalog.QWEN_35_2B, PackProfile.Q3_M).label)
    assertTrue(OptimizedSizes.of(ModelCatalog.QWEN_35_4B, PackProfile.Q4).label.startsWith("~"))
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
}
