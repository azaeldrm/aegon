package dev.aegon.chat.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BackendAndPackProfileTest {

  @Test
  fun backendNativeCodesMatchCAbiIncludingHybrid() {
    assertEquals(0, Backend.AUTO.nativeCode)
    assertEquals(1, Backend.CPU.nativeCode)
    assertEquals(2, Backend.HEXAGON.nativeCode)
    assertEquals(3, Backend.VULKAN.nativeCode)
    assertEquals(4, Backend.HYBRID.nativeCode)

    assertEquals(Backend.AUTO, Backend.fromNativeCode(0))
    assertEquals(Backend.CPU, Backend.fromNativeCode(1))
    assertEquals(Backend.HEXAGON, Backend.fromNativeCode(2))
    assertEquals(Backend.VULKAN, Backend.fromNativeCode(3))
    assertEquals(Backend.HYBRID, Backend.fromNativeCode(4))
    assertEquals(Backend.AUTO, Backend.fromNativeCode(-1))
    assertEquals(Backend.AUTO, Backend.fromNativeCode(99))
  }

  @Test
  fun hybridBackendLabelsBadgeAndDspRequirementAreConfigured() {
    assertEquals("Hybrid (GPU Prefill + NPU Decode)", Backend.HYBRID.displayLabel)
    assertEquals("Hybrid (GPU+NPU)", Backend.HYBRID.badgeLabel)

    assertTrue(DspAssets.isRequiredFor(Backend.AUTO))
    assertTrue(DspAssets.isRequiredFor(Backend.HEXAGON))
    assertTrue(DspAssets.isRequiredFor(Backend.HYBRID))
    assertFalse(DspAssets.isRequiredFor(Backend.VULKAN))
    assertFalse(DspAssets.isRequiredFor(Backend.CPU))

    val stats = EngineStats(
      activeBackend = Backend.HYBRID,
      prefillTokens = 256,
      prefillMs = 500.0,
      decodeTokens = 64,
      decodeMs = 2000.0,
    )
    assertEquals("Hybrid (GPU+NPU)", stats.backendBadge)
  }

  @Test
  fun packProfileExposesOnlyPrebuiltCatalogProfilesAndMigratesLegacyStoredValues() {
    assertEquals(listOf(PackProfile.Q3_M, PackProfile.Q4), PackProfile.entries)
    assertEquals(PackProfile.Q3_M, PackProfile.DEFAULT)

    assertEquals(0, PackProfile.Q4.nativeCode)
    assertEquals(1, PackProfile.Q3_M.nativeCode)

    assertEquals(PackProfile.Q4, PackProfile.fromNativeCode(0))
    assertEquals(PackProfile.Q3_M, PackProfile.fromNativeCode(1))
    assertNull(PackProfile.fromNativeCode(-1))
    assertNull(PackProfile.fromNativeCode(2))

    assertEquals(PackProfile.Q3_M, PackProfile.fromTag("q3_m"))
    assertEquals(PackProfile.Q4, PackProfile.fromTag("Q4"))
    assertNull(PackProfile.fromTag("q3_s"))
    assertNull(PackProfile.fromTag("q2_m"))

    assertEquals(PackProfile.Q4, PackProfile.fromStored("Q4"))
    assertEquals(PackProfile.Q3_M, PackProfile.fromStored("Q3_M"))
    assertEquals(PackProfile.DEFAULT, PackProfile.fromStored("Q3_S"))
    assertEquals(PackProfile.DEFAULT, PackProfile.fromStored("KEEP_RAW"))
    assertEquals(PackProfile.DEFAULT, PackProfile.fromStored("Q2_M"))
    assertEquals(PackProfile.DEFAULT, PackProfile.fromStored(null))
  }
}
