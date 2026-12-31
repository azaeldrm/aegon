package dev.aegon.chat.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BackendAndPackProfileTest {

  @Test
  fun backendNativeCodesMatchCAbi() {
    assertEquals(0, Backend.AUTO.nativeCode)
    assertEquals(1, Backend.HEXAGON.nativeCode)
    assertEquals(2, Backend.VULKAN.nativeCode)
    assertEquals(3, Backend.CPU.nativeCode)

    assertEquals(Backend.AUTO, Backend.fromNativeCode(0))
    assertEquals(Backend.HEXAGON, Backend.fromNativeCode(1))
    assertEquals(Backend.VULKAN, Backend.fromNativeCode(2))
    assertEquals(Backend.CPU, Backend.fromNativeCode(3))
    assertEquals(Backend.AUTO, Backend.fromNativeCode(4))
    assertEquals(Backend.AUTO, Backend.fromNativeCode(-1))
    assertEquals(Backend.AUTO, Backend.fromNativeCode(99))
  }

  @Test
  fun backendLabelsBadgeAndDspRequirementAreConfigured() {
    assertEquals("Auto", Backend.AUTO.displayLabel)
    assertEquals("Hexagon NPU", Backend.HEXAGON.displayLabel)
    assertEquals("Vulkan GPU", Backend.VULKAN.displayLabel)
    assertEquals("CPU", Backend.CPU.displayLabel)

    assertTrue(DspAssets.isRequiredFor(Backend.AUTO))
    assertTrue(DspAssets.isRequiredFor(Backend.HEXAGON))
    assertFalse(DspAssets.isRequiredFor(Backend.VULKAN))
    assertFalse(DspAssets.isRequiredFor(Backend.CPU))

    val stats = EngineStats(
      activeBackend = Backend.HEXAGON,
      prefillTokens = 256,
      prefillMs = 500.0,
      decodeTokens = 64,
      decodeMs = 2000.0,
    )
    assertEquals("Hexagon NPU", stats.backendBadge)
  }

  @Test
  fun packProfileExposesOnlyPrebuiltCatalogProfilesAndMigratesLegacyStoredValues() {
    assertEquals(listOf(PackProfile.Q4), PackProfile.entries)
    assertEquals(PackProfile.Q4, PackProfile.DEFAULT)

    assertEquals(0, PackProfile.Q4.nativeCode)

    assertEquals(PackProfile.Q4, PackProfile.fromNativeCode(0))
    assertNull(PackProfile.fromNativeCode(-1))
    assertNull(PackProfile.fromNativeCode(1))
    assertNull(PackProfile.fromNativeCode(2))

    assertEquals(PackProfile.Q4, PackProfile.fromTag("Q4"))
    assertNull(PackProfile.fromTag("q3_m"))
    assertNull(PackProfile.fromTag("q3_s"))
    assertNull(PackProfile.fromTag("q2_m"))

    assertEquals(PackProfile.Q4, PackProfile.fromStored("Q4"))
    assertEquals(PackProfile.DEFAULT, PackProfile.fromStored("Q3_M"))
    assertEquals(PackProfile.DEFAULT, PackProfile.fromStored("Q3_S"))
    assertEquals(PackProfile.DEFAULT, PackProfile.fromStored("KEEP_RAW"))
    assertEquals(PackProfile.DEFAULT, PackProfile.fromStored("Q2_M"))
    assertEquals(PackProfile.DEFAULT, PackProfile.fromStored(null))
  }
}
