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
  fun packProfileNativeCodesTagsAndDefaultMatchCAbiIncludingQ2M() {
    assertEquals(PackProfile.Q3_M, PackProfile.DEFAULT)
    assertEquals(DownloadPackChoice.Q3_M, DownloadPackChoice.DEFAULT)

    assertEquals(0, PackProfile.Q4.nativeCode)
    assertEquals(1, PackProfile.Q3_M.nativeCode)
    assertEquals(2, PackProfile.Q3_S.nativeCode)
    assertEquals(3, PackProfile.Q2_M.nativeCode)

    assertEquals(PackProfile.Q4, PackProfile.fromNativeCode(0))
    assertEquals(PackProfile.Q3_M, PackProfile.fromNativeCode(1))
    assertEquals(PackProfile.Q3_S, PackProfile.fromNativeCode(2))
    assertEquals(PackProfile.Q2_M, PackProfile.fromNativeCode(3))
    assertNull(PackProfile.fromNativeCode(-1))
    assertNull(PackProfile.fromNativeCode(4))

    assertEquals(PackProfile.Q2_M, PackProfile.fromTag("q2_m"))
    assertEquals(PackProfile.Q2_M, PackProfile.fromTag("Q2_M"))
    assertEquals("q2_m (2.4 bpw, ultra-compact)", PackProfile.Q2_M.displayLabel)
    assertEquals(PackProfile.Q2_M, DownloadPackChoice.Q2_M.profile)
    assertEquals(DownloadPackChoice.Q2_M, DownloadPackChoice.fromStored("Q2_M"))
    assertEquals(DownloadPackChoice.Q2_M, DownloadPackChoice.fromStored("q2_m"))
  }

  @Test
  fun q2mPackNamingAndSizeEstimateAreCompact() {
    val ggufBytes = 3_000_000_000L
    val q2mBytes = PackNaming.estimatePackedBytes(ggufBytes, PackProfile.Q2_M)
    val q3sBytes = PackNaming.estimatePackedBytes(ggufBytes, PackProfile.Q3_S)
    val q3mBytes = PackNaming.estimatePackedBytes(ggufBytes, PackProfile.Q3_M)
    val q4Bytes = PackNaming.estimatePackedBytes(ggufBytes, PackProfile.Q4)

    assertTrue(q2mBytes in 1L until q3sBytes)
    assertTrue(q3sBytes < q3mBytes)
    assertTrue(q3mBytes < q4Bytes)

    assertEquals(
      "gemma-4-E4B-it-q2_m.aegon",
      PackNaming.packedOutputFileName("gemma-4-E4B-it-Q4_K_M.gguf", PackProfile.Q2_M),
    )
  }
}
