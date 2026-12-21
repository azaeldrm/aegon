package dev.aegon.chat.device

import org.junit.Assert.assertEquals
import org.junit.Test

class DeviceProfileTest {
  @Test
  fun ramLabelRoundsUsableMemoryUpToTheSizeSold() {
    // MemTotal of a 12 GB Galaxy S24 Ultra (SM-S928U1).
    assertEquals("12 GB RAM", DeviceProfile.ramLabel(11_350_572L * 1024))
    assertEquals("8 GB RAM", DeviceProfile.ramLabel(7_500_000_000L))
    assertEquals("16 GB RAM", DeviceProfile.ramLabel(16L * 1024 * 1024 * 1024))
  }
}
