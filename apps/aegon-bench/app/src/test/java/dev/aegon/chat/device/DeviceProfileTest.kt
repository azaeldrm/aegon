package dev.aegon.chat.device

import org.junit.Assert.assertEquals
import org.junit.Test

class DeviceProfileTest {
  @Test
  fun ramLabelRoundsUsableMemoryUpToTheSizeSold() {
    assertEquals("12 GB RAM", DeviceProfile.ramLabel(11_350_572L * 1024))
    assertEquals("8 GB RAM", DeviceProfile.ramLabel(7_500_000_000L))
    assertEquals("8 GB RAM", DeviceProfile.ramLabel(7_394_216L * 1024))
    assertEquals("16 GB RAM", DeviceProfile.ramLabel(16L * 1024 * 1024 * 1024))
  }

  @Test
  fun chipLabelRecognizesSupportedHexagonSocs() {
    for (soc in listOf("SM8350", "SM8450", "SM8475", "SM8550", "SM8635", "SM8650", "SM8735", "SM8750", "SM8850")) {
      assertEquals("Hexagon NPU", DeviceProfile.chipLabel(soc))
    }
    assertEquals("Hexagon NPU", DeviceProfile.chipLabel(" sm8450-ab "))
    assertEquals("SM8250", DeviceProfile.chipLabel("SM8250"))
    assertEquals(null, DeviceProfile.chipLabel(""))
    assertEquals(null, DeviceProfile.chipLabel(null))
  }
}
