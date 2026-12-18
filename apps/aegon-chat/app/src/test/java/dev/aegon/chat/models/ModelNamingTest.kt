package dev.aegon.chat.models

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ModelNamingTest {
  @Test
  fun shortNamesDropExtensionAndQuantization() {
    assertEquals("gemma-4-e2b", ModelNaming.shortNameForFile("gemma-4-E2B-it-Q4_K_M.gguf"))
    assertEquals("qwen3.5-2b", ModelNaming.shortNameForFile("Qwen3.5-2B-q3_m.aegon"))
    assertEquals("qwen4-35b-a3b", ModelNaming.shortNameForFile("Qwen4-35B-A3B-Q2_G32.aegon"))
    assertEquals("my-finetune", ModelNaming.shortNameForFile("/data/My_Finetune.gguf"))
  }

  @Test
  fun badgeIsTheModelSizeOrNothing() {
    assertEquals("2B", ModelNaming.badge("qwen3.5-2b"))
    assertEquals("E4B", ModelNaming.badge("gemma-4-e4b"))
    assertEquals("MoE", ModelNaming.badge("qwen4-35b-a3b"))
    assertNull(ModelNaming.badge("my-finetune"))
  }

  @Test
  fun messagesNeverShowFileFormatsOrPacking() {
    assertEquals(
      "Model file not found: gemma-4-e2b · q3_m",
      UserText.plain("Model file not found: /data/user/0/dev.aegon.chat/files/models/gemma-4-E2B-it-q3_m.aegon"),
    )
    assertEquals("Invalid model header in qwen3.5-2b", UserText.plain("Invalid GGUF header in Qwen3.5-2B-Q4_K_M.gguf"))
    assertEquals("Optimizing failed: optimizer closed", UserText.plain("Packing failed: packer closed"))
    assertEquals("Failed to map model weights", UserText.plain("Failed to map model weights"))
  }
}
