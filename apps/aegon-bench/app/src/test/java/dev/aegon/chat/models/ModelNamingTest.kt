package dev.aegon.chat.models

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ModelNamingTest {
  @Test
  fun shortNamesDropExtensionAndQuantization() {
    assertEquals("gemma-4-e2b", ModelNaming.shortNameForFile("gemma-4-E2B-it-q4.aegon"))
    assertEquals("qwen3.5-2b", ModelNaming.shortNameForFile("Qwen3.5-2B-q4.aegon"))
    assertEquals("qwen4-35b-a3b", ModelNaming.shortNameForFile("Qwen4-35B-A3B-Q2_G32.aegon"))
    assertEquals("my-finetune", ModelNaming.shortNameForFile("/data/My_Finetune.aegon"))
  }

  @Test
  fun baseShortNameStripsTierSuffixes() {
    assertEquals("granite-4.2-8b", ModelCatalog.GRANITE_42_8B_M.baseShortName)
    assertEquals("qwen3.5-4b", ModelCatalog.QWEN_35_4B_S.baseShortName)
    assertEquals("gemma-4-e2b", ModelCatalog.GEMMA_4_E2B_S.baseShortName)
    assertEquals("qwen4-35b-a3b", ModelCatalog.QWEN4_35B_A3B_M.baseShortName)
    assertEquals("gemma-4-e2b", ModelCatalog.GEMMA_4_E2B.baseShortName)
  }

  @Test
  fun tierOfFileAndTransferNameRespectSuffixes() {
    assertEquals(ModelTier.S, ModelNaming.tierOfFile("Qwen3.5-2B-S.aegon"))
    assertEquals(ModelTier.M, ModelNaming.tierOfFile("Gemma-4-E2B-M.AEGON"))
    assertEquals(ModelTier.L, ModelNaming.tierOfFile("/data/Granite-4.2-8B-L.aegon"))
    assertNull(ModelNaming.tierOfFile("gemma-4-E2B-it-q4.aegon"))
    assertNull(ModelNaming.tierOfFile("x-2B-s.aegon"))

    assertEquals("qwen3.5-2b · S", ModelNaming.transferNameForFile("Qwen3.5-2B-S.aegon"))
    assertEquals("gemma-4-e2b · M", ModelNaming.transferNameForFile("Gemma-4-E2B-M.aegon"))
    assertEquals("x-2b", ModelNaming.transferNameForFile("x-2B-q4.aegon"))
  }

  @Test
  fun badgeIsTheModelSizeOrNothing() {
    assertEquals("2B", ModelNaming.badge("qwen3.5-2b"))
    assertEquals("E4B", ModelNaming.badge("gemma-4-e4b"))
    assertEquals("MoE", ModelNaming.badge("qwen4-35b-a3b"))
    assertNull(ModelNaming.badge("my-finetune"))
  }

  @Test
  fun messagesCleanAegonPathsAndPreserveGgufRejectionMessage() {
    assertEquals(
      "Model file not found: gemma-4-e2b · q4",
      UserText.plain("Model file not found: /data/user/0/dev.aegoninfer.bench/files/models/gemma-4-E2B-it-q4.aegon"),
    )
    assertEquals("Failed to map model weights", UserText.plain("Failed to map model weights"))
    assertEquals(
      ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE,
      UserText.plain(ModelUrlValidator.GGUF_NOT_SUPPORTED_MESSAGE),
    )
  }
}
