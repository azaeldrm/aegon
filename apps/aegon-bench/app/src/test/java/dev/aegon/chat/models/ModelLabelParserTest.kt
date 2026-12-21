package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ModelLabelParserTest {

  @Test
  fun parsesCuratedAegonProfilesAndMoeQuantTags() {
    val q3m = ModelLabelParser.parse("gemma-4-e2b-it-q3_m.aegon")
    assertEquals("Gemma 4 E2B", q3m.familyLabel)
    assertEquals("q3_m", q3m.quantTag)
    assertEquals(ModelFormat.AEGON, q3m.format)
    assertEquals(ChatTemplateFamily.GEMMA4, q3m.templateFamily)
    assertEquals("Gemma 4 E2B · q3_m", q3m.displayLabel)

    val q3s = ModelLabelParser.parse("gemma-4-E4B-q3_s.aegon")
    assertEquals("Gemma 4 E4B", q3s.familyLabel)
    assertEquals("q3_s", q3s.quantTag)
    assertEquals(ModelFormat.AEGON, q3s.format)

    val q2m = ModelLabelParser.parse("Qwen3.5-4B-q2_m.aegon")
    assertEquals("Qwen3.5-4B", q2m.familyLabel)
    assertEquals("q2_m", q2m.quantTag)
    assertEquals(ModelFormat.AEGON, q2m.format)
    assertEquals(ChatTemplateFamily.QWEN35, q2m.templateFamily)

    val q4 = ModelLabelParser.parse("Qwen3.5-2B-q4.aegon")
    assertEquals("Qwen3.5-2B", q4.familyLabel)
    assertEquals("q4", q4.quantTag)
    assertEquals(ModelFormat.AEGON, q4.format)

    val moe = ModelLabelParser.parse("Qwen4-35B-A3B-Q2_G32.aegon")
    assertEquals("Qwen4-35B-A3B", moe.familyLabel)
    assertEquals("Q2_G32", moe.quantTag)
    assertEquals(ModelFormat.AEGON, moe.format)
    assertEquals(ChatTemplateFamily.QWEN4, moe.templateFamily)
    assertEquals("Qwen4-35B-A3B · Q2_G32", moe.displayLabel)
  }

  @Test
  fun parsesGenericArbitraryAegonModels() {
    val genericWithQuant = ModelLabelParser.parse("Llama-3.2-3B-Instruct-Q4_K_M.aegon")
    assertEquals("Llama-3.2-3B-Instruct", genericWithQuant.familyLabel)
    assertEquals("Q4_K_M", genericWithQuant.quantTag)
    assertEquals(ChatTemplateFamily.CHATML, genericWithQuant.templateFamily)

    val genericNoQuant = ModelLabelParser.parse("experimental_build.aegon")
    assertEquals("experimental_build", genericNoQuant.familyLabel)
    assertNull(genericNoQuant.quantTag)
    assertEquals("experimental_build", genericNoQuant.displayLabel)
    assertEquals(ModelFormat.AEGON, genericNoQuant.format)
  }

  @Test
  fun normalizesUnderscorelessProfileTags() {
    assertEquals("q3_m", ModelLabelParser.parse("Qwen3.5-2B-q3m.aegon").quantTag)
    assertEquals("q3_s", ModelLabelParser.parse("gemma-4-E4B-q3s.aegon").quantTag)
    assertEquals("q2_m", ModelLabelParser.parse("Qwen4-35B-A3B-q2m.aegon").quantTag)
    assertEquals("q4", ModelLabelParser.parse("Qwen3.5-4B-q4.aegon").quantTag)
  }

  @Test
  fun parsesWave1New2026AegonFilenames() {
    val lfm = ModelLabelParser.parse("LFM3-1.7B-q4.aegon")
    assertEquals("LFM3-1.7B", lfm.familyLabel)
    assertEquals("q4", lfm.quantTag)
    assertEquals(ModelFormat.AEGON, lfm.format)
    assertEquals(ChatTemplateFamily.LFM3, lfm.templateFamily)
    assertEquals("1.7B", ModelNaming.badge(ModelNaming.shortName(lfm.familyLabel)))

    val minicpm = ModelLabelParser.parse("MiniCPM5-2B-q4.aegon")
    assertEquals("MiniCPM5-2B", minicpm.familyLabel)
    assertEquals("q4", minicpm.quantTag)
    assertEquals(ChatTemplateFamily.MINICPM5, minicpm.templateFamily)

    val granite3b = ModelLabelParser.parse("granite-4.2-3b-q4.aegon")
    assertEquals("Granite 4.2 3B", granite3b.familyLabel)
    assertEquals("q4", granite3b.quantTag)
    assertEquals(ChatTemplateFamily.GRANITE4, granite3b.templateFamily)
    assertEquals("granite-4.2-3b", ModelNaming.shortName(granite3b.familyLabel))

    val granite8b = ModelLabelParser.parse("granite-4.2-8b-q4.aegon")
    assertEquals("Granite 4.2 8B", granite8b.familyLabel)
    assertEquals("q4", granite8b.quantTag)
    assertEquals(ChatTemplateFamily.GRANITE4, granite8b.templateFamily)
    assertEquals("granite-4.2-8b", ModelNaming.shortName(granite8b.familyLabel))
  }
}
