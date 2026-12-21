package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ModelLabelParserTest {

  @Test
  fun parsesCuratedGgufFilenames() {
    val e2b = ModelLabelParser.parse("gemma-4-E2B-it-Q4_K_M.gguf")
    assertEquals("Gemma 4 E2B", e2b.familyLabel)
    assertEquals("Q4_K_M", e2b.quantTag)
    assertEquals(ModelFormat.GGUF, e2b.format)
    assertEquals(ChatTemplateFamily.GEMMA4, e2b.templateFamily)
    assertEquals("Gemma 4 E2B · Q4_K_M", e2b.displayLabel)
    assertNull(e2b.shardInfo)

    val e4b = ModelLabelParser.parse("gemma-4-E4B-it-Q4_K_M.gguf")
    assertEquals("Gemma 4 E4B", e4b.familyLabel)
    assertEquals("Q4_K_M", e4b.quantTag)
    assertEquals(ModelFormat.GGUF, e4b.format)

    val q2b = ModelLabelParser.parse("Qwen3.5-2B-Q4_K_M.gguf")
    assertEquals("Qwen3.5-2B", q2b.familyLabel)
    assertEquals("Q4_K_M", q2b.quantTag)
    assertEquals(ChatTemplateFamily.QWEN35, q2b.templateFamily)

    val q4b = ModelLabelParser.parse("Qwen3.5-4B-Q4_K_M.gguf")
    assertEquals("Qwen3.5-4B", q4b.familyLabel)
    assertEquals("Q4_K_M", q4b.quantTag)
    assertEquals(ChatTemplateFamily.QWEN35, q4b.templateFamily)
  }

  @Test
  fun parsesCustomAegonProfilesAndMoeQuantTags() {
    val q3m = ModelLabelParser.parse("gemma-4-e2b-it-q3_m.aegon")
    assertEquals("Gemma 4 E2B", q3m.familyLabel)
    assertEquals("q3_m", q3m.quantTag)
    assertEquals(ModelFormat.AEGON, q3m.format)
    assertEquals("Gemma 4 E2B · q3_m", q3m.displayLabel)

    val q3s = ModelLabelParser.parse("gemma-4-E4B-q3_s.aegon")
    assertEquals("Gemma 4 E4B", q3s.familyLabel)
    assertEquals("q3_s", q3s.quantTag)
    assertEquals(ModelFormat.AEGON, q3s.format)

    val q2m = ModelLabelParser.parse("Qwen3.5-4B-q2_m.aegon")
    assertEquals("Qwen3.5-4B", q2m.familyLabel)
    assertEquals("q2_m", q2m.quantTag)
    assertEquals(ModelFormat.AEGON, q2m.format)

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
  fun parsesSplitGgufShardsAndGenericArbitraryModels() {
    val shard = ModelLabelParser.parse("Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf")
    assertEquals("Qwen4-35B-A3B", shard.familyLabel)
    assertEquals("Q2_K", shard.quantTag)
    assertEquals(ModelFormat.GGUF, shard.format)
    assertEquals(ChatTemplateFamily.QWEN4, shard.templateFamily)
    assertEquals(ShardInfo("Qwen4-35B-A3B-Q2_K", 1, 3), shard.shardInfo)

    val genericWithQuant = ModelLabelParser.parse("Llama-3.2-3B-Instruct-IQ4_XS.gguf")
    assertEquals("Llama-3.2-3B-Instruct", genericWithQuant.familyLabel)
    assertEquals("IQ4_XS", genericWithQuant.quantTag)
    assertEquals(ChatTemplateFamily.CHATML, genericWithQuant.templateFamily)

    val genericNoQuant = ModelLabelParser.parse("experimental_build.aegon")
    assertEquals("experimental_build", genericNoQuant.familyLabel)
    assertNull(genericNoQuant.quantTag)
    assertEquals("experimental_build", genericNoQuant.displayLabel)
    assertEquals(ModelFormat.AEGON, genericNoQuant.format)
  }

  @Test
  fun rejectsInvalidShardPatterns() {
    assertNull(ModelLabelParser.parseShardInfo("model-00000-of-00002.gguf"))
    assertNull(ModelLabelParser.parseShardInfo("model-00003-of-00002.gguf"))
    assertNull(ModelLabelParser.parseShardInfo("model-00001-of-00001.gguf"))
    assertNull(ModelLabelParser.parseShardInfo("model-00001-of-00002.aegon"))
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
