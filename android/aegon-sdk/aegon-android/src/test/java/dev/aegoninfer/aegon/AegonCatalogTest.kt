package dev.aegoninfer.aegon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class AegonCatalogTest {
    private val sha256 = Regex("[0-9a-f]{64}")

    @Test
    fun everyModelHasCompleteDownloadDetails() {
        assertEquals(16, AegonCatalog.models.size)
        assertEquals(AegonCatalog.models.size, AegonCatalog.models.map { it.id }.toSet().size)
        for (model in AegonCatalog.models) {
            assertTrue(model.id, model.repo.endsWith("-${model.tier}-aegon"))
            assertTrue(model.id, model.url.startsWith("https://huggingface.co/${model.repo}/resolve/main/"))
            assertTrue(model.id, model.url.endsWith("/${model.fileName}"))
            assertTrue(model.id, model.fileName.endsWith("-${model.tier}.aegon"))
            assertTrue(model.id, model.sizeBytes > 0L)
            assertTrue(model.id, sha256.matches(model.sha256))
            for (file in model.drafter?.files.orEmpty()) {
                assertTrue(file.url, file.url.startsWith("https://huggingface.co/${model.repo}/resolve/main/"))
                assertTrue(file.url, file.url.endsWith("/${model.drafter?.dirName}/${file.name}"))
                assertTrue(file.url, file.sizeBytes > 0L)
                assertTrue(file.url, sha256.matches(file.sha256))
            }
        }
    }

    @Test
    fun findReturnsTheModelOrNull() {
        for (model in AegonCatalog.models) {
            assertSame(model, AegonCatalog.find(model.id))
        }
        assertNull(AegonCatalog.find("no-such-model"))
        assertNotNull(AegonCatalog.find("gemma-4-e2b")?.drafter)
        assertNull(AegonCatalog.find("minicpm5-2b")?.drafter)

        val qwen4bS = requireNotNull(AegonCatalog.find("qwen3.5-4b-s"))
        assertEquals("fitq", qwen4bS.quant)
        assertEquals("S", qwen4bS.tier)
        assertEquals("Qwen3.5-4B-S.aegon", qwen4bS.fileName)
        assertEquals("AegonInfer/Qwen3.5-4B-S-aegon", qwen4bS.repo)
        assertEquals(2, qwen4bS.archId)
        assertTrue(qwen4bS.hasVision)
        assertFalse(qwen4bS.isMoE)
        assertFalse(qwen4bS.vulkanOnly)

        val gemmaE2bS = requireNotNull(AegonCatalog.find("gemma-4-e2b-s"))
        assertEquals("fitq", gemmaE2bS.quant)
        assertEquals("S", gemmaE2bS.tier)
        assertEquals("Gemma-4-E2B-S.aegon", gemmaE2bS.fileName)
        assertEquals("AegonInfer/Gemma-4-E2B-S-aegon", gemmaE2bS.repo)
        assertEquals(1, gemmaE2bS.archId)
        assertTrue(gemmaE2bS.hasVision)
        assertFalse(gemmaE2bS.isMoE)

        val dory2S = requireNotNull(AegonCatalog.find("nemotron-dory2.0-4b-s"))
        assertEquals("fitq", dory2S.quant)
        assertEquals("S", dory2S.tier)
        assertEquals("Nemotron-Dory2.0-4B-S.aegon", dory2S.fileName)
        assertEquals("AegonInfer/Nemotron-Dory2.0-4B-S-aegon", dory2S.repo)
        assertEquals(5, dory2S.archId)
        assertTrue(dory2S.supportsLoops)
        assertFalse(dory2S.hasVision)

        val gemmaE4bM = requireNotNull(AegonCatalog.find("gemma-4-e4b-m"))
        assertEquals("fitq", gemmaE4bM.quant)
        assertEquals("M", gemmaE4bM.tier)
        assertEquals("Gemma-4-E4B-M.aegon", gemmaE4bM.fileName)
        assertEquals("AegonInfer/Gemma-4-E4B-M-aegon", gemmaE4bM.repo)
        assertEquals(1, gemmaE4bM.archId)
        assertEquals(8, gemmaE4bM.minRamGb)
        assertTrue(gemmaE4bM.hasVision)
        assertFalse(gemmaE4bM.isMoE)

        val dory2 = requireNotNull(AegonCatalog.find("nemotron-dory2.0-4b"))
        assertEquals("q4", dory2.quant)
        assertEquals(5, dory2.archId)
        assertTrue(dory2.supportsLoops)
        assertFalse(dory2.isMoE)

        val graniteM = requireNotNull(AegonCatalog.find("granite-4.2-8b-m"))
        assertEquals("fitq", graniteM.quant)
        assertEquals("M", graniteM.tier)
        assertEquals("Granite-4.2-8B-M.aegon", graniteM.fileName)
        assertEquals("AegonInfer/Granite-4.2-8B-M-aegon", graniteM.repo)
        assertEquals(4, graniteM.archId)
        assertFalse(graniteM.vulkanOnly)
        assertFalse(graniteM.isMoE)

        val qwen4M = requireNotNull(AegonCatalog.find("qwen4-35b-a3b-m"))
        assertEquals("fitq", qwen4M.quant)
        assertEquals("M", qwen4M.tier)
        assertEquals("Qwen4-35B-A3B-M.aegon", qwen4M.fileName)
        assertEquals("AegonInfer/Qwen4-35B-A3B-M-aegon", qwen4M.repo)
        assertEquals(3, qwen4M.archId)
        assertTrue(qwen4M.isMoE)
        assertFalse(qwen4M.vulkanOnly)

        val qwen4 = requireNotNull(AegonCatalog.find("qwen4-35b-a3b"))
        assertEquals("fitq", qwen4.quant)
        assertEquals("L", qwen4.tier)
        assertEquals("Qwen4-35B-A3B-L.aegon", qwen4.fileName)
        assertEquals("AegonInfer/Qwen4-35B-A3B-L-aegon", qwen4.repo)
        assertEquals(3, qwen4.archId)
        assertTrue(qwen4.isMoE)
        assertFalse(qwen4.supportsLoops)
    }

    @Test
    fun publishedModelsMatchPublishedFlag() {
        assertEquals(AegonCatalog.models.filter { it.published }, AegonCatalog.publishedModels)
        assertTrue(AegonCatalog.publishedModels.isNotEmpty())
    }

    @Test
    fun recommendationFollowsThePhoneRam() {
        val expected = mapOf(
            0L to "lfm3-1.7b",
            3_700_000_000L to "lfm3-1.7b",
            5_600_000_000L to "gemma-4-e2b-s",
            7_600_000_000L to "gemma-4-e2b-s",
            8_589_934_592L to "gemma-4-e2b-s",
            11_400_000_000L to "gemma-4-e4b-m",
            12_884_901_888L to "gemma-4-e4b-m",
            15_600_000_000L to "gemma-4-e4b",
            24_000_000_000L to "gemma-4-e4b",
            Long.MAX_VALUE to "gemma-4-e4b",
        )
        for ((ram, id) in expected) {
            assertEquals("$ram bytes", id, AegonCatalog.recommendedModel(ram).id)
            assertEquals("$ram bytes, no Hexagon", id, AegonCatalog.recommendedModel(ram, hasHexagon = false).id)
        }
    }

    @Test
    fun recommendationIsAlwaysPublicAndRunsOnTheChosenProcessor() {
        for (gb in 0L..32L) {
            for (hasHexagon in listOf(true, false)) {
                val model = AegonCatalog.recommendedModel(gb * 1_000_000_000L, hasHexagon)
                assertTrue(model.published)
                assertFalse(model.isMoE)
                assertFalse(hasHexagon && model.vulkanOnly)
            }
        }
    }
}
