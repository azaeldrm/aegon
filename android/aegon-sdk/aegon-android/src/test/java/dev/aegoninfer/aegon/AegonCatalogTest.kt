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
        assertEquals(19, AegonCatalog.models.size)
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

        val qwen4bXs = requireNotNull(AegonCatalog.find("qwen3.5-4b-xs"))
        assertEquals("fitq", qwen4bXs.quant)
        assertEquals("XS", qwen4bXs.tier)
        assertEquals("Qwen3.5-4B-XS.aegon", qwen4bXs.fileName)
        assertEquals("AegonInfer/Qwen3.5-4B-XS-aegon", qwen4bXs.repo)
        assertEquals(2, qwen4bXs.archId)
        assertTrue(qwen4bXs.hasVision)
        assertFalse(qwen4bXs.isMoE)
        assertFalse(qwen4bXs.vulkanOnly)

        val gemmaE2bXs = requireNotNull(AegonCatalog.find("gemma-4-e2b-xs"))
        assertEquals("fitq", gemmaE2bXs.quant)
        assertEquals("XS", gemmaE2bXs.tier)
        assertEquals("Gemma-4-E2B-XS.aegon", gemmaE2bXs.fileName)
        assertEquals("AegonInfer/Gemma-4-E2B-XS-aegon", gemmaE2bXs.repo)
        assertEquals(1, gemmaE2bXs.archId)
        assertTrue(gemmaE2bXs.hasVision)
        assertFalse(gemmaE2bXs.isMoE)

        val dory2Xs = requireNotNull(AegonCatalog.find("nemotron-dory2.0-4b-xs"))
        assertEquals("fitq", dory2Xs.quant)
        assertEquals("XS", dory2Xs.tier)
        assertEquals("Nemotron-Dory2.0-4B-XS.aegon", dory2Xs.fileName)
        assertEquals("AegonInfer/Nemotron-Dory2.0-4B-XS-aegon", dory2Xs.repo)
        assertEquals(5, dory2Xs.archId)
        assertTrue(dory2Xs.supportsLoops)
        assertFalse(dory2Xs.hasVision)

        val gemmaE4bS = requireNotNull(AegonCatalog.find("gemma-4-e4b-s"))
        assertEquals("fitq", gemmaE4bS.quant)
        assertEquals("S", gemmaE4bS.tier)
        assertEquals("Gemma-4-E4B-S.aegon", gemmaE4bS.fileName)
        assertEquals("AegonInfer/Gemma-4-E4B-S-aegon", gemmaE4bS.repo)
        assertEquals(1, gemmaE4bS.archId)
        assertEquals(8, gemmaE4bS.minRamGb)
        assertTrue(gemmaE4bS.hasVision)
        assertFalse(gemmaE4bS.isMoE)

        for ((id, tier, ram) in listOf(
            Triple("minicpm5-15b-a2.5b-s", "S", 8),
            Triple("minicpm5-15b-a2.5b-m", "M", 12),
            Triple("minicpm5-15b-a2.5b-l", "L", 16),
        )) {
            val mc = requireNotNull(AegonCatalog.find(id))
            assertEquals("fitq", mc.quant)
            assertEquals(tier, mc.tier)
            assertEquals(ram, mc.minRamGb)
            assertEquals(4, mc.archId)
            assertTrue(mc.isMoE)
            assertFalse(mc.vulkanOnly)
        }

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
            5_600_000_000L to "gemma-4-e2b-xs",
            7_600_000_000L to "gemma-4-e4b-s",
            8_589_934_592L to "gemma-4-e4b-s",
            11_400_000_000L to "qwen3.5-4b",
            12_884_901_888L to "qwen3.5-4b",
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
