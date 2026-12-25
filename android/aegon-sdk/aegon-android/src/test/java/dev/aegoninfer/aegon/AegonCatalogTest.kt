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
        assertEquals(AegonCatalog.models.size, AegonCatalog.models.map { it.id }.toSet().size)
        for (model in AegonCatalog.models) {
            assertTrue(model.id, model.url.startsWith("https://huggingface.co/${model.repo}/resolve/main/"))
            assertTrue(model.id, model.url.endsWith("/${model.fileName}"))
            assertTrue(model.id, model.fileName.endsWith("-${model.quant}.aegon"))
            assertTrue(model.id, model.sizeBytes > 0L)
            assertTrue(model.id, sha256.matches(model.sha256))
            for (file in model.drafter?.files.orEmpty()) {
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
    }

    @Test
    fun publishedModelsLeaveOutHeldOnes() {
        assertEquals(AegonCatalog.models.filter { it.published }, AegonCatalog.publishedModels)
        assertTrue(AegonCatalog.publishedModels.size < AegonCatalog.models.size)
    }

    @Test
    fun recommendationFollowsThePhoneRam() {
        val expected = mapOf(
            0L to "lfm3-1.7b",
            3_700_000_000L to "lfm3-1.7b",
            5_600_000_000L to "lfm3-1.7b",
            7_600_000_000L to "qwen3.5-2b",
            8_589_934_592L to "qwen3.5-2b",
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
