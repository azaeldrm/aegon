package dev.aegoninfer.aegon

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.File

class DspAssetExtractorTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun extractsFreshSkeletonAndSkipsWhenUnchanged() {
        val targetDir = File(tempFolder.root, DspAssetExtractor.DSP_DIR_NAME)
        val payload = ByteArray(4096) { i -> ((i * 31) and 0xFF).toByte() }

        val first = DspAssetExtractor.ensureExtracted(targetDir) { ByteArrayInputStream(payload) }
        assertNotNull(first)
        requireNotNull(first)
        assertTrue(first.extracted)
        assertEquals(targetDir, first.dspDir)
        assertTrue(first.skeletonFile.isFile)
        assertArrayEquals(payload, first.skeletonFile.readBytes())
        assertEquals(payload.size.toLong(), first.fingerprint.sizeBytes)

        val metaFile = File(targetDir, DspAssetExtractor.META_FILENAME)
        assertTrue(metaFile.isFile)
        assertEquals(first.fingerprint.toMetaLine(), metaFile.readText().trim())

        // Pin mtime to verify the second call performs no disk write.
        val pinnedTime = 1_700_000_000_000L
        assertTrue(first.skeletonFile.setLastModified(pinnedTime))

        val second = DspAssetExtractor.ensureExtracted(targetDir) { ByteArrayInputStream(payload) }
        assertNotNull(second)
        requireNotNull(second)
        assertFalse(second.extracted)
        assertEquals(first.fingerprint, second.fingerprint)
        assertEquals(pinnedTime, second.skeletonFile.lastModified())
    }

    @Test
    fun reExtractsWhenSizeChanges() {
        val targetDir = File(tempFolder.root, DspAssetExtractor.DSP_DIR_NAME)
        val v1 = "hexagon-skel-v1".encodeToByteArray()
        val v2 = "hexagon-skel-v2-longer-binary".encodeToByteArray()

        val first = DspAssetExtractor.ensureExtracted(targetDir) { ByteArrayInputStream(v1) }
        assertTrue(requireNotNull(first).extracted)

        val second = DspAssetExtractor.ensureExtracted(targetDir) { ByteArrayInputStream(v2) }
        requireNotNull(second)
        assertTrue(second.extracted)
        assertArrayEquals(v2, second.skeletonFile.readBytes())
        assertEquals(v2.size.toLong(), second.fingerprint.sizeBytes)
    }

    @Test
    fun reExtractsWhenSameSizeButDifferentSha256() {
        val targetDir = File(tempFolder.root, DspAssetExtractor.DSP_DIR_NAME)
        val v1 = ByteArray(1024) { 0x11 }
        val v2 = ByteArray(1024) { 0x11 }.apply { this[512] = 0x22 }

        val first = DspAssetExtractor.ensureExtracted(targetDir) { ByteArrayInputStream(v1) }
        assertTrue(requireNotNull(first).extracted)

        val second = DspAssetExtractor.ensureExtracted(targetDir) { ByteArrayInputStream(v2) }
        requireNotNull(second)
        assertTrue(second.extracted)
        assertArrayEquals(v2, second.skeletonFile.readBytes())
        assertFalse(first.fingerprint.sha256Hex == second.fingerprint.sha256Hex)
    }

    @Test
    fun reExtractsWhenExtractedFileCorruptedOnDisk() {
        val targetDir = File(tempFolder.root, DspAssetExtractor.DSP_DIR_NAME)
        val payload = ByteArray(512) { i -> (i and 0xFF).toByte() }

        val first = DspAssetExtractor.ensureExtracted(targetDir) { ByteArrayInputStream(payload) }
        assertTrue(requireNotNull(first).extracted)

        // Corrupt a single byte in place without changing file size.
        val corrupted = payload.copyOf().apply { this[100] = (this[100].toInt() xor 0xFF).toByte() }
        first.skeletonFile.writeBytes(corrupted)

        val second = DspAssetExtractor.ensureExtracted(targetDir) { ByteArrayInputStream(payload) }
        requireNotNull(second)
        assertTrue(second.extracted)
        assertArrayEquals(payload, second.skeletonFile.readBytes())
    }

    @Test
    fun returnsNullWhenAssetMissing() {
        val targetDir = File(tempFolder.root, DspAssetExtractor.DSP_DIR_NAME)
        val result = DspAssetExtractor.ensureExtracted(targetDir) { null }
        assertNull(result)
        assertFalse(File(targetDir, DspAssetExtractor.SKEL_FILENAME).exists())
    }

    @Test(expected = IllegalStateException::class)
    fun rejectsEmptyAssetWithoutLeavingTempFile() {
        val targetDir = File(tempFolder.root, DspAssetExtractor.DSP_DIR_NAME)
        try {
            DspAssetExtractor.ensureExtracted(targetDir) { ByteArrayInputStream(ByteArray(0)) }
        } finally {
            assertFalse(File(targetDir, "${DspAssetExtractor.SKEL_FILENAME}.tmp").exists())
        }
    }
}
