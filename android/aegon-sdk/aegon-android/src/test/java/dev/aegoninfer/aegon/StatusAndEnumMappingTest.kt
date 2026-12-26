package dev.aegoninfer.aegon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StatusAndEnumMappingTest {
    @Test
    fun backendEnumMatchesCAbiValues() {
        assertEquals(0, Backend.AUTO.nativeCode)
        assertEquals(1, Backend.CPU.nativeCode)
        assertEquals(2, Backend.HEXAGON.nativeCode)
        assertEquals(3, Backend.VULKAN.nativeCode)

        for (backend in Backend.entries) {
            assertEquals(backend, Backend.fromNativeCode(backend.nativeCode))
            assertEquals(backend, Backend.fromNativeCodeOrNull(backend.nativeCode))
        }
        assertNull(Backend.fromNativeCodeOrNull(-1))
        assertNull(Backend.fromNativeCodeOrNull(4))
        assertNull(Backend.fromNativeCodeOrNull(99))
    }

    @Test(expected = IllegalArgumentException::class)
    fun backendFromNativeCodeThrowsOnUnknown() {
        Backend.fromNativeCode(42)
    }

    @Test(expected = IllegalArgumentException::class)
    fun backendFromNativeCodeThrowsOnUnknownCode4() {
        Backend.fromNativeCode(4)
    }

    @Test
    fun statusEnumMatchesCAbiValues() {
        assertEquals(0, AegonStatus.OK.nativeCode)
        assertEquals(-1, AegonStatus.ERR_INVALID_ARG.nativeCode)
        assertEquals(-2, AegonStatus.ERR_IO.nativeCode)
        assertEquals(-3, AegonStatus.ERR_FORMAT.nativeCode)
        assertEquals(-4, AegonStatus.ERR_BACKEND.nativeCode)
        assertEquals(-5, AegonStatus.ERR_OOM.nativeCode)
        assertEquals(-6, AegonStatus.ERR_CONTEXT_FULL.nativeCode)
        assertEquals(-7, AegonStatus.ERR_CANCELLED.nativeCode)

        for (status in AegonStatus.entries) {
            assertEquals(status, AegonStatus.fromNativeCode(status.nativeCode))
            assertEquals(status, AegonStatus.fromNativeCodeOrNull(status.nativeCode))
        }
        assertNull(AegonStatus.fromNativeCodeOrNull(-99))
    }

    @Test(expected = IllegalArgumentException::class)
    fun statusFromNativeCodeThrowsOnUnknown() {
        AegonStatus.fromNativeCode(-99)
    }

    @Test
    fun packProfileEnumMatchesCAbiValues() {
        assertEquals(0, AegonPackProfile.Q4.nativeCode)
        assertEquals(1, AegonPackProfile.Q3_M.nativeCode)
        assertEquals(2, AegonPackProfile.Q3_S.nativeCode)

        for (profile in AegonPackProfile.entries) {
            assertEquals(profile, AegonPackProfile.fromNativeCode(profile.nativeCode))
            assertEquals(profile, AegonPackProfile.fromNativeCodeOrNull(profile.nativeCode))
        }
        assertNull(AegonPackProfile.fromNativeCodeOrNull(3))
    }

    @Test(expected = IllegalArgumentException::class)
    fun packProfileFromNativeCodeThrowsOnUnknown() {
        AegonPackProfile.fromNativeCode(3)
    }

    @Test
    fun trimLevelEnumMatchesCAbiValues() {
        assertEquals(10, AegonTrimLevel.MODERATE.nativeCode)
        assertEquals(20, AegonTrimLevel.UI_HIDDEN.nativeCode)
        assertEquals(40, AegonTrimLevel.BACKGROUND.nativeCode)
        assertEquals(80, AegonTrimLevel.COMPLETE.nativeCode)

        for (level in AegonTrimLevel.entries) {
            assertEquals(level, AegonTrimLevel.fromNativeCode(level.nativeCode))
            assertEquals(level, AegonTrimLevel.fromNativeCodeOrNull(level.nativeCode))
        }
        assertNull(AegonTrimLevel.fromNativeCodeOrNull(0))
        assertNull(AegonTrimLevel.fromNativeCodeOrNull(15))
        assertNull(AegonTrimLevel.fromNativeCodeOrNull(100))
    }

    @Test(expected = IllegalArgumentException::class)
    fun trimLevelFromNativeCodeThrowsOnUnknown() {
        AegonTrimLevel.fromNativeCode(15)
    }

    @Test
    fun statusToExceptionMappingProducesTypedSubclasses() {
        val cancelled = AegonException.fromNativeCode(-7, "user stopped")
        assertTrue(cancelled is AegonCancelledException)
        assertEquals(AegonStatus.ERR_CANCELLED, cancelled.status)
        assertEquals("user stopped", cancelled.message)

        val ctxFull = AegonException.fromNativeCode(-6, "kv cache full")
        assertTrue(ctxFull is AegonContextFullException)
        assertEquals(AegonStatus.ERR_CONTEXT_FULL, ctxFull.status)
        assertEquals("kv cache full", ctxFull.message)

        val ioErr = AegonException.fromNativeCode(-2, "file missing")
        assertEquals(AegonException::class.java, ioErr.javaClass)
        assertEquals(AegonStatus.ERR_IO, ioErr.status)
        assertEquals("file missing", ioErr.message)

        val unknownErr = AegonException.fromNativeCode(-999, "unexpected")
        assertEquals(AegonStatus.ERR_BACKEND, unknownErr.status)
        assertEquals("unexpected", unknownErr.message)
    }

    @Test
    fun nativeStatsConversionsAndThroughputCalculations() {
        val stats = NativeStats(
            activeBackend = Backend.HEXAGON.nativeCode,
            prefillTokens = 512,
            prefillMs = 250.0,
            decodeTokens = 100,
            decodeMs = 2000.0,
            vtcmBytes = 8_388_608L,
        ).toPublic()

        assertEquals(Backend.HEXAGON, stats.activeBackend)
        assertEquals(2048.0, stats.prefillTokensPerSec, 1e-6)
        assertEquals(50.0, stats.decodeTokensPerSec, 1e-6)
        assertEquals(8_388_608L, stats.vtcmBytes)

        val zeroMs = NativeStats(1, 10, 0.0, 5, 0.0, 0L).toPublic()
        assertEquals(0.0, zeroMs.prefillTokensPerSec, 1e-6)
        assertEquals(0.0, zeroMs.decodeTokensPerSec, 1e-6)

        val spec = NativeSpecStats(1, 2, 3, 4, 5, 6, 7, 1.5, 2.5, 3.5).toPublic()
        assertEquals(1L, spec.ngramRounds)
        assertEquals(6L, spec.mtpAccepted)
        assertEquals(2.5, spec.verifyMs, 1e-9)

        val vision = NativeVisionStats(2, 512, 120.5, 45.0, Backend.VULKAN.nativeCode).toPublic()
        assertEquals(2, vision.images)
        assertEquals(512, vision.imageTokens)
        assertEquals(120.5, vision.encodeMs, 1e-9)
        assertEquals(45.0, vision.loadMs, 1e-9)
        assertEquals(Backend.VULKAN, vision.encoderBackend)
    }
}
