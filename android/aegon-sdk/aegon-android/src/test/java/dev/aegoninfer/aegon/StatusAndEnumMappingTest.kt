package dev.aegoninfer.aegon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.atomic.AtomicLong

class StatusAndEnumMappingTest {
    @Test
    fun routeEnumOrderAndValuesMatchContract() {
        assertEquals(
            listOf(Route.AUTO, Route.NPU, Route.GPU, Route.CPU),
            Route.entries,
        )
        assertEquals(0, Route.AUTO.nativeValue)
        assertEquals(1, Route.NPU.nativeValue)
        assertEquals(2, Route.GPU.nativeValue)
        assertEquals(3, Route.CPU.nativeValue)

        for (route in Route.entries) {
            assertEquals(route, Route.fromNativeValue(route.nativeValue))
            assertEquals(route, Route.fromNativeValueOrNull(route.nativeValue))
        }
        assertNull(Route.fromNativeValueOrNull(-1))
        assertNull(Route.fromNativeValueOrNull(4))
    }

    @Test(expected = IllegalArgumentException::class)
    fun routeFromNativeValueThrowsOnUnknown() {
        Route.fromNativeValue(42)
    }

    @Test
    fun errorKindEnumOrderValuesAndRetryableMatchContract() {
        assertEquals(
            listOf(
                ErrorKind.INVALID_USE,
                ErrorKind.OUT_OF_MEMORY,
                ErrorKind.MODEL_INVALID,
                ErrorKind.HARDWARE_FAILED,
                ErrorKind.NPU_BUSY,
                ErrorKind.ENGINE_BUSY,
                ErrorKind.CANCELLED,
                ErrorKind.TIMEOUT,
                ErrorKind.INPUT,
                ErrorKind.INPUT_TOO_LONG,
                ErrorKind.PERMISSION,
                ErrorKind.INTERNAL,
            ),
            ErrorKind.entries,
        )
        for ((index, kind) in ErrorKind.entries.withIndex()) {
            val expectedValue = index + 1
            assertEquals(expectedValue, kind.nativeValue)
            assertEquals(kind, ErrorKind.fromNativeValue(expectedValue))
            assertEquals(kind, ErrorKind.fromNativeValueOrNull(expectedValue))
            val expectedRetryable = kind == ErrorKind.NPU_BUSY || kind == ErrorKind.ENGINE_BUSY
            assertEquals(expectedRetryable, kind.isRetryable)
        }
        assertNull(ErrorKind.fromNativeValueOrNull(0))
        assertNull(ErrorKind.fromNativeValueOrNull(13))
        assertNull(ErrorKind.fromNativeValueOrNull(-1))
    }

    @Test(expected = IllegalArgumentException::class)
    fun errorKindFromNativeValueThrowsOnUnknown() {
        ErrorKind.fromNativeValue(0)
    }

    @Test
    fun logLevelEnumOrderAndValuesMatchContract() {
        assertEquals(listOf(LogLevel.INFO, LogLevel.WARN), LogLevel.entries)
        assertEquals(0, LogLevel.INFO.nativeValue)
        assertEquals(1, LogLevel.WARN.nativeValue)
        assertEquals(LogLevel.INFO, LogLevel.fromNativeValueOrNull(0))
        assertEquals(LogLevel.WARN, LogLevel.fromNativeValueOrNull(1))
        assertNull(LogLevel.fromNativeValueOrNull(2))
    }

    @Test
    fun hardwareEventTypeAndReasonMatchContract() {
        assertEquals(
            listOf(
                HardwareEventType.YIELDED,
                HardwareEventType.RESUMED,
                HardwareEventType.WAITING,
                HardwareEventType.FELL_BACK,
                HardwareEventType.RETURNED,
                HardwareEventType.NPU_DROPPED,
            ),
            HardwareEventType.entries,
        )
        for ((index, type) in HardwareEventType.entries.withIndex()) {
            assertEquals(index, type.nativeValue)
            assertEquals(type, HardwareEventType.fromNativeValueOrNull(index))
        }
        assertNull(HardwareEventType.fromNativeValueOrNull(6))

        assertEquals(
            listOf(
                HardwareReason.NPU_BUSY,
                HardwareReason.NPU_FAILED,
                HardwareReason.NOT_SUPPORTED,
                HardwareReason.APP_REQUEST,
            ),
            HardwareReason.entries,
        )
        assertNull(HardwareReason.fromNativeValueOrNull(0))
        for ((index, reason) in HardwareReason.entries.withIndex()) {
            val expectedValue = index + 1
            assertEquals(expectedValue, reason.nativeValue)
            assertEquals(reason, HardwareReason.fromNativeValueOrNull(expectedValue))
        }
        assertNull(HardwareReason.fromNativeValueOrNull(5))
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
    fun fromNativeStatusMapsAllTwelveCodesAndUnknown() {
        for (kind in ErrorKind.entries) {
            val ex = AegonException.fromNativeStatus(kind.nativeValue, "detail-${kind.name}")
            assertEquals(kind, ex.kind)
            assertEquals(kind.isRetryable, ex.retryable)
            assertEquals("detail-${kind.name}", ex.detail)
            assertEquals("detail-${kind.name}", ex.message)
        }
        val npuBusy = AegonException.fromNativeStatus(5, "busy")
        assertTrue(npuBusy.retryable)
        val engineBusy = AegonException.fromNativeStatus(6, "busy")
        assertTrue(engineBusy.retryable)
        val cancelled = AegonException.fromNativeStatus(7, "stop")
        assertFalse(cancelled.retryable)
        val unknown = AegonException.fromNativeStatus(999, "mystery")
        assertEquals(ErrorKind.INTERNAL, unknown.kind)
        assertFalse(unknown.retryable)
        assertEquals("mystery", unknown.detail)
        val emptyDetail = AegonException(ErrorKind.TIMEOUT, false)
        assertEquals("TIMEOUT", emptyDetail.message)
        assertEquals("", emptyDetail.detail)
    }

    @Test
    fun nextJobStartsAtOneIncrementsAndWrapsBelowTwoToThe53() {
        assertEquals(0L, Aegon.CURRENT_JOB)
        val maxSafe = (1L shl 53) - 1L
        val local = AtomicLong(0L)
        assertEquals(1L, nextJobFrom(local))
        assertEquals(2L, nextJobFrom(local))
        assertEquals(3L, nextJobFrom(local))

        val nearWrap = AtomicLong(maxSafe - 1L)
        assertEquals(maxSafe, nextJobFrom(nearWrap))
        assertEquals(1L, nextJobFrom(nearWrap))
        assertEquals(2L, nextJobFrom(nearWrap))

        val firstGlobal = nextJob()
        val secondGlobal = nextJob()
        assertTrue(firstGlobal >= 1L)
        assertTrue(secondGlobal > firstGlobal)
        assertTrue(secondGlobal < (1L shl 53))
    }

    @Test
    fun nativeModelInfoResultAndStatsConversions() {
        val modelInfo = NativeModelInfo(
            id = "",
            name = "",
            family = "",
            license = "",
            memoryBytes = 1_500_000_000L,
            route = Route.NPU.nativeValue,
            maxContextLen = 4096,
            vocabSize = 151936,
            hasVision = true,
            isMoE = false,
            maxLoops = 1,
            vtcmBytes = 8_388_608L,
        ).toPublic(fallbackId = "custom-model", catalogMatch = null)
        assertEquals("custom-model", modelInfo.id)
        assertEquals("custom-model", modelInfo.name)
        assertEquals("", modelInfo.family)
        assertEquals("", modelInfo.license)
        assertEquals(1_500_000_000L, modelInfo.memoryBytes)
        assertEquals(4096, modelInfo.maxContextLen)
        assertEquals(151936, modelInfo.vocabSize)
        assertTrue(modelInfo.hasVision)
        assertFalse(modelInfo.isMoE)
        assertEquals(1, modelInfo.maxLoops)
        assertEquals(8_388_608L, modelInfo.vtcmBytes)

        val result = NativeResult(
            job = 42L,
            route = Route.GPU.nativeValue,
            fellBack = true,
            fallbackReason = HardwareReason.NPU_BUSY.nativeValue,
            hardwareWaitMs = 12.5,
            firstOutputMs = 40.0,
            totalMs = 120.0,
            stopped = false,
            prefillTokens = 64,
            prefillMs = 20.0,
            decodeTokens = 16,
            decodeMs = 100.0,
            vtcmBytes = 0L,
        ).toPublic()
        assertEquals(42L, result.job)
        assertEquals(Route.GPU, result.route)
        assertTrue(result.fellBack)
        assertEquals(HardwareReason.NPU_BUSY, result.fallbackReason)
        assertEquals(12.5, result.hardwareWaitMs, 1e-9)
        assertEquals(40.0, result.firstOutputMs, 1e-9)
        assertEquals(120.0, result.totalMs, 1e-9)
        assertFalse(result.stopped)
        assertEquals(64, result.prefillTokens)
        assertEquals(16, result.decodeTokens)

        val noFallback = NativeResult(1L, Route.NPU.nativeValue, false, 0, 0.0, 5.0, 5.0, true, 1, 1.0, 1, 4.0, 1024L).toPublic()
        assertNull(noFallback.fallbackReason)
        assertTrue(noFallback.stopped)

        val stats = NativeStats(
            route = Route.NPU.nativeValue,
            prefillTokens = 512,
            prefillMs = 250.0,
            decodeTokens = 100,
            decodeMs = 2000.0,
            vtcmBytes = 8_388_608L,
        ).toPublic()
        assertEquals(Route.NPU, stats.route)
        assertEquals(2048.0, stats.prefillTokensPerSec, 1e-6)
        assertEquals(50.0, stats.decodeTokensPerSec, 1e-6)
        assertEquals(8_388_608L, stats.vtcmBytes)

        val zeroMs = NativeStats(Route.CPU.nativeValue, 10, 0.0, 5, 0.0, 0L).toPublic()
        assertEquals(0.0, zeroMs.prefillTokensPerSec, 1e-6)
        assertEquals(0.0, zeroMs.decodeTokensPerSec, 1e-6)

        val spec = NativeSpecStats(1, 2, 3, 4, 5, 6, 7, 1.5, 2.5, 3.5).toPublic()
        assertEquals(1L, spec.ngramRounds)
        assertEquals(6L, spec.mtpAccepted)
        assertEquals(2.5, spec.verifyMs, 1e-9)

        val vision = NativeVisionStats(2, 512, 120.5, 45.0, Route.GPU.nativeValue).toPublic()
        assertEquals(2, vision.images)
        assertEquals(512, vision.imageTokens)
        assertEquals(120.5, vision.encodeMs, 1e-9)
        assertEquals(45.0, vision.loadMs, 1e-9)
        assertEquals(Route.GPU, vision.encoderRoute)
    }
}
