package dev.aegoninfer.aegon

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HexagonSupportTest {
    @Test
    fun detectsSupportedHexagonSocsOnArm64AndApi31Plus() {
        for (soc in listOf("SM8350", "SM8450", "SM8475", "SM8550", "SM8635", "SM8650", "SM8735", "SM8750", "SM8850")) {
            assertTrue(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 31, soc))
        }
        assertTrue(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a", "armeabi-v7a"), 34, "sm8450-ab"))
        assertTrue(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 36, "SM8450"))
        assertTrue(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 35, "  SM8650P  "))
    }

    @Test
    fun rejectsBelowApi31WrongAbiOrOtherSoc() {
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 30, "SM8650"))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 30, "SM8450"))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("x86_64"), 34, "SM8650"))
        assertFalse(HexagonSupport.isHexagonAvailable(emptyArray(), 34, "SM8650"))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 34, "SM8250"))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 34, null))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 34, ""))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 34, "unknown"))
    }
}
