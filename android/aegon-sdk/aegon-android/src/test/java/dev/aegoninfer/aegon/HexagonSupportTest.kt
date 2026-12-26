package dev.aegoninfer.aegon

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HexagonSupportTest {
    @Test
    fun detectsSm8650OnArm64AndApi31Plus() {
        assertTrue(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 31, "SM8650"))
        assertTrue(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a", "armeabi-v7a"), 34, "sm8650-ab"))
        assertTrue(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 35, "  SM8650P  "))
    }

    @Test
    fun rejectsBelowApi31WrongAbiOrOtherSoc() {
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 30, "SM8650"))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("x86_64"), 34, "SM8650"))
        assertFalse(HexagonSupport.isHexagonAvailable(emptyArray(), 34, "SM8650"))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 34, "SM8550"))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 34, null))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 34, ""))
        assertFalse(HexagonSupport.isHexagonAvailable(arrayOf("arm64-v8a"), 34, "unknown"))
    }
}
