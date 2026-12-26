package dev.aegoninfer.aegon

import android.os.Build
import java.util.Locale

internal object HexagonSupport {
    private const val ARM64_ABI: String = "arm64-v8a"
    private const val HEXAGON_V75_SOC_PREFIX: String = "SM8650"

    internal fun isHexagonAvailable(): Boolean {
        val sdkInt = Build.VERSION.SDK_INT
        val abis = Build.SUPPORTED_ABIS ?: emptyArray()
        val socModel = if (sdkInt >= Build.VERSION_CODES.S) {
            runCatching { Build.SOC_MODEL }.getOrNull()
        } else {
            null
        }
        return isHexagonAvailable(
            supportedAbis = abis,
            sdkInt = sdkInt,
            socModel = socModel,
        )
    }

    internal fun isHexagonAvailable(
        supportedAbis: Array<String>,
        sdkInt: Int,
        socModel: String?,
    ): Boolean {
        if (sdkInt < Build.VERSION_CODES.S) return false
        if (supportedAbis.none { it == ARM64_ABI }) return false
        val normalized = socModel?.trim()?.uppercase(Locale.US).orEmpty()
        return normalized.startsWith(HEXAGON_V75_SOC_PREFIX)
    }
}
