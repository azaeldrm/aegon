package dev.aegoninfer.aegon

import android.os.Build
import java.util.Locale

internal object HexagonSupport {
    private const val ARM64_ABI: String = "arm64-v8a"
    private val HEXAGON_NPU_SOC_PREFIXES: Set<String> = setOf(
        "SM8350",
        "SM8450",
        "SM8475",
        "SM8550",
        "SM8635",
        "SM8650",
        "SM8735",
        "SM8750",
        "SM8850",
    )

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
        return HEXAGON_NPU_SOC_PREFIXES.any { normalized.startsWith(it) }
    }
}
