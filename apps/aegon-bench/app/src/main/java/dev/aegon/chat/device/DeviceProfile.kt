package dev.aegon.chat.device

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.provider.Settings
import java.util.Locale

data class DeviceProfile(
  val name: String,
  val totalRamBytes: Long,
  val ramLabel: String,
  val chipLabel: String?,
) {
  val shortName: String
    get() = name.removePrefix("Galaxy ")

  companion object {
    private val HEXAGON_NPU_SOCS = setOf(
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
    private val RAM_SIZES_GIB = listOf(2, 3, 4, 6, 8, 12, 16, 18, 24, 32)
    private const val GIB = 1024.0 * 1024.0 * 1024.0

    fun read(context: Context): DeviceProfile {
      val memory = ActivityManager.MemoryInfo()
      context.getSystemService(ActivityManager::class.java)?.getMemoryInfo(memory)
      val deviceName = Settings.Global.getString(context.contentResolver, Settings.Global.DEVICE_NAME)
      return DeviceProfile(
        name = deviceName?.trim()?.takeIf { it.isNotEmpty() } ?: Build.MODEL,
        totalRamBytes = memory.totalMem,
        ramLabel = ramLabel(memory.totalMem),
        chipLabel = chipLabel(Build.SOC_MODEL),
      )
    }

    fun ramLabel(bytes: Long): String {
      val gib = bytes / GIB
      val size = RAM_SIZES_GIB.firstOrNull { gib <= it + 0.05 } ?: Math.round(gib).toInt()
      return "$size GB RAM"
    }

    fun chipLabel(socModel: String?): String? {
      val soc = socModel?.trim()?.uppercase(Locale.US).orEmpty()
      return when {
        HEXAGON_NPU_SOCS.any { soc.startsWith(it) } -> "Hexagon NPU"
        soc.isEmpty() || soc == Build.UNKNOWN.uppercase(Locale.US) -> null
        else -> soc
      }
    }
  }
}
