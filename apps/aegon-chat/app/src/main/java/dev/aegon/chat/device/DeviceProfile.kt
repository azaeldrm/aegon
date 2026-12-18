package dev.aegon.chat.device

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.provider.Settings
import java.util.Locale

/** What the UI says about this phone. Read once; none of it leaves the device. */
data class DeviceProfile(
  val name: String,
  val totalRamBytes: Long,
  val ramLabel: String,
  /** "Hexagon NPU" when the bundled NPU kernels support this chip, otherwise the chip's name if known. */
  val chipLabel: String?,
) {
  val shortName: String
    get() = name.removePrefix("Galaxy ")

  companion object {
    /** The bundled DSP library targets Hexagon v75, which is the NPU of these chips. */
    private val HEXAGON_V75_SOCS = setOf("SM8650")
    private val RAM_SIZES_GIB = listOf(2, 3, 4, 6, 8, 12, 16, 18, 24, 32)
    private const val GIB = 1024.0 * 1024.0 * 1024.0

    fun read(context: Context): DeviceProfile {
      val memory = ActivityManager.MemoryInfo()
      context.getSystemService(ActivityManager::class.java)?.getMemoryInfo(memory)
      val advertised = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) memory.advertisedMem else 0L
      val deviceName = Settings.Global.getString(context.contentResolver, Settings.Global.DEVICE_NAME)
      return DeviceProfile(
        name = deviceName?.trim()?.takeIf { it.isNotEmpty() } ?: Build.MODEL,
        totalRamBytes = memory.totalMem,
        ramLabel = ramLabel(if (advertised > 0L) advertised else memory.totalMem),
        chipLabel = chipLabel(Build.SOC_MODEL),
      )
    }

    /** The kernel reserves part of the RAM, so round up to the size the phone was sold with. */
    fun ramLabel(bytes: Long): String {
      val gib = bytes / GIB
      val size = RAM_SIZES_GIB.firstOrNull { gib <= it + 0.05 } ?: Math.round(gib).toInt()
      return "$size GB RAM"
    }

    fun chipLabel(socModel: String?): String? {
      val soc = socModel?.trim()?.uppercase(Locale.US).orEmpty()
      return when {
        HEXAGON_V75_SOCS.any { soc.startsWith(it) } -> "Hexagon NPU"
        soc.isEmpty() || soc == Build.UNKNOWN.uppercase(Locale.US) -> null
        else -> soc
      }
    }
  }
}
