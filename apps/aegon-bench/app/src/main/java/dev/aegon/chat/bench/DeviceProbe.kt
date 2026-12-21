package dev.aegon.chat.bench

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import java.io.File

/** Readings about the phone and this app's process. Null when the phone does not say. */
interface DeviceProbe {
  fun memory(): ProcessMemory?
  fun batteryTempC(): Double?
}

/** [residentBytes] now, and [highestBytes] since the app started (the system never lowers it). */
data class ProcessMemory(val residentBytes: Long, val highestBytes: Long) {
  companion object {
    fun parse(status: String): ProcessMemory? {
      fun bytes(key: String): Long? = status.lineSequence()
        .firstOrNull { it.startsWith(key) }
        ?.substringAfter(':')?.trim()?.substringBefore(' ')?.toLongOrNull()
        ?.times(1024L)
      val resident = bytes("VmRSS:") ?: return null
      return ProcessMemory(resident, bytes("VmHWM:") ?: resident)
    }
  }
}

/**
 * Highest memory use during one test. Samples find it to within a tenth of a second; when the test set a new
 * record for the whole process, the system's own record is exact and replaces them.
 */
class PeakMemory(before: ProcessMemory?) {
  private val recordBefore = before?.highestBytes
  var bytes: Long? = before?.residentBytes
    private set

  fun add(now: ProcessMemory?) {
    if (now == null) return
    val newRecord = now.highestBytes.takeIf { recordBefore != null && it > recordBefore }
    bytes = maxOf(bytes ?: 0L, now.residentBytes, newRecord ?: 0L)
  }
}

class AndroidDeviceProbe(private val context: Context) : DeviceProbe {
  override fun memory(): ProcessMemory? =
    runCatching { ProcessMemory.parse(File("/proc/self/status").readText()) }.getOrNull()

  override fun batteryTempC(): Double? {
    val battery = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return null
    val tenths = battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
    return if (tenths == Int.MIN_VALUE) null else tenths / 10.0
  }
}
