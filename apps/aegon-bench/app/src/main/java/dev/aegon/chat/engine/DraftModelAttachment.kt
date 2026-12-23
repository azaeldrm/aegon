package dev.aegon.chat.engine

import android.util.Log
import dev.aegon.chat.models.DrafterStorage
import dev.aegon.chat.models.ModelCatalog
import java.io.File

/**
 * Injectable native attach hook so draft-model attachment logic can be tested on the JVM without
 * loading `libaegon.so` / `libaegon_jni.so`.
 */
fun interface DraftModelAttacher {
  fun attach(sessionPtr: Long, draftDir: String): Int
}

/**
 * Single helper shared by session creation sites (`AegonEngine` and `BenchEngine`) to attach a
 * complete companion draft model directory when speculative decoding is enabled.
 *
 * Vulkan-only drafters (such as `LFM3-1.7B-DSpark`) are only attached when the active backend is
 * [Backend.VULKAN] so Hexagon/Hybrid/CPU sessions never waste 344 MiB RAM or slow down decode.
 *
 * Non-OK native status codes and any thrown exceptions are logged as warnings and ignored so
 * inference always continues cleanly without a drafter.
 */
object DraftModelAttachment {
  private const val TAG = "AegonDraftAttach"

  /**
   * Returns `true` if the companion drafter for [modelFile] / [draftDir] is restricted to Vulkan
   * (e.g. `LFM3-1.7B-DSpark`). Checks both the catalog preset and on-disk `config.json` so renamed
   * or side-loaded LFM3 DSpark drafters are guarded too.
   */
  fun isVulkanOnlyDrafter(modelFile: File?, draftDir: File): Boolean {
    if (modelFile != null && ModelCatalog.drafterSpecForFileName(modelFile.name)?.vulkanOnly == true) {
      return true
    }
    return DrafterStorage.isDsparkDir(draftDir)
  }

  /**
   * Resolves the complete companion draft directory for [modelFile], returning `null` if absent,
   * incomplete, or if the drafter is Vulkan-only and [backend] is a non-Vulkan backend.
   */
  fun resolveCompleteDir(modelFile: File?, backend: Backend? = null): File? {
    val dir = modelFile?.let { DrafterStorage.resolveCompleteDrafterDir(it) } ?: return null
    if (backend != null && backend != Backend.VULKAN && isVulkanOnlyDrafter(modelFile, dir)) {
      return null
    }
    return dir
  }

  /**
   * Attempts to attach the complete draft directory for [modelFile] to [sessionPtr] when
   * [speculative] is true. Vulkan-only drafters (e.g. `LFM3-1.7B-DSpark`) attach only when
   * [backend] is [Backend.VULKAN] and are skipped cleanly otherwise.
   *
   * Returns `true` iff attach was invoked and returned [AegonNative.STATUS_OK].
   */
  fun attachIfAvailable(
    sessionPtr: Long,
    modelFile: File?,
    speculative: Boolean,
    backend: Backend? = null,
    attacher: DraftModelAttacher = DraftModelAttacher { ptr, dir ->
      AegonNative.nativeSetDraftModel(ptr, dir)
    },
    lastErrorProvider: () -> String? = {
      runCatching { AegonNative.nativeGetLastError() }.getOrNull()
    },
    warnLog: (String) -> Unit = { msg -> runCatching { Log.w(TAG, msg) } },
  ): Boolean {
    if (sessionPtr == 0L || !speculative) return false
    val draftDir = resolveCompleteDir(modelFile, backend) ?: return false
    if (isVulkanOnlyDrafter(modelFile, draftDir) && backend != Backend.VULKAN) {
      return false
    }
    return try {
      val status = attacher.attach(sessionPtr, draftDir.absolutePath)
      if (status == AegonNative.STATUS_OK) {
        true
      } else {
        val detail = runCatching { lastErrorProvider() }.getOrNull()?.takeIf { it.isNotBlank() }
        warnLog(
          "Draft model attach returned status $status for ${draftDir.name}" +
            (detail?.let { ": $it" } ?: ""),
        )
        false
      }
    } catch (t: Throwable) {
      warnLog("Draft model attach failed for ${draftDir.name}: ${t.message ?: t.javaClass.simpleName}")
      false
    }
  }
}
