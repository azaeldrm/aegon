package dev.aegon.chat.engine

import android.util.Log
import dev.aegon.chat.models.DrafterStorage
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.models.ModelPreset
import java.io.File

fun interface DraftModelAttacher {
  fun attach(sessionPtr: Long, draftDir: String): Int
}

object DraftModelAttachment {
  private const val TAG = "AegonDraftAttach"

  fun isVulkanOnlyDrafter(
    modelFile: File?,
    draftDir: File,
    catalog: List<ModelPreset> = ModelCatalog.presets,
  ): Boolean {
    if (modelFile != null && ModelCatalog.drafterSpecForFileName(modelFile.name, catalog)?.vulkanOnly == true) {
      return true
    }
    return DrafterStorage.isDsparkDir(draftDir)
  }

  fun resolveCompleteDir(
    modelFile: File?,
    backend: Backend? = null,
    catalog: List<ModelPreset> = ModelCatalog.presets,
  ): File? {
    val dir = modelFile?.let { DrafterStorage.resolveCompleteDrafterDir(it) } ?: return null
    if (backend != null && backend != Backend.VULKAN && isVulkanOnlyDrafter(modelFile, dir, catalog)) {
      return null
    }
    return dir
  }

  fun attachIfAvailable(
    sessionPtr: Long,
    modelFile: File?,
    speculative: Boolean,
    backend: Backend? = null,
    catalog: List<ModelPreset> = ModelCatalog.presets,
    attacher: DraftModelAttacher = DraftModelAttacher { ptr, dir ->
      AegonNative.nativeSetDraftModel(ptr, dir)
    },
    lastErrorProvider: () -> String? = {
      runCatching { AegonNative.nativeGetLastError() }.getOrNull()
    },
    warnLog: (String) -> Unit = { msg -> runCatching { Log.w(TAG, msg) } },
  ): Boolean {
    if (sessionPtr == 0L || !speculative) return false
    val draftDir = resolveCompleteDir(modelFile, backend, catalog) ?: return false
    if (isVulkanOnlyDrafter(modelFile, draftDir, catalog) && backend != Backend.VULKAN) {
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
