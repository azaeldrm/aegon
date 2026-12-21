package dev.aegon.chat.engine

import android.util.Log
import dev.aegon.chat.models.DrafterStorage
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
 * Non-OK native status codes and any thrown exceptions are logged as warnings and ignored so
 * inference always continues cleanly without a drafter.
 */
object DraftModelAttachment {
  private const val TAG = "AegonDraftAttach"

  fun resolveCompleteDir(modelFile: File?): File? =
    modelFile?.let { DrafterStorage.resolveCompleteDrafterDir(it) }

  /**
   * Attempts to attach the complete draft directory for [modelFile] to [sessionPtr] when
   * [speculative] is true. Returns `true` iff attach was invoked and returned [AegonNative.STATUS_OK].
   */
  fun attachIfAvailable(
    sessionPtr: Long,
    modelFile: File?,
    speculative: Boolean,
    attacher: DraftModelAttacher = DraftModelAttacher { ptr, dir ->
      AegonNative.nativeSetDraftModel(ptr, dir)
    },
    lastErrorProvider: () -> String? = {
      runCatching { AegonNative.nativeGetLastError() }.getOrNull()
    },
    warnLog: (String) -> Unit = { msg -> runCatching { Log.w(TAG, msg) } },
  ): Boolean {
    if (sessionPtr == 0L || !speculative) return false
    val draftDir = resolveCompleteDir(modelFile) ?: return false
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
