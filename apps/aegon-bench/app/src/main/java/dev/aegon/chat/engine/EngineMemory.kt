package dev.aegon.chat.engine

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

class LowMemoryLoadException(
  val minimumContextLen: Int,
  val rawError: String,
  cause: Throwable? = null,
) : RuntimeException(rawError, cause)

object EngineMemoryGuard {
  private const val PINNED_MEMORY_MARKER = "pinned memory"
  private const val MOE_HEADROOM_MARKER = "insufficient pinned headroom for MoE expert cache"

  fun isMemoryGuardError(t: Throwable): Boolean =
    generateSequence(t) { it.cause }.any { cur ->
      cur is LowMemoryLoadException ||
        cur.message.orEmpty().contains(PINNED_MEMORY_MARKER, ignoreCase = true) ||
        cur.message.orEmpty().contains(MOE_HEADROOM_MARKER, ignoreCase = true) ||
        (cur is AegonNativeException && cur.statusCode == AegonNative.STATUS_ERR_OUT_OF_MEMORY)
    }
}

class EngineReloadSignal {
  private val _pendingPath = MutableStateFlow<String?>(null)
  val pendingPath: StateFlow<String?> = _pendingPath.asStateFlow()

  fun request(modelPath: String) {
    _pendingPath.value = modelPath
  }

  fun isPendingFor(modelPath: String): Boolean = _pendingPath.value == modelPath

  fun consumeIfMatching(modelPath: String): Boolean {
    while (true) {
      val current = _pendingPath.value
      if (current != modelPath) return false
      if (_pendingPath.compareAndSet(current, null)) return true
    }
  }

  fun clearIfMatching(modelPath: String) {
    _pendingPath.compareAndSet(modelPath, null)
  }

  fun clear() {
    _pendingPath.value = null
  }
}

data class ModelContextLimitInfo(
  val limit: Int?,
  val backend: Backend,
)

fun safeNativeModelMaxContext(route: Int, modelPath: String): Int {
  if (!AegonNativeLoadState.isLoaded) return 0
  return runCatching { AegonNative.nativeModelMaxContext(route, modelPath) }.getOrDefault(0)
}

fun queryModelContextLimit(
  modelPath: String,
  backend: Backend,
  query: (Int, String) -> Int = ::safeNativeModelMaxContext,
): ModelContextLimitInfo {
  if (backend == Backend.AUTO) {
    val npuLimit = query(Backend.HEXAGON.nativeCode, modelPath)
    if (npuLimit > 0) return ModelContextLimitInfo(npuLimit, Backend.HEXAGON)
    val gpuLimit = query(Backend.VULKAN.nativeCode, modelPath)
    if (gpuLimit > 0) return ModelContextLimitInfo(gpuLimit, Backend.VULKAN)
    return ModelContextLimitInfo(null, Backend.AUTO)
  }
  val limit = query(backend.nativeCode, modelPath).takeIf { it > 0 }
  return ModelContextLimitInfo(limit, backend)
}
