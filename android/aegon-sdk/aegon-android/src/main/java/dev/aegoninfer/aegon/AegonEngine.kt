package dev.aegoninfer.aegon

import android.app.ActivityManager
import android.content.Context
import android.content.pm.ApplicationInfo
import android.util.Log
import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Entry point for on-device LLM inference. Create via [AegonEngine.create], load models with
 * [loadModel], and call [close] when finished.
 */
public class AegonEngine internal constructor(
    enginePtr: Long,
    /** Immutable options used to construct this engine. */
    public val options: AegonEngineOptions,
    internal val native: AegonNativeBridge,
) : Closeable {
    private val handle = AtomicLong(enginePtr)

    /** Returns `true` after [close] has been called. */
    public val isClosed: Boolean
        get() = handle.get() == 0L

    internal fun requireHandle(): Long {
        val ptr = handle.get()
        check(ptr != 0L) { "AegonEngine is closed" }
        return ptr
    }

    /**
     * Loads a `.aegon` or `.gguf` model from [modelPath].
     * @throws AegonException on I/O, format, or backend errors, or [IllegalStateException] if closed.
     */
    public fun loadModel(modelPath: String): AegonModel = AegonModel.load(this, modelPath)

    /** Loads a `.aegon` or `.gguf` model from [modelFile]. */
    public fun loadModel(modelFile: File): AegonModel = loadModel(modelFile.absolutePath)

    /**
     * Queries the maximum loadable context length in tokens for [modelPath] without loading weights.
     * Returns `0` when the active backend reports no known limit.
     * @throws AegonException on I/O or backend errors, or [IllegalStateException] if closed.
     */
    public fun modelMaxContext(modelPath: String): Int {
        require(modelPath.isNotBlank()) { "Model path must not be blank" }
        return native.modelMaxContext(requireHandle(), modelPath)
    }

    /** Queries the maximum loadable context length in tokens for [modelFile] without loading weights. */
    public fun modelMaxContext(modelFile: File): Int = modelMaxContext(modelFile.absolutePath)

    /**
     * Sets active MoE experts per token for subsequently loaded models (`0` uses the default).
     * Ignored by dense models and models already loaded.
     * @throws IllegalArgumentException if [topK] is negative, [AegonException] on error, or [IllegalStateException] if closed.
     */
    public fun setMoeTopK(topK: Int) {
        require(topK >= 0) { "topK must be >= 0, got $topK" }
        native.setMoeTopK(requireHandle(), topK)
    }

    /** Destroys the engine; idempotent. Close associated [AegonModel] and [AegonSession] instances first. */
    override fun close() {
        val ptr = handle.getAndSet(0L)
        if (ptr != 0L) {
            native.destroyEngine(ptr)
        }
    }

    public companion object {
        private const val TAG: String = "AegonEngine"
        private const val VK_CACHE_FILENAME: String = "aegon_vk_pipeline_cache.bin"
        internal const val EXTRACT_NATIVE_LIBS_WARNING: String =
            "android:extractNativeLibs is not enabled on this app; add " +
                "'packaging { jniLibs { useLegacyPackaging = true } }' to your app build.gradle.kts."

        /**
         * Creates an [AegonEngine], extracting bundled Hexagon DSP assets automatically if present.
         * @throws AegonException if engine initialization fails.
         */
        @JvmStatic
        @JvmOverloads
        public fun create(
            context: Context,
            options: AegonEngineOptions = AegonEngineOptions(),
        ): AegonEngine {
            val appContext = context.applicationContext ?: context
            val appFlags = runCatching { appContext.applicationInfo.flags }.getOrDefault(0)
            warnIfExtractNativeLibsDisabled(appFlags) { msg ->
                runCatching { Log.w(TAG, msg) }
            }
            val dspDir = DspAssetExtractor.extract(appContext)
            return createInternal(
                options = options,
                dspDir = dspDir,
                cacheDir = appContext.cacheDir,
                native = JniAegonNativeBridge,
            )
        }

        /** Returns `true` when this device reports arm64-v8a support and a Hexagon v75 SoC (`SM8650*`). */
        @JvmStatic
        public fun isHexagonAvailable(): Boolean = HexagonSupport.isHexagonAvailable()

        /**
         * Returns the strongest published model that comfortably fits the device RAM and backend.
         * Uses `ActivityManager.MemoryInfo.totalMem` and [isHexagonAvailable].
         */
        @JvmStatic
        public fun recommendedModel(context: Context): AegonModelSpec {
            val appContext = context.applicationContext ?: context
            val memoryInfo = ActivityManager.MemoryInfo()
            appContext.getSystemService(ActivityManager::class.java)?.getMemoryInfo(memoryInfo)
            return AegonCatalog.recommendedModel(
                totalRamBytes = memoryInfo.totalMem,
                hasHexagon = isHexagonAvailable(),
            )
        }

        /**
         * Reclaims memory across active sessions according to [level] and returns bytes released.
         * Thread-safe; safe to call from the main thread during inference.
         */
        @JvmStatic
        public fun trimMemory(level: AegonTrimLevel): Long =
            trimMemoryInternal(level = level, native = JniAegonNativeBridge)

        internal fun trimMemoryInternal(
            level: AegonTrimLevel,
            native: AegonNativeBridge,
        ): Long = native.trimMemory(level.nativeCode)

        internal fun isExtractNativeLibsEnabled(applicationInfoFlags: Int): Boolean =
            (applicationInfoFlags and ApplicationInfo.FLAG_EXTRACT_NATIVE_LIBS) != 0

        internal fun warnIfExtractNativeLibsDisabled(
            applicationInfoFlags: Int,
            warnLog: (String) -> Unit,
        ) {
            if (!isExtractNativeLibsEnabled(applicationInfoFlags)) {
                warnLog(EXTRACT_NATIVE_LIBS_WARNING)
            }
        }

        internal fun createInternal(
            options: AegonEngineOptions,
            dspDir: File?,
            cacheDir: File?,
            native: AegonNativeBridge,
        ): AegonEngine {
            val resolvedVkCachePath = options.vkCachePath?.takeIf { it.isNotBlank() }
                ?: cacheDir?.let { File(it, VK_CACHE_FILENAME).absolutePath }

            val ptr = native.createEngine(
                backend = options.backend.nativeCode,
                numThreads = options.numThreads,
                dspLibDir = dspDir?.absolutePath,
                vkCachePath = resolvedVkCachePath,
                maxContextLen = options.maxContextLen,
                speculativeMode = options.speculativeMode.nativeCode,
            )
            return AegonEngine(enginePtr = ptr, options = options, native = native)
        }
    }
}
