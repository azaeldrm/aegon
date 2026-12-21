package dev.aegoninfer.aegon

import android.content.Context
import android.content.pm.ApplicationInfo
import android.util.Log
import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Entry point for running on-device LLM inference with Aegon.
 *
 * Create an engine via [AegonEngine.create], load one or more models with [loadModel] (or
 * [AegonModel.load]), and call [close] when finished to release native resources.
 *
 * The Hexagon v75 DSP skeleton (`assets/dsp/libaegon_dsp_skel.so`) is extracted automatically
 * to `context.filesDir/aegon_dsp/` with size + SHA-256 freshness checking and configured in
 * `ADSP_LIBRARY_PATH` / `DSP_LIBRARY_PATH` during [create].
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
     * Loads a `.aegon` or `.gguf` model from [modelPath] onto this engine's configured backend.
     *
     * @param modelPath Filesystem path to the model file.
     * @throws AegonException if loading fails (e.g. [AegonStatus.ERR_IO], [AegonStatus.ERR_FORMAT],
     *   or [AegonStatus.ERR_BACKEND]).
     * @throws IllegalStateException if this engine has been closed.
     */
    public fun loadModel(modelPath: String): AegonModel = AegonModel.load(this, modelPath)

    /**
     * Loads a `.aegon` or `.gguf` model from [modelFile] onto this engine's configured backend.
     */
    public fun loadModel(modelFile: File): AegonModel = loadModel(modelFile.absolutePath)

    /**
     * Destroys the underlying `aegon_engine_t` handle. Safe to call multiple times.
     *
     * Close any [AegonModel] and [AegonSession] instances created from this engine first.
     */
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
         * Creates a new [AegonEngine], automatically extracting and configuring the bundled
         * Hexagon v75 DSP skeleton under `context.filesDir/aegon_dsp/`.
         *
         * **Packaging requirement:** Consumer apps should enable native library extraction by
         * adding `packaging { jniLibs { useLegacyPackaging = true } }` in their app
         * `build.gradle.kts` (which sets `android:extractNativeLibs="true"` in the merged
         * manifest). If the flag is not set, [create] logs a warning and continues without
         * throwing.
         *
         * @param context Any Android [Context] (the application context is retained only for path lookup).
         * @param options Engine configuration (defaults to [Backend.AUTO], automatic thread count).
         * @throws AegonException if `aegon_engine_create` fails.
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
            if (dspDir != null) {
                val searchPath = "${dspDir.absolutePath}${DspAssetExtractor.DSP_SEARCH_SUFFIX}"
                native.setEnv("ADSP_LIBRARY_PATH", searchPath, true)
                native.setEnv("DSP_LIBRARY_PATH", searchPath, true)
            }
            if (cacheDir != null) {
                val vkCacheFile = File(cacheDir, VK_CACHE_FILENAME)
                native.setEnv("AEGON_VK_CACHE_PATH", vkCacheFile.absolutePath, false)
            }

            val ptr = native.createEngine(
                backend = options.backend.nativeCode,
                numThreads = options.numThreads,
                dspLibDir = dspDir?.absolutePath,
            )
            return AegonEngine(enginePtr = ptr, options = options, native = native)
        }
    }
}
