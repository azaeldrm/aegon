package dev.aegon.chat.engine

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.util.Log
import java.io.File
import java.io.FileNotFoundException
import java.io.FileOutputStream

object DspAssets {
    private const val TAG = "AegonDspAssets"
    const val ASSET_PATH = "dsp/libaegon_dsp_skel.so"
    const val DSP_DIR_NAME = "dsp"
    const val SKEL_FILENAME = "libaegon_dsp_skel.so"
    private const val META_FILENAME = ".dsp_skel.meta"

    @Synchronized
    fun extract(context: Context): File {
        val dspDir = File(context.filesDir, DSP_DIR_NAME)
        val skelFile = File(dspDir, SKEL_FILENAME)
        val metaFile = File(dspDir, META_FILENAME)

        val appVersionStamp = getAppVersionStamp(context)
        val expectedAssetSize = probeAssetLength(context, ASSET_PATH)

        if (skelFile.isFile && skelFile.length() > 0L && metaFile.isFile) {
            val recordedMeta = runCatching { metaFile.readText().trim() }.getOrNull()
            val actualSize = skelFile.length()
            val expectedMeta = "$appVersionStamp:$actualSize"
            val sizeMatchesAsset = expectedAssetSize < 0L || expectedAssetSize == actualSize

            if (recordedMeta == expectedMeta && sizeMatchesAsset) {
                return dspDir
            }
        }

        val assetStream = try {
            context.assets.open(ASSET_PATH)
        } catch (_: FileNotFoundException) {
            Log.w(
                TAG,
                "Bundled Hexagon DSP skeleton '$ASSET_PATH' not found in assets; " +
                    "Hexagon NPU and Hybrid backends will be unavailable (Vulkan/CPU fallback remains available).",
            )
            if (!dspDir.exists()) {
                dspDir.mkdirs()
            }
            return dspDir
        }

        if (!dspDir.exists() && !dspDir.mkdirs()) {
            assetStream.close()
            throw IllegalStateException("Failed to create DSP directory: ${dspDir.absolutePath}")
        }

        val tempFile = File(dspDir, "$SKEL_FILENAME.tmp")
        var bytesWritten = 0L

        assetStream.use { input ->
            FileOutputStream(tempFile).use { output ->
                val buffer = ByteArray(16 * 1024)
                while (true) {
                    val read = input.read(buffer)
                    if (read <= 0) break
                    output.write(buffer, 0, read)
                    bytesWritten += read
                }
                output.fd.sync()
            }
        }

        if (bytesWritten <= 0L) {
            tempFile.delete()
            throw IllegalStateException("Extracted DSP skeleton '$ASSET_PATH' was empty")
        }

        if (skelFile.exists() && !skelFile.delete()) {
            Log.w(TAG, "Failed to delete stale DSP skeleton before replace: ${skelFile.absolutePath}")
        }
        if (!tempFile.renameTo(skelFile)) {
            tempFile.delete()
            throw IllegalStateException("Failed to move DSP skeleton into place: ${skelFile.absolutePath}")
        }

        skelFile.setReadable(true, false)
        metaFile.writeText("$appVersionStamp:$bytesWritten")

        Log.i(TAG, "Extracted $SKEL_FILENAME ($bytesWritten bytes) to ${dspDir.absolutePath}")
        return dspDir
    }

    fun skeletonFile(context: Context): File = File(File(context.filesDir, DSP_DIR_NAME), SKEL_FILENAME)

    fun isRequiredFor(backend: Backend): Boolean = backend.requiresDspSkeleton

    private fun probeAssetLength(context: Context, assetPath: String): Long {
        return try {
            context.assets.openFd(assetPath).use { afd -> afd.length }
        } catch (_: Throwable) {
            -1L
        }
    }

    private fun getAppVersionStamp(context: Context): String {
        return try {
            val pm = context.packageManager
            val pkgInfo = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                pm.getPackageInfo(context.packageName, PackageManager.PackageInfoFlags.of(0))
            } else {
                @Suppress("DEPRECATION")
                pm.getPackageInfo(context.packageName, 0)
            }
            "${pkgInfo.longVersionCode}:${pkgInfo.lastUpdateTime}"
        } catch (_: Throwable) {
            "unknown:0"
        }
    }
}
