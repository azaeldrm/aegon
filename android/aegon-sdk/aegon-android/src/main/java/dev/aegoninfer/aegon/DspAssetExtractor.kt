package dev.aegoninfer.aegon

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.io.FileOutputStream
import java.io.InputStream
import java.security.MessageDigest

/**
 * Extracts the bundled Hexagon v75 ELF32 skeleton (`assets/dsp/libaegon_dsp_skel.so`)
 * into `context.filesDir/aegon_dsp/` using a size + SHA-256 freshness check.
 *
 * Android PackageManager rejects ELF32 binaries inside `jniLibs/arm64-v8a/`, so the DSP
 * skeleton is packaged under `assets/dsp/` and extracted automatically by [AegonEngine.create].
 */
internal object DspAssetExtractor {
    private const val TAG = "AegonDspExtractor"
    const val ASSET_PATH: String = "dsp/libaegon_dsp_skel.so"
    const val DSP_DIR_NAME: String = "aegon_dsp"
    const val SKEL_FILENAME: String = "libaegon_dsp_skel.so"
    const val META_FILENAME: String = ".libaegon_dsp_skel.sha256"
    const val DSP_SEARCH_SUFFIX: String = ";/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
    private const val COPY_BUFFER_BYTES: Int = 16 * 1024

    internal data class Fingerprint(
        val sizeBytes: Long,
        val sha256Hex: String,
    ) {
        fun toMetaLine(): String = "$sizeBytes:$sha256Hex"
    }

    internal data class ExtractionResult(
        val dspDir: File,
        val skeletonFile: File,
        val extracted: Boolean,
        val fingerprint: Fingerprint,
    )

    @Synchronized
    fun extract(context: Context): File? {
        val appContext = context.applicationContext ?: context
        val targetDir = File(appContext.filesDir, DSP_DIR_NAME)
        val result = ensureExtracted(targetDir) {
            try {
                appContext.assets.open(ASSET_PATH)
            } catch (_: FileNotFoundException) {
                null
            }
        }
        if (result == null) {
            runCatching {
                Log.w(
                    TAG,
                    "Bundled Hexagon DSP skeleton '$ASSET_PATH' not found in assets; " +
                        "Hexagon NPU and Hybrid backends will be unavailable.",
                )
            }
            return null
        }
        if (result.extracted) {
            runCatching {
                Log.i(
                    TAG,
                    "Extracted $SKEL_FILENAME (${result.fingerprint.sizeBytes} bytes) " +
                        "to ${result.dspDir.absolutePath}",
                )
            }
        }
        return result.dspDir
    }

    /**
     * Pure-JVM extraction and freshness check.
     *
     * Re-extracts whenever [targetDir]/[SKEL_FILENAME] is missing, empty, or differs in byte
     * size or SHA-256 digest from the stream returned by [openAsset]. Returns `null` if
     * [openAsset] returns `null` (asset not bundled).
     */
    @Synchronized
    fun ensureExtracted(
        targetDir: File,
        openAsset: () -> InputStream?,
    ): ExtractionResult? {
        val skelFile = File(targetDir, SKEL_FILENAME)
        val metaFile = File(targetDir, META_FILENAME)

        // Fast freshness check when a previously extracted file exists on disk.
        if (skelFile.isFile && skelFile.length() > 0L) {
            val assetStream = openAsset() ?: return null
            val assetFp = assetStream.use { computeFingerprint(it) }
            if (assetFp.sizeBytes <= 0L) {
                throw IllegalStateException("Bundled DSP skeleton '$ASSET_PATH' is empty")
            }

            if (isFileFresh(skelFile, assetFp)) {
                skelFile.setReadable(true, false)
                writeMetaIfStale(metaFile, assetFp)
                return ExtractionResult(
                    dspDir = targetDir,
                    skeletonFile = skelFile,
                    extracted = false,
                    fingerprint = assetFp,
                )
            }
        }

        // Extract atomically via temp file + fsync + rename.
        val copyStream = openAsset() ?: return null
        if (!targetDir.exists() && !targetDir.mkdirs()) {
            copyStream.close()
            throw IllegalStateException("Failed to create DSP directory: ${targetDir.absolutePath}")
        }

        val tempFile = File(targetDir, "$SKEL_FILENAME.tmp")
        val digest = MessageDigest.getInstance("SHA-256")
        var bytesWritten = 0L

        try {
            copyStream.use { input ->
                FileOutputStream(tempFile).use { output ->
                    val buffer = ByteArray(COPY_BUFFER_BYTES)
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                        digest.update(buffer, 0, read)
                        bytesWritten += read
                    }
                    output.fd.sync()
                }
            }

            if (bytesWritten <= 0L) {
                throw IllegalStateException("Bundled DSP skeleton '$ASSET_PATH' is empty")
            }

            if (skelFile.exists() && !skelFile.delete()) {
                throw IllegalStateException(
                    "Failed to delete stale DSP skeleton before replace: ${skelFile.absolutePath}",
                )
            }
            if (!tempFile.renameTo(skelFile)) {
                throw IllegalStateException(
                    "Failed to move DSP skeleton into place: ${skelFile.absolutePath}",
                )
            }
        } catch (t: Throwable) {
            tempFile.delete()
            throw t
        }

        // World-readable so cdsprpcd / FastRPC can open the skeleton from app-private filesDir.
        skelFile.setReadable(true, false)

        val fp = Fingerprint(
            sizeBytes = bytesWritten,
            sha256Hex = toHex(digest.digest()),
        )
        writeMetaIfStale(metaFile, fp)

        return ExtractionResult(
            dspDir = targetDir,
            skeletonFile = skelFile,
            extracted = true,
            fingerprint = fp,
        )
    }

    internal fun isFileFresh(skelFile: File, expected: Fingerprint): Boolean {
        if (!skelFile.isFile || skelFile.length() != expected.sizeBytes || expected.sizeBytes <= 0L) {
            return false
        }
        val actual = FileInputStream(skelFile).use { computeFingerprint(it) }
        return actual == expected
    }

    internal fun computeFingerprint(stream: InputStream): Fingerprint {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(COPY_BUFFER_BYTES)
        var total = 0L
        while (true) {
            val read = stream.read(buffer)
            if (read <= 0) break
            digest.update(buffer, 0, read)
            total += read
        }
        return Fingerprint(sizeBytes = total, sha256Hex = toHex(digest.digest()))
    }

    private fun writeMetaIfStale(metaFile: File, fp: Fingerprint) {
        val expected = fp.toMetaLine()
        val existing = runCatching {
            if (metaFile.isFile) metaFile.readText().trim() else null
        }.getOrNull()
        if (existing != expected) {
            runCatching { metaFile.writeText(expected) }
        }
    }

    private fun toHex(bytes: ByteArray): String {
        val chars = CharArray(bytes.size * 2)
        val digits = "0123456789abcdef"
        for (i in bytes.indices) {
            val v = bytes[i].toInt() and 0xFF
            chars[i * 2] = digits[v ushr 4]
            chars[i * 2 + 1] = digits[v and 0x0F]
        }
        return String(chars)
    }
}
