package dev.aegoninfer.aegon

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.io.FileOutputStream
import java.io.InputStream
import java.security.MessageDigest

internal object DspAssetExtractor {
    private const val TAG = "AegonDspExtractor"
    const val ASSET_PATH: String = "dsp/libaegon_dsp_skel.so"
    const val DSP_DIR_NAME: String = "aegon_dsp"
    const val SKEL_FILENAME: String = "libaegon_dsp_skel.so"
    const val META_FILENAME: String = ".libaegon_dsp_skel.sha256"
    const val V68_ASSET_PATH: String = "dsp/libaegon_dsp_skel_v68.so"
    const val V68_SKEL_FILENAME: String = "libaegon_dsp_skel_v68.so"
    const val V68_META_FILENAME: String = ".libaegon_dsp_skel_v68.sha256"
    private const val COPY_BUFFER_BYTES: Int = 16 * 1024

    private data class SkeletonAsset(
        val assetPath: String,
        val skelFilename: String,
        val metaFilename: String,
    )

    private val BUNDLED_SKELETONS = listOf(
        SkeletonAsset(ASSET_PATH, SKEL_FILENAME, META_FILENAME),
        SkeletonAsset(V68_ASSET_PATH, V68_SKEL_FILENAME, V68_META_FILENAME),
    )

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
        var foundAny = false
        for (spec in BUNDLED_SKELETONS) {
            val result = ensureExtracted(
                targetDir = targetDir,
                skelFilename = spec.skelFilename,
                metaFilename = spec.metaFilename,
                assetPath = spec.assetPath,
            ) {
                try {
                    appContext.assets.open(spec.assetPath)
                } catch (_: FileNotFoundException) {
                    null
                }
            }
            if (result == null) {
                runCatching {
                    Log.w(
                        TAG,
                        "Bundled Hexagon DSP skeleton '${spec.assetPath}' not found in assets; " +
                            "skipping extraction for ${spec.skelFilename}.",
                    )
                }
                continue
            }
            foundAny = true
            if (result.extracted) {
                runCatching {
                    Log.i(
                        TAG,
                        "Extracted ${spec.skelFilename} (${result.fingerprint.sizeBytes} bytes) " +
                            "to ${result.dspDir.absolutePath}",
                    )
                }
            }
        }
        return if (foundAny) targetDir else null
    }

    @Synchronized
    fun ensureExtracted(
        targetDir: File,
        skelFilename: String = SKEL_FILENAME,
        metaFilename: String = META_FILENAME,
        assetPath: String = ASSET_PATH,
        openAsset: () -> InputStream?,
    ): ExtractionResult? {
        val skelFile = File(targetDir, skelFilename)
        val metaFile = File(targetDir, metaFilename)

        if (skelFile.isFile && skelFile.length() > 0L) {
            val assetStream = openAsset() ?: return null
            val assetFp = assetStream.use { computeFingerprint(it) }
            if (assetFp.sizeBytes <= 0L) {
                throw IllegalStateException("Bundled DSP skeleton '$assetPath' is empty")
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

        val copyStream = openAsset() ?: return null
        if (!targetDir.exists() && !targetDir.mkdirs()) {
            copyStream.close()
            throw IllegalStateException("Failed to create DSP directory: ${targetDir.absolutePath}")
        }

        val tempFile = File(targetDir, "$skelFilename.tmp")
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
                throw IllegalStateException("Bundled DSP skeleton '$assetPath' is empty")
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
