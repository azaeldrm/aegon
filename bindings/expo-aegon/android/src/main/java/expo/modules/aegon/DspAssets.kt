package expo.modules.aegon

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.io.FileOutputStream
import java.io.InputStream
import java.security.MessageDigest

internal object DspAssets {
  private const val TAG = "ExpoAegonDsp"
  const val ASSET_PATH = "dsp/libaegon_dsp_skel.so"
  const val EXTRACT_DIR_NAME = "aegon_dsp"
  const val SKEL_FILENAME = "libaegon_dsp_skel.so"
  private const val META_FILENAME = ".dsp_skel.meta"
  const val V68_ASSET_PATH = "dsp/libaegon_dsp_skel_v68.so"
  const val V68_SKEL_FILENAME = "libaegon_dsp_skel_v68.so"
  private const val V68_META_FILENAME = ".dsp_skel_v68.meta"
  private const val BUFFER_SIZE = 16 * 1024

  private data class DigestInfo(
    val sizeBytes: Long,
    val sha256Hex: String
  )

  private data class SkeletonSpec(
    val assetPath: String,
    val skelFilename: String,
    val metaFilename: String
  )

  private val BUNDLED_SKELETONS = listOf(
    SkeletonSpec(ASSET_PATH, SKEL_FILENAME, META_FILENAME),
    SkeletonSpec(V68_ASSET_PATH, V68_SKEL_FILENAME, V68_META_FILENAME)
  )

  @Synchronized
  fun ensureExtracted(context: Context): String? {
    val dspDir = File(context.filesDir, EXTRACT_DIR_NAME)
    var extractedAny = false
    for (spec in BUNDLED_SKELETONS) {
      if (extractOne(context, dspDir, spec)) {
        extractedAny = true
      }
    }
    return if (extractedAny) dspDir.absolutePath else null
  }

  private fun extractOne(context: Context, dspDir: File, spec: SkeletonSpec): Boolean {
    val assetDigest = try {
      context.assets.open(spec.assetPath).use { stream ->
        hashStream(stream)
      }
    } catch (_: FileNotFoundException) {
      Log.w(
        TAG,
        "Bundled Hexagon DSP skeleton '${spec.assetPath}' not found in assets; " +
          "skipping extraction for ${spec.skelFilename}."
      )
      return false
    }

    if (assetDigest.sizeBytes <= 0L) {
      throw IllegalStateException("Bundled DSP skeleton '${spec.assetPath}' is empty")
    }

    val skelFile = File(dspDir, spec.skelFilename)
    val metaFile = File(dspDir, spec.metaFilename)
    val expectedMeta = "${assetDigest.sizeBytes}:${assetDigest.sha256Hex}"

    if (skelFile.isFile && skelFile.length() == assetDigest.sizeBytes) {
      val onDiskDigest = runCatching {
        FileInputStream(skelFile).use { stream -> hashStream(stream) }
      }.getOrNull()

      if (onDiskDigest != null &&
        onDiskDigest.sizeBytes == assetDigest.sizeBytes &&
        onDiskDigest.sha256Hex == assetDigest.sha256Hex
      ) {
        if (runCatching { metaFile.readText().trim() }.getOrNull() != expectedMeta) {
          runCatching { metaFile.writeText(expectedMeta) }
        }
        skelFile.setReadable(true, false)
        return true
      }
    }

    if (!dspDir.exists() && !dspDir.mkdirs()) {
      throw IllegalStateException("Failed to create DSP extraction directory: ${dspDir.absolutePath}")
    }

    val tempFile = File(dspDir, "${spec.skelFilename}.tmp")
    val writtenDigest = context.assets.open(spec.assetPath).use { input ->
      FileOutputStream(tempFile).use { output ->
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(BUFFER_SIZE)
        var total = 0L
        while (true) {
          val read = input.read(buffer)
          if (read <= 0) break
          output.write(buffer, 0, read)
          digest.update(buffer, 0, read)
          total += read
        }
        output.fd.sync()
        DigestInfo(total, toHex(digest.digest()))
      }
    }

    if (writtenDigest.sizeBytes != assetDigest.sizeBytes ||
      writtenDigest.sha256Hex != assetDigest.sha256Hex
    ) {
      tempFile.delete()
      throw IllegalStateException(
        "DSP skeleton extraction digest mismatch for '${spec.assetPath}' " +
          "(expected $expectedMeta, got ${writtenDigest.sizeBytes}:${writtenDigest.sha256Hex})"
      )
    }

    if (skelFile.exists() && !skelFile.delete()) {
      Log.w(TAG, "Failed to remove stale DSP skeleton before replace: ${skelFile.absolutePath}")
    }
    if (!tempFile.renameTo(skelFile)) {
      tempFile.delete()
      throw IllegalStateException("Failed to move DSP skeleton into place: ${skelFile.absolutePath}")
    }

    skelFile.setReadable(true, false)
    metaFile.writeText(expectedMeta)

    Log.i(
      TAG,
      "Extracted ${spec.skelFilename} (${writtenDigest.sizeBytes} bytes, sha256=${writtenDigest.sha256Hex.take(12)}...) to ${dspDir.absolutePath}"
    )
    return true
  }

  private fun hashStream(input: InputStream): DigestInfo {
    val digest = MessageDigest.getInstance("SHA-256")
    val buffer = ByteArray(BUFFER_SIZE)
    var total = 0L
    while (true) {
      val read = input.read(buffer)
      if (read <= 0) break
      digest.update(buffer, 0, read)
      total += read
    }
    return DigestInfo(total, toHex(digest.digest()))
  }

  private fun toHex(bytes: ByteArray): String {
    val chars = CharArray(bytes.size * 2)
    val hex = "0123456789abcdef"
    for (i in bytes.indices) {
      val v = bytes[i].toInt() and 0xFF
      chars[i * 2] = hex[v ushr 4]
      chars[i * 2 + 1] = hex[v and 0x0F]
    }
    return String(chars)
  }
}
