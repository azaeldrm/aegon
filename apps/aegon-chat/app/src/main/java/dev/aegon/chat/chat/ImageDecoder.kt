package dev.aegon.chat.chat

import android.content.ContentResolver
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import dev.aegon.chat.engine.ImagePixels
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import kotlin.math.max
import kotlin.math.roundToInt

class ImageDecodeException(message: String) : Exception(message)

fun interface ImagePixelLoader {
  suspend fun load(attachment: ChatImageAttachment, maxTokens: Int): ImagePixels
}

/**
 * Decodes user-selected or camera-captured photos off the main thread:
 * bounds-first subsampling, EXIF uprighting, scaling to at most [MAX_LONG_SIDE] px,
 * alpha compositing over white, RGB extraction, and cached JPEG storage.
 */
object ImageDecoder {
  const val MAX_LONG_SIDE = 1536
  const val JPEG_QUALITY = 92
  const val CACHE_SUBDIR = "chat_images"
  const val CAMERA_SUBDIR = "camera_captures"
  const val CAMERA_CAPTURE_MAX_AGE_MS = 24L * 60L * 60L * 1000L

  fun imagesCacheDir(context: Context): File =
    File(context.cacheDir, CACHE_SUBDIR).apply { mkdirs() }

  fun cameraCapturesDir(context: Context): File =
    File(context.cacheDir, CAMERA_SUBDIR).apply { mkdirs() }

  fun createCameraCaptureFile(context: Context): File =
    File(cameraCapturesDir(context), "capture_${UUID.randomUUID()}.jpg")

  /** Largest power-of-two sample size that keeps the long side at or above [maxLongSide]. */
  fun calculateInSampleSize(width: Int, height: Int, maxLongSide: Int = MAX_LONG_SIDE): Int {
    if (width <= 0 || height <= 0 || maxLongSide <= 0) return 1
    var sample = 1
    val longSide = max(width, height)
    while (longSide / (sample * 2) >= maxLongSide) {
      sample *= 2
    }
    return sample
  }

  /** Proportions scaled so the longer side is at most [maxLongSide]. */
  fun scaledDimensions(width: Int, height: Int, maxLongSide: Int = MAX_LONG_SIDE): Pair<Int, Int> {
    if (width <= 0 || height <= 0) return 1 to 1
    val longSide = max(width, height)
    if (longSide <= maxLongSide) return width to height
    val scale = maxLongSide.toDouble() / longSide.toDouble()
    val w = (width * scale).roundToInt().coerceIn(1, maxLongSide)
    val h = (height * scale).roundToInt().coerceIn(1, maxLongSide)
    return w to h
  }

  /** Converts packed ARGB_8888 pixels to tightly packed RGB bytes, blending transparency over white. */
  fun argbPixelsToRgb(pixels: IntArray): ByteArray {
    val rgb = ByteArray(pixels.size * 3)
    var out = 0
    for (px in pixels) {
      val a = (px ushr 24) and 0xFF
      val r = (px ushr 16) and 0xFF
      val g = (px ushr 8) and 0xFF
      val b = px and 0xFF
      if (a == 255) {
        rgb[out] = r.toByte()
        rgb[out + 1] = g.toByte()
        rgb[out + 2] = b.toByte()
      } else {
        val inv = 255 - a
        rgb[out] = ((r * a + 255 * inv + 127) / 255).toByte()
        rgb[out + 1] = ((g * a + 255 * inv + 127) / 255).toByte()
        rgb[out + 2] = ((b * a + 255 * inv + 127) / 255).toByte()
      }
      out += 3
    }
    return rgb
  }

  fun bitmapToRgb(bitmap: Bitmap): ByteArray {
    val w = bitmap.width
    val h = bitmap.height
    val pixels = IntArray(w * h)
    bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
    return argbPixelsToRgb(pixels)
  }

  /**
   * Decodes [uri], fixes EXIF orientation, scales to at most [MAX_LONG_SIDE], composites
   * transparent pixels over white, and saves a JPEG copy in [cacheDir].
   */
  suspend fun importFromUri(
    contentResolver: ContentResolver,
    uri: Uri,
    cacheDir: File,
  ): ChatImageAttachment = withContext(Dispatchers.IO) {
    val orientation = readExifOrientation(contentResolver, uri)

    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    openUriStream(contentResolver, uri).use { stream ->
      BitmapFactory.decodeStream(stream, null, bounds)
    }
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
      throw ImageDecodeException("Couldn't read that image. Try another photo.")
    }

    val decodeOpts = BitmapFactory.Options().apply {
      inSampleSize = calculateInSampleSize(bounds.outWidth, bounds.outHeight, MAX_LONG_SIDE)
      inPreferredConfig = Bitmap.Config.ARGB_8888
    }
    var bitmap = openUriStream(contentResolver, uri).use { stream ->
      BitmapFactory.decodeStream(stream, null, decodeOpts)
    } ?: throw ImageDecodeException("Couldn't open that image. Try another photo.")

    try {
      bitmap = applyExifOrientation(bitmap, orientation)
      bitmap = scaleIfNeeded(bitmap, MAX_LONG_SIDE)
      bitmap = compositeOverWhiteIfAlpha(bitmap)

      cacheDir.mkdirs()
      val id = UUID.randomUUID().toString()
      val outFile = File(cacheDir, "img_$id.jpg")
      val tmpFile = File(cacheDir, "img_$id.jpg.tmp")
      val ok = try {
        FileOutputStream(tmpFile).use { out ->
          bitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)
        }
      } catch (_: Throwable) {
        tmpFile.delete()
        false
      }
      if (!ok || !tmpFile.renameTo(outFile)) {
        tmpFile.delete()
        throw ImageDecodeException("Couldn't save that image. Check free storage and try again.")
      }
      ChatImageAttachment(
        id = id,
        filePath = outFile.absolutePath,
        width = bitmap.width,
        height = bitmap.height,
      )
    } finally {
      bitmap.recycle()
    }
  }

  /** Decodes a cached image file into tightly packed RGB bytes for multimodal inference. */
  suspend fun decodeFileToRgb(
    file: File,
    maxTokens: Int = 0,
  ): ImagePixels = withContext(Dispatchers.IO) {
    if (!file.isFile) {
      throw ImageDecodeException("An attached image is no longer available.")
    }
    val orientation = runCatching {
      ExifInterface(file.absolutePath).getAttributeInt(
        ExifInterface.TAG_ORIENTATION,
        ExifInterface.ORIENTATION_NORMAL,
      )
    }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(file.absolutePath, bounds)
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
      throw ImageDecodeException("Couldn't read an attached image.")
    }

    val decodeOpts = BitmapFactory.Options().apply {
      inSampleSize = calculateInSampleSize(bounds.outWidth, bounds.outHeight, MAX_LONG_SIDE)
      inPreferredConfig = Bitmap.Config.ARGB_8888
    }
    var bitmap = BitmapFactory.decodeFile(file.absolutePath, decodeOpts)
      ?: throw ImageDecodeException("Couldn't open an attached image.")

    try {
      bitmap = applyExifOrientation(bitmap, orientation)
      bitmap = scaleIfNeeded(bitmap, MAX_LONG_SIDE)
      val rgb = bitmapToRgb(bitmap)
      ImagePixels(
        rgb = rgb,
        width = bitmap.width,
        height = bitmap.height,
        maxTokens = maxTokens.coerceAtLeast(0),
      )
    } finally {
      bitmap.recycle()
    }
  }

  /** Decodes a downsampled bitmap for composer or bubble thumbnails. */
  fun decodeThumbnail(file: File, maxSidePx: Int = 384): Bitmap? {
    if (!file.isFile) return null
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(file.absolutePath, bounds)
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
    val opts = BitmapFactory.Options().apply {
      inSampleSize = calculateInSampleSize(bounds.outWidth, bounds.outHeight, maxSidePx)
      inPreferredConfig = Bitmap.Config.ARGB_8888
    }
    return BitmapFactory.decodeFile(file.absolutePath, opts)
  }

  fun deleteAttachmentFiles(attachments: Collection<ChatImageAttachment>) {
    for (att in attachments) {
      runCatching { File(att.filePath).delete() }
    }
  }

  fun clearCacheDir(cacheDir: File, keepPaths: Set<String> = emptySet()) {
    val files = cacheDir.listFiles() ?: return
    for (f in files) {
      if (f.isFile && f.absolutePath !in keepPaths) {
        runCatching { f.delete() }
      }
    }
  }

  /**
   * Removes leftover cached photos from earlier app runs without touching attachments created in
   * the current process or recent camera captures that may still be awaiting their activity result.
   */
  fun cleanupStaleCaches(
    chatImagesDir: File,
    cameraCapturesDir: File,
    processStartMs: Long,
    nowMs: Long = System.currentTimeMillis(),
    captureMaxAgeMs: Long = CAMERA_CAPTURE_MAX_AGE_MS,
    keepPaths: Set<String> = emptySet(),
  ) {
    deleteFilesOlderThan(chatImagesDir, cutoffMs = processStartMs, keepPaths = keepPaths)
    val captureCutoff = (nowMs - captureMaxAgeMs).coerceAtLeast(0L)
    deleteFilesOlderThan(cameraCapturesDir, cutoffMs = captureCutoff, keepPaths = keepPaths)
  }

  private fun deleteFilesOlderThan(dir: File, cutoffMs: Long, keepPaths: Set<String>) {
    if (!dir.isDirectory) return
    val files = dir.listFiles() ?: return
    for (f in files) {
      if (f.isFile && f.absolutePath !in keepPaths && f.lastModified() < cutoffMs) {
        runCatching { f.delete() }
      }
    }
  }

  fun defaultPixelLoader(): ImagePixelLoader = ImagePixelLoader { attachment, maxTokens ->
    decodeFileToRgb(File(attachment.filePath), maxTokens = maxTokens)
  }

  private fun openUriStream(contentResolver: ContentResolver, uri: Uri) =
    try {
      contentResolver.openInputStream(uri)
        ?: throw ImageDecodeException("Couldn't open that image. Try another photo.")
    } catch (e: ImageDecodeException) {
      throw e
    } catch (_: Throwable) {
      throw ImageDecodeException("Couldn't open that image. Try another photo.")
    }

  private fun readExifOrientation(contentResolver: ContentResolver, uri: Uri): Int =
    runCatching {
      contentResolver.openInputStream(uri)?.use { stream ->
        ExifInterface(stream).getAttributeInt(
          ExifInterface.TAG_ORIENTATION,
          ExifInterface.ORIENTATION_NORMAL,
        )
      } ?: ExifInterface.ORIENTATION_NORMAL
    }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

  internal fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
    val matrix = Matrix()
    when (orientation) {
      ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
      ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
      ExifInterface.ORIENTATION_FLIP_VERTICAL -> {
        matrix.setRotate(180f)
        matrix.postScale(-1f, 1f)
      }
      ExifInterface.ORIENTATION_TRANSPOSE -> {
        matrix.setRotate(90f)
        matrix.postScale(-1f, 1f)
      }
      ExifInterface.ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
      ExifInterface.ORIENTATION_TRANSVERSE -> {
        matrix.setRotate(-90f)
        matrix.postScale(-1f, 1f)
      }
      ExifInterface.ORIENTATION_ROTATE_270 -> matrix.setRotate(-90f)
      else -> return bitmap
    }
    val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    if (rotated !== bitmap) {
      bitmap.recycle()
    }
    return rotated
  }

  private fun scaleIfNeeded(bitmap: Bitmap, maxLongSide: Int): Bitmap {
    val (targetW, targetH) = scaledDimensions(bitmap.width, bitmap.height, maxLongSide)
    if (targetW == bitmap.width && targetH == bitmap.height) return bitmap
    val scaled = Bitmap.createScaledBitmap(bitmap, targetW, targetH, true)
    if (scaled !== bitmap) {
      bitmap.recycle()
    }
    return scaled
  }

  private fun compositeOverWhiteIfAlpha(bitmap: Bitmap): Bitmap {
    if (!bitmap.hasAlpha()) return bitmap
    val opaque = Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(opaque)
    canvas.drawColor(Color.WHITE)
    canvas.drawBitmap(bitmap, 0f, 0f, null)
    bitmap.recycle()
    return opaque
  }
}
