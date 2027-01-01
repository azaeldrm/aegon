package dev.aegoninfer.aegon.flutter

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import dev.aegoninfer.aegon.AegonImage
import java.io.File
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.io.IOException
import java.io.InputStream
import kotlin.math.max
import kotlin.math.roundToInt

internal class ImageDecodeException(
    val errorCode: String,
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

internal object ImageDecoder {
    const val MAX_LONG_SIDE = 1536

    fun decodeToImage(
        context: Context,
        pathOrUri: String,
        maxTokens: Int = 0,
    ): AegonImage {
        val trimmed = pathOrUri.trim()
        if (trimmed.isEmpty()) {
            throw ImageDecodeException(
                AegonContract.ERROR_INVALID_USE,
                "Image path/URI must be non-empty",
            )
        }
        require(maxTokens >= 0) { "maxTokens must be >= 0, got $maxTokens" }

        val openStream: () -> InputStream = resolveStreamOpener(context, trimmed)

        val orientation = runCatching {
            openStream().use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL,
                )
            }
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        try {
            openStream().use { stream ->
                BitmapFactory.decodeStream(stream, null, bounds)
            }
        } catch (e: FileNotFoundException) {
            throw ImageDecodeException(AegonContract.ERROR_INPUT, "Image not found: $trimmed", e)
        } catch (e: IOException) {
            throw ImageDecodeException(
                AegonContract.ERROR_INPUT,
                "Failed to read image '$trimmed': ${e.message}",
                e,
            )
        }

        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw ImageDecodeException(
                AegonContract.ERROR_INPUT,
                "Unsupported or unreadable image format: $trimmed",
            )
        }

        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = calculateInSampleSize(bounds.outWidth, bounds.outHeight, MAX_LONG_SIDE)
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }

        var bitmap = try {
            openStream().use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            }
        } catch (e: FileNotFoundException) {
            throw ImageDecodeException(AegonContract.ERROR_INPUT, "Image not found: $trimmed", e)
        } catch (e: IOException) {
            throw ImageDecodeException(
                AegonContract.ERROR_INPUT,
                "Failed to decode image '$trimmed': ${e.message}",
                e,
            )
        } catch (e: OutOfMemoryError) {
            throw ImageDecodeException(
                AegonContract.ERROR_OUT_OF_MEMORY,
                "Out of memory decoding image: $trimmed",
                e,
            )
        } ?: throw ImageDecodeException(
            AegonContract.ERROR_INPUT,
            "Failed to decode bitmap for image: $trimmed",
        )

        try {
            bitmap = applyExifOrientation(bitmap, orientation)
            bitmap = scaleIfNeeded(bitmap, MAX_LONG_SIDE)
            val rgb = bitmapToRgb(bitmap)
            return AegonImage(
                rgb = rgb,
                width = bitmap.width,
                height = bitmap.height,
                stride = 0,
                maxTokens = maxTokens,
            )
        } catch (e: OutOfMemoryError) {
            throw ImageDecodeException(
                AegonContract.ERROR_OUT_OF_MEMORY,
                "Out of memory converting image to RGB: $trimmed",
                e,
            )
        } finally {
            bitmap.recycle()
        }
    }

    internal fun calculateInSampleSize(width: Int, height: Int, maxLongSide: Int): Int {
        if (width <= 0 || height <= 0 || maxLongSide <= 0) return 1
        var sample = 1
        val longSide = max(width, height)
        while (longSide / (sample * 2) >= maxLongSide) {
            sample *= 2
        }
        return sample
    }

    internal fun scaledDimensions(width: Int, height: Int, maxLongSide: Int): Pair<Int, Int> {
        if (width <= 0 || height <= 0) return 1 to 1
        val longSide = max(width, height)
        if (longSide <= maxLongSide) return width to height
        val scale = maxLongSide.toDouble() / longSide.toDouble()
        val w = (width * scale).roundToInt().coerceIn(1, maxLongSide)
        val h = (height * scale).roundToInt().coerceIn(1, maxLongSide)
        return w to h
    }

    internal fun argbPixelsToRgb(pixels: IntArray): ByteArray {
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

    private fun resolveStreamOpener(context: Context, pathOrUri: String): () -> InputStream {
        if (pathOrUri.startsWith("content://", ignoreCase = true) ||
            pathOrUri.startsWith("android.resource://", ignoreCase = true)
        ) {
            val uri = Uri.parse(pathOrUri)
            return {
                context.contentResolver.openInputStream(uri)
                    ?: throw FileNotFoundException("Unable to open content URI: $pathOrUri")
            }
        }

        val localPath = normalizeLocalPath(pathOrUri)
        val file = File(localPath)
        if (!file.isFile) {
            throw ImageDecodeException(AegonContract.ERROR_INPUT, "Image file not found: $localPath")
        }
        return { FileInputStream(file) }
    }

    private fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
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

    private fun bitmapToRgb(bitmap: Bitmap): ByteArray {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        return argbPixelsToRgb(pixels)
    }
}
