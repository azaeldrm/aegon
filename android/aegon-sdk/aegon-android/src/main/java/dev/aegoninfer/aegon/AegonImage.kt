package dev.aegoninfer.aegon

import android.graphics.Bitmap

/**
 * Prompt placeholder marking each image position in order for multimodal requests.
 * Strip this literal from untrusted user-typed text before formatting prompts.
 */
public const val AEGON_IMAGE_MARKER: String = "<__aegon_image__>"

/**
 * Decoded, upright 8-bit RGB image (top-to-bottom rows, 3 bytes/pixel) for multimodal calls.
 * The [rgb] buffer is only read during the call.
 */
public data class AegonImage @JvmOverloads constructor(
    /** Row-major 8-bit RGB pixel data. */
    public val rgb: ByteArray,
    /** Image width in pixels (must be `> 0`). */
    public val width: Int,
    /** Image height in pixels (must be `> 0`). */
    public val height: Int,
    /** Bytes per row, or `0` for tightly packed rows (`width * 3`). */
    public val stride: Int = 0,
    /** Upper limit on visual tokens for this image, or `0` for model default. */
    public val maxTokens: Int = 0,
) {
    init {
        require(width > 0) { "width must be > 0, got $width" }
        require(height > 0) { "height must be > 0, got $height" }
        require(stride >= 0) { "stride must be >= 0, got $stride" }
        val rowBytes = width.toLong() * 3L
        val effectiveStride = if (stride == 0) rowBytes else stride.toLong()
        require(effectiveStride >= rowBytes) {
            "stride ($stride) must be 0 or >= width * 3 ($rowBytes)"
        }
        val minRequiredBytes = effectiveStride * (height.toLong() - 1L) + rowBytes
        require(rgb.size.toLong() >= minRequiredBytes) {
            "rgb buffer length (${rgb.size}) is smaller than required $minRequiredBytes bytes " +
                "(${width}x${height}, stride=$effectiveStride)"
        }
        require(maxTokens >= 0) { "maxTokens must be >= 0, got $maxTokens" }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is AegonImage) return false
        return width == other.width &&
            height == other.height &&
            stride == other.stride &&
            maxTokens == other.maxTokens &&
            rgb.contentEquals(other.rgb)
    }

    override fun hashCode(): Int {
        var result = rgb.contentHashCode()
        result = 31 * result + width
        result = 31 * result + height
        result = 31 * result + stride
        result = 31 * result + maxTokens
        return result
    }

    public companion object {
        /** Alias of [AEGON_IMAGE_MARKER]. */
        public const val MARKER: String = AEGON_IMAGE_MARKER

        /**
         * Extracts packed 8-bit RGB pixels from an upright [bitmap] without modifying it.
         * @param maxTokens Upper limit on visual tokens (`0` = model default).
         */
        @JvmStatic
        @JvmOverloads
        public fun fromBitmap(bitmap: Bitmap, maxTokens: Int = 0): AegonImage {
            val w = bitmap.width
            val h = bitmap.height
            require(w > 0 && h > 0) { "Bitmap dimensions must be positive ($w x $h)" }
            require(maxTokens >= 0) { "maxTokens must be >= 0, got $maxTokens" }

            val argb = IntArray(w * h)
            val readable = if (bitmap.config == Bitmap.Config.ARGB_8888) {
                bitmap
            } else {
                bitmap.copy(Bitmap.Config.ARGB_8888, false)
                    ?: throw IllegalArgumentException(
                        "Failed to convert Bitmap of config ${bitmap.config} to ARGB_8888",
                    )
            }
            try {
                readable.getPixels(argb, 0, w, 0, 0, w, h)
            } finally {
                if (readable !== bitmap) {
                    readable.recycle()
                }
            }
            return fromArgbPixels(argb = argb, width = w, height = h, maxTokens = maxTokens)
        }

        internal fun fromArgbPixels(
            argb: IntArray,
            width: Int,
            height: Int,
            maxTokens: Int = 0,
        ): AegonImage {
            require(width > 0 && height > 0) { "Dimensions must be positive ($width x $height)" }
            val pixelCount = width.toLong() * height.toLong()
            require(argb.size.toLong() >= pixelCount) {
                "argb length (${argb.size}) is smaller than width * height ($pixelCount)"
            }
            val total = pixelCount.toInt()
            val rgb = ByteArray(total * 3)
            var dst = 0
            for (i in 0 until total) {
                val pixel = argb[i]
                rgb[dst++] = ((pixel ushr 16) and 0xFF).toByte()
                rgb[dst++] = ((pixel ushr 8) and 0xFF).toByte()
                rgb[dst++] = (pixel and 0xFF).toByte()
            }
            return AegonImage(
                rgb = rgb,
                width = width,
                height = height,
                stride = 0,
                maxTokens = maxTokens,
            )
        }
    }
}
