package dev.aegon.chat.engine

/**
 * Decoded upright RGB image ready for `aegon_generate_multimodal`.
 * [rgb] holds `width * height * 3` bytes in row-major top-to-bottom RGB order.
 */
data class ImagePixels(
    val rgb: ByteArray,
    val width: Int,
    val height: Int,
    val maxTokens: Int = 0,
) {
    init {
        require(width > 0 && height > 0) { "Image dimensions must be positive ($width x $height)" }
        val expected = width.toLong() * height.toLong() * 3L
        require(rgb.size.toLong() == expected) {
            "RGB buffer size ${rgb.size} does not match ${width}x${height}x3 ($expected)"
        }
        require(maxTokens >= 0) { "maxTokens must be non-negative" }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is ImagePixels) return false
        return width == other.width &&
            height == other.height &&
            maxTokens == other.maxTokens &&
            rgb.contentEquals(other.rgb)
    }

    override fun hashCode(): Int {
        var result = rgb.contentHashCode()
        result = 31 * result + width
        result = 31 * result + height
        result = 31 * result + maxTokens
        return result
    }
}
