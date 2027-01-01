package dev.aegoninfer.aegon

/**
 * Streaming callback invoked for each decoded token piece during generation.
 * Multibyte UTF-8 sequences are assembled before delivery.
 */
public fun interface GenerateListener {
    /**
     * Receives a decoded UTF-8 [text] piece for [tokenId].
     * @param tokenId Vocabulary token ID, or `-1` when flushing trailing bytes at end-of-stream.
     * @return `true` to continue generation, `false` to stop cleanly.
     */
    public fun onToken(tokenId: Int, text: String): Boolean
}

/** Progress callback invoked periodically during [AegonPacker.packFile]. */
public fun interface AegonPackProgressCallback {
    /**
     * Receives a packing progress update.
     * @param fraction Completion fraction in `[0.0f, 1.0f]`.
     * @return `true` to continue packing, `false` to cancel and delete partial output.
     */
    public fun onProgress(fraction: Float, stage: String): Boolean
}

internal fun interface RawTokenCallback {
    fun onTokenBytes(tokenId: Int, pieceUtf8: ByteArray): Boolean
}

internal fun interface RawHardwareCallback {
    fun onRawHardwareEvent(type: Int, route: Int, reason: Int, job: Long, waitedMs: Double)
}

internal fun interface RawLogCallback {
    fun onRawLog(level: Int, message: String)
}
