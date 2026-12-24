package dev.aegoninfer.aegon

/**
 * Streaming callback invoked for each decoded token piece during [AegonSession.generate] and
 * [AegonSession.generateWithImages]. Multibyte UTF-8 sequences are assembled before delivery.
 */
public fun interface AegonTokenCallback {
    /**
     * Receives a decoded UTF-8 text piece.
     * @param tokenId Vocabulary token ID, or `-1` when flushing trailing bytes at end-of-stream.
     * @return `true` to stop generation early, `false` to continue.
     */
    public fun onToken(tokenId: Int, piece: String): Boolean
}

/** Progress callback invoked periodically during [AegonPacker.packFile]. */
public fun interface AegonPackProgressCallback {
    /**
     * Receives a packing progress update.
     * @param fraction Completion fraction in `[0.0f, 1.0f]`.
     * @return `true` to cancel packing and delete partial output, `false` to continue.
     */
    public fun onProgress(fraction: Float, stage: String): Boolean
}

internal fun interface RawTokenCallback {
    fun onTokenBytes(tokenId: Int, pieceUtf8: ByteArray): Boolean
}
