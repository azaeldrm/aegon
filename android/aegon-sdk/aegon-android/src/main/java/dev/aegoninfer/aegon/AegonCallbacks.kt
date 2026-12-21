package dev.aegoninfer.aegon

/**
 * Streaming callback invoked for each decoded token piece during [AegonSession.generate] and
 * [AegonSession.generateWithImages].
 *
 * Multibyte UTF-8 characters split across adjacent BPE tokens are buffered automatically by the
 * SDK before invoking [onToken], so [piece] never cuts a valid code point in half.
 */
public fun interface AegonTokenCallback {
    /**
     * Receives a decoded token piece.
     *
     * @param tokenId Native vocabulary token ID (`-1` if flushing trailing incomplete bytes at end-of-stream).
     * @param piece Decoded UTF-8 text piece.
     * @return `true` to stop generation early, or `false` to continue generating.
     */
    public fun onToken(tokenId: Int, piece: String): Boolean
}

/**
 * Progress callback invoked periodically during [AegonPacker.packFile].
 */
public fun interface AegonPackProgressCallback {
    /**
     * Receives a packing progress update.
     *
     * Method signature MUST remain `onProgress(FLjava/lang/String;)Z` to match `aegon_jni.cpp`.
     *
     * @param fraction Completion fraction in `[0.0f, 1.0f]`.
     * @param stage Human-readable stage description (may be empty).
     * @return `true` to cancel packing promptly (partial output is deleted), or `false` to continue.
     */
    public fun onProgress(fraction: Float, stage: String): Boolean
}

/**
 * Internal raw-byte token callback invoked directly by `libaegon_jni.so`.
 *
 * Method signature MUST remain `onTokenBytes(I[B)Z` to match `aegon_jni.cpp`.
 */
internal fun interface RawTokenCallback {
    fun onTokenBytes(tokenId: Int, pieceUtf8: ByteArray): Boolean
}
