package dev.aegoninfer.aegon

import java.io.ByteArrayOutputStream

/**
 * Stateful UTF-8 byte assembler for streaming token pieces.
 *
 * BPE tokenizers frequently split multibyte UTF-8 characters (such as CJK glyphs or 4-byte emoji)
 * across consecutive tokens. [Utf8PieceAssembler] buffers any valid-looking incomplete UTF-8
 * sequence at the tail of each piece until subsequent tokens complete it, while letting genuinely
 * invalid byte sequences advance immediately so streaming never stalls.
 */
internal class Utf8PieceAssembler {
    private val pending = ByteArrayOutputStream()

    /** Returns `true` if incomplete UTF-8 tail bytes are currently buffered. */
    val hasPendingBytes: Boolean
        get() = pending.size() > 0

    /**
     * Appends raw UTF-8 [bytes] and returns the longest complete UTF-8 prefix ready to emit.
     * Returns an empty string if only an incomplete multibyte prefix is currently buffered.
     */
    fun push(bytes: ByteArray): String {
        if (bytes.isEmpty() && pending.size() == 0) {
            return ""
        }
        if (bytes.isNotEmpty()) {
            pending.write(bytes)
        }
        val buf = pending.toByteArray()
        val completeLen = completePrefixLength(buf)
        if (completeLen == 0) {
            return ""
        }
        val emitted = String(buf, 0, completeLen, Charsets.UTF_8)
        pending.reset()
        if (completeLen < buf.size) {
            pending.write(buf, completeLen, buf.size - completeLen)
        }
        return emitted
    }

    /**
     * Flushes any trailing buffered bytes at end-of-stream (decoded with UTF-8 replacement
     * characters if incomplete) and resets the internal buffer.
     */
    fun flush(): String {
        if (pending.size() == 0) {
            return ""
        }
        val remaining = pending.toByteArray()
        pending.reset()
        return String(remaining, Charsets.UTF_8)
    }

    /** Discards any buffered bytes. */
    fun reset() {
        pending.reset()
    }

    internal companion object {
        private fun isContinuation(b: Int): Boolean = (b and 0xC0) == 0x80

        /**
         * Computes the length of the longest prefix of [data] ending on a complete UTF-8 boundary.
         */
        fun completePrefixLength(data: ByteArray): Int {
            val len = data.size
            var i = 0
            while (i < len) {
                val b0 = data[i].toInt() and 0xFF
                when {
                    b0 < 0x80 -> {
                        i += 1
                    }
                    b0 in 0xC2..0xDF -> {
                        if (i + 2 > len) {
                            return i
                        }
                        val b1 = data[i + 1].toInt() and 0xFF
                        i += if (isContinuation(b1)) 2 else 1
                    }
                    b0 in 0xE0..0xEF -> {
                        fun validB1(b1: Int): Boolean = when (b0) {
                            0xE0 -> b1 in 0xA0..0xBF
                            0xED -> b1 in 0x80..0x9F
                            else -> isContinuation(b1)
                        }
                        if (i + 3 > len) {
                            if (i + 1 == len || validB1(data[i + 1].toInt() and 0xFF)) {
                                return i
                            }
                            i += 1
                        } else {
                            val b1 = data[i + 1].toInt() and 0xFF
                            val b2 = data[i + 2].toInt() and 0xFF
                            i += if (validB1(b1) && isContinuation(b2)) 3 else 1
                        }
                    }
                    b0 in 0xF0..0xF4 -> {
                        fun validB1(b1: Int): Boolean = when (b0) {
                            0xF0 -> b1 in 0x90..0xBF
                            0xF4 -> b1 in 0x80..0x8F
                            else -> isContinuation(b1)
                        }
                        if (i + 4 > len) {
                            val ok1 = (i + 1 == len) || validB1(data[i + 1].toInt() and 0xFF)
                            val ok2 = (i + 2 >= len) || isContinuation(data[i + 2].toInt() and 0xFF)
                            if (ok1 && ok2) {
                                return i
                            }
                            i += 1
                        } else {
                            val b1 = data[i + 1].toInt() and 0xFF
                            val b2 = data[i + 2].toInt() and 0xFF
                            val b3 = data[i + 3].toInt() and 0xFF
                            i += if (validB1(b1) && isContinuation(b2) && isContinuation(b3)) 4 else 1
                        }
                    }
                    else -> {
                        // Stray continuation byte or invalid lead byte: advance so decoder replaces.
                        i += 1
                    }
                }
            }
            return i
        }
    }
}
