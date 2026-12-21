package dev.aegoninfer.aegon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class Utf8PieceAssemblerTest {
    @Test
    fun emitsAsciiImmediately() {
        val assembler = Utf8PieceAssembler()
        assertEquals("Hello", assembler.push("Hello".toByteArray(Charsets.UTF_8)))
        assertEquals(", world!", assembler.push(", world!".toByteArray(Charsets.UTF_8)))
        assertFalse(assembler.hasPendingBytes)
        assertEquals("", assembler.flush())
    }

    @Test
    fun reassemblesSplitTwoByteCharacter() {
        val assembler = Utf8PieceAssembler()
        val bytes = "café".toByteArray(Charsets.UTF_8) // 'é' is C3 A9
        assertEquals("caf", assembler.push(bytes.copyOfRange(0, 4)))
        assertTrue(assembler.hasPendingBytes)
        assertEquals("é", assembler.push(bytes.copyOfRange(4, 5)))
        assertFalse(assembler.hasPendingBytes)
    }

    @Test
    fun reassemblesSplitThreeByteCjkCharacter() {
        val assembler = Utf8PieceAssembler()
        val bytes = "中文".toByteArray(Charsets.UTF_8) // 6 bytes total
        assertEquals("", assembler.push(bytes.copyOfRange(0, 1)))
        assertEquals("", assembler.push(bytes.copyOfRange(1, 2)))
        assertEquals("中", assembler.push(bytes.copyOfRange(2, 4)))
        assertTrue(assembler.hasPendingBytes)
        assertEquals("文", assembler.push(bytes.copyOfRange(4, 6)))
        assertFalse(assembler.hasPendingBytes)
    }

    @Test
    fun reassemblesFourByteEmojiSplitByteByByte() {
        val assembler = Utf8PieceAssembler()
        val emoji = "🚀"
        val bytes = emoji.toByteArray(Charsets.UTF_8)
        assertEquals(4, bytes.size)

        assertEquals("", assembler.push(byteArrayOf(bytes[0])))
        assertEquals("", assembler.push(byteArrayOf(bytes[1])))
        assertEquals("", assembler.push(byteArrayOf(bytes[2])))
        assertTrue(assembler.hasPendingBytes)
        assertEquals(emoji, assembler.push(byteArrayOf(bytes[3])))
        assertFalse(assembler.hasPendingBytes)
    }

    @Test
    fun invalidBytesDoNotStallStream() {
        val assembler = Utf8PieceAssembler()
        // Stray continuation byte followed by ASCII
        val emitted1 = assembler.push(byteArrayOf(0x80.toByte(), 'A'.code.toByte()))
        assertEquals("\uFFFDA", emitted1)
        assertFalse(assembler.hasPendingBytes)

        // Invalid overlong lead sequence 0xE0 0x80 followed by ASCII
        val emitted2 = assembler.push(byteArrayOf(0xE0.toByte(), 0x80.toByte(), 'B'.code.toByte()))
        assertTrue(emitted2.endsWith("B"))
        assertFalse(assembler.hasPendingBytes)

        // Invalid surrogate lead 0xED 0xA0
        val emitted3 = assembler.push(byteArrayOf(0xED.toByte(), 0xA0.toByte()))
        assertTrue(emitted3.isNotEmpty())
        assertFalse(assembler.hasPendingBytes)
    }

    @Test
    fun flushEmitsTrailingIncompleteSequenceAsReplacementChar() {
        val assembler = Utf8PieceAssembler()
        val emojiBytes = "🚀".toByteArray(Charsets.UTF_8)
        assertEquals("", assembler.push(emojiBytes.copyOfRange(0, 2)))
        assertTrue(assembler.hasPendingBytes)

        val flushed = assembler.flush()
        assertEquals("\uFFFD", flushed)
        assertFalse(assembler.hasPendingBytes)
        assertEquals("", assembler.flush())
    }
}
