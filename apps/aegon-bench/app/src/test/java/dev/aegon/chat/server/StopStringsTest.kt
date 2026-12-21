package dev.aegon.chat.server

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StopStringsTest {

  @Test
  fun emptyStopListPassesChunksStraightThrough() {
    val matcher = StopStrings(emptyList())
    val r1 = matcher.feed("hello ")
    val r2 = matcher.feed("world")
    assertEquals("hello ", r1.emit)
    assertFalse(r1.matched)
    assertEquals("world", r2.emit)
    assertFalse(r2.matched)
    assertEquals("", matcher.flush())
  }

  @Test
  fun cutsBeforeMatchWithinSingleChunkAndIgnoresSubsequentChunks() {
    val matcher = StopStrings(listOf("STOP"))
    val r1 = matcher.feed("Hello STOP world")
    assertEquals("Hello ", r1.emit)
    assertTrue(r1.matched)
    assertTrue(matcher.matched)

    val r2 = matcher.feed("more")
    assertEquals("", r2.emit)
    assertTrue(r2.matched)
    assertEquals("", matcher.flush())
  }

  @Test
  fun detectsStopStringSplitAcrossSingleCharTokens() {
    val matcher = StopStrings(listOf("\nUser:"))
    val out = StringBuilder()
    val tokens = listOf("Hi", " ", "there", "\n", "Us", "er", ":", " extra")
    var stoppedAt = -1
    for ((i, tok) in tokens.withIndex()) {
      val res = matcher.feed(tok)
      out.append(res.emit)
      if (res.matched) {
        stoppedAt = i
        break
      }
    }
    assertEquals(6, stoppedAt)
    assertEquals("Hi there", out.toString())
  }

  @Test
  fun releasesHeldPrefixWhenNextTokenDiverges() {
    val matcher = StopStrings(listOf("STOP"))
    val r1 = matcher.feed("Hello ST")
    assertEquals("Hello ", r1.emit)
    assertFalse(r1.matched)

    val r2 = matcher.feed("AR")
    assertEquals("STAR", r2.emit)
    assertFalse(r2.matched)
    assertEquals("", matcher.flush())
  }

  @Test
  fun flushesUnmatchedTrailingPrefixAtStreamEnd() {
    val matcher = StopStrings(listOf("END"))
    val r1 = matcher.feed("almost EN")
    assertEquals("almost ", r1.emit)
    assertFalse(r1.matched)
    assertEquals("EN", matcher.flush())
    assertEquals("", matcher.flush())
  }

  @Test
  fun picksEarliestMatchAmongMultipleStopsAndHandlesOverlap() {
    val matcher1 = StopStrings(listOf("WORLD", "LO W"))
    val res1 = matcher1.feed("HELLO WORLD")
    assertEquals("HEL", res1.emit)
    assertTrue(res1.matched)

    val matcher2 = StopStrings(listOf("aaab"))
    val out = StringBuilder()
    for (ch in listOf("aa", "aa", "b!")) {
      val res = matcher2.feed(ch)
      out.append(res.emit)
      if (res.matched) break
    }
    assertTrue(matcher2.matched)
    assertEquals("a", out.toString())
  }

  @Test
  fun ignoresEmptyStopEntries() {
    val matcher = StopStrings(listOf("", "DONE", ""))
    val r1 = matcher.feed("ok ")
    assertEquals("ok ", r1.emit)
    assertFalse(r1.matched)
    val r2 = matcher.feed("DONE!")
    assertEquals("", r2.emit)
    assertTrue(r2.matched)
  }
}
