package dev.aegon.chat.server

/**
 * Streaming stop-string detector for assistant content.
 *
 * Holds back only the longest trailing suffix that could still complete a stop string across
 * future token boundaries, and cuts strictly before the earliest match.
 */
internal class StopStrings(stops: List<String>) {
  data class FeedResult(val emit: String, val matched: Boolean)

  private val patterns: List<String> = stops.filter { it.isNotEmpty() }.distinct()
  private val maxPatternLen: Int = patterns.maxOfOrNull { it.length } ?: 0
  private val pending = StringBuilder()

  var matched: Boolean = false
    private set

  fun feed(chunk: String): FeedResult {
    if (matched) return FeedResult(emit = "", matched = true)
    if (chunk.isEmpty()) return FeedResult(emit = "", matched = false)
    if (patterns.isEmpty()) return FeedResult(emit = chunk, matched = false)

    pending.append(chunk)

    var earliestIdx = -1
    for (pattern in patterns) {
      val idx = pending.indexOf(pattern)
      if (idx >= 0 && (earliestIdx < 0 || idx < earliestIdx)) {
        earliestIdx = idx
      }
    }
    if (earliestIdx >= 0) {
      val emit = pending.substring(0, earliestIdx)
      pending.setLength(0)
      matched = true
      return FeedResult(emit = emit, matched = true)
    }

    val hold = longestPrefixOverlap(pending)
    val safeLen = pending.length - hold
    if (safeLen <= 0) {
      return FeedResult(emit = "", matched = false)
    }
    val emit = pending.substring(0, safeLen)
    pending.delete(0, safeLen)
    return FeedResult(emit = emit, matched = false)
  }

  /** Emits any buffered non-matching tail when the stream ends or a non-content part begins. */
  fun flush(): String {
    if (matched || pending.isEmpty()) return ""
    val tail = pending.toString()
    pending.setLength(0)
    return tail
  }

  private fun longestPrefixOverlap(buf: CharSequence): Int {
    val maxCheck = minOf(buf.length, maxPatternLen - 1)
    for (len in maxCheck downTo 1) {
      val start = buf.length - len
      for (pattern in patterns) {
        if (pattern.length > len && buf.regionMatches(start, pattern, 0, len)) {
          return len
        }
      }
    }
    return 0
  }
}
