package dev.aegon.chat.bench

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchSessionTest {
  private val calls = mutableListOf<String>()
  private var next = 1L

  private fun open(hasDraftModel: Boolean, attaches: Boolean = true) = openBenchSession(
    hasDraftModel = hasDraftModel,
    create = { speculative -> next++.also { calls += "create $it speculative=$speculative" } },
    attach = { calls += "attach $it"
      attaches },
    destroy = { calls += "destroy $it" },
  )

  @Test
  fun aDownloadedDraftModelIsUsed() {
    val session = open(hasDraftModel = true)
    assertTrue(session.drafted)
    assertEquals(1L, session.handle)
    assertEquals(listOf("create 1 speculative=true", "attach 1"), calls)
  }

  @Test
  fun withoutADraftModelTheTestIsPlain() {
    val session = open(hasDraftModel = false)
    assertFalse(session.drafted)
    assertEquals(listOf("create 1 speculative=false"), calls)
  }

  @Test
  fun aDraftModelThatFailsLeavesNothingBehind() {
    val session = open(hasDraftModel = true, attaches = false)
    assertFalse(session.drafted)
    assertEquals(2L, session.handle)
    assertEquals(
      listOf("create 1 speculative=true", "attach 1", "destroy 1", "create 2 speculative=false"),
      calls,
    )
  }

  @Test
  fun aModelThatCannotOpenASessionStillFailsTheTest() {
    assertThrows(IllegalStateException::class.java) {
      openBenchSession(true, create = { error("no memory") }, attach = { true }, destroy = {})
    }
  }
}
