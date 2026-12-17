package dev.aegon.chat.markdown

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class MarkdownParserTest {

  @Test
  fun parsesBoldItalicAndMixedEmphasis() {
    val blocks = MarkdownParser.parse(
      "Plain **bold** __bold2__ *italic* _italic2_ ***both*** ___both2___ ~~strike~~.",
    )
    assertEquals(1, blocks.size)
    val para = blocks[0] as MarkdownBlock.Paragraph
    assertEquals(
      listOf(
        MarkdownInline.Text("Plain "),
        MarkdownInline.Bold(listOf(MarkdownInline.Text("bold"))),
        MarkdownInline.Text(" "),
        MarkdownInline.Bold(listOf(MarkdownInline.Text("bold2"))),
        MarkdownInline.Text(" "),
        MarkdownInline.Italic(listOf(MarkdownInline.Text("italic"))),
        MarkdownInline.Text(" "),
        MarkdownInline.Italic(listOf(MarkdownInline.Text("italic2"))),
        MarkdownInline.Text(" "),
        MarkdownInline.Bold(listOf(MarkdownInline.Italic(listOf(MarkdownInline.Text("both"))))),
        MarkdownInline.Text(" "),
        MarkdownInline.Bold(listOf(MarkdownInline.Italic(listOf(MarkdownInline.Text("both2"))))),
        MarkdownInline.Text(" "),
        MarkdownInline.Strikethrough(listOf(MarkdownInline.Text("strike"))),
        MarkdownInline.Text("."),
      ),
      para.inlines,
    )
  }

  @Test
  fun parsesNestedBoldAndItalic() {
    val blocks = MarkdownParser.parse(
      "**bold with *italic* inside** and *italic with **bold** inside* and **bold *tail*** and *italic **tail***",
    )
    val para = blocks[0] as MarkdownBlock.Paragraph
    assertEquals(
      listOf(
        MarkdownInline.Bold(
          listOf(
            MarkdownInline.Text("bold with "),
            MarkdownInline.Italic(listOf(MarkdownInline.Text("italic"))),
            MarkdownInline.Text(" inside"),
          ),
        ),
        MarkdownInline.Text(" and "),
        MarkdownInline.Italic(
          listOf(
            MarkdownInline.Text("italic with "),
            MarkdownInline.Bold(listOf(MarkdownInline.Text("bold"))),
            MarkdownInline.Text(" inside"),
          ),
        ),
        MarkdownInline.Text(" and "),
        MarkdownInline.Bold(
          listOf(
            MarkdownInline.Text("bold "),
            MarkdownInline.Italic(listOf(MarkdownInline.Text("tail"))),
          ),
        ),
        MarkdownInline.Text(" and "),
        MarkdownInline.Italic(
          listOf(
            MarkdownInline.Text("italic "),
            MarkdownInline.Bold(listOf(MarkdownInline.Text("tail"))),
          ),
        ),
      ),
      para.inlines,
    )
  }

  @Test
  fun parsesInlineCodeProtectingSpecialCharactersAndEscapes() {
    val blocks = MarkdownParser.parse(
      "Use `*not italic* and **not bold**` and ``code with ` tick`` plus snake_case_var, 2 * 3 * 4, and \\*escaped\\*.",
    )
    val para = blocks[0] as MarkdownBlock.Paragraph
    assertEquals(
      listOf(
        MarkdownInline.Text("Use "),
        MarkdownInline.Code("*not italic* and **not bold**"),
        MarkdownInline.Text(" and "),
        MarkdownInline.Code("code with ` tick"),
        MarkdownInline.Text(" plus snake_case_var, 2 * 3 * 4, and *escaped*."),
      ),
      para.inlines,
    )
  }

  @Test
  fun parsesLinksIncludingNestedParensAndInlineFormatting() {
    val blocks = MarkdownParser.parse(
      "See [Aegon](https://aegon.dev) and [**Rust**](https://en.wikipedia.org/wiki/Rust_(programming_language)).",
    )
    val para = blocks[0] as MarkdownBlock.Paragraph
    assertEquals(
      listOf(
        MarkdownInline.Text("See "),
        MarkdownInline.Link(
          children = listOf(MarkdownInline.Text("Aegon")),
          url = "https://aegon.dev",
        ),
        MarkdownInline.Text(" and "),
        MarkdownInline.Link(
          children = listOf(MarkdownInline.Bold(listOf(MarkdownInline.Text("Rust")))),
          url = "https://en.wikipedia.org/wiki/Rust_(programming_language)",
        ),
        MarkdownInline.Text("."),
      ),
      para.inlines,
    )
  }

  @Test
  fun parsesAllSixHeadingLevels() {
    val md = """
      # Heading 1
      ## Heading 2 **bold**
      ### Heading 3
      #### Heading 4
      ##### Heading 5
      ###### Heading 6 ###
    """.trimIndent()
    val blocks = MarkdownParser.parse(md)
    assertEquals(6, blocks.size)
    assertEquals(MarkdownBlock.Heading(1, listOf(MarkdownInline.Text("Heading 1"))), blocks[0])
    assertEquals(
      MarkdownBlock.Heading(
        2,
        listOf(
          MarkdownInline.Text("Heading 2 "),
          MarkdownInline.Bold(listOf(MarkdownInline.Text("bold"))),
        ),
      ),
      blocks[1],
    )
    assertEquals(3, (blocks[2] as MarkdownBlock.Heading).level)
    assertEquals(4, (blocks[3] as MarkdownBlock.Heading).level)
    assertEquals(5, (blocks[4] as MarkdownBlock.Heading).level)
    assertEquals(MarkdownBlock.Heading(6, listOf(MarkdownInline.Text("Heading 6"))), blocks[5])
  }

  @Test
  fun parsesNestedBulletAndNumberedLists() {
    val md = """
      - Top bullet one
        - Nested bullet A
        - Nested bullet B
          1. Deep ordered 1
          2. Deep ordered 2
      - Top bullet two

      1. First step
      2. Second step
         - Sub-note under step 2
      3) Third step
    """.trimIndent()

    val blocks = MarkdownParser.parse(md)
    assertEquals(10, blocks.size)

    fun assertItem(index: Int, depth: Int, marker: ListMarker, text: String) {
      val item = blocks[index] as MarkdownBlock.ListItem
      assertEquals("depth at $index", depth, item.depth)
      assertEquals("marker at $index", marker, item.marker)
      assertEquals("text at $index", text, item.inlines.plainText())
    }

    assertItem(0, 0, ListMarker.Bullet, "Top bullet one")
    assertItem(1, 1, ListMarker.Bullet, "Nested bullet A")
    assertItem(2, 1, ListMarker.Bullet, "Nested bullet B")
    assertItem(3, 2, ListMarker.Ordered(1, '.'), "Deep ordered 1")
    assertItem(4, 2, ListMarker.Ordered(2, '.'), "Deep ordered 2")
    assertItem(5, 0, ListMarker.Bullet, "Top bullet two")
    assertItem(6, 0, ListMarker.Ordered(1, '.'), "First step")
    assertItem(7, 0, ListMarker.Ordered(2, '.'), "Second step")
    assertItem(8, 1, ListMarker.Bullet, "Sub-note under step 2")
    assertItem(9, 0, ListMarker.Ordered(3, ')'), "Third step")
  }

  @Test
  fun parsesFencedCodeBlocksClosedAndUnclosed() {
    val closedMd = """
      ```kotlin
      fun greet(name: String) {
        println("Hello *${'$'}name*")
      }
      ```
    """.trimIndent()
    val closedBlocks = MarkdownParser.parse(closedMd)
    assertEquals(1, closedBlocks.size)
    val code = closedBlocks[0] as MarkdownBlock.CodeBlock
    assertEquals("kotlin", code.language)
    assertEquals("fun greet(name: String) {\n  println(\"Hello *\$name*\")\n}", code.code)
    assertTrue(code.isClosed)

    val unclosedMd = "```python\nx = 1\nprint(x)"
    val unclosedBlocks = MarkdownParser.parse(unclosedMd)
    assertEquals(1, unclosedBlocks.size)
    val openCode = unclosedBlocks[0] as MarkdownBlock.CodeBlock
    assertEquals("python", openCode.language)
    assertEquals("x = 1\nprint(x)", openCode.code)
    assertFalse(openCode.isClosed)
  }

  @Test
  fun parsesBlockQuotesAndHorizontalRules() {
    val md = """
      > A **clean** quote
      > spanning two lines.

      ---

      ***

      ___
    """.trimIndent()
    val blocks = MarkdownParser.parse(md)
    assertEquals(4, blocks.size)
    val quote = blocks[0] as MarkdownBlock.BlockQuote
    assertEquals(1, quote.blocks.size)
    val innerPara = quote.blocks[0] as MarkdownBlock.Paragraph
    assertEquals(
      listOf(
        MarkdownInline.Text("A "),
        MarkdownInline.Bold(listOf(MarkdownInline.Text("clean"))),
        MarkdownInline.Text(" quote\nspanning two lines."),
      ),
      innerPara.inlines,
    )
    assertEquals(MarkdownBlock.HorizontalRule, blocks[1])
    assertEquals(MarkdownBlock.HorizontalRule, blocks[2])
    assertEquals(MarkdownBlock.HorizontalRule, blocks[3])
  }

  @Test
  fun parsesGfmPipeTablesWithAlignmentAndInlineStyles() {
    val md = """
      | Protocol | Reliable | Overhead |
      | :--- | :---: | ---: |
      | **TCP** | Yes | `20 bytes` |
      | **UDP** | No | `8 bytes` |
    """.trimIndent()
    val blocks = MarkdownParser.parse(md)
    assertEquals(1, blocks.size)
    val table = blocks[0] as MarkdownBlock.Table
    assertEquals(listOf("Protocol", "Reliable", "Overhead"), table.headers.map { it.plainText() })
    assertEquals(
      listOf(TextAlignMode.START, TextAlignMode.CENTER, TextAlignMode.END),
      table.alignments,
    )
    assertEquals(2, table.rows.size)
    assertEquals(listOf(MarkdownInline.Bold(listOf(MarkdownInline.Text("TCP")))), table.rows[0][0])
    assertEquals(listOf(MarkdownInline.Code("20 bytes")), table.rows[0][2])
    assertEquals(listOf(MarkdownInline.Code("8 bytes")), table.rows[1][2])
  }

  @Test
  fun unclosedInlineMarkersRenderAsPlainText() {
    val samples = listOf(
      "Start **unclosed bold",
      "Start **almost closed*",
      "Start __unclosed under",
      "Start __almost closed_",
      "Start *unclosed italic",
      "Start _unclosed under italic",
      "Start ***unclosed triple",
      "Start ***almost*",
      "Start ***almost**",
      "Start `unclosed code",
      "Start ``unclosed double ` code",
      "Start [label](",
      "Start [label](https://example.com",
      "Start ~~unclosed strike~",
    )
    for (sample in samples) {
      val blocks = MarkdownParser.parse(sample)
      assertEquals("expected single paragraph for: $sample", 1, blocks.size)
      val para = blocks[0] as MarkdownBlock.Paragraph
      assertEquals(
        "unclosed marker should remain plain text for: $sample",
        listOf(MarkdownInline.Text(sample)),
        para.inlines,
      )
    }
  }

  @Test
  fun streamingPrefixByPrefixIsExceptionFreeStableAndMatchesFullRender() {
    val sample = """
      # Comparing TCP and UDP

      **TCP** and *UDP* are the two main transport protocols on the internet. Use `netstat -an` or `*not italic*` for diagnostics, and see [RFC 9293](https://www.rfc-editor.org/rfc/rfc9293).

      ## Key differences

      - **TCP** is connection-oriented:
        - Guarantees ordered delivery
        - Retransmits lost packets
      - **UDP** is connectionless:
        1. Sends independent datagrams
        2. Minimal overhead (`8 bytes`)

      > In short: choose **TCP** for reliability, *UDP* for low latency.

      ---

      | Feature | TCP | UDP |
      | :--- | :---: | ---: |
      | Handshake | Yes | No |
      | Header | `20B` | `8B` |

      ```kotlin
      fun compare(reliable: Boolean): String {
        return if (reliable) "TCP" else "UDP"
      }
      ```

      That wraps up ***both*** protocols with __underscores__ and _italics_!
    """.trimIndent()

    val full = MarkdownParser.parse(sample)
    assertTrue("full sample should produce rich block list", full.size >= 10)

    val incremental = IncrementalMarkdownParser()
    var prevClosed = emptyList<ClosedBlock>()

    for (len in 1..sample.length) {
      val prefix = sample.substring(0, len)
      val stateless = MarkdownParser.parseStreaming(prefix)
      incremental.advance(prefix)
      val incDoc = incremental.document

      assertEquals("closedBlocks mismatch at len=$len", stateless.closedBlocks, incDoc.closedBlocks)
      assertEquals("openBlocks mismatch at len=$len", stateless.openBlocks, incDoc.openBlocks)
      assertTrue(
        "closedBlocks shrank at len=$len (${stateless.closedBlocks.size} < ${prevClosed.size})",
        stateless.closedBlocks.size >= prevClosed.size,
      )
      for (i in prevClosed.indices) {
        assertEquals(
          "closed block #$i mutated at len=$len",
          prevClosed[i],
          stateless.closedBlocks[i],
        )
        assertSame(
          "incremental closed block #$i was reallocated at len=$len",
          prevClosed[i],
          incDoc.closedBlocks[i],
        )
        assertEquals(
          "closed block #$i differs from final full render at len=$len",
          full[i],
          stateless.closedBlocks[i].block,
        )
      }

      prevClosed = incDoc.closedBlocks
    }

    assertEquals(full, MarkdownParser.parseStreaming(sample).allBlocks)
    assertEquals(full, incremental.document.allBlocks)

    val closedBeforeFinalize = incremental.closedBlocks.toList()
    incremental.finalize(sample)
    assertEquals(emptyList<MarkdownBlock>(), incremental.openBlocks)
    assertEquals(full, incremental.document.allBlocks)
    for (i in closedBeforeFinalize.indices) {
      assertSame(closedBeforeFinalize[i], incremental.closedBlocks[i])
    }
  }

  @Test
  fun streamingEdgeTransitionsWithoutBlankLinesRemainStable() {
    val trickySamples = listOf(
      "Intro:\n- Item 1\n- - -\nAfter",
      "A | B\n- | -\n1 | 2\nDone",
      "Para\n| A | B |\n|---|---|\n| 1 | 2 |\nTail",
      "> Quote\n>5 is not a quote",
      "Before\n```kt\nval x = 1\n```",
      "Before\n```kt\nval x = 1\n```not a close\n```",
      "Before\n---",
      "Before\n---not a rule",
      "Line 1\nLine 2\n# Heading without blank\nNext",
      "Check **bold** and **bold* still typing** and ***triple***",
    )

    for (sample in trickySamples) {
      val full = MarkdownParser.parse(sample)
      val inc = IncrementalMarkdownParser()
      var prevClosed = emptyList<ClosedBlock>()

      for (len in 1..sample.length) {
        val prefix = sample.substring(0, len)
        val doc = MarkdownParser.parseStreaming(prefix)
        inc.advance(prefix)

        assertEquals("inc mismatch for '$sample' at len=$len", doc, inc.document)
        assertTrue(
          "closed shrank for '$sample' at len=$len",
          doc.closedBlocks.size >= prevClosed.size,
        )
        for (i in prevClosed.indices) {
          assertEquals(
            "closed block #$i changed for '$sample' at len=$len",
            prevClosed[i],
            doc.closedBlocks[i],
          )
        }
        prevClosed = doc.closedBlocks
      }

      assertEquals("final mismatch for '$sample'", full, MarkdownParser.parseStreaming(sample).allBlocks)
    }
  }

  @Test
  fun unclosedCodeFenceStreamsAsCodeBlockInProgress() {
    val prefix = "Here is code:\n```kotlin\nfun hi() = \"ok"
    val doc = MarkdownParser.parseStreaming(prefix)
    assertEquals(1, doc.closedBlocks.size)
    assertEquals(MarkdownBlock.Paragraph(listOf(MarkdownInline.Text("Here is code:"))), doc.closedBlocks[0].block)
    assertEquals(
      listOf(MarkdownBlock.CodeBlock(language = "kotlin", code = "fun hi() = \"ok", isClosed = false)),
      doc.openBlocks,
    )
  }

  @Test
  fun tableCellHtmlLineBreaksAreNotRenderedLiterally() {
    val blocks = MarkdownParser.parse("| A | B |\n|---|---|\n| x<br>y | p<br/>q<BR />r |\n")
    val table = blocks[0] as MarkdownBlock.Table
    val cells = table.rows[0].map { it.plainText() }
    assertFalse(cells.any { it.contains("<br", ignoreCase = true) })
    assertTrue(cells[0].contains("x") && cells[0].contains("y"))
  }
}
