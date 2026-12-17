package dev.aegon.chat.markdown

object MarkdownParser {
  /** Models often emit HTML line breaks inside GFM table cells; render them as real line breaks. */
  internal val BR_TAG_REGEX = Regex("""<br\s*/?>""", RegexOption.IGNORE_CASE)

  private const val MAX_QUOTE_DEPTH = 4
  private const val MAX_INLINE_DEPTH = 8
  private const val MAX_LIST_DEPTH = 4

  fun parse(text: String): List<MarkdownBlock> {
    return parseStreaming(text).allBlocks
  }

  fun parseStreaming(text: String): StreamingMarkdownDocument {
    val result = parseTail(
      text = text,
      startOffset = 0,
      initialIndentStack = emptyList(),
      nextBlockId = 0,
      quoteDepth = 0,
    )
    return StreamingMarkdownDocument(
      closedBlocks = result.closedBlocks,
      openBlocks = result.openBlocks,
    )
  }

  internal data class TailParseResult(
    val closedBlocks: List<ClosedBlock>,
    val openBlocks: List<MarkdownBlock>,
    val committedOffset: Int,
    val committedIndentStack: List<Int>,
    val nextBlockId: Int,
  )

  private data class LineSlice(
    val start: Int,
    val end: Int,
    val content: String,
    val hasNewline: Boolean,
  )

  private data class FenceOpener(
    val char: Char,
    val length: Int,
    val language: String?,
  )

  private data class HeadingMatch(
    val level: Int,
    val text: String,
  )

  private data class ListItemMatch(
    val indent: Int,
    val marker: ListMarker,
    val content: String,
  )

  private sealed interface OpenState {
    data object None : OpenState

    data class Paragraph(
      val startOffset: Int,
      val lines: MutableList<LineSlice>,
    ) : OpenState

    data class Heading(
      val startOffset: Int,
      val level: Int,
      val text: String,
    ) : OpenState

    data class ListItem(
      val startOffset: Int,
      val depth: Int,
      val marker: ListMarker,
      val lines: MutableList<String>,
    ) : OpenState

    data class CodeFence(
      val startOffset: Int,
      val opener: FenceOpener,
      val codeLines: MutableList<String>,
      val closedAtEofWithoutNewline: Boolean = false,
    ) : OpenState

    data class BlockQuote(
      val startOffset: Int,
      val lines: MutableList<String>,
    ) : OpenState

    data class Table(
      val startOffset: Int,
      val headerCells: List<String>,
      val alignments: List<TextAlignMode>,
      val rows: MutableList<List<String>>,
    ) : OpenState
  }

  internal fun parseTail(
    text: String,
    startOffset: Int,
    initialIndentStack: List<Int>,
    nextBlockId: Int,
    quoteDepth: Int,
  ): TailParseResult {
    if (startOffset >= text.length) {
      return TailParseResult(
        closedBlocks = emptyList(),
        openBlocks = emptyList(),
        committedOffset = startOffset,
        committedIndentStack = initialIndentStack,
        nextBlockId = nextBlockId,
      )
    }

    val lines = splitLines(text, startOffset)
    val closed = mutableListOf<ClosedBlock>()
    val open = mutableListOf<MarkdownBlock>()
    val workingIndentStack = initialIndentStack.toMutableList()
    var committedIndentStack = initialIndentStack.toList()
    var committedOffset = startOffset
    var blockId = nextBlockId
    var state: OpenState = OpenState.None

    fun commitBlock(rawStart: Int, rawEnd: Int, block: MarkdownBlock, resetListIndent: Boolean) {
      if (resetListIndent) {
        workingIndentStack.clear()
      }
      closed += ClosedBlock(
        id = blockId++,
        rawText = text.substring(rawStart, rawEnd),
        block = block,
      )
      committedOffset = rawEnd
      committedIndentStack = workingIndentStack.toList()
    }

    fun resolveListDepth(indent: Int): Int {
      if (workingIndentStack.isEmpty()) {
        workingIndentStack.add(indent)
        return 0
      }
      val top = workingIndentStack.last()
      when {
        indent > top -> {
          workingIndentStack.add(indent)
        }
        indent < top -> {
          while (workingIndentStack.size > 1 && workingIndentStack.last() > indent) {
            workingIndentStack.removeAt(workingIndentStack.lastIndex)
          }
          if (workingIndentStack.last() != indent) {
            workingIndentStack[workingIndentStack.lastIndex] = indent
          }
        }
      }
      return (workingIndentStack.size - 1).coerceAtMost(MAX_LIST_DEPTH)
    }

    fun buildParagraphBlock(paraLines: List<LineSlice>): MarkdownBlock.Paragraph {
      val joined = paraLines.joinToString("\n") { stripTrailingHardBreakSyntax(it.content) }
      return MarkdownBlock.Paragraph(parseInlines(joined))
    }

    fun buildListItemBlock(item: OpenState.ListItem): MarkdownBlock.ListItem {
      val joined = item.lines.joinToString("\n") { stripTrailingHardBreakSyntax(it) }
      return MarkdownBlock.ListItem(
        depth = item.depth,
        marker = item.marker,
        inlines = parseInlines(joined),
      )
    }

    fun buildBlockQuoteBlock(quoteLines: List<String>): MarkdownBlock.BlockQuote {
      val innerText = quoteLines.joinToString("\n")
      val innerBlocks = if (quoteDepth < MAX_QUOTE_DEPTH) {
        parseTail(
          text = innerText,
          startOffset = 0,
          initialIndentStack = emptyList(),
          nextBlockId = 0,
          quoteDepth = quoteDepth + 1,
        ).let { res -> res.closedBlocks.map { it.block } + res.openBlocks }
      } else {
        listOf(MarkdownBlock.Paragraph(parseInlines(innerText)))
      }
      return MarkdownBlock.BlockQuote(innerBlocks)
    }

    fun buildTableBlock(
      headerCells: List<String>,
      alignments: List<TextAlignMode>,
      rawRows: List<List<String>>,
    ): MarkdownBlock.Table {
      val colCount = headerCells.size
      val parsedHeaders = headerCells.map { parseInlines(it.replace(MarkdownParser.BR_TAG_REGEX, "\n")) }
      val parsedRows = rawRows.map { row ->
        List(colCount) { idx ->
          val cell = row.getOrNull(idx).orEmpty()
          if (cell.isEmpty()) emptyList() else parseInlines(cell.replace(MarkdownParser.BR_TAG_REGEX, "\n"))
        }
      }
      return MarkdownBlock.Table(
        headers = parsedHeaders,
        alignments = alignments,
        rows = parsedRows,
      )
    }

    fun startFreshFromLine(line: LineSlice): Boolean {
      if (line.content.isBlank()) {
        if (line.hasNewline) {
          committedOffset = line.end
          committedIndentStack = workingIndentStack.toList()
        }
        return false
      }

      val fence = parseFenceOpener(line.content)
      if (fence != null) {
        workingIndentStack.clear()
        state = OpenState.CodeFence(
          startOffset = line.start,
          opener = fence,
          codeLines = mutableListOf(),
        )
        return false
      }

      val heading = parseAtxHeading(line.content, line.hasNewline)
      if (heading != null) {
        val block = MarkdownBlock.Heading(heading.level, parseInlines(heading.text))
        if (line.hasNewline) {
          commitBlock(line.start, line.end, block, resetListIndent = true)
          state = OpenState.None
        } else {
          workingIndentStack.clear()
          state = OpenState.Heading(line.start, heading.level, heading.text)
        }
        return false
      }

      if (isHorizontalRule(line.content)) {
        if (line.hasNewline) {
          commitBlock(line.start, line.end, MarkdownBlock.HorizontalRule, resetListIndent = true)
          state = OpenState.None
        } else {
          open += MarkdownBlock.HorizontalRule
          state = OpenState.None
        }
        return !line.hasNewline
      }

      val quoteInner = parseQuoteLine(line.content, line.hasNewline)
      if (quoteInner != null) {
        workingIndentStack.clear()
        state = OpenState.BlockQuote(
          startOffset = line.start,
          lines = mutableListOf(quoteInner),
        )
        return false
      }

      val listMatch = parseListItemStart(line.content)
      if (listMatch != null) {
        val depth = resolveListDepth(listMatch.indent)
        state = OpenState.ListItem(
          startOffset = line.start,
          depth = depth,
          marker = listMatch.marker,
          lines = mutableListOf(listMatch.content),
        )
        return false
      }

      workingIndentStack.clear()
      state = OpenState.Paragraph(
        startOffset = line.start,
        lines = mutableListOf(line),
      )
      return false
    }

    var idx = 0
    var finishedViaEofOpen = false
    while (idx < lines.size) {
      val line = lines[idx]
      when (val current = state) {
        OpenState.None -> {
          finishedViaEofOpen = startFreshFromLine(line)
          idx++
        }

        is OpenState.Heading -> {
          // A heading only stays open when it was the last line (!hasNewline), so we never reach here.
          idx++
        }

        is OpenState.CodeFence -> {
          if (isFenceCloser(line.content, current.opener.char, current.opener.length)) {
            val codeText = current.codeLines.joinToString("\n")
            val block = MarkdownBlock.CodeBlock(
              language = current.opener.language,
              code = codeText,
              isClosed = true,
            )
            if (line.hasNewline) {
              commitBlock(current.startOffset, line.end, block, resetListIndent = true)
              state = OpenState.None
            } else {
              state = current.copy(closedAtEofWithoutNewline = true)
            }
          } else {
            current.codeLines.add(line.content)
          }
          idx++
        }

        is OpenState.BlockQuote -> {
          if (line.content.isBlank()) {
            if (line.hasNewline) {
              commitBlock(current.startOffset, line.end, buildBlockQuoteBlock(current.lines), resetListIndent = true)
              state = OpenState.None
            }
            idx++
          } else {
            val quoteInner = parseQuoteLine(line.content, line.hasNewline)
            if (quoteInner != null) {
              current.lines.add(quoteInner)
              idx++
            } else if (!line.hasNewline && isPotentialQuotePrefix(line.content)) {
              open += buildBlockQuoteBlock(current.lines)
              open += MarkdownBlock.Paragraph(parseInlines(line.content))
              state = OpenState.None
              finishedViaEofOpen = true
              idx++
            } else {
              commitBlock(current.startOffset, line.start, buildBlockQuoteBlock(current.lines), resetListIndent = true)
              state = OpenState.None
            }
          }
        }

        is OpenState.ListItem -> {
          if (line.content.isBlank()) {
            if (line.hasNewline) {
              commitBlock(current.startOffset, line.end, buildListItemBlock(current), resetListIndent = false)
              state = OpenState.None
            }
            idx++
          } else if (isHorizontalRule(line.content)) {
            if (line.hasNewline) {
              commitBlock(current.startOffset, line.start, buildListItemBlock(current), resetListIndent = true)
              commitBlock(line.start, line.end, MarkdownBlock.HorizontalRule, resetListIndent = true)
              state = OpenState.None
            } else if (parseListItemStart(line.content) != null) {
              commitBlock(current.startOffset, line.start, buildListItemBlock(current), resetListIndent = false)
              open += MarkdownBlock.HorizontalRule
              state = OpenState.None
              finishedViaEofOpen = true
            } else {
              open += buildListItemBlock(current)
              open += MarkdownBlock.HorizontalRule
              state = OpenState.None
              finishedViaEofOpen = true
            }
            idx++
          } else if (parseListItemStart(line.content) != null) {
            commitBlock(current.startOffset, line.start, buildListItemBlock(current), resetListIndent = false)
            state = OpenState.None
          } else if (parseAtxHeading(line.content, line.hasNewline) != null) {
            commitBlock(current.startOffset, line.start, buildListItemBlock(current), resetListIndent = true)
            state = OpenState.None
          } else if (parseFenceOpener(line.content) != null) {
            val fence = parseFenceOpener(line.content)!!
            if (line.hasNewline) {
              commitBlock(current.startOffset, line.start, buildListItemBlock(current), resetListIndent = true)
              state = OpenState.None
            } else {
              open += buildListItemBlock(current)
              open += MarkdownBlock.CodeBlock(language = fence.language, code = "", isClosed = false)
              state = OpenState.None
              finishedViaEofOpen = true
              idx++
            }
          } else if (parseQuoteLine(line.content, line.hasNewline) != null) {
            commitBlock(current.startOffset, line.start, buildListItemBlock(current), resetListIndent = true)
            state = OpenState.None
          } else {
            current.lines.add(line.content.trimStart())
            idx++
          }
        }

        is OpenState.Paragraph -> {
          if (line.content.isBlank()) {
            if (line.hasNewline) {
              commitBlock(current.startOffset, line.end, buildParagraphBlock(current.lines), resetListIndent = true)
              state = OpenState.None
            }
            idx++
          } else {
            val headerCandidate = current.lines.last()
            val tableMatch = parseTableHeaderAndDelimiter(headerCandidate.content, line.content)
            if (tableMatch != null) {
              val (headerCells, alignments) = tableMatch
              if (line.hasNewline) {
                if (current.lines.size > 1) {
                  val preceding = current.lines.dropLast(1)
                  commitBlock(
                    current.startOffset,
                    headerCandidate.start,
                    buildParagraphBlock(preceding),
                    resetListIndent = true,
                  )
                }
                state = OpenState.Table(
                  startOffset = headerCandidate.start,
                  headerCells = headerCells,
                  alignments = alignments,
                  rows = mutableListOf(),
                )
              } else {
                if (current.lines.size > 1) {
                  open += buildParagraphBlock(current.lines.dropLast(1))
                }
                open += buildTableBlock(headerCells, alignments, emptyList())
                state = OpenState.None
                finishedViaEofOpen = true
              }
              idx++
            } else if (isHorizontalRule(line.content)) {
              if (line.hasNewline) {
                commitBlock(current.startOffset, line.start, buildParagraphBlock(current.lines), resetListIndent = true)
                commitBlock(line.start, line.end, MarkdownBlock.HorizontalRule, resetListIndent = true)
                state = OpenState.None
              } else if (
                parseListItemStart(line.content) != null &&
                !(headerCandidate.content.contains('|') && isPotentialTableDelimiterPrefix(line.content))
              ) {
                commitBlock(current.startOffset, line.start, buildParagraphBlock(current.lines), resetListIndent = true)
                open += MarkdownBlock.HorizontalRule
                state = OpenState.None
                finishedViaEofOpen = true
              } else {
                open += buildParagraphBlock(current.lines)
                open += MarkdownBlock.HorizontalRule
                state = OpenState.None
                finishedViaEofOpen = true
              }
              idx++
            } else if (parseAtxHeading(line.content, line.hasNewline) != null) {
              commitBlock(current.startOffset, line.start, buildParagraphBlock(current.lines), resetListIndent = true)
              state = OpenState.None
            } else if (parseFenceOpener(line.content) != null) {
              val fence = parseFenceOpener(line.content)!!
              if (line.hasNewline) {
                commitBlock(current.startOffset, line.start, buildParagraphBlock(current.lines), resetListIndent = true)
                state = OpenState.None
              } else {
                open += buildParagraphBlock(current.lines)
                open += MarkdownBlock.CodeBlock(language = fence.language, code = "", isClosed = false)
                state = OpenState.None
                finishedViaEofOpen = true
                idx++
              }
            } else if (parseQuoteLine(line.content, line.hasNewline) != null) {
              commitBlock(current.startOffset, line.start, buildParagraphBlock(current.lines), resetListIndent = true)
              state = OpenState.None
            } else {
              val listMatch = parseListItemStart(line.content)
              if (listMatch != null) {
                val couldBeTableDelimiterPrefix = !line.hasNewline &&
                  headerCandidate.content.contains('|') &&
                  isPotentialTableDelimiterPrefix(line.content)
                if (couldBeTableDelimiterPrefix) {
                  open += buildParagraphBlock(current.lines)
                  val depth = resolveListDepth(listMatch.indent)
                  open += MarkdownBlock.ListItem(
                    depth = depth,
                    marker = listMatch.marker,
                    inlines = parseInlines(listMatch.content),
                  )
                  state = OpenState.None
                  finishedViaEofOpen = true
                  idx++
                } else {
                  commitBlock(current.startOffset, line.start, buildParagraphBlock(current.lines), resetListIndent = true)
                  state = OpenState.None
                }
              } else {
                current.lines.add(line)
                idx++
              }
            }
          }
        }

        is OpenState.Table -> {
          if (line.content.isBlank()) {
            if (line.hasNewline) {
              commitBlock(
                current.startOffset,
                line.end,
                buildTableBlock(current.headerCells, current.alignments, current.rows),
                resetListIndent = true,
              )
              state = OpenState.None
            }
            idx++
          } else if (isHorizontalRule(line.content)) {
            if (line.hasNewline) {
              commitBlock(
                current.startOffset,
                line.start,
                buildTableBlock(current.headerCells, current.alignments, current.rows),
                resetListIndent = true,
              )
              commitBlock(line.start, line.end, MarkdownBlock.HorizontalRule, resetListIndent = true)
              state = OpenState.None
            } else if (parseListItemStart(line.content) != null) {
              commitBlock(
                current.startOffset,
                line.start,
                buildTableBlock(current.headerCells, current.alignments, current.rows),
                resetListIndent = true,
              )
              open += MarkdownBlock.HorizontalRule
              state = OpenState.None
              finishedViaEofOpen = true
            } else {
              open += buildTableBlock(current.headerCells, current.alignments, current.rows)
              open += MarkdownBlock.HorizontalRule
              state = OpenState.None
              finishedViaEofOpen = true
            }
            idx++
          } else if (
            parseAtxHeading(line.content, line.hasNewline) != null ||
            parseQuoteLine(line.content, line.hasNewline) != null ||
            parseListItemStart(line.content) != null
          ) {
            commitBlock(
              current.startOffset,
              line.start,
              buildTableBlock(current.headerCells, current.alignments, current.rows),
              resetListIndent = true,
            )
            state = OpenState.None
          } else if (parseFenceOpener(line.content) != null) {
            val fence = parseFenceOpener(line.content)!!
            if (line.hasNewline) {
              commitBlock(
                current.startOffset,
                line.start,
                buildTableBlock(current.headerCells, current.alignments, current.rows),
                resetListIndent = true,
              )
              state = OpenState.None
            } else {
              open += buildTableBlock(current.headerCells, current.alignments, current.rows)
              open += MarkdownBlock.CodeBlock(language = fence.language, code = "", isClosed = false)
              state = OpenState.None
              finishedViaEofOpen = true
              idx++
            }
          } else if (containsUnescapedPipe(line.content)) {
            current.rows.add(splitTableCells(line.content))
            idx++
          } else if (line.hasNewline) {
            commitBlock(
              current.startOffset,
              line.start,
              buildTableBlock(current.headerCells, current.alignments, current.rows),
              resetListIndent = true,
            )
            state = OpenState.None
          } else {
            open += buildTableBlock(current.headerCells, current.alignments, current.rows)
            open += MarkdownBlock.Paragraph(parseInlines(stripTrailingHardBreakSyntax(line.content)))
            state = OpenState.None
            finishedViaEofOpen = true
            idx++
          }
        }
      }
    }

    if (!finishedViaEofOpen) {
      when (val tail = state) {
        OpenState.None -> Unit
        is OpenState.Paragraph -> open += buildParagraphBlock(tail.lines)
        is OpenState.Heading -> open += MarkdownBlock.Heading(tail.level, parseInlines(tail.text))
        is OpenState.ListItem -> open += buildListItemBlock(tail)
        is OpenState.CodeFence -> open += MarkdownBlock.CodeBlock(
          language = tail.opener.language,
          code = tail.codeLines.joinToString("\n"),
          isClosed = tail.closedAtEofWithoutNewline,
        )
        is OpenState.BlockQuote -> open += buildBlockQuoteBlock(tail.lines)
        is OpenState.Table -> open += buildTableBlock(tail.headerCells, tail.alignments, tail.rows)
      }
    }

    return TailParseResult(
      closedBlocks = closed,
      openBlocks = open,
      committedOffset = committedOffset,
      committedIndentStack = committedIndentStack,
      nextBlockId = blockId,
    )
  }

  private fun splitLines(text: String, startOffset: Int): List<LineSlice> {
    val result = mutableListOf<LineSlice>()
    var i = startOffset
    val len = text.length
    while (i < len) {
      val nl = text.indexOf('\n', i)
      if (nl == -1) {
        val raw = text.substring(i, len)
        val content = if (raw.endsWith('\r')) raw.dropLast(1) else raw
        result += LineSlice(start = i, end = len, content = content, hasNewline = false)
        break
      } else {
        val rawEnd = if (nl > i && text[nl - 1] == '\r') nl - 1 else nl
        result += LineSlice(
          start = i,
          end = nl + 1,
          content = text.substring(i, rawEnd),
          hasNewline = true,
        )
        i = nl + 1
      }
    }
    return result
  }

  private fun countLeadingSpaces(line: String, maxSpaces: Int = Int.MAX_VALUE): Int {
    var count = 0
    while (count < line.length && count < maxSpaces && line[count] == ' ') {
      count++
    }
    return count
  }

  private fun parseFenceOpener(line: String): FenceOpener? {
    val spaces = countLeadingSpaces(line, 4)
    if (spaces > 3 || spaces >= line.length) return null
    val ch = line[spaces]
    if (ch != '`' && ch != '~') return null
    var i = spaces
    while (i < line.length && line[i] == ch) i++
    val fenceLen = i - spaces
    if (fenceLen < 3) return null
    val rest = line.substring(i)
    if (ch == '`' && rest.contains('`')) return null
    val trimmed = rest.trim()
    val language = trimmed.takeIf { it.isNotEmpty() }?.substringBefore(' ')?.substringBefore('\t')
    return FenceOpener(char = ch, length = fenceLen, language = language)
  }

  private fun isFenceCloser(line: String, fenceChar: Char, minLen: Int): Boolean {
    val spaces = countLeadingSpaces(line, 4)
    if (spaces > 3 || spaces >= line.length) return false
    if (line[spaces] != fenceChar) return false
    var i = spaces
    while (i < line.length && line[i] == fenceChar) i++
    if (i - spaces < minLen) return false
    while (i < line.length) {
      if (line[i] != ' ' && line[i] != '\t') return false
      i++
    }
    return true
  }

  private fun parseAtxHeading(line: String, hasNewline: Boolean): HeadingMatch? {
    val spaces = countLeadingSpaces(line, 4)
    if (spaces > 3 || spaces >= line.length) return null
    if (line[spaces] != '#') return null
    var i = spaces
    while (i < line.length && line[i] == '#') i++
    val level = i - spaces
    if (level !in 1..6) return null
    if (i == line.length) {
      return if (hasNewline) HeadingMatch(level, "") else null
    }
    if (line[i] != ' ' && line[i] != '\t') return null
    var text = line.substring(i).trim()
    // Strip optional closing ATX hashes preceded by space/tab.
    var end = text.length
    while (end > 0 && text[end - 1] == '#') end--
    if (end < text.length && (end == 0 || text[end - 1] == ' ' || text[end - 1] == '\t')) {
      text = text.substring(0, end).trimEnd()
    }
    return HeadingMatch(level, text)
  }

  private fun isHorizontalRule(line: String): Boolean {
    val spaces = countLeadingSpaces(line, 4)
    if (spaces > 3 || spaces >= line.length) return false
    val ch = line[spaces]
    if (ch != '-' && ch != '*' && ch != '_') return false
    var count = 0
    for (i in spaces until line.length) {
      val c = line[i]
      when {
        c == ch -> count++
        c == ' ' || c == '\t' -> Unit
        else -> return false
      }
    }
    return count >= 3
  }

  private fun parseQuoteLine(line: String, hasNewline: Boolean): String? {
    val spaces = countLeadingSpaces(line, 4)
    if (spaces > 3 || spaces >= line.length) return null
    if (line[spaces] != '>') return null
    val after = spaces + 1
    if (after == line.length) {
      return if (hasNewline) "" else null
    }
    return when (line[after]) {
      ' ', '\t' -> line.substring(after + 1)
      else -> null
    }
  }

  private fun isPotentialQuotePrefix(line: String): Boolean {
    val spaces = countLeadingSpaces(line, 4)
    return spaces <= 3 && spaces == line.length - 1 && line[spaces] == '>'
  }

  private fun parseListItemStart(line: String): ListItemMatch? {
    var i = 0
    var indent = 0
    while (i < line.length) {
      when (line[i]) {
        ' ' -> {
          indent++
          i++
        }
        '\t' -> {
          indent += 4
          i++
        }
        else -> break
      }
    }
    if (i >= line.length) return null

    val ch = line[i]
    if (ch == '-' || ch == '*' || ch == '+') {
      val next = i + 1
      if (next < line.length && (line[next] == ' ' || line[next] == '\t')) {
        return ListItemMatch(
          indent = indent,
          marker = ListMarker.Bullet,
          content = line.substring(next + 1).trimStart(),
        )
      }
      return null
    }

    if (ch.isDigit()) {
      val startDigits = i
      while (i < line.length && line[i].isDigit() && i - startDigits < 9) i++
      if (i >= line.length) return null
      val delim = line[i]
      if (delim != '.' && delim != ')') return null
      val next = i + 1
      if (next < line.length && (line[next] == ' ' || line[next] == '\t')) {
        val number = line.substring(startDigits, i).toIntOrNull() ?: return null
        return ListItemMatch(
          indent = indent,
          marker = ListMarker.Ordered(number = number, delimiter = delim),
          content = line.substring(next + 1).trimStart(),
        )
      }
    }

    return null
  }

  private fun isPotentialTableDelimiterPrefix(line: String): Boolean {
    if (line.isBlank()) return false
    return line.all { it == '-' || it == ':' || it == '|' || it == ' ' || it == '\t' }
  }

  private fun parseTableHeaderAndDelimiter(
    headerLine: String,
    delimiterLine: String,
  ): Pair<List<String>, List<TextAlignMode>>? {
    if (!containsUnescapedPipe(headerLine) || !containsUnescapedPipe(delimiterLine)) return null
    val delimCells = splitTableCells(delimiterLine)
    if (delimCells.isEmpty()) return null
    val alignments = mutableListOf<TextAlignMode>()
    for (cell in delimCells) {
      val align = parseDelimiterCell(cell) ?: return null
      alignments += align
    }
    val headerCells = splitTableCells(headerLine)
    if (headerCells.size != alignments.size) return null
    return headerCells to alignments
  }

  private fun parseDelimiterCell(cell: String): TextAlignMode? {
    if (cell.isEmpty()) return null
    val leftColon = cell.startsWith(':')
    val rightColon = cell.endsWith(':')
    val start = if (leftColon) 1 else 0
    val end = if (rightColon) cell.length - 1 else cell.length
    if (end <= start) return null
    for (i in start until end) {
      if (cell[i] != '-') return null
    }
    return when {
      leftColon && rightColon -> TextAlignMode.CENTER
      rightColon -> TextAlignMode.END
      else -> TextAlignMode.START
    }
  }

  private fun containsUnescapedPipe(line: String): Boolean {
    var i = 0
    while (i < line.length) {
      val ch = line[i]
      if (ch == '\\' && i + 1 < line.length) {
        i += 2
      } else if (ch == '|') {
        return true
      } else {
        i++
      }
    }
    return false
  }

  private fun splitTableCells(line: String): List<String> {
    var trimmed = line.trim()
    if (trimmed.startsWith('|')) {
      trimmed = trimmed.substring(1)
    }
    if (trimmed.endsWith('|') && !isEscapedAt(trimmed, trimmed.length - 1)) {
      trimmed = trimmed.dropLast(1)
    }

    val cells = mutableListOf<String>()
    val current = StringBuilder()
    var i = 0
    var codeTicks = 0
    while (i < trimmed.length) {
      val ch = trimmed[i]
      if (ch == '`') {
        var run = 0
        while (i + run < trimmed.length && trimmed[i + run] == '`') run++
        if (codeTicks == 0) {
          codeTicks = run
        } else if (codeTicks == run) {
          codeTicks = 0
        }
        repeat(run) { current.append('`') }
        i += run
      } else if (codeTicks == 0 && ch == '\\' && i + 1 < trimmed.length && trimmed[i + 1] == '|') {
        current.append('|')
        i += 2
      } else if (codeTicks == 0 && ch == '|') {
        cells += current.toString().trim()
        current.setLength(0)
        i++
      } else {
        current.append(ch)
        i++
      }
    }
    cells += current.toString().trim()
    return cells
  }

  private fun isEscapedAt(s: String, index: Int): Boolean {
    var slashes = 0
    var i = index - 1
    while (i >= 0 && s[i] == '\\') {
      slashes++
      i--
    }
    return slashes % 2 == 1
  }

  private fun stripTrailingHardBreakSyntax(line: String): String {
    if (line.endsWith("  ")) {
      return line.trimEnd(' ')
    }
    if (line.endsWith('\\') && !isEscapedAt(line, line.length - 1)) {
      return line.dropLast(1)
    }
    return line
  }

  fun parseInlines(text: String): List<MarkdownInline> {
    if (text.isEmpty()) return emptyList()
    return parseInlinesInternal(text, allowLinks = true, depth = 0)
  }

  private fun parseInlinesInternal(
    text: String,
    allowLinks: Boolean,
    depth: Int,
  ): List<MarkdownInline> {
    if (text.isEmpty()) return emptyList()
    if (depth >= MAX_INLINE_DEPTH) return listOf(MarkdownInline.Text(text))

    val out = mutableListOf<MarkdownInline>()
    val plain = StringBuilder()

    fun flushPlain() {
      if (plain.isNotEmpty()) {
        val chunk = plain.toString()
        plain.setLength(0)
        val last = out.lastOrNull()
        if (last is MarkdownInline.Text) {
          out[out.lastIndex] = MarkdownInline.Text(last.text + chunk)
        } else {
          out += MarkdownInline.Text(chunk)
        }
      }
    }

    var i = 0
    val len = text.length
    while (i < len) {
      val ch = text[i]
      when {
        ch == '\\' -> {
          if (i + 1 < len && isEscapablePunctuation(text[i + 1])) {
            plain.append(text[i + 1])
            i += 2
          } else {
            plain.append('\\')
            i++
          }
        }

        ch == '`' -> {
          var ticks = 0
          while (i + ticks < len && text[i + ticks] == '`') ticks++
          val closePos = findClosingBackticks(text, i + ticks, ticks)
          if (closePos != -1) {
            flushPlain()
            var code = text.substring(i + ticks, closePos)
            if (code.length >= 2 && code.startsWith(' ') && code.endsWith(' ') && code.any { it != ' ' }) {
              code = code.substring(1, code.length - 1)
            }
            out += MarkdownInline.Code(code)
            i = closePos + ticks
          } else {
            repeat(ticks) { plain.append('`') }
            i += ticks
          }
        }

        ch == '[' && allowLinks -> {
          val link = tryParseLink(text, i, depth)
          if (link != null) {
            flushPlain()
            out += link.first
            i = link.second
          } else {
            plain.append('[')
            i++
          }
        }

        ch == '~' && i + 1 < len && text[i + 1] == '~' -> {
          var run = 0
          while (i + run < len && text[i + run] == '~') run++
          if (run == 2 && i + 2 < len && !text[i + 2].isWhitespace()) {
            val closePos = findClosingStrikethrough(text, i + 2)
            if (closePos != -1 && closePos > i + 2) {
              flushPlain()
              val inner = text.substring(i + 2, closePos)
              out += MarkdownInline.Strikethrough(parseInlinesInternal(inner, allowLinks, depth + 1))
              i = closePos + 2
            } else {
              plain.append("~~")
              i += 2
            }
          } else {
            repeat(run) { plain.append('~') }
            i += run
          }
        }

        ch == '*' || ch == '_' -> {
          var runLen = 0
          while (i + runLen < len && text[i + runLen] == ch) runLen++

          val canOpen = canOpenEmphasis(text, i, runLen, ch)
          if (!canOpen) {
            repeat(runLen) { plain.append(ch) }
            i += runLen
          } else {
            val matched = when {
              runLen >= 3 -> tryParseTripleEmphasis(text, i, runLen, ch, allowLinks, depth)
              runLen == 2 -> tryParseDoubleEmphasis(text, i, ch, allowLinks, depth)
              else -> tryParseSingleEmphasis(text, i, ch, allowLinks, depth)
            }
            if (matched != null) {
              flushPlain()
              out += matched.first
              i = matched.second
            } else {
              repeat(runLen) { plain.append(ch) }
              i += runLen
            }
          }
        }

        else -> {
          plain.append(ch)
          i++
        }
      }
    }

    flushPlain()
    return out
  }

  private fun isEscapablePunctuation(ch: Char): Boolean {
    return ch in "\\`*_{}[]()#+-.!~|>"
  }

  private fun findClosingBackticks(text: String, start: Int, ticks: Int): Int {
    var i = start
    val len = text.length
    while (i < len) {
      if (text[i] == '`') {
        var run = 0
        while (i + run < len && text[i + run] == '`') run++
        if (run == ticks) return i
        i += run
      } else {
        i++
      }
    }
    return -1
  }

  private fun tryParseLink(
    text: String,
    start: Int,
    depth: Int,
  ): Pair<MarkdownInline.Link, Int>? {
    val len = text.length
    var i = start + 1
    var bracketDepth = 0
    var closeBracket = -1
    while (i < len) {
      when (text[i]) {
        '\\' -> i += if (i + 1 < len) 2 else 1
        '`' -> {
          var ticks = 0
          while (i + ticks < len && text[i + ticks] == '`') ticks++
          val closeCode = findClosingBackticks(text, i + ticks, ticks)
          i = if (closeCode != -1) closeCode + ticks else i + ticks
        }
        '[' -> {
          bracketDepth++
          i++
        }
        ']' -> {
          if (bracketDepth == 0) {
            closeBracket = i
            break
          } else {
            bracketDepth--
            i++
          }
        }
        '\n' -> return null
        else -> i++
      }
    }
    if (closeBracket == -1) return null
    val openParen = closeBracket + 1
    if (openParen >= len || text[openParen] != '(') return null

    var p = openParen + 1
    while (p < len && (text[p] == ' ' || text[p] == '\t')) p++
    if (p >= len) return null

    val urlBuilder = StringBuilder()
    var parenDepth = 0
    var closeParen = -1

    if (text[p] == '<') {
      p++
      while (p < len && text[p] != '>' && text[p] != '\n') {
        if (text[p] == '\\' && p + 1 < len) {
          urlBuilder.append(text[p + 1])
          p += 2
        } else {
          urlBuilder.append(text[p])
          p++
        }
      }
      if (p >= len || text[p] != '>') return null
      p++
      while (p < len && (text[p] == ' ' || text[p] == '\t')) p++
      if (p < len && (text[p] == '"' || text[p] == '\'')) {
        val quote = text[p++]
        while (p < len && text[p] != quote && text[p] != '\n') {
          p += if (text[p] == '\\' && p + 1 < len) 2 else 1
        }
        if (p >= len || text[p] != quote) return null
        p++
        while (p < len && (text[p] == ' ' || text[p] == '\t')) p++
      }
      if (p < len && text[p] == ')') {
        closeParen = p
      }
    } else {
      while (p < len) {
        val c = text[p]
        when {
          c == '\n' -> return null
          c == '\\' && p + 1 < len -> {
            urlBuilder.append(text[p + 1])
            p += 2
          }
          c == '(' -> {
            parenDepth++
            urlBuilder.append(c)
            p++
          }
          c == ')' -> {
            if (parenDepth == 0) {
              closeParen = p
              break
            } else {
              parenDepth--
              urlBuilder.append(c)
              p++
            }
          }
          c == ' ' || c == '\t' -> {
            while (p < len && (text[p] == ' ' || text[p] == '\t')) p++
            if (p < len && (text[p] == '"' || text[p] == '\'')) {
              val quote = text[p++]
              while (p < len && text[p] != quote && text[p] != '\n') {
                p += if (text[p] == '\\' && p + 1 < len) 2 else 1
              }
              if (p >= len || text[p] != quote) return null
              p++
              while (p < len && (text[p] == ' ' || text[p] == '\t')) p++
            }
            if (p < len && text[p] == ')') {
              closeParen = p
            }
            break
          }
          else -> {
            urlBuilder.append(c)
            p++
          }
        }
      }
    }

    if (closeParen == -1) return null
    val url = urlBuilder.toString()
    if (url.isEmpty()) return null
    val labelText = text.substring(start + 1, closeBracket)
    if (labelText.isEmpty()) return null

    val children = parseInlinesInternal(labelText, allowLinks = false, depth = depth + 1)
    return MarkdownInline.Link(children = children, url = url) to (closeParen + 1)
  }

  private fun findClosingStrikethrough(text: String, start: Int): Int {
    var i = start
    val len = text.length
    while (i < len) {
      when (text[i]) {
        '\\' -> i += if (i + 1 < len) 2 else 1
        '`' -> {
          var ticks = 0
          while (i + ticks < len && text[i + ticks] == '`') ticks++
          val close = findClosingBackticks(text, i + ticks, ticks)
          i = if (close != -1) close + ticks else i + ticks
        }
        '~' -> {
          var run = 0
          while (i + run < len && text[i + run] == '~') run++
          if (run == 2 && i > start && !text[i - 1].isWhitespace()) {
            return i
          }
          i += run
        }
        else -> i++
      }
    }
    return -1
  }

  private fun canOpenEmphasis(text: String, start: Int, runLen: Int, ch: Char): Boolean {
    val after = start + runLen
    if (after >= text.length) return false
    if (text[after].isWhitespace()) return false
    if (ch == '_' && start > 0 && text[start - 1].isLetterOrDigit()) return false
    return true
  }

  private fun canCloseEmphasis(text: String, start: Int, runLen: Int, ch: Char): Boolean {
    if (start <= 0) return false
    if (text[start - 1].isWhitespace()) return false
    val after = start + runLen
    if (ch == '_' && after < text.length && text[after].isLetterOrDigit()) return false
    return true
  }

  private fun tryParseTripleEmphasis(
    text: String,
    start: Int,
    runLen: Int,
    ch: Char,
    allowLinks: Boolean,
    depth: Int,
  ): Pair<MarkdownInline, Int>? {
    if (runLen != 3) return null
    val contentStart = start + 3
    // 1) Direct closing ***
    val directClose = findClosingRunExactOrMore(text, contentStart, ch, target = 3)
    if (directClose != -1 && directClose > contentStart) {
      val inner = text.substring(contentStart, directClose)
      val parsed = parseInlinesInternal(inner, allowLinks, depth + 1)
      return MarkdownInline.Bold(listOf(MarkdownInline.Italic(parsed))) to (directClose + 3)
    }

    // 2) Nested ***a* b** (inner italic closes first, outer bold closes later)
    val firstSingle = findClosingSingleRun(text, contentStart, ch)
    if (firstSingle != -1 && firstSingle > contentStart) {
      val outerDouble = findClosingDoubleRun(text, firstSingle + 1, ch)
      if (outerDouble != -1) {
        val italicPart = text.substring(contentStart, firstSingle)
        val restPart = text.substring(firstSingle + 1, outerDouble)
        val children = mutableListOf<MarkdownInline>()
        children += MarkdownInline.Italic(parseInlinesInternal(italicPart, allowLinks, depth + 1))
        children += parseInlinesInternal(restPart, allowLinks, depth + 1)
        return MarkdownInline.Bold(children) to (outerDouble + 2)
      }
    }

    // 3) Nested ***a** b* (inner bold closes first, outer italic closes later)
    val firstDouble = findClosingDoubleRun(text, contentStart, ch)
    if (firstDouble != -1 && firstDouble > contentStart) {
      val outerSingle = findClosingSingleRun(text, firstDouble + 2, ch)
      if (outerSingle != -1) {
        val boldPart = text.substring(contentStart, firstDouble)
        val restPart = text.substring(firstDouble + 2, outerSingle)
        val children = mutableListOf<MarkdownInline>()
        children += MarkdownInline.Bold(parseInlinesInternal(boldPart, allowLinks, depth + 1))
        children += parseInlinesInternal(restPart, allowLinks, depth + 1)
        return MarkdownInline.Italic(children) to (outerSingle + 1)
      }
    }

    return null
  }

  private fun tryParseDoubleEmphasis(
    text: String,
    start: Int,
    ch: Char,
    allowLinks: Boolean,
    depth: Int,
  ): Pair<MarkdownInline, Int>? {
    val contentStart = start + 2
    val closePos = findClosingDoubleRun(text, contentStart, ch)
    if (closePos == -1 || closePos <= contentStart) return null
    val inner = text.substring(contentStart, closePos)
    val children = parseInlinesInternal(inner, allowLinks, depth + 1)
    return MarkdownInline.Bold(children) to (closePos + 2)
  }

  private fun tryParseSingleEmphasis(
    text: String,
    start: Int,
    ch: Char,
    allowLinks: Boolean,
    depth: Int,
  ): Pair<MarkdownInline, Int>? {
    val contentStart = start + 1
    val closePos = findClosingSingleRun(text, contentStart, ch)
    if (closePos == -1 || closePos <= contentStart) return null
    val inner = text.substring(contentStart, closePos)
    val children = parseInlinesInternal(inner, allowLinks, depth + 1)
    return MarkdownInline.Italic(children) to (closePos + 1)
  }

  private fun findClosingRunExactOrMore(
    text: String,
    start: Int,
    ch: Char,
    target: Int,
  ): Int {
    var i = start
    val len = text.length
    while (i < len) {
      when (text[i]) {
        '\\' -> i += if (i + 1 < len) 2 else 1
        '`' -> {
          var ticks = 0
          while (i + ticks < len && text[i + ticks] == '`') ticks++
          val close = findClosingBackticks(text, i + ticks, ticks)
          i = if (close != -1) close + ticks else i + ticks
        }
        ch -> {
          var run = 0
          while (i + run < len && text[i + run] == ch) run++
          if (run >= target && canCloseEmphasis(text, i, run, ch)) {
            return i
          }
          i += run
        }
        else -> i++
      }
    }
    return -1
  }

  private fun findClosingDoubleRun(text: String, start: Int, ch: Char): Int {
    var i = start
    val len = text.length
    var singleDepth = 0
    while (i < len) {
      when (text[i]) {
        '\\' -> i += if (i + 1 < len) 2 else 1
        '`' -> {
          var ticks = 0
          while (i + ticks < len && text[i + ticks] == '`') ticks++
          val close = findClosingBackticks(text, i + ticks, ticks)
          i = if (close != -1) close + ticks else i + ticks
        }
        ch -> {
          var run = 0
          while (i + run < len && text[i + run] == ch) run++
          val canClose = canCloseEmphasis(text, i, run, ch)
          val canOpen = canOpenEmphasis(text, i, run, ch)
          when {
            run >= 2 && canClose -> {
              if (singleDepth > 0 && run >= 3) {
                return i + (run - 2)
              }
              return i
            }
            run == 1 && canClose && singleDepth > 0 -> {
              singleDepth--
            }
            run == 1 && canOpen -> {
              singleDepth++
            }
          }
          i += run
        }
        else -> i++
      }
    }
    return -1
  }

  private fun findClosingSingleRun(text: String, start: Int, ch: Char): Int {
    var i = start
    val len = text.length
    var doubleDepth = 0
    while (i < len) {
      when (text[i]) {
        '\\' -> i += if (i + 1 < len) 2 else 1
        '`' -> {
          var ticks = 0
          while (i + ticks < len && text[i + ticks] == '`') ticks++
          val close = findClosingBackticks(text, i + ticks, ticks)
          i = if (close != -1) close + ticks else i + ticks
        }
        ch -> {
          var run = 0
          while (i + run < len && text[i + run] == ch) run++
          val canClose = canCloseEmphasis(text, i, run, ch)
          val canOpen = canOpenEmphasis(text, i, run, ch)
          when {
            run == 1 && canClose && doubleDepth == 0 -> {
              return i
            }
            run >= 3 && canClose && doubleDepth > 0 -> {
              doubleDepth--
              if (doubleDepth == 0) {
                return i + (run - 1)
              }
            }
            run >= 2 && canClose && doubleDepth > 0 -> {
              doubleDepth--
            }
            run >= 2 && canOpen -> {
              doubleDepth++
            }
          }
          i += run
        }
        else -> i++
      }
    }
    return -1
  }
}

class IncrementalMarkdownParser {
  private var lastText: String = ""
  private var committedOffset: Int = 0
  private var committedIndentStack: List<Int> = emptyList()
  private var nextBlockId: Int = 0
  private val closedBlocksMutable: MutableList<ClosedBlock> = mutableListOf()
  private var openBlocksCached: List<MarkdownBlock> = emptyList()

  val closedBlocks: List<ClosedBlock>
    get() = closedBlocksMutable

  val openBlocks: List<MarkdownBlock>
    get() = openBlocksCached

  val document: StreamingMarkdownDocument
    get() = StreamingMarkdownDocument(
      closedBlocks = closedBlocksMutable.toList(),
      openBlocks = openBlocksCached,
    )

  fun reset() {
    lastText = ""
    committedOffset = 0
    committedIndentStack = emptyList()
    nextBlockId = 0
    closedBlocksMutable.clear()
    openBlocksCached = emptyList()
  }

  /**
   * Advances the parser with the latest streamed [text].
   * Returns `true` if one or more new closed blocks were committed in this step.
   */
  fun advance(text: String): Boolean {
    if (text == lastText) return false

    if (lastText.isNotEmpty() && !text.startsWith(lastText)) {
      reset()
    }

    val tail = MarkdownParser.parseTail(
      text = text,
      startOffset = committedOffset,
      initialIndentStack = committedIndentStack,
      nextBlockId = nextBlockId,
      quoteDepth = 0,
    )

    val addedClosed = tail.closedBlocks.isNotEmpty()
    if (addedClosed) {
      closedBlocksMutable.addAll(tail.closedBlocks)
    }
    committedOffset = tail.committedOffset
    committedIndentStack = tail.committedIndentStack
    nextBlockId = tail.nextBlockId
    openBlocksCached = tail.openBlocks
    lastText = text
    return addedClosed
  }

  /**
   * Finalizes the stream: promotes any remaining open blocks into [closedBlocks]
   * without touching already-closed block IDs or instances.
   */
  fun finalize(text: String): Boolean {
    val addedFromAdvance = advance(text)
    if (openBlocksCached.isEmpty()) return addedFromAdvance

    val rawTail = if (committedOffset < text.length) text.substring(committedOffset) else ""
    for (block in openBlocksCached) {
      closedBlocksMutable += ClosedBlock(
        id = nextBlockId++,
        rawText = rawTail,
        block = block,
      )
    }
    committedOffset = text.length
    openBlocksCached = emptyList()
    return true
  }
}
