package dev.aegon.chat.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalFontFamilyResolver
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.MultiParagraphIntrinsics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.intl.LocaleList
import androidx.compose.ui.text.style.Hyphens
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.aegon.chat.markdown.ClosedBlock
import dev.aegon.chat.markdown.IncrementalMarkdownParser
import dev.aegon.chat.markdown.ListMarker
import dev.aegon.chat.markdown.MarkdownBlock
import dev.aegon.chat.markdown.MarkdownInline
import dev.aegon.chat.markdown.TextAlignMode
import dev.aegon.chat.ui.components.CardShape
import dev.aegon.chat.ui.components.HexDot
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import dev.aegon.chat.ui.theme.LocalReducedMotion
import dev.aegon.chat.ui.theme.MonoFamily
import kotlinx.coroutines.delay
import kotlin.math.ceil

@Immutable
internal data class ClosedBlocksSnapshot(
  val blocks: List<ClosedBlock>,
) {
  companion object {
    val EMPTY = ClosedBlocksSnapshot(emptyList())
  }
}

@Immutable
internal data class OpenBlocksSnapshot(
  val blocks: List<MarkdownBlock>,
  val precedingBlock: MarkdownBlock?,
) {
  companion object {
    val EMPTY = OpenBlocksSnapshot(emptyList(), null)
  }
}

@Stable
internal class MarkdownStreamController {
  private val parser = IncrementalMarkdownParser()
  private var lastText: String? = null
  private var lastIsStreaming: Boolean? = null

  var closedSnapshot: ClosedBlocksSnapshot by mutableStateOf(ClosedBlocksSnapshot.EMPTY)
    private set

  var openSnapshot: OpenBlocksSnapshot by mutableStateOf(OpenBlocksSnapshot.EMPTY)
    private set

  fun sync(text: String, isStreaming: Boolean) {
    if (text == lastText && isStreaming == lastIsStreaming) return

    val closedChanged = if (isStreaming) {
      parser.advance(text)
    } else {
      parser.finalize(text)
    }

    if (closedChanged || (lastText != null && parser.closedBlocks.size != closedSnapshot.blocks.size)) {
      closedSnapshot = ClosedBlocksSnapshot(parser.closedBlocks.toList())
    }

    val nextOpen = if (isStreaming) {
      OpenBlocksSnapshot(
        blocks = parser.openBlocks,
        precedingBlock = parser.closedBlocks.lastOrNull()?.block,
      )
    } else {
      OpenBlocksSnapshot.EMPTY
    }
    if (nextOpen != openSnapshot) {
      openSnapshot = nextOpen
    }

    lastText = text
    lastIsStreaming = isStreaming
  }
}

@Composable
fun MarkdownAnswer(
  messageId: Long,
  text: String,
  isStreaming: Boolean,
  modifier: Modifier = Modifier,
) {
  val controller = remember(messageId) { MarkdownStreamController() }
  controller.sync(text = text, isStreaming = isStreaming)

  Column(modifier = modifier.fillMaxWidth()) {
    ClosedBlocksSection(controller = controller)
    OpenBlocksLeaf(controller = controller)
  }
}

@Composable
private fun ClosedBlocksSection(controller: MarkdownStreamController) {
  val blocks = controller.closedSnapshot.blocks
  for (i in blocks.indices) {
    val entry = blocks[i]
    val prevBlock = if (i > 0) blocks[i - 1].block else null
    key(entry.id) {
      ClosedBlockView(entry = entry, prevBlock = prevBlock)
    }
  }
}

@Composable
private fun ClosedBlockView(
  entry: ClosedBlock,
  prevBlock: MarkdownBlock?,
) {
  val topSpace = blockTopSpacing(prev = prevBlock, current = entry.block)
  if (topSpace > 0.dp) {
    Spacer(modifier = Modifier.height(topSpace))
  }
  val block = remember(entry.rawText, entry.block) { entry.block }
  MarkdownBlockView(block = block, muted = false)
}

@Composable
private fun OpenBlocksLeaf(controller: MarkdownStreamController) {
  val snapshot = controller.openSnapshot
  val blocks = snapshot.blocks
  if (blocks.isEmpty()) return

  val caret = rememberCaret()
  var prev = snapshot.precedingBlock
  for (i in blocks.indices) {
    val block = blocks[i]
    val topSpace = blockTopSpacing(prev = prev, current = block)
    if (topSpace > 0.dp) {
      Spacer(modifier = Modifier.height(topSpace))
    }
    MarkdownBlockView(block = block, muted = false, caret = caret.takeIf { i == blocks.lastIndex })
    prev = block
  }
}

@Stable
private class Caret(val color: Color) {
  var visible by mutableStateOf(true)
}

@Composable
private fun rememberCaret(): Caret {
  val color = Aegon.colors.signalText
  val caret = remember(color) { Caret(color) }
  val blinks = !LocalReducedMotion.current
  LaunchedEffect(caret, blinks) {
    caret.visible = true
    while (blinks) {
      delay(CARET_BLINK_MS)
      caret.visible = !caret.visible
    }
  }
  return caret
}

@Stable
private class CaretAnchor {
  var layout: TextLayoutResult? by mutableStateOf(null)
}

private fun Modifier.drawCaret(caret: Caret?, anchor: CaretAnchor): Modifier =
  if (caret == null) {
    this
  } else {
    drawWithContent {
      drawContent()
      val layout = anchor.layout ?: return@drawWithContent
      if (!caret.visible) return@drawWithContent
      val end = layout.getCursorRect(layout.layoutInput.text.length)
      drawRect(
        color = caret.color,
        topLeft = Offset(end.left + 3.dp.toPx(), end.center.y - 8.sp.toPx()),
        size = Size(7.dp.toPx(), 16.sp.toPx()),
      )
    }
  }

private const val CARET_BLINK_MS = 500L

private fun blockTopSpacing(prev: MarkdownBlock?, current: MarkdownBlock): Dp {
  if (prev == null) return 0.dp
  return when {
    current is MarkdownBlock.Heading -> when (current.level) {
      1 -> 14.dp
      2 -> 12.dp
      3 -> 10.dp
      else -> 8.dp
    }
    prev is MarkdownBlock.ListItem && current is MarkdownBlock.ListItem -> 4.dp
    prev is MarkdownBlock.Heading -> 6.dp
    else -> 10.dp
  }
}

@Composable
private fun MarkdownBlockView(
  block: MarkdownBlock,
  muted: Boolean,
  caret: Caret? = null,
) {
  when (block) {
    is MarkdownBlock.Paragraph -> ParagraphBlockView(block = block, muted = muted, caret = caret)
    is MarkdownBlock.Heading -> HeadingBlockView(block = block, muted = muted, caret = caret)
    is MarkdownBlock.ListItem -> ListItemBlockView(block = block, muted = muted, caret = caret)
    is MarkdownBlock.CodeBlock -> CodeBlockView(block = block)
    is MarkdownBlock.BlockQuote -> BlockQuoteView(block = block, caret = caret)
    MarkdownBlock.HorizontalRule -> HorizontalRuleView()
    is MarkdownBlock.Table -> TableBlockView(block = block, isOpen = caret != null)
  }
}

@Composable
private fun ParagraphBlockView(
  block: MarkdownBlock.Paragraph,
  muted: Boolean,
  caret: Caret?,
) {
  val anchor = remember { CaretAnchor() }
  val colors = MaterialTheme.colorScheme
  val baseStyle = MaterialTheme.typography.bodyLarge
  val textColor = if (muted) colors.onSurfaceVariant else colors.onSurface
  val annotated = remember(block.inlines, colors) {
    buildMarkdownAnnotatedString(
      inlines = block.inlines,
      colors = colors,
      codeFontSize = 13.sp,
    )
  }
  Text(
    text = annotated,
    onTextLayout = { anchor.layout = it },
    style = baseStyle.copy(
      color = textColor,
      lineHeight = 23.sp,
    ),
    modifier = Modifier.fillMaxWidth().drawCaret(caret, anchor),
  )
}

@Composable
private fun HeadingBlockView(
  block: MarkdownBlock.Heading,
  muted: Boolean,
  caret: Caret?,
) {
  val anchor = remember { CaretAnchor() }
  val colors = MaterialTheme.colorScheme
  val typography = MaterialTheme.typography
  val baseStyle = when (block.level) {
    1 -> typography.titleLarge.copy(fontSize = 19.sp, lineHeight = 25.sp)
    2 -> typography.titleMedium.copy(fontSize = 17.sp, lineHeight = 23.sp)
    3 -> typography.titleSmall.copy(fontSize = 16.sp, lineHeight = 22.sp)
    4 -> typography.titleSmall
    5 -> typography.titleSmall.copy(fontSize = 14.sp)
    else -> typography.labelLarge.copy(fontWeight = FontWeight.Medium)
  }
  val color = if (muted || block.level >= 5) colors.onSurfaceVariant else colors.onSurface
  val codeSize = (baseStyle.fontSize.value * 0.85f).coerceAtLeast(11f).sp

  val annotated = remember(block.inlines, colors, codeSize) {
    buildMarkdownAnnotatedString(
      inlines = block.inlines,
      colors = colors,
      codeFontSize = codeSize,
    )
  }
  Text(
    text = annotated,
    onTextLayout = { anchor.layout = it },
    style = baseStyle.copy(color = color),
    modifier = Modifier.fillMaxWidth().drawCaret(caret, anchor),
  )
}

@Composable
private fun ListItemBlockView(
  block: MarkdownBlock.ListItem,
  muted: Boolean,
  caret: Caret?,
) {
  val anchor = remember { CaretAnchor() }
  val colors = MaterialTheme.colorScheme
  val bodyStyle = MaterialTheme.typography.bodyLarge
  val textColor = if (muted) colors.onSurfaceVariant else colors.onSurface
  val indentDp = (block.depth * 18).dp
  val marker = block.marker
  val markerMinWidth = when (block.marker) {
    ListMarker.Bullet -> 16.dp
    is ListMarker.Ordered -> 24.dp
  }
  val annotated = remember(block.inlines, colors) {
    buildMarkdownAnnotatedString(
      inlines = block.inlines,
      colors = colors,
      codeFontSize = 13.sp,
    )
  }

  Row(
    modifier = Modifier
      .fillMaxWidth()
      .padding(start = indentDp),
  ) {
    when (marker) {
      ListMarker.Bullet -> Box(
        modifier = Modifier
          .width(markerMinWidth)
          .height(with(LocalDensity.current) { 23.sp.toDp() }),
        contentAlignment = Alignment.CenterStart,
      ) {
        HexDot(
          color = if (block.depth == 0) colors.onSurfaceVariant else colors.outlineVariant,
          width = 6.dp,
          height = 7.dp,
        )
      }
      is ListMarker.Ordered -> Text(
        text = marker.label,
        style = AegonType.monoValue.copy(color = colors.onSurfaceVariant, lineHeight = 23.sp),
        modifier = Modifier
          .widthIn(min = markerMinWidth)
          .padding(end = 6.dp),
      )
    }
    Text(
      text = annotated,
      onTextLayout = { anchor.layout = it },
      style = bodyStyle.copy(
        color = textColor,
        lineHeight = 23.sp,
      ),
      modifier = Modifier.weight(1f).drawCaret(caret, anchor),
    )
  }
}

@Composable
private fun CodeBlockView(block: MarkdownBlock.CodeBlock) {
  val colors = MaterialTheme.colorScheme
  val shape = CardShape
  Column(
    modifier = Modifier
      .fillMaxWidth()
      .clip(shape)
      .background(colors.surfaceContainer)
      .border(1.dp, colors.outlineVariant, shape),
  ) {
    if (!block.language.isNullOrBlank()) {
      Text(
        text = block.language,
        style = MaterialTheme.typography.labelSmall,
        color = colors.onSurfaceVariant,
        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
      )
      HorizontalDivider(color = colors.outlineVariant, thickness = 1.dp)
    }
    Box(
      modifier = Modifier
        .fillMaxWidth()
        .horizontalScroll(rememberScrollState())
        .padding(horizontal = 12.dp, vertical = 10.dp),
    ) {
      Text(
        text = block.code,
        style = AegonType.code,
        color = colors.onSurface,
        softWrap = false,
      )
    }
  }
}

@Composable
private fun BlockQuoteView(
  block: MarkdownBlock.BlockQuote,
  caret: Caret? = null,
) {
  val ruleColor = Aegon.colors.signalText
  Column(
    modifier = Modifier
      .fillMaxWidth()
      .drawBehind {
        val strokePx = 2.dp.toPx()
        drawRoundRect(
          color = ruleColor,
          topLeft = Offset.Zero,
          size = Size(strokePx, size.height),
          cornerRadius = CornerRadius(strokePx / 2f, strokePx / 2f),
        )
      }
      .padding(start = 14.dp, top = 2.dp, bottom = 2.dp),
  ) {
    for (i in block.blocks.indices) {
      val child = block.blocks[i]
      val prev = if (i > 0) block.blocks[i - 1] else null
      val topSpace = blockTopSpacing(prev = prev, current = child)
      if (topSpace > 0.dp) {
        Spacer(modifier = Modifier.height(topSpace))
      }
      MarkdownBlockView(
        block = child,
        muted = true,
        caret = caret.takeIf { i == block.blocks.lastIndex },
      )
    }
  }
}

@Composable
private fun HorizontalRuleView() {
  HorizontalDivider(
    modifier = Modifier
      .fillMaxWidth()
      .padding(vertical = 4.dp),
    thickness = 1.dp,
    color = MaterialTheme.colorScheme.outlineVariant,
  )
}

private data class CellCacheKey(
  val inlines: List<MarkdownInline>,
  val isHeader: Boolean,
)

private class MeasuredCell(
  val annotated: AnnotatedString,
  val loPx: Float,
  val measure: CellMeasure,
)

private class TableMeasureCache {
  var entries: Map<CellCacheKey, MeasuredCell> = emptyMap()
}

private class TableStreamFitHolder {
  var state: TableStreamFitState? = null
}

private val ENGLISH_LOCALE_LIST = LocaleList("en")

@Composable
private fun TableBlockView(
  block: MarkdownBlock.Table,
  isOpen: Boolean,
) {
  val colCount = block.headers.size
  if (colCount == 0) return

  val density = LocalDensity.current
  val fontFamilyResolver = LocalFontFamilyResolver.current
  val colors = MaterialTheme.colorScheme

  BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
    val maxWidthPx = constraints.maxWidth
    if (maxWidthPx <= 0) return@BoxWithConstraints

    val maxWidthDp = with(density) { maxWidthPx.toDp().value }
    val gutterPx = with(density) { TABLE_GUTTER_DP.dp.roundToPx() }
    val gutterDp = with(density) { gutterPx.toDp() }
    val cellSp = tableCellSp(colCount, maxWidthDp, density.fontScale)
    val emDp = with(density) { cellSp.sp.toDp().value }

    val headerStyle = AegonType.segment.copy(color = colors.onSurfaceVariant)
    val headerCodeSp = 11.sp
    val bodyStyle = if (cellSp == 12) {
      AegonType.caption.copy(lineHeight = 17.sp, color = colors.onSurface)
    } else {
      AegonType.small.copy(color = colors.onSurface)
    }
    val bodyCodeSp = if (cellSp == 12) 11.sp else 12.sp

    val measureCache = remember(density, fontFamilyResolver, colors, cellSp) { TableMeasureCache() }
    val streamHolder = remember(block.headers, maxWidthPx, density) { TableStreamFitHolder() }

    val previousEntries = measureCache.entries
    val nextEntries = HashMap<CellCacheKey, MeasuredCell>(previousEntries.size.coerceAtLeast(colCount * 4))

    fun measure(inlines: List<MarkdownInline>, isHeader: Boolean): MeasuredCell {
      val key = CellCacheKey(inlines = inlines, isHeader = isHeader)
      previousEntries[key]?.let { cached ->
        nextEntries[key] = cached
        return cached
      }
      nextEntries[key]?.let { cached ->
        return cached
      }
      val style = if (isHeader) headerStyle else bodyStyle
      val codeSp = if (isHeader) headerCodeSp else bodyCodeSp
      val annotated = buildMarkdownAnnotatedString(inlines, colors, codeFontSize = codeSp)
      val loPx: Float
      val hiPx: Float
      if (annotated.isEmpty()) {
        loPx = 0f
        hiPx = 0f
      } else {
        val intrinsics = MultiParagraphIntrinsics(
          annotatedString = annotated,
          style = style,
          placeholders = emptyList(),
          density = density,
          fontFamilyResolver = fontFamilyResolver,
        )
        loPx = ceil(intrinsics.minIntrinsicWidth)
        hiPx = ceil(intrinsics.maxIntrinsicWidth)
      }
      val measured = MeasuredCell(
        annotated = annotated,
        loPx = loPx,
        measure = CellMeasure(
          lo = loPx / density.density,
          hi = hiPx / density.density,
          charCount = annotated.length,
          isHeader = isHeader,
        ),
      )
      nextEntries[key] = measured
      return measured
    }

    val measuredHeaders = List(colCount) { col ->
      measure(block.headers[col], isHeader = true)
    }
    val measuredBodyRows = block.rows.map { row ->
      List(colCount) { col ->
        measure(row.getOrNull(col).orEmpty(), isHeader = false)
      }
    }
    measureCache.entries = nextEntries

    val allCols = List(colCount) { col ->
      buildList(1 + measuredBodyRows.size) {
        add(measuredHeaders[col].measure)
        for (row in measuredBodyRows) {
          add(row[col].measure)
        }
      }
    }

    val fitResult = if (isOpen) {
      val doneRowCount = (measuredBodyRows.size - 1).coerceAtLeast(0)
      val doneCols = if (measuredBodyRows.isEmpty()) {
        allCols
      } else {
        List(colCount) { col ->
          buildList(1 + doneRowCount) {
            add(measuredHeaders[col].measure)
            for (r in 0 until doneRowCount) {
              add(measuredBodyRows[r][col].measure)
            }
          }
        }
      }
      val nextState = tableStreamFit(
        state = streamHolder.state,
        doneColumns = doneCols,
        allColumns = allCols,
        doneRowCount = doneRowCount,
        maxWidthDp = maxWidthDp,
        emDp = emDp,
      )
      streamHolder.state = nextState
      nextState.result
    } else {
      streamHolder.state = null
      tableFit(
        demand = tableDemand(allCols, emDp),
        maxWidthDp = maxWidthDp,
        emDp = emDp,
      )
    }

    val colWidthsPx = roundTableColumnWidthsPx(
      widthsDp = fitResult.widthsDp,
      density = density.density,
      maxWidthPx = maxWidthPx,
      gutterPx = gutterPx,
      scroll = fitResult.scroll,
    )
    val totalWidthPx = colWidthsPx.sum() + gutterPx * (colCount - 1)

    if (fitResult.scroll) {
      val scrollState = rememberScrollState()
      val fadeColor = colors.background
      Box(
        modifier = Modifier
          .fillMaxWidth()
          .drawWithContent {
            drawContent()
            val fadePx = 28.dp.toPx().coerceAtMost(size.width / 2f)
            if (fadePx <= 0f) return@drawWithContent
            if (scrollState.canScrollForward) {
              val startX = size.width - fadePx
              drawRect(
                brush = Brush.horizontalGradient(
                  colors = listOf(Color.Transparent, fadeColor),
                  startX = startX,
                  endX = size.width,
                ),
                topLeft = Offset(startX, 0f),
                size = Size(fadePx, size.height),
              )
            }
            if (scrollState.canScrollBackward) {
              drawRect(
                brush = Brush.horizontalGradient(
                  colors = listOf(fadeColor, Color.Transparent),
                  startX = 0f,
                  endX = fadePx,
                ),
                topLeft = Offset(0f, 0f),
                size = Size(fadePx, size.height),
              )
            }
          },
      ) {
        Box(
          modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(scrollState),
        ) {
          TableContent(
            alignments = block.alignments,
            headerCells = measuredHeaders,
            bodyRows = measuredBodyRows,
            headerStyle = headerStyle,
            bodyStyle = bodyStyle,
            colWidthsPx = colWidthsPx,
            gutterDp = gutterDp,
            step = fitResult.step,
            modifier = Modifier.width(with(density) { totalWidthPx.toDp() }),
          )
        }
      }
    } else {
      TableContent(
        alignments = block.alignments,
        headerCells = measuredHeaders,
        bodyRows = measuredBodyRows,
        headerStyle = headerStyle,
        bodyStyle = bodyStyle,
        colWidthsPx = colWidthsPx,
        gutterDp = gutterDp,
        step = fitResult.step,
        modifier = Modifier.fillMaxWidth(),
      )
    }
  }
}

@Composable
private fun TableContent(
  alignments: List<TextAlignMode>,
  headerCells: List<MeasuredCell>,
  bodyRows: List<List<MeasuredCell>>,
  headerStyle: TextStyle,
  bodyStyle: TextStyle,
  colWidthsPx: IntArray,
  gutterDp: Dp,
  step: TableFitStep,
  modifier: Modifier = Modifier,
) {
  val density = LocalDensity.current
  val colors = MaterialTheme.colorScheme
  Column(modifier = modifier) {
    Row(
      modifier = Modifier
        .fillMaxWidth()
        .padding(bottom = 7.dp),
      horizontalArrangement = Arrangement.spacedBy(gutterDp),
      verticalAlignment = Alignment.Bottom,
    ) {
      for (col in headerCells.indices) {
        val cell = headerCells[col]
        val widthPx = colWidthsPx[col]
        val align = alignments.getOrElse(col) { TextAlignMode.START }.toComposeTextAlign()
        val hyphenate = step == TableFitStep.SQUEEZE && cell.loPx > widthPx
        Text(
          text = cell.annotated,
          style = headerStyle.copy(
            textAlign = align,
            hyphens = if (hyphenate) Hyphens.Auto else Hyphens.None,
            localeList = if (hyphenate) ENGLISH_LOCALE_LIST else null,
          ),
          modifier = Modifier.width(with(density) { widthPx.toDp() }),
        )
      }
    }

    HorizontalDivider(
      modifier = Modifier.fillMaxWidth(),
      thickness = 1.dp,
      color = colors.onSurfaceVariant.copy(alpha = 0.55f),
    )

    for (rowIdx in bodyRows.indices) {
      if (rowIdx > 0) {
        HorizontalDivider(
          modifier = Modifier.fillMaxWidth(),
          thickness = 1.dp,
          color = colors.outlineVariant,
        )
      }
      val row = bodyRows[rowIdx]
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .padding(vertical = 8.dp),
        horizontalArrangement = Arrangement.spacedBy(gutterDp),
        verticalAlignment = Alignment.Top,
      ) {
        for (col in headerCells.indices) {
          val cell = row[col]
          val widthPx = colWidthsPx[col]
          val align = alignments.getOrElse(col) { TextAlignMode.START }.toComposeTextAlign()
          val hyphenate = step == TableFitStep.SQUEEZE && cell.loPx > widthPx
          Text(
            text = cell.annotated,
            style = bodyStyle.copy(
              textAlign = align,
              hyphens = if (hyphenate) Hyphens.Auto else Hyphens.None,
              localeList = if (hyphenate) ENGLISH_LOCALE_LIST else null,
            ),
            modifier = Modifier.width(with(density) { widthPx.toDp() }),
          )
        }
      }
    }
  }
}

private fun TextAlignMode.toComposeTextAlign(): TextAlign = when (this) {
  TextAlignMode.START -> TextAlign.Start
  TextAlignMode.CENTER -> TextAlign.Center
  TextAlignMode.END -> TextAlign.End
}

internal fun buildMarkdownAnnotatedString(
  inlines: List<MarkdownInline>,
  colors: ColorScheme,
  codeFontSize: TextUnit,
): AnnotatedString = buildAnnotatedString {
  fun appendNodes(nodes: List<MarkdownInline>) {
    for (node in nodes) {
      when (node) {
        is MarkdownInline.Text -> append(node.text)
        is MarkdownInline.Bold -> {
          pushStyle(SpanStyle(fontWeight = FontWeight.Bold))
          appendNodes(node.children)
          pop()
        }
        is MarkdownInline.Italic -> {
          pushStyle(SpanStyle(fontStyle = FontStyle.Italic))
          appendNodes(node.children)
          pop()
        }
        is MarkdownInline.Strikethrough -> {
          pushStyle(
            SpanStyle(
              textDecoration = TextDecoration.LineThrough,
              color = colors.onSurfaceVariant,
            ),
          )
          appendNodes(node.children)
          pop()
        }
        is MarkdownInline.Code -> {
          pushStyle(
            SpanStyle(
              fontFamily = MonoFamily,
              fontSize = codeFontSize,
              background = colors.surfaceContainer,
              color = colors.onSurface,
            ),
          )
          append(node.code)
          pop()
        }
        is MarkdownInline.Link -> {
          pushStyle(
            SpanStyle(
              color = colors.onSurface,
              textDecoration = TextDecoration.Underline,
            ),
          )
          appendNodes(node.children)
          pop()
        }
      }
    }
  }
  appendNodes(inlines)
}
