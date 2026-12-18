package dev.aegon.chat.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Box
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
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
import dev.aegon.chat.markdown.plainText
import dev.aegon.chat.ui.components.CardShape
import dev.aegon.chat.ui.components.HexDot
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import dev.aegon.chat.ui.theme.LocalReducedMotion
import dev.aegon.chat.ui.theme.MonoFamily
import kotlinx.coroutines.delay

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

/**
 * The yellow block that marks where the next token lands. It is drawn over the text instead of being
 * part of it, so it never changes line breaks or heights. It blinks, or holds still with reduced motion.
 */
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

/** Layout of the block the caret is on. */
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
    is MarkdownBlock.BlockQuote -> BlockQuoteView(block = block)
    MarkdownBlock.HorizontalRule -> HorizontalRuleView()
    is MarkdownBlock.Table -> TableBlockView(block = block)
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
      // Small hexagon bullet, centred on the first line at any font scale; nested levels are quieter.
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
private fun BlockQuoteView(block: MarkdownBlock.BlockQuote) {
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
      MarkdownBlockView(block = child, muted = true)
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

@Composable
private fun TableBlockView(block: MarkdownBlock.Table) {
  val colors = MaterialTheme.colorScheme
  val shape = CardShape
  val colCount = block.headers.size
  if (colCount == 0) return

  // Widths are estimated from the text length, so they have to grow with the font scale too.
  val fontScale = LocalDensity.current.fontScale
  val columnWidths = remember(block, fontScale) {
    List(colCount) { col ->
      var maxChars = block.headers[col].plainText().length
      for (row in block.rows) {
        val len = row.getOrNull(col)?.plainText()?.length ?: 0
        if (len > maxChars) maxChars = len
      }
      (maxChars * 8.5f * fontScale + 28f).dp.coerceIn(76.dp, 220.dp * fontScale)
    }
  }
  val totalWidth = remember(columnWidths) {
    columnWidths.fold(0.dp) { acc, w -> acc + w }
  }

  Box(
    modifier = Modifier
      .clip(shape)
      .border(1.dp, colors.outlineVariant, shape)
      .horizontalScroll(rememberScrollState()),
  ) {
    Column(modifier = Modifier.width(totalWidth)) {
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .background(colors.surfaceContainer),
      ) {
        for (col in 0 until colCount) {
          val align = block.alignments.getOrElse(col) { TextAlignMode.START }.toComposeTextAlign()
          val headerAnnotated = remember(block.headers[col], colors) {
            buildMarkdownAnnotatedString(block.headers[col], colors, codeFontSize = 12.sp)
          }
          Text(
            text = headerAnnotated,
            style = AegonType.buttonSmall.copy(
              fontWeight = FontWeight.SemiBold,
              color = colors.onSurface,
              textAlign = align,
            ),
            modifier = Modifier
              .width(columnWidths[col])
              .padding(horizontal = 10.dp, vertical = 8.dp),
          )
        }
      }

      for (row in block.rows) {
        HorizontalDivider(color = colors.outlineVariant, thickness = 1.dp)
        Row(modifier = Modifier.fillMaxWidth()) {
          for (col in 0 until colCount) {
            val align = block.alignments.getOrElse(col) { TextAlignMode.START }.toComposeTextAlign()
            val cellInlines = row.getOrNull(col).orEmpty()
            val cellAnnotated = remember(cellInlines, colors) {
              buildMarkdownAnnotatedString(cellInlines, colors, codeFontSize = 12.5.sp)
            }
            Text(
              text = cellAnnotated,
              style = AegonType.small.copy(
                color = colors.onSurface,
                textAlign = align,
              ),
              modifier = Modifier
                .width(columnWidths[col])
                .padding(horizontal = 10.dp, vertical = 7.dp),
            )
          }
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
