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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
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

  var prev = snapshot.precedingBlock
  for (i in blocks.indices) {
    val block = blocks[i]
    val topSpace = blockTopSpacing(prev = prev, current = block)
    if (topSpace > 0.dp) {
      Spacer(modifier = Modifier.height(topSpace))
    }
    MarkdownBlockView(block = block, muted = false)
    prev = block
  }
}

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
) {
  when (block) {
    is MarkdownBlock.Paragraph -> ParagraphBlockView(block = block, muted = muted)
    is MarkdownBlock.Heading -> HeadingBlockView(block = block, muted = muted)
    is MarkdownBlock.ListItem -> ListItemBlockView(block = block, muted = muted)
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
) {
  val colors = MaterialTheme.colorScheme
  val baseStyle = MaterialTheme.typography.bodyLarge
  val textColor = if (muted) colors.onSurfaceVariant else colors.onSurface
  val annotated = remember(block.inlines, colors) {
    buildMarkdownAnnotatedString(
      inlines = block.inlines,
      colors = colors,
      codeFontSize = 13.5.sp,
    )
  }
  Text(
    text = annotated,
    style = baseStyle.copy(
      color = textColor,
      lineHeight = 24.sp,
    ),
    modifier = Modifier.fillMaxWidth(),
  )
}

@Composable
private fun HeadingBlockView(
  block: MarkdownBlock.Heading,
  muted: Boolean,
) {
  val colors = MaterialTheme.colorScheme
  val typography = MaterialTheme.typography
  val baseStyle = when (block.level) {
    1 -> typography.titleLarge.copy(fontWeight = FontWeight.SemiBold)
    2 -> typography.titleMedium.copy(fontWeight = FontWeight.SemiBold, fontSize = 18.sp)
    3 -> typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
    4 -> typography.titleSmall.copy(fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
    5 -> typography.titleSmall.copy(fontWeight = FontWeight.SemiBold)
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
    style = baseStyle.copy(color = color),
    modifier = Modifier.fillMaxWidth(),
  )
}

@Composable
private fun ListItemBlockView(
  block: MarkdownBlock.ListItem,
  muted: Boolean,
) {
  val colors = MaterialTheme.colorScheme
  val bodyStyle = MaterialTheme.typography.bodyLarge
  val textColor = if (muted) colors.onSurfaceVariant else colors.onSurface
  val indentDp = (block.depth * 18).dp
  val markerText = when (val m = block.marker) {
    ListMarker.Bullet -> when (block.depth) {
      0 -> "•"
      1 -> "◦"
      else -> "▪"
    }
    is ListMarker.Ordered -> m.label
  }
  val markerMinWidth = when (block.marker) {
    ListMarker.Bullet -> 16.dp
    is ListMarker.Ordered -> 24.dp
  }
  val annotated = remember(block.inlines, colors) {
    buildMarkdownAnnotatedString(
      inlines = block.inlines,
      colors = colors,
      codeFontSize = 13.5.sp,
    )
  }

  Row(
    modifier = Modifier
      .fillMaxWidth()
      .padding(start = indentDp),
  ) {
    Text(
      text = markerText,
      style = bodyStyle.copy(
        color = colors.onSurfaceVariant,
        lineHeight = 24.sp,
      ),
      modifier = Modifier
        .widthIn(min = markerMinWidth)
        .padding(end = 6.dp),
    )
    Text(
      text = annotated,
      style = bodyStyle.copy(
        color = textColor,
        lineHeight = 24.sp,
      ),
      modifier = Modifier.weight(1f),
    )
  }
}

@Composable
private fun CodeBlockView(block: MarkdownBlock.CodeBlock) {
  val colors = MaterialTheme.colorScheme
  val shape = RoundedCornerShape(10.dp)
  Column(
    modifier = Modifier
      .fillMaxWidth()
      .clip(shape)
      .background(colors.surfaceContainerHighest)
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
        style = TextStyle(
          fontFamily = FontFamily.Monospace,
          fontSize = 13.sp,
          lineHeight = 19.sp,
          color = colors.onSurface,
        ),
        softWrap = false,
      )
    }
  }
}

@Composable
private fun BlockQuoteView(block: MarkdownBlock.BlockQuote) {
  val ruleColor = MaterialTheme.colorScheme.outline
  Column(
    modifier = Modifier
      .fillMaxWidth()
      .drawBehind {
        val strokePx = 3.dp.toPx()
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
  val shape = RoundedCornerShape(8.dp)
  val colCount = block.headers.size
  if (colCount == 0) return

  val columnWidths = remember(block) {
    List(colCount) { col ->
      var maxChars = block.headers[col].plainText().length
      for (row in block.rows) {
        val len = row.getOrNull(col)?.plainText()?.length ?: 0
        if (len > maxChars) maxChars = len
      }
      (maxChars * 8.5f + 28f).dp.coerceIn(76.dp, 220.dp)
    }
  }
  val totalWidth = remember(columnWidths) {
    columnWidths.fold(0.dp) { acc, w -> acc + w }
  }

  Box(
    modifier = Modifier
      .fillMaxWidth()
      .clip(shape)
      .border(1.dp, colors.outlineVariant, shape)
      .horizontalScroll(rememberScrollState()),
  ) {
    Column(modifier = Modifier.width(totalWidth)) {
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .background(colors.surfaceContainerHigh),
      ) {
        for (col in 0 until colCount) {
          val align = block.alignments.getOrElse(col) { TextAlignMode.START }.toComposeTextAlign()
          val headerAnnotated = remember(block.headers[col], colors) {
            buildMarkdownAnnotatedString(block.headers[col], colors, codeFontSize = 12.sp)
          }
          Text(
            text = headerAnnotated,
            style = MaterialTheme.typography.labelLarge.copy(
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
              style = MaterialTheme.typography.bodyMedium.copy(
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
              fontFamily = FontFamily.Monospace,
              fontSize = codeFontSize,
              background = colors.surfaceContainerHighest,
              color = colors.onSurface,
            ),
          )
          append(node.code)
          pop()
        }
        is MarkdownInline.Link -> {
          pushStyle(
            SpanStyle(
              color = colors.primary,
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
