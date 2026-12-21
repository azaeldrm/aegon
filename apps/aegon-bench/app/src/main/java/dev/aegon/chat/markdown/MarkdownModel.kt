package dev.aegon.chat.markdown

enum class TextAlignMode {
  START,
  CENTER,
  END,
}

sealed interface MarkdownInline {
  data class Text(val text: String) : MarkdownInline
  data class Bold(val children: List<MarkdownInline>) : MarkdownInline
  data class Italic(val children: List<MarkdownInline>) : MarkdownInline
  data class Strikethrough(val children: List<MarkdownInline>) : MarkdownInline
  data class Code(val code: String) : MarkdownInline
  data class Link(val children: List<MarkdownInline>, val url: String) : MarkdownInline
}

sealed interface ListMarker {
  data object Bullet : ListMarker
  data class Ordered(val number: Int, val delimiter: Char = '.') : ListMarker {
    val label: String get() = "$number$delimiter"
  }
}

sealed interface MarkdownBlock {
  data class Paragraph(val inlines: List<MarkdownInline>) : MarkdownBlock
  data class Heading(val level: Int, val inlines: List<MarkdownInline>) : MarkdownBlock
  data class ListItem(
    val depth: Int,
    val marker: ListMarker,
    val inlines: List<MarkdownInline>,
  ) : MarkdownBlock
  data class CodeBlock(
    val language: String?,
    val code: String,
    val isClosed: Boolean = true,
  ) : MarkdownBlock
  data class BlockQuote(val blocks: List<MarkdownBlock>) : MarkdownBlock
  data object HorizontalRule : MarkdownBlock
  data class Table(
    val headers: List<List<MarkdownInline>>,
    val alignments: List<TextAlignMode>,
    val rows: List<List<List<MarkdownInline>>>,
  ) : MarkdownBlock
}

data class ClosedBlock(
  val id: Int,
  val rawText: String,
  val block: MarkdownBlock,
)

data class StreamingMarkdownDocument(
  val closedBlocks: List<ClosedBlock>,
  val openBlocks: List<MarkdownBlock>,
) {
  val allBlocks: List<MarkdownBlock>
    get() = closedBlocks.map { it.block } + openBlocks
}

fun List<MarkdownInline>.plainText(): String = buildString {
  for (node in this@plainText) {
    when (node) {
      is MarkdownInline.Text -> append(node.text)
      is MarkdownInline.Bold -> append(node.children.plainText())
      is MarkdownInline.Italic -> append(node.children.plainText())
      is MarkdownInline.Strikethrough -> append(node.children.plainText())
      is MarkdownInline.Code -> append(node.code)
      is MarkdownInline.Link -> append(node.children.plainText())
    }
  }
}
