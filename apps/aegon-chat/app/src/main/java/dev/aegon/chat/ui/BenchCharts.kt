package dev.aegon.chat.ui

import androidx.annotation.DrawableRes
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorProducer
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import dev.aegon.chat.bench.BenchEntry
import dev.aegon.chat.bench.BenchMath
import dev.aegon.chat.bench.BenchMeasurement
import dev.aegon.chat.bench.BenchPlan
import dev.aegon.chat.bench.BenchProcessor
import dev.aegon.chat.bench.BenchResult
import dev.aegon.chat.bench.BenchText
import dev.aegon.chat.bench.SpeedPoint
import dev.aegon.chat.ui.components.AegonIcon
import dev.aegon.chat.ui.components.CardShape
import dev.aegon.chat.ui.components.HexDot
import dev.aegon.chat.ui.components.topHairline
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import dev.aegon.chat.ui.theme.LocalReducedMotion
import dev.aegon.chat.ui.theme.MonoFamily
import java.util.Locale

private val GrowEase = CubicBezierEasing(0.2f, 0.7f, 0.2f, 1f)

/** Chart colour of a processor, the same as on the website: hybrid yellow, Vulkan in the text colour, Hexagon grey. */
val BenchProcessor.color: Color
  @Composable get() = when (this) {
    BenchProcessor.HYBRID -> Aegon.colors.signalText
    BenchProcessor.VULKAN -> Aegon.colors.text
    BenchProcessor.HEXAGON -> if (Aegon.colors.isDark) Color(0xFF85888B) else Color(0xFF85867F)
    BenchProcessor.CPU -> if (Aegon.colors.isDark) Color(0xFF5FA8E0) else Color(0xFF2468A0)
  }

internal object BenchType {
  val big = number(34.sp, (-0.04).em)
  val sheet = number(24.sp, (-0.02).em)
  val card = number(20.sp, (-0.02).em)
  val value = number(13.sp, 0.em)

  private fun number(size: TextUnit, tracking: TextUnit) = TextStyle(
    fontFamily = MonoFamily,
    fontWeight = FontWeight.Medium,
    fontSize = size,
    lineHeight = size * 1.15f,
    letterSpacing = tracking,
  )
}

/** Small hexagon and a spaced label above a group. */
@Composable
internal fun BenchLabel(text: String, modifier: Modifier = Modifier) {
  Row(
    modifier = modifier.padding(bottom = 8.dp),
    horizontalArrangement = Arrangement.spacedBy(8.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    HexDot(Aegon.colors.line, width = 6.dp, height = 7.dp)
    Text(
      text.uppercase(Locale.US),
      style = AegonType.label,
      color = Aegon.colors.textMuted,
      modifier = Modifier.semantics { heading() },
    )
  }
}

/** A title on the left and what the numbers mean on the right, below it when there is no room. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun ChartTitle(title: String, note: String, modifier: Modifier = Modifier, style: TextStyle = AegonType.sheetTitle) {
  FlowRow(modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
    Text(
      title,
      style = style,
      color = Aegon.colors.text,
      modifier = Modifier.alignByBaseline().padding(end = 10.dp).semantics { heading() },
    )
    Text(note, style = AegonType.caption, color = Aegon.colors.textMuted, modifier = Modifier.alignByBaseline())
  }
}

/** Widest of [texts] in [style]. Measured, because Android does not enlarge every text size equally. */
@Composable
private fun widestOf(texts: List<String>, style: TextStyle): Dp {
  val measurer = rememberTextMeasurer()
  val density = LocalDensity.current
  return remember(texts, style, density) {
    with(density) {
      texts.maxOf { measurer.measure(it, style, softWrap = false, maxLines = 1, density = density).size.width }.toDp() + 1.dp
    }
  }
}

/** A number that shrinks a little rather than running past its box, with its unit. */
@Composable
internal fun NumberWithUnit(
  value: String,
  unit: String,
  style: TextStyle,
  unitSize: TextUnit,
  modifier: Modifier = Modifier,
  color: () -> Color = { Color.Unspecified },
) {
  val base = Aegon.colors.text
  Row(modifier) {
    BasicText(
      text = value,
      style = style,
      color = ColorProducer { color().takeIf { it != Color.Unspecified } ?: base },
      maxLines = 1,
      softWrap = false,
      autoSize = TextAutoSize.StepBased(minFontSize = 12.sp, maxFontSize = style.fontSize, stepSize = 1.sp),
      modifier = Modifier.weight(1f, fill = false).alignByBaseline(),
    )
    Text(
      unit,
      style = AegonType.monoMeta.copy(fontSize = unitSize),
      color = Aegon.colors.textMuted,
      maxLines = 1,
      softWrap = false,
      modifier = Modifier.padding(start = 4.dp).alignByBaseline(),
    )
  }
}

/** Two cells side by side, or one below the other when the text is too large for that. */
@Composable
internal fun TwoColumns(
  count: Int,
  modifier: Modifier = Modifier,
  gap: Dp = 8.dp,
  rowGap: Dp = gap,
  minWidth: Dp = 260.dp,
  cell: @Composable (Int) -> Unit,
) {
  val fontScale = LocalDensity.current.fontScale
  BoxWithConstraints(modifier.fillMaxWidth()) {
    val columns = if (count == 1 || maxWidth / fontScale < minWidth) 1 else 2
    Column(verticalArrangement = Arrangement.spacedBy(rowGap)) {
      for (row in (0 until count).chunked(columns)) {
        Row(horizontalArrangement = Arrangement.spacedBy(gap)) {
          row.forEach { Box(Modifier.weight(1f)) { cell(it) } }
          if (row.size < columns) Box(Modifier.weight(1f))
        }
      }
    }
  }
}

@Composable
internal fun MetricCard(
  @DrawableRes icon: Int,
  label: String,
  value: String,
  unit: String,
  note: String,
  active: Boolean,
  modifier: Modifier = Modifier,
  /** False while the number changes all the time, so a screen reader is not flooded. */
  readValue: Boolean = true,
) {
  val c = Aegon.colors
  Column(
    modifier = modifier
      .fillMaxWidth()
      .background(c.surface, CardShape)
      .border(1.dp, if (active) c.signalText else Color.Transparent, CardShape)
      .drawBehind {
        val arm = 7.dp.toPx()
        val half = 0.5.dp.toPx()
        val ink = c.textMuted.copy(alpha = 0.7f)
        drawLine(ink, Offset(0f, half), Offset(arm, half), 1.dp.toPx())
        drawLine(ink, Offset(half, 0f), Offset(half, arm), 1.dp.toPx())
      }
      .clearAndSetSemantics {
        contentDescription = if (!readValue || value == NO_VALUE) "$label, $note" else "$label $value $unit, $note"
      }
      .padding(horizontal = 12.dp, vertical = 10.dp),
    verticalArrangement = Arrangement.spacedBy(3.dp),
  ) {
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
      AegonIcon(icon, null, size = 14.dp, tint = c.textMuted)
      Text(label.uppercase(Locale.US), style = AegonType.label, color = c.textMuted)
    }
    NumberWithUnit(value, unit, BenchType.card, 11.sp)
    Text(note, style = AegonType.monoTag, color = c.textMuted)
  }
}

internal const val NO_VALUE = "—"

/** One line of the speed chart. The one being measured is thicker and ends in a dot. */
internal class SpeedLine(val processor: BenchProcessor, val points: List<SpeedPoint>, val live: Boolean = false)

internal fun speedLines(entries: List<BenchEntry>): List<SpeedLine> =
  entries.mapNotNull { e -> e.measurement?.let { SpeedLine(e.processor, it.speedLine) } }

/** Speed by tokens written. Every line starts at its own first token, so lines can be compared directly. */
@Composable
internal fun SpeedChart(lines: List<SpeedLine>, height: Dp, modifier: Modifier = Modifier) {
  val c = Aegon.colors
  val axis = remember(lines) { BenchMath.speedAxis(lines.map { it.points }) }
  val colors = lines.map { it.processor.color }
  // Three labels have to fit above each other, whatever the text size.
  val labels = with(LocalDensity.current) { AegonType.monoTag.lineHeight.toDp() } * 3.2f
  val chartHeight = maxOf(height, labels)
  Row(modifier.fillMaxWidth().clearAndSetSemantics { contentDescription = describe(lines) }) {
    Column(
      Modifier.height(chartHeight).widthIn(min = 26.dp).padding(end = 6.dp),
      verticalArrangement = Arrangement.SpaceBetween,
    ) {
      listOf(axis?.high, axis?.middle, axis?.low).forEach { value ->
        Text(
          value?.let { axis?.label(it) }.orEmpty(),
          style = AegonType.monoTag,
          color = c.textMuted,
          maxLines = 1,
          softWrap = false,
        )
      }
    }
    Column(Modifier.weight(1f)) {
      Canvas(Modifier.fillMaxWidth().height(chartHeight)) {
        for (i in 0..2) {
          val y = size.height * i / 2
          drawLine(c.line, Offset(0f, y), Offset(size.width, y), 1.dp.toPx())
        }
        if (axis == null) return@Canvas
        lines.forEachIndexed { i, line ->
          val at = { p: SpeedPoint ->
            Offset(size.width * p.token / BenchPlan.OUTPUT_TOKENS, size.height * (1 - axis.position(p.rate)))
          }
          polyline(line.points.map(at), colors[i], if (line.live) 3.dp else 2.dp)
          if (line.live) {
            line.points.lastOrNull()?.let {
              drawCircle(c.bg, 8.5.dp.toPx(), at(it))
              drawCircle(colors[i], 5.5.dp.toPx(), at(it))
            }
          }
        }
      }
      Row(Modifier.fillMaxWidth().padding(top = 4.dp), horizontalArrangement = Arrangement.SpaceBetween) {
        for (i in 0..4) {
          Text("${BenchPlan.OUTPUT_TOKENS * i / 4}", style = AegonType.monoTag, color = c.textMuted, maxLines = 1)
        }
      }
    }
  }
}

private fun describe(lines: List<SpeedLine>): String {
  // The line being drawn is left out, so the description does not change with every token.
  val done = lines.filter { !it.live && it.points.isNotEmpty() }
  if (done.isEmpty()) return "Chart of decode speed by tokens written. No finished processor yet."
  return "Chart of decode speed by tokens written. " + done.joinToString(" ") { line ->
    val low = BenchText.reading(line.points.minOf { it.rate })
    val high = BenchText.reading(line.points.maxOf { it.rate })
    "${line.processor.spoken}: between $low and $high tokens per second."
  }
}

private fun DrawScope.polyline(points: List<Offset>, color: Color, width: Dp) {
  if (points.size < 2) return
  val path = Path().apply {
    moveTo(points[0].x, points[0].y)
    for (i in 1 until points.size) lineTo(points[i].x, points[i].y)
  }
  drawPath(path, color, style = Stroke(width.toPx(), join = StrokeJoin.Round))
}

/** One processor's line on its own scale. The dashed line is its average. */
@Composable
internal fun SparkLine(
  points: List<SpeedPoint>,
  average: Double?,
  color: Color,
  modifier: Modifier = Modifier,
  height: Dp = 38.dp,
) {
  val base = Aegon.colors.line
  val axis = remember(points) { BenchMath.speedAxis(listOf(points)) }
  Canvas(modifier.fillMaxWidth().height(height).clearAndSetSemantics {}) {
    val inset = 2.dp.toPx()
    val room = size.height - 2 * inset
    val y = { rate: Double -> inset + room * (1 - (axis?.position(rate) ?: 0.73f)) }
    val baseY = y(average ?: 0.0)
    val dash = PathEffect.dashPathEffect(floatArrayOf(2.dp.toPx(), 3.dp.toPx()))
    drawLine(base, Offset(0f, baseY), Offset(size.width, baseY), 1.dp.toPx(), pathEffect = dash)
    polyline(points.map { Offset(size.width * it.token / BenchPlan.OUTPUT_TOKENS, y(it.rate)) }, color, 2.dp)
  }
}

/** A row of the "Time to first token" chart. */
internal class WaitRow(
  val processor: BenchProcessor,
  /** Null when there is nothing to draw: [note] then says why. */
  val loadSeconds: Double?,
  val totalSeconds: Double? = null,
  val note: String? = null,
  val live: Boolean = false,
  val failed: Boolean = false,
)

internal fun waitRow(entry: BenchEntry, notRun: String): WaitRow = when (val result = entry.result) {
  is BenchResult.Done ->
    WaitRow(entry.processor, result.measurement.loadSeconds, result.measurement.firstTokenSeconds)
  is BenchResult.Failed -> WaitRow(entry.processor, null, note = result.message, failed = true)
  BenchResult.NotRun -> WaitRow(entry.processor, null, note = notRun)
}

/** Load (pale), then prefill (solid), for every processor on one scale that ends at [scaleSeconds]. */
@Composable
internal fun WaitBars(
  rows: List<WaitRow>,
  scaleSeconds: Double,
  modifier: Modifier = Modifier,
  onOpen: ((BenchProcessor) -> Unit)? = null,
) {
  val c = Aegon.colors
  val values = rows.map { it.totalSeconds?.let(BenchText::shortSeconds) }
  // All bars need the same room, or the same time would not have the same length.
  val digits = maxOf(5, values.maxOf { it?.length ?: 0 })
  val valueWidth = widestOf(listOf("0".repeat(digits)), BenchType.value)
  val nameWidth = 18.dp + widestOf(rows.map { it.processor.label }, AegonType.monoMeta)
  val scale by animateFloatAsState(
    targetValue = scaleSeconds.toFloat(),
    animationSpec = if (LocalReducedMotion.current) snap() else tween(250),
    label = "scale",
  )
  Column(modifier) {
    rows.forEachIndexed { i, row ->
      val color = row.processor.color
      val canOpen = onOpen != null && (row.loadSeconds != null || row.failed)
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .then(if (canOpen) Modifier.clickable(role = Role.Button) { onOpen(row.processor) } else Modifier)
          .clearAndSetSemantics { contentDescription = describe(row) }
          .heightIn(min = 20.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
      ) {
        Row(
          Modifier.width(nameWidth),
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Box(Modifier.size(10.dp).background(color, RoundedCornerShape(2.dp)))
          Text(
            row.processor.label,
            style = AegonType.monoMeta,
            color = if (row.live) c.text else c.textMuted,
            maxLines = 1,
            softWrap = false,
          )
        }
        if (row.loadSeconds != null && row.totalSeconds != null) {
          Canvas(Modifier.weight(1f).height(12.dp)) {
            val end = (row.totalSeconds / scale).toFloat().coerceIn(0f, 1f) * size.width
            val split = (row.loadSeconds / scale).toFloat().coerceIn(0f, 1f) * size.width
            drawRect(color.copy(alpha = 0.45f), size = Size(split, size.height))
            val from = split + 2.dp.toPx()
            if (end > from) drawEndRounded(color, from, end)
          }
          Text(
            values[i].orEmpty(),
            style = BenchType.value,
            color = c.text,
            textAlign = TextAlign.End,
            maxLines = 1,
            softWrap = false,
            modifier = Modifier.width(valueWidth),
          )
        } else {
          Text(
            row.note ?: NO_VALUE,
            style = AegonType.caption,
            color = if (row.failed) c.err else c.textMuted,
            textAlign = TextAlign.End,
            modifier = Modifier.weight(1f),
          )
        }
      }
    }
  }
}

private fun describe(row: WaitRow): String {
  val name = row.processor.spoken
  return when {
    // Read once, not with every tick of the clock.
    row.live -> "$name: being tested"
    row.loadSeconds != null && row.totalSeconds != null ->
      "$name: first token after ${BenchText.shortSeconds(row.totalSeconds)}, " +
        "of which ${BenchText.seconds(row.loadSeconds)} s to load"
    else -> "$name: ${row.note.takeUnless { it == NO_VALUE } ?: "waiting for its turn"}"
  }
}

private fun DrawScope.drawEndRounded(color: Color, from: Float, to: Float) {
  val r = CornerRadius(4.dp.toPx().coerceAtMost((to - from) / 2))
  val path = Path().apply {
    addRoundRect(RoundRect(Rect(from, 0f, to, size.height), topRight = r, bottomRight = r))
  }
  drawPath(path, color)
}

/** What the four small bar charts of the results show. */
internal enum class BenchMetric(
  val title: String,
  val unit: String,
  val spokenUnit: String,
  val value: (BenchMeasurement) -> Double?,
  val format: (Double) -> String,
) {
  PREFILL("Prefill", "tok/s", "tokens per second", { it.readingRate }, BenchText::reading),
  DECODE("Decode", "tok/s", "tokens per second", { it.writingRate }, BenchText::writing),
  LOAD("Load", "seconds", "seconds", { it.loadSeconds }, BenchText::seconds),
  MEMORY("Memory", "GB peak", "gigabytes at most", { it.peakMemoryBytes?.div(1e9) }, { BenchText.gigabytes((it * 1e9).toLong()) }),
}

@Composable
internal fun MetricBars(metric: BenchMetric, done: List<BenchEntry>, onOpen: (BenchProcessor) -> Unit) {
  val c = Aegon.colors
  val reduced = LocalReducedMotion.current
  val rows = done.map { it.processor to it.measurement?.let(metric.value) }
  val max = rows.maxOfOrNull { it.second ?: 0.0 } ?: 0.0
  val texts = rows.map { (_, v) -> v?.let(metric.format) ?: NO_VALUE }
  val named = rows.any { it.first == BenchProcessor.CPU }
  val textWidth = widestOf(texts, BenchType.value) +
    if (named) 8.dp + widestOf(listOf("CPU"), AegonType.monoTag) else 0.dp
  val grow = remember { Animatable(if (reduced) 1f else 0f) }
  LaunchedEffect(Unit) { grow.animateTo(1f, tween(900, easing = GrowEase)) }
  Column(Modifier.fillMaxWidth().topHairline(c.line).padding(top = 9.dp)) {
    ChartTitle(metric.title, metric.unit, Modifier.padding(bottom = 5.dp), AegonType.sheetTitle.copy(fontSize = 14.sp))
    rows.forEachIndexed { i, (processor, value) ->
      val color = processor.color
      BoxWithConstraints(
        Modifier
          .fillMaxWidth()
          .clickable(role = Role.Button) { onOpen(processor) }
          .clearAndSetSemantics {
            contentDescription = "${processor.spoken}, ${metric.title.lowercase(Locale.US)}: " +
              if (value == null) "not known" else "${texts[i]} ${metric.spokenUnit}"
          }
          .heightIn(min = 20.dp),
        contentAlignment = Alignment.CenterStart,
      ) {
        val room = (maxWidth - textWidth - 8.dp).coerceAtLeast(0.dp)
        val share = if (value != null && max > 0.0) (value / max).toFloat() else 0f
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Canvas(Modifier.width(room * share).height(14.dp)) { drawEndRounded(color, 0f, size.width * grow.value) }
          Text(texts[i], style = BenchType.value, color = c.text, maxLines = 1, softWrap = false)
          // Not part of the usual three, so its colour alone would not say enough.
          if (processor == BenchProcessor.CPU) {
            Text("CPU", style = AegonType.monoTag, color = c.textMuted, maxLines = 1, softWrap = false)
          }
        }
      }
    }
  }
}

/** A group of the bench page with its usual spacing. */
@Composable
internal fun BenchSection(content: @Composable ColumnScope.() -> Unit) =
  Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp), content = content)
