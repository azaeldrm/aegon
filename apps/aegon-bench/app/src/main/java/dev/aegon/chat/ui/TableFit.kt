package dev.aegon.chat.ui

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

internal const val TABLE_GUTTER_DP = 12f
internal const val WHOLE_CHARS = 10
internal const val WORD_CAP_EM = 8f
internal const val SCROLL_COL_EM = 14f
internal const val FIT_COLS = 4
internal const val FLOOR_EM = 3.5f
internal const val SMALL_BELOW_EM = 10f
internal const val STREAM_GROW_EPSILON_DP = 0.5f

internal enum class TableFitStep {
  NATURAL,
  SHARE,
  SHARE_WORD,
  SQUEEZE,
  SCROLL,
}

internal data class CellMeasure(
  val lo: Float,
  val hi: Float,
  val charCount: Int,
  val isHeader: Boolean,
)

internal data class ColumnDemand(
  val word: Float,
  val whole: Float,
  val want: Float,
)

internal data class TableFitResult(
  val step: TableFitStep,
  val widthsDp: List<Float>,
  val scroll: Boolean = step == TableFitStep.SCROLL,
)

internal data class TableStreamFitState(
  val result: TableFitResult,
  val doneRows: Int,
)

internal fun tableRoomDp(colCount: Int, maxWidthDp: Float): Float {
  if (colCount <= 0) return 0f
  return (maxWidthDp - TABLE_GUTTER_DP * (colCount - 1)).coerceAtLeast(0f)
}

internal fun tableCellSp(colCount: Int, maxWidthDp: Float, fontScale: Float): Int =
  if (colCount >= 3 && tableRoomDp(colCount, maxWidthDp) / colCount < SMALL_BELOW_EM * 13f * fontScale) {
    12
  } else {
    13
  }

internal fun tableDemand(columns: List<List<CellMeasure>>, emDp: Float): List<ColumnDemand> {
  val minCol = 2f * emDp
  val wordCap = WORD_CAP_EM * emDp
  return columns.map { cells ->
    var word = minCol
    var whole = minCol
    var want = minCol
    for (c in cells) {
      val run = min(c.lo, wordCap)
      word = max(word, run)
      whole = max(whole, if (!c.isHeader && c.charCount <= WHOLE_CHARS) c.hi else run)
      want = max(want, c.hi)
    }
    ColumnDemand(word = word, whole = whole, want = want)
  }
}

private fun share(
  demand: List<ColumnDemand>,
  room: Float,
  floorOf: (ColumnDemand) -> Float,
): List<Float> {
  val widths = FloatArray(demand.size)
  var open = demand.indices.toList()
  var left = room
  while (open.isNotEmpty()) {
    val total = open.sumOf { sqrt(demand[it].want.toDouble()) }.toFloat()
    if (total <= 0f) {
      val equal = left / open.size
      for (i in open) widths[i] = equal
      return widths.toList()
    }
    fun part(i: Int): Float = left * sqrt(demand[i].want) / total
    val belowFloor = open.filter { part(it) < floorOf(demand[it]) }
    val pinned: List<Int>
    val valueOf: (ColumnDemand) -> Float
    if (belowFloor.isNotEmpty()) {
      pinned = belowFloor
      valueOf = floorOf
    } else {
      val aboveWant = open.filter { part(it) > demand[it].want }
      if (aboveWant.isEmpty()) {
        for (i in open) widths[i] = part(i)
        return widths.toList()
      }
      pinned = aboveWant
      valueOf = { it.want }
    }
    for (i in pinned) {
      widths[i] = valueOf(demand[i])
      left -= widths[i]
    }
    val pinnedSet = pinned.toSet()
    open = open.filter { it !in pinnedSet }
  }
  if (left > 0f) {
    val slack = demand.indices.sumOf { (demand[it].want - widths[it]).coerceAtLeast(0f).toDouble() }.toFloat()
    if (slack > 0f) {
      for (i in demand.indices) {
        val s = (demand[i].want - widths[i]).coerceAtLeast(0f)
        if (s > 0f) widths[i] += left * s / slack
      }
    }
  }
  return widths.toList()
}

private fun level(demand: List<ColumnDemand>, room: Float): List<Float> {
  val widths = FloatArray(demand.size)
  var left = room
  var count = demand.size
  for (i in demand.indices.sortedBy { demand[it].word }) {
    val alloc = min(demand[i].word, left / count)
    widths[i] = alloc
    left -= alloc
    count--
  }
  return widths.toList()
}

internal fun tableFit(
  demand: List<ColumnDemand>,
  maxWidthDp: Float,
  emDp: Float,
): TableFitResult {
  val n = demand.size
  if (n == 0) return TableFitResult(step = TableFitStep.NATURAL, widthsDp = emptyList())
  val room = tableRoomDp(n, maxWidthDp)
  val scrollCap = SCROLL_COL_EM * emDp
  if (room <= 0f) {
    return TableFitResult(
      step = TableFitStep.SCROLL,
      widthsDp = demand.map { max(it.whole, min(it.want, scrollCap)) },
    )
  }
  val sumWant = demand.sumOf { it.want.toDouble() }.toFloat()
  if (sumWant <= room) {
    val widths = if (sumWant <= 0f) {
      List(n) { room / n }
    } else {
      demand.map { it.want * room / sumWant }
    }
    return TableFitResult(step = TableFitStep.NATURAL, widthsDp = widths)
  }
  val sumWhole = demand.sumOf { it.whole.toDouble() }.toFloat()
  if (sumWhole <= room) {
    return TableFitResult(
      step = TableFitStep.SHARE,
      widthsDp = share(demand, room) { it.whole },
    )
  }
  val sumWord = demand.sumOf { it.word.toDouble() }.toFloat()
  if (sumWord <= room) {
    return TableFitResult(
      step = TableFitStep.SHARE_WORD,
      widthsDp = share(demand, room) { it.word },
    )
  }
  if (n <= FIT_COLS && room / n >= FLOOR_EM * emDp) {
    return TableFitResult(
      step = TableFitStep.SQUEEZE,
      widthsDp = level(demand, room),
    )
  }
  return TableFitResult(
    step = TableFitStep.SCROLL,
    widthsDp = demand.map { max(it.whole, min(it.want, scrollCap)) },
  )
}

internal fun tableStreamFit(
  state: TableStreamFitState?,
  doneColumns: List<List<CellMeasure>>,
  allColumns: List<List<CellMeasure>>,
  doneRowCount: Int,
  maxWidthDp: Float,
  emDp: Float,
): TableStreamFitState {
  val d = tableDemand(doneColumns, emDp)
  val all = if (allColumns === doneColumns) d else tableDemand(allColumns, emDp)
  val room = tableRoomDp(d.size, maxWidthDp)

  fun next(): TableStreamFitState {
    val merged = List(d.size) { i ->
      val word = all[i].word
      val whole = max(d[i].whole, word)
      val baseWant = if (doneRowCount == 0) room else d[i].want
      val want = max(baseWant, whole)
      ColumnDemand(word = word, whole = whole, want = want)
    }
    return TableStreamFitState(
      result = tableFit(merged, maxWidthDp, emDp),
      doneRows = doneRowCount,
    )
  }

  if (state == null || state.result.widthsDp.size != d.size || doneRowCount < state.doneRows) {
    return next()
  }
  if (
    state.result.step != TableFitStep.SQUEEZE &&
    all.indices.any { all[it].word > state.result.widthsDp[it] + STREAM_GROW_EPSILON_DP }
  ) {
    return next()
  }
  if (doneRowCount == state.doneRows || doneRowCount > 2) {
    return state
  }
  return next()
}

internal fun roundTableColumnWidthsPx(
  widthsDp: List<Float>,
  density: Float,
  maxWidthPx: Int,
  gutterPx: Int,
  scroll: Boolean,
): IntArray {
  val n = widthsDp.size
  if (n == 0) return IntArray(0)
  if (scroll) {
    return IntArray(n) { i -> ceil(widthsDp[i] * density).toInt().coerceAtLeast(1) }
  }
  val result = IntArray(n) { i -> floor(widthsDp[i] * density).toInt().coerceAtLeast(0) }
  val totalGutters = gutterPx * (n - 1)
  val leftover = maxWidthPx - (result.sum() + totalGutters)
  if (leftover != 0) {
    result[n - 1] = (result[n - 1] + leftover).coerceAtLeast(0)
  }
  return result
}
