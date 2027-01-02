package dev.aegon.chat.ui

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class TableFitTest {
  private fun cell(lo: Float, hi: Float, charCount: Int = 12, isHeader: Boolean = false) =
    CellMeasure(lo = lo, hi = hi, charCount = charCount, isHeader = isHeader)

  @Test
  fun emptyInputsAreHandledCleanly() {
    val result = tableFit(emptyList(), maxWidthDp = 333f, emDp = 13f)
    assertEquals(TableFitStep.NATURAL, result.step)
    assertTrue(result.widthsDp.isEmpty())
    assertFalse(result.scroll)
    assertEquals(0f, tableRoomDp(0, 333f), 0.001f)
    assertEquals(0, roundTableColumnWidthsPx(emptyList(), 2f, 666, 24, false).size)
  }

  @Test
  fun widthsPlusGuttersEqualMaxWidthAcrossFittingSteps() {
    val maxWidthDp = 333f
    val emDp = 12f
    val cases = listOf(
      "natural-1col" to listOf(ColumnDemand(word = 60f, whole = 80f, want = 120f)),
      "natural-3col" to listOf(
        ColumnDemand(word = 40f, whole = 50f, want = 60f),
        ColumnDemand(word = 40f, whole = 60f, want = 80f),
        ColumnDemand(word = 40f, whole = 70f, want = 90f),
      ),
      "share-3col" to listOf(
        ColumnDemand(word = 50f, whole = 70f, want = 220f),
        ColumnDemand(word = 40f, whole = 60f, want = 120f),
        ColumnDemand(word = 40f, whole = 55f, want = 100f),
      ),
      "share-word-3col" to listOf(
        ColumnDemand(word = 60f, whole = 150f, want = 260f),
        ColumnDemand(word = 55f, whole = 120f, want = 200f),
        ColumnDemand(word = 50f, whole = 110f, want = 180f),
      ),
      "squeeze-4col" to listOf(
        ColumnDemand(word = 96f, whole = 140f, want = 200f),
        ColumnDemand(word = 88f, whole = 140f, want = 200f),
        ColumnDemand(word = 96f, whole = 140f, want = 200f),
        ColumnDemand(word = 40f, whole = 80f, want = 140f),
      ),
    )

    val expectedSteps = mapOf(
      "natural-1col" to TableFitStep.NATURAL,
      "natural-3col" to TableFitStep.NATURAL,
      "share-3col" to TableFitStep.SHARE,
      "share-word-3col" to TableFitStep.SHARE_WORD,
      "squeeze-4col" to TableFitStep.SQUEEZE,
    )

    for ((name, demand) in cases) {
      val fit = tableFit(demand, maxWidthDp = maxWidthDp, emDp = emDp)
      assertEquals(name, expectedSteps[name], fit.step)
      assertFalse(name, fit.scroll)
      val totalDp = fit.widthsDp.sum() + TABLE_GUTTER_DP * (demand.size - 1)
      assertEquals(name, maxWidthDp, totalDp, 0.01f)

      if (fit.step != TableFitStep.SQUEEZE) {
        for (i in demand.indices) {
          assertTrue(
            "$name col $i width ${fit.widthsDp[i]} < word ${demand[i].word}",
            fit.widthsDp[i] + 0.001f >= demand[i].word,
          )
        }
      }

      for (density in listOf(2f, 2.625f, 3f)) {
        val maxWidthPx = (maxWidthDp * density).toInt()
        val gutterPx = (TABLE_GUTTER_DP * density + 0.5f).toInt()
        val px = roundTableColumnWidthsPx(
          widthsDp = fit.widthsDp,
          density = density,
          maxWidthPx = maxWidthPx,
          gutterPx = gutterPx,
          scroll = false,
        )
        assertEquals(
          "$name density=$density",
          maxWidthPx,
          px.sum() + gutterPx * (demand.size - 1),
        )
      }
    }
  }

  @Test
  fun oneToFourColumnsNeverScrollAtPhoneWidthsAndFontScales() {
    for (widthDp in listOf(333f, 282f)) {
      for (fontScale in listOf(1.0f, 1.3f)) {
        for (colCount in 1..4) {
          val cellSp = tableCellSp(colCount, widthDp, fontScale)
          val emDp = cellSp * fontScale
          val cols = List(colCount) {
            listOf(
              cell(lo = 300f, hi = 400f, charCount = 40, isHeader = true),
              cell(lo = 500f, hi = 900f, charCount = 60, isHeader = false),
            )
          }
          val fit = tableFit(tableDemand(cols, emDp), widthDp, emDp)
          assertNotEquals(
            "width=$widthDp scale=$fontScale cols=$colCount",
            TableFitStep.SCROLL,
            fit.step,
          )
          assertFalse(fit.scroll)
          val totalDp = fit.widthsDp.sum() + TABLE_GUTTER_DP * (colCount - 1)
          assertEquals(widthDp, totalDp, 0.01f)
        }
      }
    }
  }

  @Test
  fun shortBodyValuesStayUnwrappedInShareWhileHeadersDoNot() {
    val emDp = 12f
    val cols = listOf(
      listOf(cell(lo = 30f, hi = 30f, charCount = 5, isHeader = true), cell(lo = 60f, hi = 240f, charCount = 30)),
      listOf(cell(lo = 30f, hi = 30f, charCount = 4, isHeader = true), cell(lo = 25f, hi = 50f, charCount = 6)),
      listOf(cell(lo = 30f, hi = 50f, charCount = 6, isHeader = true), cell(lo = 30f, hi = 60f, charCount = 8)),
    )
    val demand = tableDemand(cols, emDp)
    assertEquals(30f, demand[2].word, 0.001f)
    assertEquals(60f, demand[2].whole, 0.001f)
    assertEquals(50f, demand[1].whole, 0.001f)

    val fit = tableFit(demand, maxWidthDp = 333f, emDp = emDp)
    assertEquals(TableFitStep.SHARE, fit.step)
    assertTrue(fit.widthsDp[1] + 0.001f >= 50f)
    assertTrue(fit.widthsDp[2] + 0.001f >= 60f)

    val headerOnly = listOf(
      listOf(cell(lo = 25f, hi = 65f, charCount = 8, isHeader = true)),
    )
    val headerDemand = tableDemand(headerOnly, emDp)
    assertEquals(25f, headerDemand[0].whole, 0.001f)
    assertEquals(65f, headerDemand[0].want, 0.001f)
  }

  @Test
  fun longUnbreakableTokensAreCappedAtEightEmInWordDemand() {
    val emDp = 12f
    val cols = listOf(
      listOf(cell(lo = 280f, hi = 280f, charCount = 35)),
      listOf(cell(lo = 45f, hi = 180f, charCount = 24)),
      listOf(cell(lo = 45f, hi = 120f, charCount = 16)),
    )
    val demand = tableDemand(cols, emDp)
    assertEquals(WORD_CAP_EM * emDp, demand[0].word, 0.001f)
    assertEquals(WORD_CAP_EM * emDp, demand[0].whole, 0.001f)
    assertEquals(280f, demand[0].want, 0.001f)

    val fit = tableFit(demand, maxWidthDp = 333f, emDp = emDp)
    assertEquals(TableFitStep.SHARE, fit.step)
    assertTrue(fit.widthsDp[1] >= 45f)
    assertTrue(fit.widthsDp[2] >= 45f)
  }

  @Test
  fun sharePinsColumnsAboveWantWhenNeeded() {
    val emDp = 12f
    val demand = listOf(
      ColumnDemand(word = 24f, whole = 24f, want = 30f),
      ColumnDemand(word = 40f, whole = 40f, want = 400f),
      ColumnDemand(word = 40f, whole = 40f, want = 400f),
    )
    val fit = tableFit(demand, maxWidthDp = 333f, emDp = emDp)
    assertEquals(TableFitStep.SHARE, fit.step)
    assertEquals(30f, fit.widthsDp[0], 0.001f)
    assertEquals(333f, fit.widthsDp.sum() + TABLE_GUTTER_DP * 2, 0.01f)
  }

  @Test
  fun fivePlusColumnsFitWhenWordsFitAndScrollOtherwise() {
    val emDp = 12f
    val fittingCols = List(5) {
      listOf(cell(lo = 35f, hi = 80f, charCount = 8))
    }
    val fitting = tableFit(tableDemand(fittingCols, emDp), maxWidthDp = 333f, emDp = emDp)
    assertEquals(TableFitStep.SHARE_WORD, fitting.step)
    assertFalse(fitting.scroll)
    assertEquals(333f, fitting.widthsDp.sum() + TABLE_GUTTER_DP * 4, 0.01f)
    for (w in fitting.widthsDp) {
      assertTrue(w + 0.001f >= 35f)
    }

    val scrollingCols = List(6) { idx ->
      listOf(
        cell(lo = 70f, hi = if (idx == 0) 240f else 110f, charCount = if (idx == 0) 30 else 12),
      )
    }
    val scrolling = tableFit(tableDemand(scrollingCols, emDp), maxWidthDp = 282f, emDp = emDp)
    assertEquals(TableFitStep.SCROLL, scrolling.step)
    assertTrue(scrolling.scroll)
    assertEquals(SCROLL_COL_EM * emDp, scrolling.widthsDp[0], 0.001f)
    assertEquals(110f, scrolling.widthsDp[1], 0.001f)

    val px = roundTableColumnWidthsPx(scrolling.widthsDp, density = 2f, maxWidthPx = 564, gutterPx = 24, scroll = true)
    assertEquals(kotlin.math.ceil(SCROLL_COL_EM * emDp * 2f).toInt(), px[0])
  }

  @Test
  fun cellSpSwitchesToTwelveOnlyForThreePlusNarrowColumns() {
    assertEquals(13, tableCellSp(colCount = 1, maxWidthDp = 282f, fontScale = 1.3f))
    assertEquals(13, tableCellSp(colCount = 2, maxWidthDp = 282f, fontScale = 1.3f))
    assertEquals(12, tableCellSp(colCount = 3, maxWidthDp = 333f, fontScale = 1.0f))
    assertEquals(12, tableCellSp(colCount = 3, maxWidthDp = 282f, fontScale = 1.0f))
    assertEquals(13, tableCellSp(colCount = 3, maxWidthDp = 600f, fontScale = 1.0f))
    assertEquals(13, tableCellSp(colCount = 4, maxWidthDp = 600f, fontScale = 1.0f))
    assertEquals(12, tableCellSp(colCount = 4, maxWidthDp = 600f, fontScale = 1.3f))
  }

  @Test
  fun streamFitUsesNearEqualColumnsWhileHeaderOnlyAndFreezesAfterThreeDoneRows() {
    val maxWidthDp = 333f
    val emDp = 12f
    val header = listOf(
      cell(lo = 35f, hi = 40f, charCount = 5, isHeader = true),
      cell(lo = 35f, hi = 60f, charCount = 7, isHeader = true),
      cell(lo = 35f, hi = 80f, charCount = 9, isHeader = true),
    )

    fun colsOf(rows: List<List<CellMeasure>>): List<List<CellMeasure>> =
      List(3) { col ->
        buildList {
          add(header[col])
          for (row in rows) add(row[col])
        }
      }

    val s0 = tableStreamFit(
      state = null,
      doneColumns = colsOf(emptyList()),
      allColumns = colsOf(emptyList()),
      doneRowCount = 0,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    val room = tableRoomDp(3, maxWidthDp)
    for (w in s0.result.widthsDp) {
      assertEquals(room / 3f, w, 0.01f)
    }

    val liveRow1 = listOf(
      cell(lo = 40f, hi = 240f, charCount = 30),
      cell(lo = 35f, hi = 40f, charCount = 5),
      cell(lo = 35f, hi = 40f, charCount = 5),
    )
    val s0WithLive = tableStreamFit(
      state = s0,
      doneColumns = colsOf(emptyList()),
      allColumns = colsOf(listOf(liveRow1)),
      doneRowCount = 0,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertSame(s0, s0WithLive)

    val row1 = listOf(
      cell(lo = 40f, hi = 220f, charCount = 30),
      cell(lo = 35f, hi = 45f, charCount = 6),
      cell(lo = 35f, hi = 45f, charCount = 6),
    )
    val s1 = tableStreamFit(
      state = s0WithLive,
      doneColumns = colsOf(listOf(row1)),
      allColumns = colsOf(listOf(row1)),
      doneRowCount = 1,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertTrue(s1.result.widthsDp[0] > s1.result.widthsDp[1] + 20f)
    assertEquals(1, s1.doneRows)

    val row2 = listOf(
      cell(lo = 40f, hi = 220f, charCount = 30),
      cell(lo = 40f, hi = 180f, charCount = 24),
      cell(lo = 35f, hi = 45f, charCount = 6),
    )
    val s2 = tableStreamFit(
      state = s1,
      doneColumns = colsOf(listOf(row1, row2)),
      allColumns = colsOf(listOf(row1, row2)),
      doneRowCount = 2,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertTrue(s2.result.widthsDp[1] > s1.result.widthsDp[1] + 10f)
    assertEquals(2, s2.doneRows)

    val row3 = listOf(
      cell(lo = 40f, hi = 100f, charCount = 14),
      cell(lo = 40f, hi = 100f, charCount = 14),
      cell(lo = 40f, hi = 260f, charCount = 36),
    )
    val s3 = tableStreamFit(
      state = s2,
      doneColumns = colsOf(listOf(row1, row2, row3)),
      allColumns = colsOf(listOf(row1, row2, row3)),
      doneRowCount = 3,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertSame(s2, s3)

    val widerWordRow = listOf(
      cell(lo = 40f, hi = 100f, charCount = 14),
      cell(lo = 40f, hi = 100f, charCount = 14),
      cell(lo = 95f, hi = 120f, charCount = 14),
    )
    val s4 = tableStreamFit(
      state = s3,
      doneColumns = colsOf(listOf(row1, row2, row3)),
      allColumns = colsOf(listOf(row1, row2, row3, widerWordRow)),
      doneRowCount = 3,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertTrue(s4 !== s3)
    assertTrue(s4.result.widthsDp[2] + 0.001f >= 95f)
  }

  @Test
  fun streamFitRuleThreeIsSkippedInSqueezeMode() {
    val maxWidthDp = 282f
    val emDp = 15.6f
    val header = List(3) { cell(lo = 90f, hi = 180f, charCount = 20, isHeader = true) }
    val row1 = List(3) { cell(lo = 95f, hi = 180f, charCount = 20) }
    val row2 = listOf(
      cell(lo = 120f, hi = 200f, charCount = 20),
      cell(lo = 95f, hi = 180f, charCount = 20),
      cell(lo = 95f, hi = 180f, charCount = 20),
    )
    val doneCols = List(3) { col -> listOf(header[col], row1[col]) }
    val allCols = List(3) { col -> listOf(header[col], row1[col], row2[col]) }

    val squeezed = tableStreamFit(
      state = null,
      doneColumns = doneCols,
      allColumns = doneCols,
      doneRowCount = 1,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertEquals(TableFitStep.SQUEEZE, squeezed.result.step)

    val after = tableStreamFit(
      state = squeezed,
      doneColumns = doneCols,
      allColumns = allCols,
      doneRowCount = 1,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertSame(squeezed, after)
  }

  @Test
  fun shareDistributesLeftoverWhenFloorThenWantPinEmptiesOpenSet() {
    val demand = listOf(
      ColumnDemand(word = 53.66f, whole = 62.03f, want = 62.48f),
      ColumnDemand(word = 92.51f, whole = 112.84f, want = 137.59f),
      ColumnDemand(word = 97.01f, whole = 124.80f, want = 181.94f),
    )
    val fit = tableFit(demand, maxWidthDp = 333f, emDp = 15.6f)
    assertEquals(TableFitStep.SHARE, fit.step)
    assertEquals(333f, fit.widthsDp.sum() + 24f, 0.01f)
    for (i in demand.indices) {
      assertTrue(
        "col $i width ${fit.widthsDp[i]} < whole ${demand[i].whole}",
        fit.widthsDp[i] + 0.001f >= demand[i].whole,
      )
      assertTrue(
        "col $i width ${fit.widthsDp[i]} > want ${demand[i].want}",
        fit.widthsDp[i] <= demand[i].want + 0.001f,
      )
    }
  }

  @Test
  fun streamFitResetsOnRowShrinkAndColumnCountChange() {
    val maxWidthDp = 333f
    val emDp = 12f
    val threeHeader = listOf(
      cell(lo = 40f, hi = 60f, charCount = 7, isHeader = true),
      cell(lo = 40f, hi = 60f, charCount = 7, isHeader = true),
      cell(lo = 40f, hi = 60f, charCount = 7, isHeader = true),
    )
    val threeRow = listOf(
      cell(lo = 40f, hi = 200f, charCount = 24),
      cell(lo = 40f, hi = 60f, charCount = 7),
      cell(lo = 40f, hi = 60f, charCount = 7),
    )
    val twoDoneCols = List(3) { col -> listOf(threeHeader[col], threeRow[col], threeRow[col]) }
    val state2 = tableStreamFit(
      state = null,
      doneColumns = twoDoneCols,
      allColumns = twoDoneCols,
      doneRowCount = 2,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertEquals(2, state2.doneRows)

    val shrunkCols = List(3) { col -> listOf(threeHeader[col], threeRow[col]) }
    val afterShrink = tableStreamFit(
      state = state2,
      doneColumns = shrunkCols,
      allColumns = shrunkCols,
      doneRowCount = 1,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertEquals(1, afterShrink.doneRows)
    assertTrue(afterShrink !== state2)

    val twoColHeader = List(2) { listOf(cell(lo = 40f, hi = 60f, charCount = 7, isHeader = true)) }
    val afterColChange = tableStreamFit(
      state = state2,
      doneColumns = twoColHeader,
      allColumns = twoColHeader,
      doneRowCount = 2,
      maxWidthDp = maxWidthDp,
      emDp = emDp,
    )
    assertEquals(2, afterColChange.result.widthsDp.size)
    assertTrue(afterColChange !== state2)
  }

  @Test
  fun roundTableColumnWidthsPxHandlesNegativeLeftoverAndNarrowMaxWidth() {
    val density = 2.625f
    val gutterPx = 32
    val maxWidthPx = 874
    val widthsDp = listOf(103.24f, 103.24f, 103.24f)
    val rounded = roundTableColumnWidthsPx(
      widthsDp = widthsDp,
      density = density,
      maxWidthPx = maxWidthPx,
      gutterPx = gutterPx,
      scroll = false,
    )
    assertEquals(maxWidthPx, rounded.sum() + gutterPx * 2)
    assertEquals(268, rounded[2])
    assertTrue(rounded.all { it >= 0 })

    val tooNarrow = roundTableColumnWidthsPx(
      widthsDp = listOf(10f, 10f, 10f),
      density = density,
      maxWidthPx = 40,
      gutterPx = gutterPx,
      scroll = false,
    )
    assertTrue(tooNarrow.all { it >= 0 })
  }
}
