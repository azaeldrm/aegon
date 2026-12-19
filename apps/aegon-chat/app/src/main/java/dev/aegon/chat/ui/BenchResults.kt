package dev.aegon.chat.ui

import android.content.ClipData
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.key
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.aegon.chat.R
import dev.aegon.chat.bench.BenchEntry
import dev.aegon.chat.bench.BenchMeasurement
import dev.aegon.chat.bench.BenchPlan
import dev.aegon.chat.bench.BenchProcessor
import dev.aegon.chat.bench.BenchResult
import dev.aegon.chat.bench.BenchRun
import dev.aegon.chat.bench.BenchText
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.components.topHairline
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import kotlinx.coroutines.launch

@Composable
internal fun ColumnScope.NoResults(head: @Composable ColumnScope.() -> Unit, onNewTest: () -> Unit) = BenchPane {
  head()
  EmptyBench(
    icon = R.drawable.ic_telemetry,
    title = "No results yet",
    text = "Run a benchmark and its results are kept here, on this phone.",
    button = "New test",
    onClick = onNewTest,
  )
}

@Composable
internal fun ColumnScope.BenchResults(
  head: @Composable ColumnScope.() -> Unit,
  run: BenchRun,
  date: String,
  onPastRuns: () -> Unit,
  onOpen: (BenchProcessor) -> Unit,
) = BenchPane(gap = 13) {
  val c = Aegon.colors
  val done = run.done
  head()
  Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
    Column(Modifier.weight(1f)) {
      Text(run.modelName, style = AegonType.monoName, color = c.text, modifier = Modifier.semantics { heading() })
      Text(
        "$date · ${run.profile}" + if (run.complete) "" else " · incomplete",
        style = AegonType.monoMeta,
        color = c.textMuted,
      )
    }
    LinkButton("Past runs", onPastRuns)
  }
  if (done.isNotEmpty()) {
    BenchSection {
      ChartTitle("Writing speed", "tok/s, by tokens written")
      SpeedChart(remember(run) { speedLines(run.entries) }, height = 124.dp)
    }
  }
  BenchSection {
    ChartTitle("Time to first token", "pale: load · solid: read prompt")
    WaitBars(
      rows = run.entries.map { waitRow(it, notRun = "not run") },
      scaleSeconds = done.maxOfOrNull { it.measurement?.firstTokenSeconds ?: 0.0 } ?: 1.0,
      onOpen = onOpen,
    )
  }
  if (done.isNotEmpty()) {
    key(run.id) {
      TwoColumns(BenchMetric.entries.size, gap = 22.dp, rowGap = 10.dp, minWidth = 240.dp) { i ->
        MetricBars(BenchMetric.entries[i], done, onOpen)
      }
    }
    Text(BenchText.MEMORY_NOTE, style = AegonType.caption, color = c.textMuted)
    if (run.hybridLoadsWhileReading) {
      Text(BenchText.HYBRID_LOAD_NOTE, style = AegonType.caption, color = c.textMuted)
    }
  }
}

/** Sheet with a handle and a title row; its parts run from edge to edge. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun BenchSheet(title: String, note: String, content: @Composable ColumnScope.() -> Unit) {
  val c = Aegon.colors
  Column(
    Modifier
      .fillMaxWidth()
      .verticalScroll(rememberScrollState())
      .navigationBarsPadding()
      .padding(top = 8.dp, bottom = 14.dp),
  ) {
    Box(
      Modifier
        .align(Alignment.CenterHorizontally)
        .size(36.dp, 4.dp)
        .background(c.line, RoundedCornerShape(2.dp)),
    )
    FlowRow(
      Modifier.fillMaxWidth().padding(horizontal = 18.dp, vertical = 12.dp),
      horizontalArrangement = Arrangement.SpaceBetween,
      itemVerticalAlignment = Alignment.CenterVertically,
    ) {
      Text(title, style = AegonType.sheetTitle, color = c.text, modifier = Modifier.semantics { heading() })
      Text(note, style = AegonType.monoMeta, color = c.textMuted)
    }
    content()
  }
}

@Composable
internal fun PastRunsSheet(
  runs: List<BenchRun>,
  selectedId: Long?,
  dateOf: (BenchRun) -> String,
  onSelect: (BenchRun) -> Unit,
) = BenchSheet("Past runs", "kept on this phone") {
  val c = Aegon.colors
  Column(Modifier.selectableGroup()) {
    runs.forEach { run ->
      Row(
        Modifier
          .fillMaxWidth()
          .topHairline(c.line)
          .selectable(selected = run.id == selectedId, role = Role.RadioButton) { onSelect(run) }
          .heightIn(min = 52.dp)
          .padding(horizontal = 18.dp, vertical = 10.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically,
      ) {
        BenchRadio(run.id == selectedId, c.surface)
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
          Text(run.modelName, style = AegonType.backend, color = c.text)
          Text("${dateOf(run)} · ${BenchText.processors(run)}", style = AegonType.small, color = c.textMuted)
        }
      }
    }
  }
}

/** One processor of one run. [onRunAgain] is null when the model is no longer on the phone. */
@Composable
internal fun BenchDetailSheet(
  run: BenchRun,
  entry: BenchEntry,
  device: String,
  date: String,
  onRunAgain: (() -> Unit)?,
) = BenchSheet(run.modelName, "${entry.processor.label} · ${run.profile}") {
  val c = Aegon.colors
  val failed = entry.result as? BenchResult.Failed
  val measured = entry.measurement
  Column(
    Modifier.fillMaxWidth().topHairline(c.line).padding(horizontal = 18.dp, vertical = 13.dp),
    verticalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    if (measured != null) {
      ChartTitle("Writing speed", "while it wrote ${BenchPlan.OUTPUT_TOKENS} tokens", style = AegonType.sheetTitle.copy(fontSize = 14.sp))
      val points = remember(measured) { measured.speedLine }
      Box(
        Modifier.clearAndSetSemantics {
          contentDescription = "Speed line, between ${BenchText.reading(points.minOf { it.rate })} and " +
            "${BenchText.reading(points.maxOf { it.rate })} tokens per second"
        },
      ) { SparkLine(points, measured.writingRate, entry.processor.color) }
    } else if (failed != null) {
      StateText(failed.message, c.err, style = AegonType.row)
      failed.detail?.let { Text("The engine said: $it", style = AegonType.small, color = c.textMuted) }
    }
  }
  if (measured != null) DetailNumbers(measured)
  Column(
    Modifier.fillMaxWidth().topHairline(c.line).padding(horizontal = 18.dp, vertical = 14.dp),
    verticalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    if (measured != null) Text(BenchText.MEMORY_NOTE, style = AegonType.caption, color = c.textMuted)
    if (run.hybridLoadsWhileReading && entry.processor == BenchProcessor.HYBRID) {
      Text(BenchText.HYBRID_LOAD_NOTE, style = AegonType.caption, color = c.textMuted)
    }
    if (onRunAgain == null) {
      Text(
        "This model is no longer on this phone, so it cannot run again.",
        style = AegonType.caption,
        color = c.textMuted,
      )
    }
    val clipboard = LocalClipboard.current
    val scope = rememberCoroutineScope()
    TwoColumns(if (measured != null) 2 else 1, gap = 10.dp, minWidth = 290.dp) { i ->
      if (i == 0) {
        AegonButton(
          "Run again",
          { onRunAgain?.invoke() },
          Modifier.fillMaxWidth().heightIn(min = 48.dp),
          icon = R.drawable.ic_regenerate,
          small = true,
          enabled = onRunAgain != null,
        )
      } else if (measured != null) {
        AegonButton(
          "Copy numbers",
          {
            val text = BenchText.copy(run, entry.processor, measured, device, date)
            scope.launch { clipboard.setClipEntry(ClipEntry(ClipData.newPlainText("Benchmark", text))) }
          },
          Modifier.fillMaxWidth().heightIn(min = 48.dp),
          icon = R.drawable.ic_copy,
          small = true,
        )
      }
    }
  }
}

@Composable
private fun DetailNumbers(m: BenchMeasurement) {
  val c = Aegon.colors
  val cells = listOf(
    Triple("Writing", BenchText.writing(m.writingRate), "tok/s"),
    Triple("Reading", BenchText.reading(m.readingRate), "tok/s"),
    Triple("Load", BenchText.seconds(m.loadSeconds), "s"),
    Triple("Peak memory", m.peakMemoryBytes?.let(BenchText::gigabytes) ?: NO_VALUE, "GB"),
  )
  // The gaps between the cells are the lines of the table.
  Box(Modifier.fillMaxWidth().background(c.line).padding(top = 1.dp)) {
    TwoColumns(cells.size, gap = 1.dp) { i ->
      val (label, value, unit) = cells[i]
      Column(
        Modifier
          .fillMaxWidth()
          .background(c.surface)
          .semantics(mergeDescendants = true) {}
          .padding(horizontal = 18.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
      ) {
        Text(label, style = AegonType.small, color = c.textMuted)
        NumberWithUnit(value, unit, BenchType.sheet, 12.sp)
      }
    }
  }
}
