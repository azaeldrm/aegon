package dev.aegon.chat.ui

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.State
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.aegon.chat.R
import dev.aegon.chat.bench.BenchMath
import dev.aegon.chat.bench.BenchMoment
import dev.aegon.chat.bench.BenchPlan
import dev.aegon.chat.bench.BenchProcessor
import dev.aegon.chat.bench.BenchStage
import dev.aegon.chat.bench.BenchStep
import dev.aegon.chat.bench.BenchText
import dev.aegon.chat.bench.BenchTrace
import dev.aegon.chat.bench.Cooling
import dev.aegon.chat.bench.LiveBench
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonTopBar
import dev.aegon.chat.ui.components.HexDot
import dev.aegon.chat.ui.components.PillShape
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import dev.aegon.chat.ui.theme.LocalReducedMotion
import kotlinx.coroutines.delay

private const val CLOCK_TICK_MS = 33L

/** While tokens are written the screen is redrawn less often, to leave the processors to the test. */
private const val WRITING_TICK_MS = 100L
private const val CALM_TICK_MS = 500L

@Composable
internal fun BenchRunning(
  live: LiveBench,
  actions: BenchActions,
  clockNs: () -> Long,
  modifier: Modifier = Modifier,
) {
  val cooling = live.step as? BenchStep.CoolingDown
  val trace = (live.step as? BenchStep.Testing)?.trace
  val reduced = LocalReducedMotion.current
  // The screen looks at the engine's notes at its own pace; the engine never waits for it.
  val moment = produceState(BenchMoment.of(trace, clockNs(), holdNs(reduced)), trace, reduced) {
    while (true) {
      value = BenchMoment.of(trace, clockNs(), holdNs(reduced))
      delay(
        when {
          reduced -> CALM_TICK_MS
          value.stage == BenchStage.WRITING -> WRITING_TICK_MS
          else -> CLOCK_TICK_MS
        },
      )
    }
  }

  // On a short screen the two lines give way, so the bars of all processors stay in view.
  val short = with(LocalDensity.current) { LocalWindowInfo.current.containerSize.height.toDp() } < 850.dp

  Column(modifier.fillMaxSize()) {
    AegonTopBar(title = "Running", subtitle = "same prompt for every test") {
      ProcessorPill(live.processor, active = cooling == null)
    }
    BenchPane(
      topPadding = 14,
      gap = 12,
      footer = {
        val canSkip = cooling != null && !live.stopping
        TwoColumns(if (canSkip) 2 else 1, minWidth = 290.dp) { i ->
          if (canSkip && i == 0) {
            AegonButton("Skip cooling", actions.onSkipCooling, Modifier.fillMaxWidth().heightIn(min = 48.dp))
          } else {
            AegonButton(
              if (live.stopping) "Stopping after this step" else "Stop",
              actions.onStop,
              Modifier.fillMaxWidth().heightIn(min = 48.dp),
              icon = R.drawable.ic_stop,
              enabled = !live.stopping,
            )
          }
        }
      },
    ) {
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        LiveCard(live, cooling, trace, moment, clockNs, short)
        LiveMetrics(live, trace, moment)
      }
      BenchSection {
        ChartTitle("Decode speed", "tok/s, by tokens written")
        LiveSpeedChart(live, trace, moment, if (short) 60.dp else 79.dp)
      }
      BenchSection {
        ChartTitle("Time to first token", "pale: load · solid: prefill")
        LiveWaitBars(live, trace, moment)
      }
    }
  }
}

private fun holdNs(reduced: Boolean) = if (reduced) 0L else BenchMoment.HOLD_NS

@Composable
private fun ProcessorPill(processor: BenchProcessor, active: Boolean) {
  val c = Aegon.colors
  Row(
    Modifier.border(1.dp, c.line, PillShape).padding(horizontal = 10.dp, vertical = 6.dp),
    horizontalArrangement = Arrangement.spacedBy(7.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    HexDot(if (active) processor.color else c.textMuted)
    Text(processor.label, style = AegonType.pill, color = c.text, maxLines = 1, softWrap = false)
  }
}

@Composable
private fun LiveCard(
  live: LiveBench,
  cooling: BenchStep.CoolingDown?,
  trace: BenchTrace?,
  moment: State<BenchMoment>,
  clockNs: () -> Long,
  short: Boolean,
) {
  val c = Aegon.colors
  Column(
    Modifier
      .fillMaxWidth()
      .background(c.surface, RoundedCornerShape(10.dp))
      .padding(horizontal = 16.dp, vertical = 13.dp),
    verticalArrangement = Arrangement.spacedBy(9.dp),
  ) {
    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
      Text(live.run.modelName, style = AegonType.backend.copy(letterSpacing = 0.sp), color = c.text, modifier = Modifier.weight(1f))
      Text(
        if (cooling != null) "next: ${live.processor.label}" else live.processor.label,
        style = AegonType.backend.copy(letterSpacing = 0.sp),
        color = c.textMuted,
      )
    }
    if (cooling != null) {
      CoolingClock(cooling, clockNs)
    } else {
      TwoColumns(2, gap = 12.dp) { i -> if (i == 0) Clock(live, moment) else Rate(live, moment) }
      LiveSpark(live.processor.color, trace, moment, if (short) 26.dp else 38.dp)
    }
  }
}

@Composable
private fun CoolingClock(cooling: BenchStep.CoolingDown, clockNs: () -> Long) {
  val seconds by produceState(0L, cooling) {
    while (true) {
      value = ((clockNs() - cooling.sinceNs) / 1_000_000_000L).coerceAtLeast(0L)
      delay(250)
    }
  }
  BigNumber(
    value = "$seconds",
    unit = "s",
    label = "cooling down, ${Cooling.MAX_NS / 1_000_000_000L} s at most",
    active = false,
    spoken = "Cooling down before the next processor, ${Cooling.MAX_NS / 1_000_000_000L} seconds at most",
  )
}

@Composable
private fun Clock(live: LiveBench, moment: State<BenchMoment>) {
  val now = moment.value
  val stage = now.stage
  val label = when {
    stage == BenchStage.STARTING -> "getting ready"
    stage == BenchStage.LOADING -> "loading the model"
    stage == BenchStage.READING -> "prefill"
    else -> "to first token"
  }
  BigNumber(
    value = if (stage == BenchStage.STARTING) "0.000" else BenchText.clock(now.clockNs),
    unit = "s",
    label = label,
    active = stage != BenchStage.WRITING,
    // Says the step when it changes, and the measured time once. Never the running clock.
    spoken = live.processor.spoken + ", " +
      if (now.tokens > 0) "first token after ${BenchText.clock(now.clockNs)} seconds" else label,
  )
}

@Composable
private fun Rate(live: LiveBench, moment: State<BenchMoment>) {
  val now = moment.value
  val writing = now.stage == BenchStage.WRITING
  BigNumber(
    value = now.writingRate?.takeIf { writing }?.let(BenchText::writing) ?: NO_VALUE,
    unit = "tok/s",
    label = "decode",
    active = writing,
    spoken = "${live.processor.spoken}, ${if (writing) "decode" else "waiting for the first token"}",
  )
}

@Composable
private fun BigNumber(value: String, unit: String, label: String, active: Boolean, spoken: String) {
  val c = Aegon.colors
  val color = animateColorAsState(
    targetValue = if (active) c.signalText else c.text,
    animationSpec = if (LocalReducedMotion.current) snap() else tween(250),
    label = "handover",
  )
  Column(
    Modifier.clearAndSetSemantics {
      contentDescription = spoken
      liveRegion = LiveRegionMode.Polite
    },
    verticalArrangement = Arrangement.spacedBy(3.dp),
  ) {
    NumberWithUnit(value, unit, BenchType.big, 12.5.sp, color = { color.value })
    Text(label, style = AegonType.monoValue, color = if (active) c.text else c.textMuted)
  }
}

/** Points of the line being written, recomputed only when there are new tokens to show. */
@Composable
private fun rememberLivePoints(trace: BenchTrace?, moment: State<BenchMoment>) = remember(trace) {
  derivedStateOf {
    val now = moment.value
    if (trace == null || now.stage != BenchStage.WRITING) emptyList() else BenchMath.speedLine(now.tokens, trace::tokenNs)
  }
}

@Composable
private fun LiveSpark(color: Color, trace: BenchTrace?, moment: State<BenchMoment>, height: Dp) {
  val points by rememberLivePoints(trace, moment)
  val count = points.lastOrNull()?.token ?: 0
  val average = if (trace != null && count > 1) {
    BenchMath.rate(count - 1, trace.tokenNs(count - 1) - trace.tokenNs(0))
  } else {
    null
  }
  SparkLine(points, average, color, height = height)
}

@Composable
private fun LiveMetrics(live: LiveBench, trace: BenchTrace?, moment: State<BenchMoment>) {
  val stage by remember { derivedStateOf { moment.value.stage } }
  TwoColumns(4, minWidth = 230.dp) { i ->
    when (i) {
      // Left, because decode runs on the right.
      0 -> MetricCard(
        icon = R.drawable.ic_speed,
        label = "Prefill",
        value = moment.value.readingRate?.let(BenchText::reading) ?: NO_VALUE,
        unit = "tok/s",
        note = "${BenchPlan.PROMPT_TOKENS}-token prompt",
        active = stage == BenchStage.READING,
      )
      1 -> {
        val now = moment.value
        MetricCard(
          icon = R.drawable.ic_pack,
          label = "Load",
          value = if (stage == BenchStage.STARTING) NO_VALUE else BenchText.seconds(now.loadNs / 1e9),
          unit = "s",
          note = "model load",
          active = stage == BenchStage.LOADING,
          readValue = stage != BenchStage.LOADING,
        )
      }
      2 -> {
        // Looked up whenever the moment changes, which it does while a test runs.
        moment.value
        MetricCard(
          icon = R.drawable.ic_memory,
          label = "Memory",
          value = trace?.peakMemoryBytes?.let(BenchText::gigabytes) ?: NO_VALUE,
          unit = "GB",
          note = "app peak so far",
          active = false,
        )
      }
      else -> MetricCard(
        icon = R.drawable.ic_backend_cpu,
        label = "Phone",
        value = live.batteryTempC?.let(BenchText::temperature) ?: NO_VALUE,
        unit = "°C",
        note = "battery sensor",
        active = false,
      )
    }
  }
}

@Composable
private fun LiveSpeedChart(live: LiveBench, trace: BenchTrace?, moment: State<BenchMoment>, height: Dp) {
  val finished = remember(live.run) { speedLines(live.run.entries) }
  val points by rememberLivePoints(trace, moment)
  val lines = remember(finished, points) {
    if (points.isEmpty()) finished else finished + SpeedLine(live.processor, points, live = true)
  }
  SpeedChart(lines, height)
}

@Composable
private fun LiveWaitBars(live: LiveBench, trace: BenchTrace?, moment: State<BenchMoment>) {
  val now = moment.value
  val rows = live.run.entries.map { entry ->
    if (entry.processor == live.processor && trace != null && now.stage != BenchStage.STARTING) {
      WaitRow(entry.processor, now.loadNs / 1e9, now.clockNs / 1e9, live = true)
    } else {
      waitRow(entry, notRun = NO_VALUE)
    }
  }
  WaitBars(rows, BenchMath.timeScale(rows.maxOf { it.totalSeconds ?: 0.0 }))
}
