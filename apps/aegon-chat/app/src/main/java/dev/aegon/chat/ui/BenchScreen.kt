package dev.aegon.chat.ui

import android.text.format.DateFormat
import androidx.annotation.DrawableRes
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.R
import dev.aegon.chat.bench.BenchModel
import dev.aegon.chat.bench.BenchProcessor
import dev.aegon.chat.bench.BenchRun
import dev.aegon.chat.bench.BenchState
import dev.aegon.chat.bench.BenchText
import dev.aegon.chat.bench.LiveBench
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.models.ByteFormat
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonDialog
import dev.aegon.chat.ui.components.AegonIcon
import dev.aegon.chat.ui.components.AegonSheet
import dev.aegon.chat.ui.components.AegonTopBar
import dev.aegon.chat.ui.components.ButtonKind
import dev.aegon.chat.ui.components.CardShape
import dev.aegon.chat.ui.components.HexBadge
import dev.aegon.chat.ui.components.HexBadgeText
import dev.aegon.chat.ui.components.HexShape
import dev.aegon.chat.ui.components.NoticeRow
import dev.aegon.chat.ui.components.SegmentedChoice
import dev.aegon.chat.ui.components.bottomHairline
import dev.aegon.chat.ui.components.topHairline
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import java.time.ZoneId

/** Everything the Bench tab can ask the app to do. */
class BenchActions(
  val onRun: (BenchModel, Set<BenchProcessor>) -> Unit,
  val onStop: () -> Unit,
  val onSkipCooling: () -> Unit,
  val onDismissNotice: () -> Unit,
  val onFreshRunShown: () -> Unit,
  val onOpenModels: () -> Unit,
)

private enum class BenchPage(val label: String) { NEW("New test"), RESULTS("Results") }

/** Work that has to end before a benchmark can start, because it would share the processors. */
internal enum class BenchBlocker { CHAT, TRANSFER, IMPORT }

internal fun benchBlocker(chat: ChatEngineStatus, models: ModelManagerUiState): BenchBlocker? = when {
  models.importProgress != null -> BenchBlocker.IMPORT
  chat is ChatEngineStatus.Loading || chat is ChatEngineStatus.Generating -> BenchBlocker.CHAT
  models.activeTransfer != null -> BenchBlocker.TRANSFER
  else -> null
}

private class PendingRun(val model: BenchModel, val processors: Set<BenchProcessor>, val blocker: BenchBlocker)

private val ProcessorsSaver = listSaver<Set<BenchProcessor>, String>(
  save = { chosen -> chosen.map { it.id } },
  restore = { ids -> ids.mapNotNull(BenchProcessor::byId).toSet() },
)

@Composable
fun BenchScreen(
  state: BenchState,
  models: ModelManagerUiState,
  chatStatus: ChatEngineStatus,
  device: DeviceProfile,
  actions: BenchActions,
  modifier: Modifier = Modifier,
  /** The engine's clock and the time of day. Only tests pass their own. */
  clockNs: () -> Long = System::nanoTime,
  wallMs: () -> Long = System::currentTimeMillis,
  zone: ZoneId = ZoneId.systemDefault(),
) {
  var page by rememberSaveable { mutableStateOf(BenchPage.NEW) }
  var modelId by rememberSaveable { mutableStateOf<String?>(null) }
  var processors by rememberSaveable(stateSaver = ProcessorsSaver) { mutableStateOf(BenchProcessor.DEFAULT) }
  var runId by rememberSaveable { mutableStateOf<Long?>(null) }
  var openProcessor by rememberSaveable { mutableStateOf<BenchProcessor?>(null) }
  var showPast by rememberSaveable { mutableStateOf(false) }
  var pending by remember { mutableStateOf<PendingRun?>(null) }

  LaunchedEffect(state.freshRunId) {
    val fresh = state.freshRunId ?: return@LaunchedEffect
    runId = fresh
    page = BenchPage.RESULTS
    openProcessor = null
    showPast = false
    actions.onFreshRunShown()
  }

  val run: (BenchModel, Set<BenchProcessor>) -> Unit = { model, chosen ->
    val blocker = benchBlocker(chatStatus, models)
    if (blocker == null) actions.onRun(model, chosen) else pending = PendingRun(model, chosen, blocker)
  }

  val live = state.live
  if (live != null) {
    BenchRunning(live, actions, clockNs, modifier)
    return
  }

  val use24Hours = DateFormat.is24HourFormat(LocalContext.current)
  val dateOf: (BenchRun) -> String = { BenchText.date(it.startedAtMs, wallMs(), zone, use24Hours) }
  val available = remember(models.installed) { models.installed.mapNotNull(BenchModel::of) }
  val shownRun = state.runs.firstOrNull { it.id == runId } ?: state.runs.firstOrNull()

  Column(modifier.fillMaxSize()) {
    AegonTopBar(
      title = "Bench",
      subtitle = if (page == BenchPage.NEW) "test speed on this phone" else deviceLine(device),
    )
    val head: @Composable ColumnScope.() -> Unit = {
      SegmentedChoice(
        options = BenchPage.entries,
        selected = page,
        onSelect = { page = it },
        label = { it.label },
        modifier = Modifier.fillMaxWidth(),
        fill = true,
      )
      state.notice?.let { NoticeRow(it, Aegon.colors.textMuted, actions.onDismissNotice) }
    }
    when (page) {
      BenchPage.NEW -> {
        val chosenModel = available.firstOrNull { it.id == modelId }
          ?: available.firstOrNull { it.id == models.activeModel?.id }
          ?: available.firstOrNull()
        val effectiveProcessors = if (chosenModel != null) {
          processors.filterTo(linkedSetOf()) { chosenModel.supports(it) }
        } else {
          processors
        }
        NewTest(
          head = head,
          models = available,
          scanned = models.hasScanned,
          selected = chosenModel,
          onSelect = { modelId = it.id },
          processors = effectiveProcessors,
          onToggle = { p, on -> processors = if (on) processors + p else processors - p },
          onRun = { chosenModel?.let { run(it, effectiveProcessors) } },
          onOpenModels = actions.onOpenModels,
        )
      }
      BenchPage.RESULTS -> if (shownRun == null) {
        NoResults(head, onNewTest = { page = BenchPage.NEW })
      } else {
        BenchResults(head, shownRun, dateOf(shownRun), onPastRuns = { showPast = true }, onOpen = { openProcessor = it })
      }
    }
  }

  if (showPast) {
    AegonSheet(onDismiss = { showPast = false }) {
      PastRunsSheet(state.runs, shownRun?.id, dateOf) {
        runId = it.id
        showPast = false
      }
    }
  }
  val openEntry = shownRun?.entries?.firstOrNull { it.processor == openProcessor }
  if (shownRun != null && openEntry != null) {
    val model = available.firstOrNull { it.id == shownRun.modelId }
    AegonSheet(onDismiss = { openProcessor = null }) {
      BenchDetailSheet(
        run = shownRun,
        entry = openEntry,
        device = deviceLine(device),
        date = dateOf(shownRun),
        onRunAgain = model?.let {
          {
            openProcessor = null
            run(it, setOf(openEntry.processor))
          }
        },
      )
    }
  }
  pending?.let { wanted ->
    BlockerDialog(
      blocker = wanted.blocker,
      onRun = {
        pending = null
        actions.onRun(wanted.model, wanted.processors)
      },
      onOpenModels = {
        pending = null
        actions.onOpenModels()
      },
      onDismiss = { pending = null },
    )
  }
}

private fun deviceLine(device: DeviceProfile) = "${device.name} · ${device.ramLabel.removeSuffix(" RAM")}"

/** Scrolls when the content is taller than the screen; [footer] stays in reach at the bottom. */
@Composable
internal fun ColumnScope.BenchPane(
  footer: (@Composable ColumnScope.() -> Unit)? = null,
  topPadding: Int = 6,
  gap: Int = 14,
  content: @Composable ColumnScope.() -> Unit,
) {
  BoxWithConstraints(Modifier.weight(1f).fillMaxWidth()) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .verticalScroll(rememberScrollState())
        .heightIn(min = maxHeight)
        .padding(start = 18.dp, end = 18.dp, top = topPadding.dp, bottom = 12.dp),
      verticalArrangement = Arrangement.spacedBy(gap.dp),
      content = content,
    )
  }
  if (footer != null) {
    Column(
      Modifier.fillMaxWidth().padding(start = 18.dp, end = 18.dp, bottom = 14.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
      content = footer,
    )
  }
}

@Composable
private fun ColumnScope.NewTest(
  head: @Composable ColumnScope.() -> Unit,
  models: List<BenchModel>,
  scanned: Boolean,
  selected: BenchModel?,
  onSelect: (BenchModel) -> Unit,
  processors: Set<BenchProcessor>,
  onToggle: (BenchProcessor, Boolean) -> Unit,
  onRun: () -> Unit,
  onOpenModels: () -> Unit,
) {
  val c = Aegon.colors
  if (models.isEmpty()) {
    BenchPane {
      head()
      if (scanned) {
        EmptyBench(
          icon = R.drawable.ic_models,
          title = "Get a model first",
          text = "Bench measures how fast a model runs on each processor of this phone.",
          button = "Open Models",
          onClick = onOpenModels,
        )
      }
    }
    return
  }
  BenchPane(
    footer = {
      AegonButton(
        "Run benchmark",
        onRun,
        Modifier.fillMaxWidth().heightIn(min = 48.dp),
        kind = ButtonKind.PRIMARY,
        icon = R.drawable.ic_telemetry,
        enabled = selected != null && processors.isNotEmpty(),
      )
    },
  ) {
    head()
    Column {
      BenchLabel("Model")
      Column(Modifier.fillMaxWidth().bottomHairline(c.line).selectableGroup()) {
        models.forEach { ModelRow(it, it.id == selected?.id, onClick = { onSelect(it) }) }
      }
    }
    Column(Modifier.padding(top = 4.dp)) {
      BenchLabel("Run on")
      TwoColumns(BenchProcessor.entries.size) { i ->
        val processor = BenchProcessor.entries[i]
        val supported = selected?.supports(processor) != false
        ProcessorTile(
          processor = processor,
          checked = supported && processor in processors,
          enabled = supported,
        ) { onToggle(processor, it) }
      }
    }
    Spacer(Modifier.weight(1f))
    Text(
      if (processors.isEmpty()) {
        "Choose at least one processor."
      } else if (selected?.vulkanOnly == true) {
        "This model runs on Vulkan GPU only — Hexagon and Hybrid are disabled because its weights do not fit the NPU."
      } else {
        "Same prompt on each processor. Aegon lets the phone cool in between, so the numbers can be compared."
      },
      style = AegonType.small,
      color = c.textMuted,
    )
  }
}

@Composable
private fun ModelRow(model: BenchModel, selected: Boolean, onClick: () -> Unit) {
  val c = Aegon.colors
  Row(
    modifier = Modifier
      .fillMaxWidth()
      .topHairline(c.line)
      .selectable(selected = selected, role = Role.RadioButton, onClick = onClick)
      .padding(vertical = 10.dp),
    horizontalArrangement = Arrangement.spacedBy(12.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    HexBadge { ink ->
      val size = model.badge
      if (size != null) HexBadgeText(size, ink) else AegonIcon(R.drawable.ic_models, null, size = 16.dp, tint = ink)
    }
    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(1.dp)) {
      Text(model.name, style = AegonType.monoName, color = c.text)
      Text(
        buildString {
          append(ByteFormat.formatModelSize(model.sizeBytes))
          append(" · ")
          append(model.profile)
          if (model.vulkanOnly) append(" · GPU only")
        },
        style = AegonType.monoMeta,
        color = c.textMuted,
      )
    }
    BenchRadio(selected, c.bg)
  }
}

@Composable
internal fun BenchRadio(selected: Boolean, hole: Color) {
  val c = Aegon.colors
  Box(
    Modifier.size(19.dp, 22.dp).background(if (selected) c.signal else c.line, HexShape),
    contentAlignment = Alignment.Center,
  ) {
    if (selected) {
      Box(Modifier.size(5.dp, 6.dp).background(c.onSignal, HexShape))
    } else {
      Box(Modifier.size(15.dp, 18.dp).background(hole, HexShape))
    }
  }
}

@get:DrawableRes
internal val BenchProcessor.icon: Int
  get() = when (this) {
    BenchProcessor.HEXAGON -> R.drawable.ic_backend_hexagon
    BenchProcessor.VULKAN -> R.drawable.ic_backend_vulkan
    BenchProcessor.HYBRID -> R.drawable.ic_backend_hybrid
    BenchProcessor.CPU -> R.drawable.ic_backend_cpu
  }

@Composable
private fun ProcessorTile(
  processor: BenchProcessor,
  checked: Boolean,
  enabled: Boolean = true,
  onChange: (Boolean) -> Unit,
) {
  val c = Aegon.colors
  val ink = if (checked && enabled) c.text else c.textMuted
  Row(
    modifier = Modifier
      .fillMaxWidth()
      .alpha(if (enabled) 1f else 0.45f)
      .clip(CardShape)
      .background(if (checked && enabled) c.surface else Color.Transparent)
      .border(1.dp, c.line, CardShape)
      .toggleable(value = checked, enabled = enabled, role = Role.Checkbox, onValueChange = onChange)
      .heightIn(min = 56.dp)
      .padding(horizontal = 11.dp, vertical = 9.dp),
    horizontalArrangement = Arrangement.spacedBy(9.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    AegonIcon(processor.icon, null, size = 18.dp, tint = ink)
    Column(Modifier.weight(1f)) {
      Text(processor.label, style = AegonType.monoValueStrong, color = ink)
      Text(if (enabled) processor.hint else "GPU only", style = AegonType.monoTag, color = c.textMuted)
    }
    val shape = RoundedCornerShape(5.dp)
    Box(
      Modifier
        .size(22.dp)
        .background(if (checked && enabled) c.signal else Color.Transparent, shape)
        .then(if (checked && enabled) Modifier else Modifier.border(1.dp, c.textMuted, shape)),
      contentAlignment = Alignment.Center,
    ) {
      if (checked && enabled) AegonIcon(R.drawable.ic_check, null, size = 14.dp, tint = c.onSignal)
    }
  }
}

@Composable
internal fun ColumnScope.EmptyBench(
  @DrawableRes icon: Int,
  title: String,
  text: String,
  button: String,
  onClick: () -> Unit,
) {
  val c = Aegon.colors
  Column(
    Modifier.fillMaxWidth().weight(1f),
    horizontalAlignment = Alignment.CenterHorizontally,
    verticalArrangement = Arrangement.spacedBy(12.dp, Alignment.CenterVertically),
  ) {
    AegonIcon(icon, null, size = 40.dp, tint = c.textMuted)
    Text(title, style = AegonType.title, color = c.text, textAlign = TextAlign.Center)
    Text(text, style = AegonType.row, color = c.textMuted, textAlign = TextAlign.Center)
    AegonButton(button, onClick, Modifier.heightIn(min = 48.dp), kind = ButtonKind.PRIMARY)
  }
}

@Composable
internal fun BlockerDialog(
  blocker: BenchBlocker,
  onRun: () -> Unit,
  onOpenModels: () -> Unit,
  onDismiss: () -> Unit,
) {
  val (title, text, confirm) = when (blocker) {
    BenchBlocker.CHAT -> Triple(
      "Chat is busy",
      "It is working on an answer. Stop it and run the benchmark? What is written so far stays in the chat.",
      "Stop and run",
    )
    BenchBlocker.TRANSFER -> Triple(
      "A model is being prepared",
      "That would slow the benchmark down. Pause it and run the benchmark? You can continue it in Models.",
      "Pause and run",
    )
    BenchBlocker.IMPORT -> Triple(
      "A model is being imported",
      "That would slow the benchmark down. Wait until it is done, or cancel it in Models.",
      "Open Models",
    )
  }
  AegonDialog(
    title = title,
    confirmLabel = confirm,
    onConfirm = if (blocker == BenchBlocker.IMPORT) onOpenModels else onRun,
    onDismiss = onDismiss,
  ) {
    Text(text, style = AegonType.row, color = Aegon.colors.textMuted)
  }
}

/** Shown in Chat when a message has to wait for the benchmark. The message stays in the input. */
@Composable
fun BenchRunningDialog(live: LiveBench?, onStop: () -> Unit, onDismiss: () -> Unit) {
  LaunchedEffect(live == null) { if (live == null) onDismiss() }
  if (live == null) return
  AegonDialog(
    title = if (live.stopping) "The benchmark is stopping" else "A benchmark is running",
    confirmLabel = if (live.stopping) "Stopping" else "Stop it",
    confirmEnabled = !live.stopping,
    onConfirm = onStop,
    onDismiss = onDismiss,
    dismissLabel = if (live.stopping) "Close" else "Keep running",
  ) {
    Text(
      if (live.stopping) {
        "It finishes the step it is in. This closes when Chat can answer again."
      } else {
        "Chat can answer when it is done. Stop it now? Processors that are finished keep their results."
      },
      style = AegonType.row,
      color = Aegon.colors.textMuted,
    )
  }
}

/** The screen going dark would end the benchmark. */
@Composable
fun KeepScreenOn() {
  val view = LocalView.current
  DisposableEffect(view) {
    view.keepScreenOn = true
    onDispose { view.keepScreenOn = false }
  }
}

/** A quiet button made of words and a chevron. */
@Composable
internal fun LinkButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier) {
  val c = Aegon.colors
  Row(
    modifier = modifier.clickable(role = Role.Button, onClick = onClick).padding(vertical = 4.dp),
    horizontalArrangement = Arrangement.spacedBy(4.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    Text(text, style = AegonType.buttonSmall, color = c.textMuted)
    AegonIcon(R.drawable.ic_chevron, null, size = 14.dp, tint = c.textMuted)
  }
}
