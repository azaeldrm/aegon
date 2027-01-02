package dev.aegon.chat.ui

import android.content.ClipData
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.BasicAlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.R
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ContextLimit
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.ByteFormat
import dev.aegon.chat.models.CatalogState
import dev.aegon.chat.models.CatalogSyncErrorKind
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.models.ModelNaming
import dev.aegon.chat.models.ModelPreset
import dev.aegon.chat.models.ModelTier
import dev.aegon.chat.models.ModelUrlValidator
import dev.aegon.chat.models.OptimizedSizes
import dev.aegon.chat.models.PendingDownload
import dev.aegon.chat.models.TransferStatus
import dev.aegon.chat.models.TransferView
import dev.aegon.chat.models.UrlValidationResult
import dev.aegon.chat.models.baseShortName
import dev.aegon.chat.models.lineName
import dev.aegon.chat.models.profileLabel
import dev.aegon.chat.models.shortLabel
import dev.aegon.chat.models.shortName
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.contextLabel
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonCard
import dev.aegon.chat.ui.components.AegonDialog
import dev.aegon.chat.ui.components.AegonDialogCard
import dev.aegon.chat.ui.components.AegonIcon
import dev.aegon.chat.ui.components.AegonIconButton
import dev.aegon.chat.ui.components.AegonNavRow
import dev.aegon.chat.ui.components.AegonSwitchRow
import dev.aegon.chat.ui.components.AegonTag
import dev.aegon.chat.ui.components.AegonTextField
import dev.aegon.chat.ui.components.AegonTopBar
import dev.aegon.chat.ui.components.ButtonKind
import dev.aegon.chat.ui.components.GroupLabel
import dev.aegon.chat.ui.components.HexBadge
import dev.aegon.chat.ui.components.HexBadgeText
import dev.aegon.chat.ui.components.ModelLine
import dev.aegon.chat.ui.components.ModelLineSize
import dev.aegon.chat.ui.components.NoticeRow
import dev.aegon.chat.ui.components.SegmentedChoice
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import dev.aegon.chat.ui.theme.badgeStyle
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class ModelsPage { INSTALLED, BROWSE }

class ModelsActions(
  val onStartChat: () -> Unit,
  val onSelectModel: (String) -> Unit,
  val onDeleteModel: (String) -> Unit,
  val onGetPreset: (ModelPreset) -> Unit,
  val onGetLink: (DownloadSpec) -> Unit,
  val onImportFile: () -> Unit,
  val onPause: () -> Unit,
  val onCancel: () -> Unit,
  val onRetry: () -> Unit,
  val onDiscard: () -> Unit,
  val onResumeDownload: (PendingDownload) -> Unit,
  val onDiscardDownload: (String) -> Unit,
  val onRefreshCatalog: () -> Unit,
  val onRescan: () -> Unit,
  val onDismissNotice: () -> Unit,
  val onOpenContext: (InstalledModel) -> Unit = {},
)

private sealed interface Confirm {
  data class Delete(val model: InstalledModel) : Confirm
  data class StopTransfer(val transfer: TransferView) : Confirm
  data class DiscardDownload(val pending: PendingDownload) : Confirm
}

@Composable
fun ModelsScreen(
  state: ModelManagerUiState,
  device: DeviceProfile,
  profile: PackProfile,
  page: ModelsPage,
  onPageChange: (ModelsPage) -> Unit,
  actions: ModelsActions,
  modifier: Modifier = Modifier,
  contextSize: Int = AppSettings.DEFAULT_CONTEXT_SIZE,
  backend: Backend? = null,
  nowMs: Long = System.currentTimeMillis(),
  contextOverrides: Map<String, Int> = emptyMap(),
  lastFitContexts: Map<String, Int> = emptyMap(),
  engineState: EngineState = EngineState(),
) {
  var confirm by remember { mutableStateOf<Confirm?>(null) }
  var showLinkDialog by rememberSaveable { mutableStateOf(false) }
  var query by rememberSaveable { mutableStateOf("") }
  var onlyFitting by rememberSaveable { mutableStateOf(true) }
  var selectedTierCode by rememberSaveable { mutableStateOf<String?>(null) }
  val selectedTier = ModelTier.fromCode(selectedTierCode)

  val subtitle = when {
    page == ModelsPage.BROWSE -> catalogSubtitle(state.catalogState, nowMs)
    state.hasScanned -> "${ByteFormat.formatModelSize(state.availableFreeBytes)} free"
    else -> "On this phone"
  }

  Column(modifier.fillMaxSize()) {
    AegonTopBar(
      title = if (page == ModelsPage.BROWSE) "Browse" else "Models",
      subtitle = subtitle,
      subtitleLiveRegion = page == ModelsPage.BROWSE,
    ) {
      if (page == ModelsPage.INSTALLED) {
        AegonIconButton(
          icon = R.drawable.ic_regenerate,
          contentDescription = "Look for new models on this device",
          onClick = actions.onRescan,
          enabled = !state.isScanning,
        )
      } else {
        AegonIconButton(
          icon = R.drawable.ic_regenerate,
          contentDescription = "Refresh models from Hugging Face",
          onClick = actions.onRefreshCatalog,
          enabled = !state.catalogState.isSyncing,
        )
      }
    }
    LazyColumn(
      modifier = Modifier.weight(1f),
      contentPadding = PaddingValues(start = 18.dp, end = 18.dp, top = 6.dp, bottom = 18.dp),
      verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
      item(key = "pages") {
        SegmentedChoice(
          options = ModelsPage.entries,
          selected = page,
          onSelect = onPageChange,
          label = {
            when (it) {
              ModelsPage.INSTALLED -> "On device · ${state.installed.size}"
              ModelsPage.BROWSE -> "Browse"
            }
          },
          modifier = Modifier.fillMaxWidth(),
          fill = true,
        )
      }
      activity(state, actions)
      when (page) {
        ModelsPage.INSTALLED -> installed(
          state = state,
          actions = actions,
          contextSize = contextSize,
          contextOverrides = contextOverrides,
          lastFitContexts = lastFitContexts,
          engineState = engineState,
          onBrowse = { onPageChange(ModelsPage.BROWSE) },
          onDelete = { confirm = Confirm.Delete(it) },
        )
        ModelsPage.BROWSE -> browse(
          state = state,
          device = device,
          profile = profile,
          contextSize = contextSize,
          backend = backend,
          query = query,
          onQueryChange = { query = it },
          onlyFitting = onlyFitting,
          onOnlyFittingChange = { onlyFitting = it },
          selectedTier = selectedTier,
          onSelectTier = { selectedTierCode = it?.code },
          onOpenLink = { showLinkDialog = true },
          actions = actions,
        )
      }
    }
  }

  confirm?.let { ConfirmDialog(it, state.activeModel?.id, actions, onDismiss = { confirm = null }) }
  if (showLinkDialog) {
    LinkDialog(
      catalog = state.catalogState.presets,
      onGet = {
        showLinkDialog = false
        actions.onGetLink(it)
      },
      onDismiss = { showLinkDialog = false },
    )
  }
}

private fun LazyListScope.activity(
  state: ModelManagerUiState,
  actions: ModelsActions,
) {
  val transfer = state.transfer
  if (transfer != null || state.pausedDownloads.isNotEmpty()) {
    item(key = "transfer") { TransferSection(state, actions) }
  }
  state.installed.firstOrNull { it.id == state.recentlyInstalledModelId }?.let { ready ->
    item(key = "ready") {
      ReadyCard(
        model = ready,
        isActive = ready.id == state.activeModel?.id,
        onStartChat = actions.onStartChat,
        onMakeActive = { actions.onSelectModel(ready.id) },
        onDismiss = actions.onDismissNotice,
      )
    }
  }
  if (state.errorMessage != null) {
    item(key = "error") { NoticeRow(state.errorMessage, Aegon.colors.err, actions.onDismissNotice) }
  }
  if (state.statusBanner != null) {
    item(key = "notice") { NoticeRow(state.statusBanner, Aegon.colors.textMuted, actions.onDismissNotice) }
  }
}

@Composable
internal fun TransferSection(
  state: ModelManagerUiState,
  actions: ModelsActions,
  modifier: Modifier = Modifier,
) {
  var confirm by remember { mutableStateOf<Confirm?>(null) }
  Column(modifier, verticalArrangement = Arrangement.spacedBy(10.dp)) {
    state.transfer?.let { transfer ->
      TransferCard(
        transfer = transfer,
        onPause = actions.onPause,
        onResume = actions.onRetry,
        onCancel = { confirm = Confirm.StopTransfer(transfer) },
      )
    }
    state.pausedDownloads.forEach { pending ->
      TransferCard(
        transfer = TransferView.ofPausedDownload(pending),
        onPause = {},
        onResume = { actions.onResumeDownload(pending) },
        onCancel = { confirm = Confirm.DiscardDownload(pending) },
      )
    }
  }
  confirm?.let { ConfirmDialog(it, state.activeModel?.id, actions, onDismiss = { confirm = null }) }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ReadyCard(
  model: InstalledModel,
  isActive: Boolean,
  onStartChat: () -> Unit,
  onMakeActive: () -> Unit,
  onDismiss: () -> Unit,
) {
  val c = Aegon.colors
  AegonCard {
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
      HexBadge(highlighted = true) { ink -> AegonIcon(R.drawable.ic_check, null, size = 18.dp, tint = ink) }
      Column(Modifier.weight(1f)) {
        Text("Ready", style = AegonType.title, color = c.text)
        Text(model.shortLabel, style = AegonType.monoValue, color = c.text)
        Text(
          "${ByteFormat.formatModelSize(model.sizeBytes)} on device",
          style = AegonType.monoMeta,
          color = c.textMuted,
        )
      }
    }
    FlowRow(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
    ) {
      AegonButton("Dismiss", onDismiss, kind = ButtonKind.GHOST, small = true)
      if (isActive) {
        AegonButton("Start chatting", onStartChat, kind = ButtonKind.PRIMARY, small = true)
      } else {
        AegonButton("Make active", onMakeActive, kind = ButtonKind.PRIMARY, small = true)
      }
    }
  }
}

private fun LazyListScope.installed(
  state: ModelManagerUiState,
  actions: ModelsActions,
  contextSize: Int,
  contextOverrides: Map<String, Int>,
  lastFitContexts: Map<String, Int>,
  engineState: EngineState,
  onBrowse: () -> Unit,
  onDelete: (InstalledModel) -> Unit,
) {
  if (state.installed.isEmpty() && state.hasScanned) {
    item(key = "empty") { NoModels(onBrowse, actions.onImportFile) }
  }
  items(state.installed, key = { it.id }) { model ->
    InstalledCard(
      model = model,
      isActive = model.id == state.activeModel?.id,
      canDelete = !state.isInUse(model.id),
      contextSize = contextSize,
      contextOverrides = contextOverrides,
      lastFitContexts = lastFitContexts,
      engineState = engineState,
      onOpenContext = { actions.onOpenContext(model) },
      onMakeActive = { actions.onSelectModel(model.id) },
      onDelete = { onDelete(model) },
    )
  }
  if (state.installed.isNotEmpty()) {
    item(key = "storage") {
      Text(
        text = "${ByteFormat.formatModelSize(state.installed.sumOf { it.sizeBytes })} used · " +
          "${ByteFormat.formatModelSize(state.availableFreeBytes)} free",
        style = AegonType.monoMeta,
        color = Aegon.colors.textMuted,
        modifier = Modifier.padding(top = 2.dp),
      )
    }
    item(key = "import") {
      AegonNavRow(
        title = "Import local file",
        subtitle = "Your original file is left untouched",
        onClick = actions.onImportFile,
        enabled = !state.isTransferActive,
      )
    }
  }
  if (state.adbPushPath.isNotEmpty()) {
    item(key = "adb") {
      val clipboard = LocalClipboard.current
      val scope = rememberCoroutineScope()
      AegonNavRow(
        title = "Copy folder path",
        subtitle = "Developers: models pushed with adb to this folder are picked up here",
        onClick = {
          scope.launch { clipboard.setClipEntry(ClipEntry(ClipData.newPlainText("Folder", state.adbPushPath))) }
        },
      )
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun NoModels(onBrowse: () -> Unit, onImport: () -> Unit) {
  val c = Aegon.colors
  Column(
    modifier = Modifier.fillMaxWidth().padding(vertical = 36.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
    verticalArrangement = Arrangement.spacedBy(14.dp),
  ) {
    AegonIcon(R.drawable.ic_empty, null, size = 40.dp, tint = c.textMuted)
    Text("No model on this device yet", style = AegonType.title, color = c.text, textAlign = TextAlign.Center)
    FlowRow(horizontalArrangement = Arrangement.spacedBy(10.dp, Alignment.CenterHorizontally)) {
      AegonButton("Browse", onBrowse, kind = ButtonKind.PRIMARY, icon = R.drawable.ic_search)
      AegonButton("Import local file", onImport, icon = R.drawable.ic_attach)
    }
  }
}

internal fun catalogSubtitle(catalog: CatalogState, nowMs: Long): String {
  val lastSyncedMs = catalog.lastSyncedMs
  return when {
    catalog.isSyncing -> "Checking Hugging Face"
    catalog.lastErrorKind == CatalogSyncErrorKind.OFFLINE && !catalog.hasSyncedSuccessfully -> "Offline · built-in list"
    catalog.lastErrorKind == CatalogSyncErrorKind.OFFLINE && lastSyncedMs != null ->
      "Offline · list from ${formatShortDate(lastSyncedMs)}"
    catalog.lastErrorKind == CatalogSyncErrorKind.UNAVAILABLE -> "Hugging Face unavailable"
    catalog.hasSyncedSuccessfully && catalog.newRepoIds.isNotEmpty() ->
      "Hugging Face · ${catalog.newRepoIds.size} new"
    catalog.hasSyncedSuccessfully && lastSyncedMs != null ->
      "Hugging Face · ${formatSyncAge(lastSyncedMs, nowMs)}"
    else -> "Built-in list"
  }
}

private fun formatSyncAge(syncedAtMs: Long, nowMs: Long): String {
  val ageMs = (nowMs - syncedAtMs).coerceAtLeast(0L)
  return when {
    ageMs < 60_000L -> "just now"
    ageMs < 3_600_000L -> "${ageMs / 60_000L} min ago"
    ageMs < 86_400_000L -> "${ageMs / 3_600_000L} h ago"
    else -> formatShortDate(syncedAtMs)
  }
}

private fun formatShortDate(timestampMs: Long): String =
  SimpleDateFormat("MMM d", Locale.US).format(Date(timestampMs))

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun InstalledCard(
  model: InstalledModel,
  isActive: Boolean,
  canDelete: Boolean,
  contextSize: Int,
  contextOverrides: Map<String, Int>,
  lastFitContexts: Map<String, Int>,
  engineState: EngineState,
  onOpenContext: () -> Unit,
  onMakeActive: () -> Unit,
  onDelete: () -> Unit,
) {
  val c = Aegon.colors
  AegonCard(selected = isActive) {
    ModelHeading(
      name = model.shortName,
      detail = if (model.tier != null) {
        ByteFormat.formatModelSize(model.sizeBytes)
      } else {
        "${ByteFormat.formatModelSize(model.sizeBytes)} · ${model.profileLabel}"
      },
      highlighted = isActive,
      badge = model.tier?.code,
      badgeStyle = model.tier?.badgeStyle ?: AegonType.badge,
      badgeDescription = model.tier?.let { "Size ${it.spokenSize}" },
    ) {
      if (isActive) StateText("Active", c.signalText)
    }
    if (model.vulkanOnly) {
      FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
      ) {
        AegonTag("GPU only")
      }
    }
    InstalledActionsRow(
      leading = {
        ContextLink(
          model = model,
          contextSize = contextSize,
          contextOverrides = contextOverrides,
          lastFitContexts = lastFitContexts,
          engineState = engineState,
          onOpenContext = onOpenContext,
        )
      },
      trailing = {
        Row(
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          AegonButton("Delete", onDelete, kind = ButtonKind.GHOST, small = true, enabled = canDelete)
          if (!isActive) AegonButton("Make active", onMakeActive, small = true)
        }
      },
    )
  }
}

@Composable
private fun InstalledActionsRow(
  leading: @Composable () -> Unit,
  trailing: @Composable () -> Unit,
) {
  Layout(
    modifier = Modifier.fillMaxWidth(),
    contents = listOf(leading, trailing),
  ) { (leadingMeasurables, trailingMeasurables), constraints ->
    val gapPx = 8.dp.roundToPx()
    val maxW = constraints.maxWidth
    val childConstraints = constraints.copy(minWidth = 0, minHeight = 0)
    val leadingPlaceable = leadingMeasurables.first().measure(childConstraints)
    val trailingPlaceable = trailingMeasurables.first().measure(childConstraints)
    val sameLine = leadingPlaceable.width + gapPx + trailingPlaceable.width <= maxW
    if (sameLine) {
      val h = maxOf(leadingPlaceable.height, trailingPlaceable.height)
      layout(maxW, h) {
        leadingPlaceable.placeRelative(0, (h - leadingPlaceable.height) / 2)
        trailingPlaceable.placeRelative(maxW - trailingPlaceable.width, (h - trailingPlaceable.height) / 2)
      }
    } else {
      val h = leadingPlaceable.height + gapPx + trailingPlaceable.height
      layout(maxW, h) {
        leadingPlaceable.placeRelative(0, 0)
        trailingPlaceable.placeRelative(maxW - trailingPlaceable.width, leadingPlaceable.height + gapPx)
      }
    }
  }
}

@Composable
private fun ContextLink(
  model: InstalledModel,
  contextSize: Int,
  contextOverrides: Map<String, Int>,
  lastFitContexts: Map<String, Int>,
  engineState: EngineState,
  onOpenContext: () -> Unit,
) {
  val c = Aegon.colors
  val isOwn = model.id in contextOverrides
  val choice = contextOverrides[model.id] ?: contextSize
  val isLoadedMatch = engineState.isLoaded &&
    engineState.loadedModelPath == model.file.absolutePath &&
    engineState.requestedContextLen == choice
  val lastFit = lastFitContexts[model.id]
  val valueText = when {
    isLoadedMatch && choice == AppSettings.CONTEXT_MAX -> "Max · ${engineState.contextLen}"
    isLoadedMatch && engineState.contextLimit == ContextLimit.MEMORY ->
      "${contextLabel(choice)} → ${engineState.contextLen}"
    !isLoadedMatch && choice == AppSettings.CONTEXT_MAX && lastFit != null -> "Max · $lastFit"
    else -> contextLabel(choice)
  }
  val spoken = when {
    isLoadedMatch && engineState.contextLimit == ContextLimit.MEMORY && choice != AppSettings.CONTEXT_MAX ->
      "Context length ${contextLabel(choice)}, running at ${engineState.contextLen} to fit free memory. Change"
    isLoadedMatch && choice == AppSettings.CONTEXT_MAX ->
      "Context length Max, running at ${engineState.contextLen}. Change"
    !isLoadedMatch && choice == AppSettings.CONTEXT_MAX && lastFit != null ->
      "Context length Max, last fit $lastFit, ${if (isOwn) "set for this model" else "default"}. Change"
    isOwn -> "Context length ${contextLabel(choice)}, set for this model. Change"
    else -> "Context length ${contextLabel(choice)}, default. Change"
  }
  Row(
    modifier = Modifier
      .clickable(role = Role.Button, onClick = onOpenContext)
      .heightIn(min = 34.dp)
      .clearAndSetSemantics { contentDescription = spoken },
    horizontalArrangement = Arrangement.spacedBy(3.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    Text(
      text = buildAnnotatedString {
        withStyle(SpanStyle(color = c.textMuted)) { append("ctx ") }
        withStyle(SpanStyle(color = if (isOwn) c.text else c.textMuted)) { append(valueText) }
      },
      style = AegonType.monoValue,
      maxLines = 1,
      softWrap = false,
    )
    AegonIcon(R.drawable.ic_chevron, null, size = 14.dp, tint = c.textMuted)
  }
}

@Composable
private fun ModelHeading(
  name: String,
  detail: String,
  highlighted: Boolean = false,
  badge: String? = null,
  badgeStyle: TextStyle = AegonType.badge,
  badgeDescription: String? = null,
  trailing: @Composable () -> Unit,
) {
  val c = Aegon.colors
  Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
    val badgeModifier = if (badgeDescription != null) {
      Modifier.clearAndSetSemantics { contentDescription = badgeDescription }
    } else {
      Modifier
    }
    HexBadge(modifier = badgeModifier, highlighted = highlighted) { ink ->
      val text = badge ?: ModelNaming.badge(name)
      if (text != null) {
        HexBadgeText(text, ink, style = badgeStyle)
      } else {
        AegonIcon(R.drawable.ic_models, null, size = 16.dp, tint = ink)
      }
    }
    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
      Text(name, style = AegonType.monoName, color = c.text)
      if (detail.isNotBlank()) {
        Text(detail, style = AegonType.caption, color = c.textMuted)
      }
    }
    trailing()
  }
}

private fun LazyListScope.browse(
  state: ModelManagerUiState,
  device: DeviceProfile,
  profile: PackProfile,
  contextSize: Int,
  backend: Backend?,
  query: String,
  onQueryChange: (String) -> Unit,
  onlyFitting: Boolean,
  onOnlyFittingChange: (Boolean) -> Unit,
  selectedTier: ModelTier?,
  onSelectTier: (ModelTier?) -> Unit,
  onOpenLink: () -> Unit,
  actions: ModelsActions,
) {
  item(key = "device") {
    AegonSwitchRow(
      title = "Fits this phone",
      subtitle = listOfNotNull(device.shortName, device.ramLabel, device.chipLabel).joinToString(" · "),
      checked = onlyFitting,
      onCheckedChange = onOnlyFittingChange,
    )
  }
  item(key = "search") {
    SearchField(query, onQueryChange, Modifier.fillMaxWidth())
  }
  item(key = "tiers") {
    SegmentedChoice(
      options = listOf(null) + ModelTier.entries,
      selected = selectedTier,
      onSelect = onSelectTier,
      label = { it?.code ?: "All" },
      description = {
        when (it) {
          null -> "All sizes"
          ModelTier.XS -> "Extra small, 6 GB phones"
          ModelTier.S -> "Small, 8 GB phones"
          ModelTier.M -> "Medium, 12 GB phones"
          ModelTier.L -> "Large, 16 GB and up"
        }
      },
      modifier = Modifier.fillMaxWidth(),
      fill = true,
    )
  }

  val all = browseEntries(state.catalogState, device, profile, contextSize, backend)
  val inTier = if (selectedTier == null) all else all.filter { it.preset.tier == selectedTier }
  val matchedInTier = inTier.filter { it.matches(query) }
  val matchedAnyTier = if (selectedTier == null) matchedInTier else all.filter { it.matches(query) }
  val shown = matchedInTier.filter { !onlyFitting || it.fits }
  val hiddenCount = matchedInTier.size - shown.size
  val ownTier = phoneTier(device.totalRamBytes)

  for (tier in ModelTier.entries) {
    val tierEntries = shown
      .filter { it.preset.tier == tier }
      .sortedBy { it.sizeBytes }
    if (tierEntries.isEmpty()) continue
    item(key = "tier-${tier.code}") {
      Column {
        GroupLabel(
          text = tierHeader(tier),
          trailing = if (tier == ownTier) "This phone" else null,
        )
        Text(
          text = tierSubtitle(tier),
          style = AegonType.caption,
          color = Aegon.colors.textMuted,
          modifier = Modifier.padding(top = 6.dp),
        )
      }
    }
    items(tierEntries, key = { it.preset.repo.ifBlank { it.preset.fileName } }) { entry ->
      BrowseCard(
        entry = entry,
        isInstalled = ModelCatalog.isInstalled(entry.preset, state.installed),
        isDownloading = state.activeTransfer?.sourceFileName.equals(entry.preset.fileName, ignoreCase = true),
        canGet = !state.isTransferActive,
        onGet = { actions.onGetPreset(entry.preset) },
      )
    }
  }

  val trimmedQuery = query.trim()
  val note = when {
    trimmedQuery.isNotEmpty() && matchedAnyTier.isEmpty() ->
      BrowseNoteSpec("No model matches “$trimmedQuery”.")
    trimmedQuery.isNotEmpty() && selectedTier != null && matchedInTier.isEmpty() ->
      BrowseNoteSpec("“$trimmedQuery” is not in ${selectedTier.code}.", "Search all") { onSelectTier(null) }
    trimmedQuery.isNotEmpty() && shown.isEmpty() && hiddenCount > 0 ->
      BrowseNoteSpec("“$trimmedQuery” needs more RAM than this phone has.", "Show") { onOnlyFittingChange(false) }
    selectedTier != null && shown.isEmpty() && hiddenCount > 0 ->
      BrowseNoteSpec("No ${selectedTier.code} model fits this phone.", "Show") { onOnlyFittingChange(false) }
    selectedTier != null && shown.isEmpty() && trimmedQuery.isEmpty() && hiddenCount == 0 ->
      BrowseNoteSpec("No ${selectedTier.code} models available.")
    shown.isEmpty() && hiddenCount > 0 ->
      BrowseNoteSpec("No model fits this phone.", "Show") { onOnlyFittingChange(false) }
    onlyFitting && hiddenCount > 0 -> {
      val text = if (hiddenCount == 1) {
        "1 more model needs more RAM."
      } else {
        "$hiddenCount more models need more RAM."
      }
      BrowseNoteSpec(text, "Show") { onOnlyFittingChange(false) }
    }
    else -> null
  }
  if (note != null) {
    item(key = "note") { BrowseNote(note) }
  }

  item(key = "import") {
    AegonNavRow(
      title = "Import local file",
      subtitle = "Your original file is left untouched",
      onClick = actions.onImportFile,
      enabled = !state.isTransferActive,
    )
  }
  item(key = "link") {
    AegonNavRow(
      title = "Add from a link",
      subtitle = "A direct link to an AegonInfer model file",
      onClick = onOpenLink,
      enabled = !state.isTransferActive,
    )
  }
}

private data class BrowseNoteSpec(
  val text: String,
  val buttonLabel: String? = null,
  val onClick: (() -> Unit)? = null,
)

@Composable
private fun BrowseNote(spec: BrowseNoteSpec) {
  Row(
    modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    Text(
      text = spec.text,
      style = AegonType.small,
      color = Aegon.colors.textMuted,
      modifier = Modifier.weight(1f),
    )
    val label = spec.buttonLabel
    val onClick = spec.onClick
    if (label != null && onClick != null) {
      AegonButton(label, onClick = onClick, small = true)
    }
  }
}

@Composable
private fun SearchField(query: String, onQueryChange: (String) -> Unit, modifier: Modifier = Modifier) {
  val focus = LocalFocusManager.current
  AegonTextField(
    value = query,
    onValueChange = onQueryChange,
    label = "Search models",
    modifier = modifier,
    leadingIcon = R.drawable.ic_search,
    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
    keyboardActions = KeyboardActions(onSearch = { focus.clearFocus() }),
    trailing = if (query.isEmpty()) {
      null
    } else {
      { AegonIconButton(R.drawable.ic_close, "Clear search", onClick = { onQueryChange("") }, iconSize = 16.dp) }
    },
  )
}

private data class BrowseEntry(
  val preset: ModelPreset,
  val effectiveProfile: PackProfile,
  val about: String,
  val sizeBytes: Long,
  val fits: Boolean,
  val requiredRamLabel: String,
  val contextCapLabel: String?,
  val isNew: Boolean,
) {
  fun matches(query: String): Boolean {
    val words = query.trim().lowercase(Locale.US).split(Regex("""\s+""")).filter { it.isNotEmpty() }
    if (words.isEmpty()) return true
    val tags = buildString {
      if (preset.vulkanOnly) append(" gpu only vulkan")
      if (preset.supportsVision) append(" vision image")
      if (preset.isMoE) append(" moe")
      if (preset.drafter != null) append(" drafter")
    }
    val text = "${preset.baseShortName} ${preset.displayName} $about$tags".lowercase(Locale.US)
    val tierCode = preset.tier.code.lowercase(Locale.US)
    return words.all { word ->
      if (word == "xs" || word == "s" || word == "m" || word == "l") {
        word == tierCode
      } else {
        word in text
      }
    }
  }
}

private fun phoneTier(totalRamBytes: Long): ModelTier {
  val gb = DeviceFit.reportedRamGb(totalRamBytes)
  return when {
    gb < 8 -> ModelTier.XS
    gb < 12 -> ModelTier.S
    gb < 16 -> ModelTier.M
    else -> ModelTier.L
  }
}

private fun tierHeader(tier: ModelTier): String = when (tier) {
  ModelTier.XS -> "XS · 6 GB phones"
  ModelTier.S -> "S · 8 GB phones"
  ModelTier.M -> "M · 12 GB phones"
  ModelTier.L -> "L · 16 GB+ flagships"
}

private fun tierSubtitle(tier: ModelTier): String = when (tier) {
  ModelTier.XS -> "Small models and the lightest builds"
  ModelTier.S -> "Mid-size models, compact builds"
  ModelTier.M -> "Higher precision and large MoE models"
  ModelTier.L -> "Highest precision. Some also run on 12 GB"
}

internal fun browseDescription(preset: ModelPreset): String = when (preset.id) {
  "lfm3-1.7b", "lfm3-1.7b-xs" -> "Liquid LFM3 · fastest replies"
  "minicpm5-2b", "minicpm5-2b-xs" -> "OpenBMB MiniCPM5 · compact"
  "qwen3.5-2b", "qwen3.5-2b-xs" -> "Qwen 3.5 · fast"
  "granite-4.2-3b", "granite-4.2-3b-s" -> "IBM Granite 4.2 · crisp and capable"
  "nemotron-dory2.0-4b-s", "nemotron-dory2.0-4b-xs" -> "NVIDIA Nemotron · smaller build"
  "nemotron-dory2.0-4b" -> "NVIDIA Nemotron · higher precision"
  "qwen3.5-4b-s", "qwen3.5-4b-xs" -> "Qwen 3.5 · smaller build"
  "qwen3.5-4b" -> "Qwen 3.5 · higher precision"
  "gemma-4-e2b-s", "gemma-4-e2b-xs" -> "Google Gemma 4 · smaller build"
  "gemma-4-e2b" -> "Google Gemma 4 · higher precision"
  "gemma-4-e4b-m", "gemma-4-e4b-s" -> "Google Gemma 4 · smaller build"
  "gemma-4-e4b" -> "Google Gemma 4 · higher precision"
  "granite-4.2-8b-m" -> "IBM Granite 4.2 · smaller build"
  "granite-4.2-8b" -> "IBM Granite 4.2 · higher precision"
  "minicpm5-15b-a2.5b-s" -> "OpenBMB MiniCPM5 · smallest build"
  "minicpm5-15b-a2.5b-m" -> "OpenBMB MiniCPM5 · smaller build"
  "minicpm5-15b-a2.5b-l", "minicpm5-15b-a2.5b" -> "OpenBMB MiniCPM5 · higher precision"
  "qwen4-35b-a3b-m" -> "Qwen 4 · smaller build"
  "qwen4-35b-a3b" -> "Qwen 4 · higher precision"
  else -> familyDisplayName(preset.family)
}

private fun familyDisplayName(family: ChatTemplateFamily): String = when (family) {
  ChatTemplateFamily.GEMMA4 -> "Google Gemma 4"
  ChatTemplateFamily.QWEN35 -> "Qwen 3.5"
  ChatTemplateFamily.QWEN4 -> "Qwen 4"
  ChatTemplateFamily.LFM3 -> "Liquid LFM3"
  ChatTemplateFamily.MINICPM5 -> "OpenBMB MiniCPM5"
  ChatTemplateFamily.GRANITE4 -> "IBM Granite 4.2"
  ChatTemplateFamily.DORY2 -> "NVIDIA Nemotron"
  ChatTemplateFamily.AUTO, ChatTemplateFamily.CHATML -> ""
}

private fun browseSizeText(entry: BrowseEntry): String {
  val preset = entry.preset
  val drafter = preset.drafter
  return when {
    preset.isMoE -> {
      val activeRamBytes = preset.activeRamBytes
      if (activeRamBytes != null) {
        val ramText = String.format(Locale.US, "%.1f GB", activeRamBytes / 1_000_000_000.0)
        "${ByteFormat.formatModelSize(entry.sizeBytes)} storage · $ramText RAM"
      } else {
        "${ByteFormat.formatModelSize(entry.sizeBytes)} storage"
      }
    }
    drafter != null ->
      "${ByteFormat.formatModelSize(entry.sizeBytes)} + ${ByteFormat.formatModelSize(drafter.expectedBytes)} drafter"
    else -> ByteFormat.formatModelSize(entry.sizeBytes)
  }
}

private fun browseEntries(
  catalog: CatalogState,
  device: DeviceProfile,
  profile: PackProfile,
  contextSize: Int = AppSettings.DEFAULT_CONTEXT_SIZE,
  backend: Backend? = null,
): List<BrowseEntry> =
  catalog.presets.map { preset ->
    val effectiveProfile = preset.resolveProfile(profile)
    val size = OptimizedSizes.of(preset, effectiveProfile)
    val fits = DeviceFit.fitsInRam(
      preset = preset,
      profile = effectiveProfile,
      totalRamBytes = device.totalRamBytes,
      contextSize = DeviceFit.BASE_CONTEXT_TOKENS,
      backend = backend,
    )
    val contextCapLabel = if (
      fits &&
      !preset.isMoE &&
      contextSize != AppSettings.CONTEXT_MAX &&
      !DeviceFit.fitsInRam(preset, effectiveProfile, device.totalRamBytes, contextSize, backend)
    ) {
      DeviceFit.maxFittingContext(
        preset = preset,
        profile = effectiveProfile,
        totalRamBytes = device.totalRamBytes,
        contextSizes = AppSettings.PRESET_CONTEXT_SIZES,
        backend = backend,
      )?.let { "Up to ${contextLabel(it)} context" }
    } else {
      null
    }
    val requiredRamLabel = if (!fits) {
      DeviceFit.requiredRamLabel(preset, effectiveProfile, backend)
    } else {
      ""
    }
    val normalizedRepo = preset.repo.trim().lowercase(Locale.US)
    BrowseEntry(
      preset = preset,
      effectiveProfile = effectiveProfile,
      about = browseDescription(preset),
      sizeBytes = size.bytes,
      fits = fits,
      requiredRamLabel = requiredRamLabel,
      contextCapLabel = contextCapLabel,
      isNew = normalizedRepo.isNotEmpty() && normalizedRepo in catalog.newRepoIds,
    )
  }

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun BrowseCard(
  entry: BrowseEntry,
  isInstalled: Boolean,
  isDownloading: Boolean,
  canGet: Boolean,
  onGet: () -> Unit,
) {
  val c = Aegon.colors
  AegonCard {
    ModelHeading(
      name = entry.preset.baseShortName,
      detail = entry.about,
      badge = entry.preset.tier.code,
      badgeStyle = entry.preset.tier.badgeStyle,
      badgeDescription = "Size ${entry.preset.tier.spokenSize}",
    ) {
      when {
        isInstalled -> StateText("On device", c.ok)
        isDownloading -> StateText("Downloading", c.signalText)
        !entry.preset.isSupportedFamily -> StateText("Needs app update", c.textMuted)
        else -> AegonButton("Get", onGet, small = true, enabled = canGet, icon = R.drawable.ic_download)
      }
    }
    FlowRow(
      horizontalArrangement = Arrangement.spacedBy(6.dp),
      verticalArrangement = Arrangement.spacedBy(6.dp),
      itemVerticalAlignment = Alignment.CenterVertically,
    ) {
      Text(browseSizeText(entry), style = AegonType.monoValue, color = c.text)
      if (!entry.fits) AegonTag(entry.requiredRamLabel, color = c.text)
      if (entry.fits && entry.contextCapLabel != null) AegonTag(entry.contextCapLabel)
      if (entry.isNew) AegonTag("New", color = c.signalText)
      if (entry.preset.supportsVision) AegonTag("Vision")
      if (entry.preset.isMoE) AegonTag("MoE")
      if (entry.preset.vulkanOnly) AegonTag("GPU only")
    }
  }
}

@Composable
private fun ConfirmDialog(
  confirm: Confirm,
  activeModelId: String?,
  actions: ModelsActions,
  onDismiss: () -> Unit,
) {
  val c = Aegon.colors
  when (confirm) {
    is Confirm.Delete -> AegonDialog(
      title = "Delete this model?",
      confirmLabel = "Delete",
      dismissLabel = "Keep",
      onConfirm = {
        onDismiss()
        actions.onDeleteModel(confirm.model.id)
      },
      onDismiss = onDismiss,
    ) {
      ModelLine(
        name = confirm.model.lineName,
        tier = confirm.model.tier,
        active = confirm.model.id == activeModelId,
        size = ModelLineSize.NAME,
      )
      Text(
        "This frees ${ByteFormat.formatModelSize(confirm.model.sizeBytes)} on this device.",
        style = AegonType.row,
        color = c.textMuted,
      )
    }
    is Confirm.StopTransfer -> AegonDialog(
      title = "Stop getting ${confirm.transfer.name}?",
      confirmLabel = "Stop",
      dismissLabel = "Go back",
      onConfirm = {
        onDismiss()
        if (confirm.transfer.status == TransferStatus.RUNNING) actions.onCancel() else actions.onDiscard()
      },
      onDismiss = onDismiss,
    ) {
      Text(
        "What was fetched so far is removed from this device.",
        style = AegonType.row,
        color = c.textMuted,
      )
    }
    is Confirm.DiscardDownload -> AegonDialog(
      title = "Discard this download?",
      confirmLabel = "Discard",
      dismissLabel = "Keep",
      onConfirm = {
        onDismiss()
        actions.onDiscardDownload(confirm.pending.fileName)
      },
      onDismiss = onDismiss,
    ) {
      Text(
        "${ByteFormat.formatModelSize(confirm.pending.partBytes)} already downloaded is removed.",
        style = AegonType.row,
        color = c.textMuted,
      )
    }
  }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun LinkDialog(
  onGet: (DownloadSpec) -> Unit,
  onDismiss: () -> Unit,
  catalog: List<ModelPreset> = ModelCatalog.presets,
) {
  BasicAlertDialog(onDismissRequest = onDismiss) {
    LinkDialogCard(onGet = onGet, onDismiss = onDismiss, catalog = catalog)
  }
}

@Composable
internal fun LinkDialogCard(
  onGet: (DownloadSpec) -> Unit,
  onDismiss: () -> Unit,
  catalog: List<ModelPreset> = ModelCatalog.presets,
) {
  var url by rememberSaveable { mutableStateOf("") }
  val problem = when (val result = ModelUrlValidator.validate(url)) {
    is UrlValidationResult.Invalid -> result.reason
    is UrlValidationResult.Valid -> null
  }
  val submit = { ModelUrlValidator.resolveDownloadSpec(url, catalog)?.let(onGet) ?: Unit }
  AegonDialogCard(
    title = "Add from a link",
    confirmLabel = "Get",
    confirmEnabled = problem == null,
    onConfirm = { submit() },
    onDismiss = onDismiss,
  ) {
    Text(
      "Paste the direct https link to an AegonInfer model file.",
      style = AegonType.row,
      color = Aegon.colors.textMuted,
    )
    AegonTextField(
      value = url,
      onValueChange = { url = it },
      label = "Link to a model file",
      placeholder = "https://",
      textStyle = AegonType.monoValue,
      singleLine = false,
      maxLines = 4,
      fill = Aegon.colors.bg,
      keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Done),
      keyboardActions = KeyboardActions(onDone = { if (problem == null) submit() }),
    )
    if (url.isNotBlank() && problem != null) StateText(problem, Aegon.colors.err, style = AegonType.caption)
  }
}
