package dev.aegon.chat.ui

import android.content.ClipData
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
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
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.R
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.ByteFormat
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.models.ModelNaming
import dev.aegon.chat.models.ModelPreset
import dev.aegon.chat.models.ModelUrlValidator
import dev.aegon.chat.models.OptimizedSizes
import dev.aegon.chat.models.PendingDownload
import dev.aegon.chat.models.TransferOrigin
import dev.aegon.chat.models.TransferStatus
import dev.aegon.chat.models.TransferView
import dev.aegon.chat.models.UrlValidationResult
import dev.aegon.chat.models.isOptimized
import dev.aegon.chat.models.shortLabel
import dev.aegon.chat.models.shortName
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonCard
import dev.aegon.chat.ui.components.AegonDialog
import dev.aegon.chat.ui.components.AegonIcon
import dev.aegon.chat.ui.components.AegonIconButton
import dev.aegon.chat.ui.components.AegonInlineSwitch
import dev.aegon.chat.ui.components.AegonNavRow
import dev.aegon.chat.ui.components.AegonSheet
import dev.aegon.chat.ui.components.AegonTag
import dev.aegon.chat.ui.components.AegonTextField
import dev.aegon.chat.ui.components.AegonTopBar
import dev.aegon.chat.ui.components.ButtonKind
import dev.aegon.chat.ui.components.HexBadge
import dev.aegon.chat.ui.components.HexBadgeText
import dev.aegon.chat.ui.components.HexDot
import dev.aegon.chat.ui.components.NoticeRow
import dev.aegon.chat.ui.components.OptionGroup
import dev.aegon.chat.ui.components.OptionRow
import dev.aegon.chat.ui.components.SegmentedChoice
import dev.aegon.chat.ui.components.SheetBody
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import kotlinx.coroutines.launch

enum class ModelsPage { INSTALLED, BROWSE }

/** Everything the Models tab can ask the app to do. */
class ModelsActions(
  val onStartChat: () -> Unit,
  val onSelectModel: (String) -> Unit,
  val onDeleteModel: (String) -> Unit,
  val onOptimizeModel: (InstalledModel) -> Unit,
  val onGetPreset: (ModelPreset) -> Unit,
  val onGetLink: (DownloadSpec) -> Unit,
  val onImportFile: () -> Unit,
  val onPause: () -> Unit,
  val onCancel: () -> Unit,
  val onResumeOptimize: () -> Unit,
  val onRetry: () -> Unit,
  val onDiscard: () -> Unit,
  val onResumeDownload: (PendingDownload) -> Unit,
  val onDiscardDownload: (String) -> Unit,
  val onProfileChange: (PackProfile) -> Unit,
  val onRescan: () -> Unit,
  val onDismissNotice: () -> Unit,
  val onGetImageSupport: (InstalledModel, ModelPreset) -> Unit = { _, _ -> },
)

private sealed interface Confirm {
  data class Delete(val model: InstalledModel) : Confirm
  data class StopTransfer(val transfer: TransferView, val keepsModel: Boolean) : Confirm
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
) {
  var confirm by remember { mutableStateOf<Confirm?>(null) }
  var showLinkDialog by rememberSaveable { mutableStateOf(false) }
  var showProfiles by rememberSaveable { mutableStateOf(false) }
  var query by rememberSaveable { mutableStateOf("") }
  var onlyFitting by rememberSaveable { mutableStateOf(true) }

  Column(modifier.fillMaxSize()) {
    AegonTopBar(
      title = if (page == ModelsPage.BROWSE) "Browse" else "Models",
      subtitle = "profile · ${profile.tag}",
    ) {
      if (page == ModelsPage.INSTALLED) {
        AegonIconButton(
          icon = R.drawable.ic_regenerate,
          contentDescription = "Look for new models on this device",
          onClick = actions.onRescan,
          enabled = !state.isScanning,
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
      activity(state, profile, actions)
      when (page) {
        ModelsPage.INSTALLED -> installed(
          state = state,
          actions = actions,
          onBrowse = { onPageChange(ModelsPage.BROWSE) },
          onDelete = { confirm = Confirm.Delete(it) },
        )
        ModelsPage.BROWSE -> browse(
          state = state,
          device = device,
          profile = profile,
          query = query,
          onQueryChange = { query = it },
          onlyFitting = onlyFitting,
          onOnlyFittingChange = { onlyFitting = it },
          onOpenProfiles = { showProfiles = true },
          onOpenLink = { showLinkDialog = true },
          actions = actions,
        )
      }
    }
  }

  confirm?.let { ConfirmDialog(it, actions, onDismiss = { confirm = null }) }
  if (showLinkDialog) {
    LinkDialog(
      onGet = {
        showLinkDialog = false
        actions.onGetLink(it)
      },
      onDismiss = { showLinkDialog = false },
    )
  }
  if (showProfiles) {
    AegonSheet(onDismiss = { showProfiles = false }) {
      ProfileSheetContent(
        selected = profile,
        onSelect = {
          actions.onProfileChange(it)
          showProfiles = false
        },
      )
    }
  }
}

/** What is happening right now: transfers, the model that just got ready, messages. */
private fun LazyListScope.activity(
  state: ModelManagerUiState,
  profile: PackProfile,
  actions: ModelsActions,
) {
  val transfer = state.transfer
  if (transfer != null || state.pausedDownloads.isNotEmpty()) {
    item(key = "transfer") { TransferSection(state, profile, actions) }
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

/** The model being prepared and any paused downloads. Stopping one asks first, wherever this is shown. */
@Composable
internal fun TransferSection(
  state: ModelManagerUiState,
  profile: PackProfile,
  actions: ModelsActions,
  modifier: Modifier = Modifier,
) {
  var confirm by remember { mutableStateOf<Confirm?>(null) }
  Column(modifier, verticalArrangement = Arrangement.spacedBy(10.dp)) {
    state.transfer?.let { transfer ->
      TransferCard(
        transfer = transfer,
        onPause = actions.onPause,
        onResume = if (transfer.status == TransferStatus.FAILED) actions.onRetry else actions.onResumeOptimize,
        onCancel = {
          confirm = Confirm.StopTransfer(transfer, keepsModel = state.transferOrigin == TransferOrigin.EXISTING)
        },
      )
    }
    state.pausedDownloads.forEach { pending ->
      TransferCard(
        transfer = TransferView.ofPausedDownload(pending, profile),
        onPause = {},
        onResume = { actions.onResumeDownload(pending) },
        onCancel = { confirm = Confirm.DiscardDownload(pending) },
      )
    }
  }
  confirm?.let { ConfirmDialog(it, actions, onDismiss = { confirm = null }) }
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
  onBrowse: () -> Unit,
  onDelete: (InstalledModel) -> Unit,
) {
  if (state.installed.isEmpty() && state.hasScanned) {
    item(key = "empty") { NoModels(onBrowse, actions.onImportFile) }
  }
  items(state.installed, key = { it.id }) { model ->
    val imageSupportPreset = if (model.isOptimized && !model.hasVision) {
      ModelCatalog.visionPresetFor(model)
    } else {
      null
    }
    InstalledCard(
      model = model,
      isActive = model.id == state.activeModel?.id,
      canOptimize = !state.isTransferActive,
      canDelete = !state.isInUse(model.id),
      onMakeActive = { actions.onSelectModel(model.id) },
      onOptimize = { actions.onOptimizeModel(model) },
      onGetImageSupport = imageSupportPreset?.let { preset -> { actions.onGetImageSupport(model, preset) } },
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

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun InstalledCard(
  model: InstalledModel,
  isActive: Boolean,
  canOptimize: Boolean,
  canDelete: Boolean,
  onMakeActive: () -> Unit,
  onOptimize: () -> Unit,
  onGetImageSupport: (() -> Unit)?,
  onDelete: () -> Unit,
) {
  val c = Aegon.colors
  val splitInParts = model.shardCount > 1
  AegonCard(selected = isActive) {
    ModelHeading(
      name = model.shortName,
      detail = "${ByteFormat.formatModelSize(model.sizeBytes)} · ${model.shortLabel.substringAfter(" · ")}",
      highlighted = isActive,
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
    if (!model.isOptimized) {
      Text(
        text = when {
          splitInParts && !model.completeShards -> "Some parts of this model are missing."
          splitInParts -> "This model is split in ${model.shardCount} parts and runs as it is."
          else -> "Runs as it is. Optimizing makes it smaller and lets it start faster."
        },
        style = AegonType.small,
        color = c.textMuted,
      )
    }
    FlowRow(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      AegonButton("Delete", onDelete, kind = ButtonKind.GHOST, small = true, enabled = canDelete)
      if (!model.isOptimized && !splitInParts) {
        AegonButton("Optimize", onOptimize, small = true, enabled = canOptimize, icon = R.drawable.ic_speed)
      }
      if (onGetImageSupport != null) {
        AegonButton("Get image support", onGetImageSupport, small = true, enabled = canOptimize, icon = R.drawable.ic_attach)
      }
      if (!isActive) AegonButton("Make active", onMakeActive, small = true)
    }
  }
}

@Composable
private fun ModelHeading(
  name: String,
  detail: String,
  highlighted: Boolean = false,
  trailing: @Composable () -> Unit,
) {
  val c = Aegon.colors
  Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
    HexBadge(highlighted = highlighted) { ink ->
      val size = ModelNaming.badge(name)
      if (size != null) HexBadgeText(size, ink) else AegonIcon(R.drawable.ic_models, null, size = 16.dp, tint = ink)
    }
    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
      Text(name, style = AegonType.monoName, color = c.text)
      Text(detail, style = AegonType.caption, color = c.textMuted)
    }
    trailing()
  }
}

@OptIn(ExperimentalLayoutApi::class)
private fun LazyListScope.browse(
  state: ModelManagerUiState,
  device: DeviceProfile,
  profile: PackProfile,
  query: String,
  onQueryChange: (String) -> Unit,
  onlyFitting: Boolean,
  onOnlyFittingChange: (Boolean) -> Unit,
  onOpenProfiles: () -> Unit,
  onOpenLink: () -> Unit,
  actions: ModelsActions,
) {
  item(key = "device") { DeviceStrip(device) }
  item(key = "search") {
    // Side by side as designed; stacked when the screen is narrow or the text is large.
    BoxWithConstraints {
      val sideBySide = maxWidth / LocalDensity.current.fontScale >= 340.dp
      if (sideBySide) {
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
          SearchField(query, onQueryChange, Modifier.weight(1f))
          AegonInlineSwitch("Fits in RAM", onlyFitting, onOnlyFittingChange)
        }
      } else {
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
          SearchField(query, onQueryChange)
          AegonInlineSwitch("Fits in RAM", onlyFitting, onOnlyFittingChange)
        }
      }
    }
  }

  val all = browseEntries(device, profile)
  val shown = all.filter { it.matches(query) && (!onlyFitting || it.fits) }
  items(shown, key = { it.preset.id }) { entry ->
    val original = state.installed.firstOrNull {
      !it.isOptimized && it.shardCount == 1 && it.shortName == entry.preset.shortName
    }
    BrowseCard(
      entry = entry,
      selectedProfile = profile,
      isInstalled = state.installed.any {
        it.isOptimized &&
          it.shortName == entry.preset.shortName &&
          it.quantTag.equals(entry.effectiveProfile.tag, ignoreCase = true)
      },
      canGet = !state.isTransferActive,
      onGet = { actions.onGetPreset(entry.preset) },
      onOptimize = original?.let { { actions.onOptimizeModel(it) } },
    )
  }
  if (shown.isEmpty()) {
    item(key = "none") {
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
          text = if (all.any { it.matches(query) }) {
            "Nothing here fits in this phone's RAM."
          } else {
            "No model matches “${query.trim()}”."
          },
          style = AegonType.row,
          color = Aegon.colors.textMuted,
        )
        if (onlyFitting && all.any { it.matches(query) }) {
          AegonButton("Show all sizes", onClick = { onOnlyFittingChange(false) }, small = true)
        }
      }
    }
  }
  item(key = "profile") {
    AegonNavRow(
      title = "Optimization profile",
      subtitle = "Applied when a model is downloaded or imported",
      value = profile.tag,
      onClick = onOpenProfiles,
      modifier = Modifier.padding(top = 4.dp),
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
  item(key = "link") {
    AegonNavRow(
      title = "Add from a link",
      subtitle = "A model file on the web, over https",
      onClick = onOpenLink,
      enabled = !state.isTransferActive,
    )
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
  val sizeLabel: String,
  val downloadBytes: Long,
  val fits: Boolean,
) {
  fun matches(query: String): Boolean {
    val words = query.trim().lowercase().split(' ').filter { it.isNotEmpty() }
    val tags = buildString {
      if (preset.vulkanOnly) append(" gpu only vulkan")
      if (preset.supportsVision) append(" vision image")
    }
    val text = "${preset.shortName} ${preset.displayName} $about$tags".lowercase()
    return words.all { it in text }
  }
}

private fun browseEntries(device: DeviceProfile, profile: PackProfile): List<BrowseEntry> =
  ModelCatalog.presets
    .map { preset ->
      val effectiveProfile = preset.resolveProfile(profile)
      val size = OptimizedSizes.of(preset, effectiveProfile)
      BrowseEntry(
        preset = preset,
        effectiveProfile = effectiveProfile,
        about = when (preset.id) {
          ModelCatalog.LFM3_1_7B.id -> "Liquid LFM3 · fastest replies"
          ModelCatalog.MINICPM5_2B.id -> "OpenBMB MiniCPM5 · quick and compact"
          ModelCatalog.QWEN_35_2B.id -> "Qwen 3.5 · fast · vision"
          ModelCatalog.GRANITE_42_3B.id -> "IBM Granite 4.2 · crisp and capable"
          ModelCatalog.GEMMA_4_E2B.id -> "Google Gemma 4 · everyday chat · vision"
          ModelCatalog.QWEN_35_4B.id -> "Qwen 3.5 · balanced · vision"
          ModelCatalog.GEMMA_4_E4B.id -> "Google Gemma 4 · stronger · vision"
          ModelCatalog.GRANITE_42_8B.id -> "IBM Granite 4.2 · largest dense"
          else -> preset.displayName
        },
        sizeBytes = size.bytes,
        sizeLabel = size.label,
        downloadBytes = preset.totalDownloadBytes(effectiveProfile),
        fits = DeviceFit.fitsInRam(size.bytes, device.totalRamBytes, drafterBytes = preset.drafter?.expectedBytes ?: 0L),
      )
    }

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun DeviceStrip(device: DeviceProfile) {
  val c = Aegon.colors
  FlowRow(
    modifier = Modifier
      .fillMaxWidth()
      .border(1.dp, c.line, RoundedCornerShape(7.dp))
      .padding(horizontal = 10.dp, vertical = 7.dp)
      .semantics(mergeDescendants = true) {},
    horizontalArrangement = Arrangement.spacedBy(8.dp),
    verticalArrangement = Arrangement.spacedBy(2.dp),
    itemVerticalAlignment = Alignment.CenterVertically,
  ) {
    AegonIcon(R.drawable.ic_memory, null, size = 15.dp, tint = c.textMuted)
    val parts = listOfNotNull(device.shortName, device.ramLabel, device.chipLabel)
    parts.forEachIndexed { index, part ->
      Text(part, style = AegonType.monoTag, color = if (index == 0) c.text else c.textMuted)
      if (index < parts.lastIndex) HexDot(c.textMuted, width = 4.dp, height = 5.dp)
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun BrowseCard(
  entry: BrowseEntry,
  selectedProfile: PackProfile,
  isInstalled: Boolean,
  canGet: Boolean,
  onGet: () -> Unit,
  /** Set when the model is already on the device, not optimized, so there is nothing to download. */
  onOptimize: (() -> Unit)?,
) {
  val c = Aegon.colors
  AegonCard {
    ModelHeading(name = entry.preset.shortName, detail = entry.about) {
      if (isInstalled) {
        StateText("On device", c.ok)
      } else if (onOptimize != null) {
        AegonButton("Optimize", onOptimize, small = true, enabled = canGet, icon = R.drawable.ic_speed)
      } else {
        AegonButton("Get", onGet, small = true, enabled = canGet, icon = R.drawable.ic_download)
      }
    }
    FlowRow(
      horizontalArrangement = Arrangement.spacedBy(6.dp),
      verticalArrangement = Arrangement.spacedBy(6.dp),
      itemVerticalAlignment = Alignment.CenterVertically,
    ) {
      Text(entry.sizeLabel, style = AegonType.monoValue, color = c.text)
      if (entry.fits) AegonTag("Fits in RAM", color = c.ok) else AegonTag("Needs more RAM", color = c.warn)
      if (entry.preset.vulkanOnly) AegonTag("GPU only")
      entry.preset.minFreeRamBytes?.let { minFree ->
        AegonTag("≥ ${ByteFormat.formatModelSize(minFree)} free", color = c.warn)
      }
      if (entry.effectiveProfile != selectedProfile) {
        AegonTag(entry.effectiveProfile.tag)
      }
      AegonTag("${ByteFormat.formatModelSize(entry.downloadBytes)} download")
    }
  }
}

@Composable
private fun ConfirmDialog(confirm: Confirm, actions: ModelsActions, onDismiss: () -> Unit) {
  val c = Aegon.colors
  when (confirm) {
    is Confirm.Delete -> AegonDialog(
      title = "Delete ${confirm.model.shortName}?",
      confirmLabel = "Delete",
      dismissLabel = "Keep",
      onConfirm = {
        onDismiss()
        actions.onDeleteModel(confirm.model.id)
      },
      onDismiss = onDismiss,
    ) {
      Text(
        "This frees ${ByteFormat.formatModelSize(confirm.model.sizeBytes)} on this device.",
        style = AegonType.row,
        color = c.textMuted,
      )
    }
    is Confirm.StopTransfer -> AegonDialog(
      title = "Stop getting ${confirm.transfer.name}?".takeUnless { confirm.keepsModel }
        ?: "Stop optimizing ${confirm.transfer.name}?",
      confirmLabel = "Stop",
      dismissLabel = "Go back",
      onConfirm = {
        onDismiss()
        if (confirm.transfer.status == TransferStatus.RUNNING) actions.onCancel() else actions.onDiscard()
      },
      onDismiss = onDismiss,
    ) {
      Text(
        if (confirm.keepsModel) {
          "The model you have is kept."
        } else {
          "What was fetched so far is removed from this device."
        },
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

@Composable
internal fun LinkDialog(onGet: (DownloadSpec) -> Unit, onDismiss: () -> Unit) {
  var url by rememberSaveable { mutableStateOf("") }
  val problem = when (val result = ModelUrlValidator.validate(url)) {
    is UrlValidationResult.Invalid -> result.reason
    is UrlValidationResult.Valid -> null
  }
  val submit = { ModelUrlValidator.resolveDownloadSpec(url)?.let(onGet) ?: Unit }
  AegonDialog(
    title = "Add from a link",
    confirmLabel = "Get",
    confirmEnabled = problem == null,
    onConfirm = { submit() },
    onDismiss = onDismiss,
  ) {
    Text(
      "Paste the direct https link to a model file. It is downloaded and optimized for this device.",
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

@Composable
internal fun ProfileSheetContent(selected: PackProfile, onSelect: (PackProfile) -> Unit) {
  SheetBody(title = "Optimization profile", subtitle = null) {
    OptionGroup {
      PackProfile.entries.forEach { option ->
        OptionRow(
          name = option.tag,
          tag = "Default".takeIf { option == PackProfile.DEFAULT },
          description = option.description,
          selected = option == selected,
          onClick = { onSelect(option) },
          nameStyle = AegonType.monoName,
        )
      }
    }
    Text(
      "Used for the next model you get. Catalog models that only ship q4 download q4 directly. Models already on this device do not change.",
      style = AegonType.caption,
      color = Aegon.colors.textMuted,
      modifier = Modifier.padding(top = 6.dp),
    )
  }
}
