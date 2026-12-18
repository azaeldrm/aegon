package dev.aegon.chat.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Compress
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Link
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.aegon.chat.ImportTransferProgress
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.engine.DownloadPackChoice
import dev.aegon.chat.engine.PackNaming
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.ByteFormat
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.models.ModelFormat
import dev.aegon.chat.models.ModelPreset
import dev.aegon.chat.models.ModelUrlValidator
import dev.aegon.chat.models.PendingDownload
import dev.aegon.chat.models.PipelineProgress
import dev.aegon.chat.models.PipelineResult
import dev.aegon.chat.models.PipelineStage
import dev.aegon.chat.models.UrlValidationResult

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun ModelManagerScreen(
  state: ModelManagerUiState,
  selectedPackChoice: DownloadPackChoice,
  canNavigateBack: Boolean,
  onBack: () -> Unit,
  onRescan: () -> Unit,
  onOpenSettings: () -> Unit,
  onSelectModel: (String) -> Unit,
  onDeleteModel: (String) -> Unit,
  onPackChoiceChange: (DownloadPackChoice) -> Unit,
  onDownloadPreset: (ModelPreset, DownloadPackChoice) -> Unit,
  onDownloadCustomUrl: (DownloadSpec, DownloadPackChoice) -> Unit,
  onResumePending: (PendingDownload, DownloadPackChoice) -> Unit,
  onDiscardPending: (String) -> Unit,
  onImportFile: () -> Unit,
  onPackExistingModel: (InstalledModel, PackProfile, Boolean) -> Unit,
  onPauseTransfer: () -> Unit,
  onCancelTransfer: (keepSourceGguf: Boolean) -> Unit,
  onResumePausedPack: () -> Unit,
  onDiscardPausedPack: (deleteSourceGguf: Boolean) -> Unit,
  onRetryFailed: () -> Unit,
  onDismissBanner: () -> Unit,
) {
  LaunchedEffect(Unit) {
    onRescan()
  }

  var showCustomUrlDialog by rememberSaveable { mutableStateOf(false) }
  var pendingDeleteModel by remember { mutableStateOf<InstalledModel?>(null) }
  var pendingPackModel by remember { mutableStateOf<InstalledModel?>(null) }
  var showCancelPackDialog by remember { mutableStateOf(false) }

  Scaffold(
    topBar = {
      TopAppBar(
        title = {
          Column {
            Text(
              text = "Models",
              style = MaterialTheme.typography.titleLarge,
            )
            Text(
              text = "${ByteFormat.formatBytes(state.availableFreeBytes)} free",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
        },
        navigationIcon = {
          if (canNavigateBack) {
            IconButton(onClick = onBack) {
              Icon(
                imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                contentDescription = "Back to chat",
              )
            }
          }
        },
        actions = {
          IconButton(onClick = onRescan, enabled = !state.isScanning) {
            Icon(
              imageVector = Icons.Rounded.Refresh,
              contentDescription = "Rescan models",
            )
          }
          IconButton(onClick = onOpenSettings) {
            Icon(
              imageVector = Icons.Rounded.Settings,
              contentDescription = "Settings",
            )
          }
        },
      )
    },
    contentWindowInsets = WindowInsets(0, 0, 0, 0),
  ) { innerPadding ->
    LazyColumn(
      modifier = Modifier
        .fillMaxSize()
        .padding(innerPadding)
        .navigationBarsPadding(),
      contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
      verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
      // Status or error banner
      if (state.errorMessage != null) {
        item(key = "error_banner") {
          Surface(
            shape = RoundedCornerShape(12.dp),
            color = MaterialTheme.colorScheme.errorContainer,
            contentColor = MaterialTheme.colorScheme.onErrorContainer,
          ) {
            Column(
              modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
              verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
              Row(
                verticalAlignment = Alignment.Top,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier.fillMaxWidth(),
              ) {
                Text(
                  text = state.errorMessage,
                  style = MaterialTheme.typography.bodyMedium,
                  modifier = Modifier.weight(1f),
                )
                IconButton(
                  onClick = onDismissBanner,
                  modifier = Modifier.size(28.dp),
                ) {
                  Icon(
                    imageVector = Icons.Rounded.Close,
                    contentDescription = "Dismiss",
                    modifier = Modifier.size(18.dp),
                  )
                }
              }
              if (state.failedSpec != null && !state.isTransferActive) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                  Button(onClick = onRetryFailed) {
                    Text(if (state.failedCanResume) "Resume & Retry" else "Retry")
                  }
                }
              }
            }
          }
        }
      } else if (state.statusBanner != null) {
        item(key = "status_banner") {
          Surface(
            shape = RoundedCornerShape(12.dp),
            color = MaterialTheme.colorScheme.secondaryContainer,
            contentColor = MaterialTheme.colorScheme.onSecondaryContainer,
          ) {
            Row(
              modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
              verticalAlignment = Alignment.CenterVertically,
              horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
              Text(
                text = state.statusBanner,
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.weight(1f),
              )
              val newId = state.recentlyInstalledModelId
              if (newId != null) {
                TextButton(onClick = { onSelectModel(newId) }) {
                  Text("Make active")
                }
              }
              IconButton(
                onClick = onDismissBanner,
                modifier = Modifier.size(28.dp),
              ) {
                Icon(
                  imageVector = Icons.Rounded.Close,
                  contentDescription = "Dismiss",
                  modifier = Modifier.size(18.dp),
                )
              }
            }
          }
        }
      }

      // Active download/pack progress card
      val activeTransfer = state.activeTransfer
      if (activeTransfer != null) {
        item(key = "active_transfer") {
          ActiveTransferCard(
            progress = activeTransfer,
            onPause = onPauseTransfer,
            onCancel = {
              if (activeTransfer.stage == PipelineStage.PACKING) {
                showCancelPackDialog = true
              } else {
                onCancelTransfer(false)
              }
            },
          )
        }
      }

      // Active SAF import progress card
      val importProgress = state.importProgress
      if (importProgress != null) {
        item(key = "active_import") {
          ActiveImportCard(
            progress = importProgress,
            onCancel = { onCancelTransfer(false) },
          )
        }
      }

      // Paused pack card (if user paused during packing)
      val pausedPack = state.pausedPack
      if (pausedPack != null && !state.isTransferActive) {
        item(key = "paused_pack") {
          PausedPackCard(
            paused = pausedPack,
            onResume = onResumePausedPack,
            onKeepRaw = { onDiscardPausedPack(false) },
            onDeleteGguf = { onDiscardPausedPack(true) },
          )
        }
      }

      // Resumable partial downloads
      if (state.pendingDownloads.isNotEmpty() && !state.isTransferActive) {
        item(key = "pending_header") {
          Text(
            text = "Paused downloads",
            style = MaterialTheme.typography.titleSmall,
            color = MaterialTheme.colorScheme.primary,
          )
        }
        items(state.pendingDownloads, key = { "pending_${it.fileName}" }) { pending ->
          PendingDownloadCard(
            pending = pending,
            onResume = { onResumePending(pending, selectedPackChoice) },
            onDiscard = { onDiscardPending(pending.fileName) },
          )
        }
      }

      // Installed models section
      item(key = "installed_header") {
        Row(
          modifier = Modifier.fillMaxWidth(),
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.SpaceBetween,
        ) {
          Text(
            text = "Installed models (${state.installed.size})",
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold,
          )
        }
      }

      if (state.installed.isEmpty()) {
        item(key = "installed_empty") {
          Card(
            colors = CardDefaults.cardColors(
              containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
            ),
          ) {
            Column(
              modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
              verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
              Text(
                text = "No models installed yet",
                style = MaterialTheme.typography.titleSmall,
              )
              Text(
                text = "Download a preset below (automatically packed to .aegon on-device), paste a custom HTTPS URL, import a local .gguf/.aegon file, or push files with adb.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
          }
        }
      } else {
        items(state.installed, key = { "installed_${it.id}" }) { model ->
          val isActive = state.activeModel?.id == model.id
          InstalledModelCard(
            model = model,
            isActive = isActive,
            transferBusy = state.isTransferActive,
            onActivate = { onSelectModel(model.id) },
            onPack = { pendingPackModel = model },
            onDelete = { pendingDeleteModel = model },
          )
        }
      }

      // Add local / custom model actions
      item(key = "add_actions") {
        Row(
          modifier = Modifier.fillMaxWidth(),
          horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
          OutlinedButton(
            onClick = onImportFile,
            enabled = !state.isTransferActive,
            modifier = Modifier.weight(1f),
          ) {
            Icon(
              imageVector = Icons.Rounded.FolderOpen,
              contentDescription = null,
              modifier = Modifier.size(18.dp),
            )
            Spacer(modifier = Modifier.width(6.dp))
            Text("Import file")
          }
          OutlinedButton(
            onClick = { showCustomUrlDialog = true },
            enabled = !state.isTransferActive,
            modifier = Modifier.weight(1f),
          ) {
            Icon(
              imageVector = Icons.Rounded.Link,
              contentDescription = null,
              modifier = Modifier.size(18.dp),
            )
            Spacer(modifier = Modifier.width(6.dp))
            Text("Custom URL")
          }
        }
      }

      item(key = "presets_divider") {
        HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
      }

      // Download presets + profile picker
      item(key = "presets_header") {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
          Text(
            text = "Download from HuggingFace",
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold,
          )
          Text(
            text = "On-device packing profile for downloaded .gguf models:",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
          FlowRow(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
          ) {
            DownloadPackChoice.entries.forEach { choice ->
              FilterChip(
                selected = selectedPackChoice == choice,
                onClick = { onPackChoiceChange(choice) },
                enabled = !state.isTransferActive,
                label = { Text(choice.shortLabel) },
              )
            }
          }
          Text(
            text = selectedPackChoice.description,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }

      items(ModelCatalog.presets, key = { "preset_${it.id}" }) { preset ->
        val expectedPackedName = selectedPackChoice.profile?.let {
          PackNaming.packedOutputFileName(preset.fileName, it)
        }
        val alreadyInstalled = state.installed.any { m ->
          m.fileName.equals(preset.fileName, ignoreCase = true) ||
            (expectedPackedName != null && m.fileName.equals(expectedPackedName, ignoreCase = true))
        }
        PresetCard(
          preset = preset,
          packChoice = selectedPackChoice,
          availableFreeBytes = state.availableFreeBytes,
          alreadyInstalled = alreadyInstalled,
          transferBusy = state.isTransferActive,
          onDownload = { onDownloadPreset(preset, selectedPackChoice) },
        )
      }

      // Developer adb push path hint
      if (state.adbPushPath.isNotBlank()) {
        item(key = "adb_hint") {
          Surface(
            shape = RoundedCornerShape(10.dp),
            color = MaterialTheme.colorScheme.surfaceContainerLow,
            modifier = Modifier
              .fillMaxWidth()
              .padding(top = 4.dp),
          ) {
            Column(
              modifier = Modifier.padding(12.dp),
              verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
              Text(
                text = "Developer adb push auto-discovery",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
              SelectionContainer {
                Text(
                  text = "adb push <model.aegon|.gguf> ${state.adbPushPath}/",
                  style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                  color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
              }
            }
          }
        }
      }
    }
  }

  if (showCustomUrlDialog) {
    CustomUrlDialog(
      initialPackChoice = selectedPackChoice,
      onDismiss = { showCustomUrlDialog = false },
      onConfirm = { spec, choice ->
        showCustomUrlDialog = false
        onDownloadCustomUrl(spec, choice)
      },
    )
  }

  pendingDeleteModel?.let { target ->
    AlertDialog(
      onDismissRequest = { pendingDeleteModel = null },
      title = { Text("Delete model?") },
      text = {
        Text(
          "Delete ${target.displayName} (${target.fileName}, ${ByteFormat.formatBytes(target.sizeBytes)}) from this device?",
        )
      },
      confirmButton = {
        Button(
          onClick = {
            pendingDeleteModel = null
            onDeleteModel(target.id)
          },
        ) {
          Text("Delete")
        }
      },
      dismissButton = {
        TextButton(onClick = { pendingDeleteModel = null }) {
          Text("Cancel")
        }
      },
    )
  }

  pendingPackModel?.let { target ->
    PackExistingModelDialog(
      model = target,
      availableFreeBytes = state.availableFreeBytes,
      onDismiss = { pendingPackModel = null },
      onConfirm = { profile, deleteSource ->
        pendingPackModel = null
        onPackExistingModel(target, profile, deleteSource)
      },
    )
  }

  if (showCancelPackDialog) {
    AlertDialog(
      onDismissRequest = { showCancelPackDialog = false },
      title = { Text("Cancel packing?") },
      text = {
        Text("The partial .aegon file will be deleted. Do you want to keep or delete the downloaded .gguf source file?")
      },
      confirmButton = {
        Button(
          onClick = {
            showCancelPackDialog = false
            onCancelTransfer(true)
          },
        ) {
          Text("Keep .gguf")
        }
      },
      dismissButton = {
        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
          TextButton(onClick = { showCancelPackDialog = false }) {
            Text("Continue")
          }
          TextButton(
            onClick = {
              showCancelPackDialog = false
              onCancelTransfer(false)
            },
          ) {
            Text("Delete .gguf")
          }
        }
      },
    )
  }
}

@Composable
private fun ActiveTransferCard(
  progress: PipelineProgress,
  onPause: () -> Unit,
  onCancel: () -> Unit,
) {
  Card(
    colors = CardDefaults.cardColors(
      containerColor = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f),
    ),
  ) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .padding(14.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      Text(
        text = progress.statusHeadline(),
        style = MaterialTheme.typography.titleSmall,
        fontWeight = FontWeight.SemiBold,
      )
      Text(
        text = progress.sourceFileName,
        style = MaterialTheme.typography.bodySmall,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
      )
      val fraction = progress.fraction
      if (fraction != null) {
        LinearProgressIndicator(
          progress = { fraction },
          modifier = Modifier.fillMaxWidth(),
        )
      } else {
        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
      }
      Text(
        text = progress.detailLine(),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        if (progress.stage == PipelineStage.DOWNLOADING || progress.stage == PipelineStage.PACKING) {
          OutlinedButton(onClick = onPause) {
            Icon(
              imageVector = Icons.Rounded.Pause,
              contentDescription = null,
              modifier = Modifier.size(16.dp),
            )
            Spacer(modifier = Modifier.width(4.dp))
            Text("Pause")
          }
        }
        TextButton(onClick = onCancel) {
          Text("Cancel")
        }
      }
    }
  }
}

@Composable
private fun ActiveImportCard(
  progress: ImportTransferProgress,
  onCancel: () -> Unit,
) {
  Card(
    colors = CardDefaults.cardColors(
      containerColor = MaterialTheme.colorScheme.secondaryContainer,
    ),
  ) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .padding(14.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      val pct = progress.percent
      Text(
        text = if (pct != null) "Importing $pct%" else "Importing file…",
        style = MaterialTheme.typography.titleSmall,
        fontWeight = FontWeight.SemiBold,
      )
      Text(
        text = progress.fileName,
        style = MaterialTheme.typography.bodySmall,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
      )
      val frac = progress.fraction
      if (frac != null) {
        LinearProgressIndicator(progress = { frac }, modifier = Modifier.fillMaxWidth())
      } else {
        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
      }
      val speed = ByteFormat.formatSpeed(progress.bytesPerSec)
      val size = ByteFormat.formatProgressMb(progress.bytesCopied, progress.totalBytes)
      Text(
        text = if (speed.isNotEmpty()) "$size · $speed" else size,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      TextButton(onClick = onCancel) {
        Text("Cancel")
      }
    }
  }
}

@Composable
private fun PausedPackCard(
  paused: PipelineResult.PausedPack,
  onResume: () -> Unit,
  onKeepRaw: () -> Unit,
  onDeleteGguf: () -> Unit,
) {
  Card(
    colors = CardDefaults.cardColors(
      containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
    ),
  ) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .padding(14.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      Text(
        text = "Packing paused (${paused.profile.tag})",
        style = MaterialTheme.typography.titleSmall,
        fontWeight = FontWeight.SemiBold,
      )
      Text(
        text = paused.sourceGgufFile.name,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
      )
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(onClick = onResume) {
          Icon(
            imageVector = Icons.Rounded.PlayArrow,
            contentDescription = null,
            modifier = Modifier.size(16.dp),
          )
          Spacer(modifier = Modifier.width(4.dp))
          Text("Resume pack")
        }
        OutlinedButton(onClick = onKeepRaw) {
          Text("Keep .gguf")
        }
        TextButton(onClick = onDeleteGguf) {
          Text("Delete")
        }
      }
    }
  }
}

@Composable
private fun PendingDownloadCard(
  pending: PendingDownload,
  onResume: () -> Unit,
  onDiscard: () -> Unit,
) {
  Card(
    colors = CardDefaults.cardColors(
      containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
    ),
  ) {
    Row(
      modifier = Modifier
        .fillMaxWidth()
        .padding(12.dp),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
      Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(
          text = pending.fileName,
          style = MaterialTheme.typography.bodyMedium,
          fontWeight = FontWeight.Medium,
          maxLines = 1,
          overflow = TextOverflow.Ellipsis,
        )
        Text(
          text = ByteFormat.formatProgressMb(pending.partBytes, pending.expectedBytes),
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
      FilledTonalButton(onClick = onResume) {
        Text("Resume")
      }
      TextButton(onClick = onDiscard) {
        Text("Discard")
      }
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun InstalledModelCard(
  model: InstalledModel,
  isActive: Boolean,
  transferBusy: Boolean,
  onActivate: () -> Unit,
  onPack: () -> Unit,
  onDelete: () -> Unit,
) {
  val colors = MaterialTheme.colorScheme
  Card(
    modifier = Modifier
      .fillMaxWidth()
      .clickable(onClick = onActivate),
    colors = CardDefaults.cardColors(
      containerColor = if (isActive) {
        colors.primaryContainer.copy(alpha = 0.45f)
      } else {
        colors.surfaceContainerLow
      },
    ),
    border = if (isActive) BorderStroke(1.5.dp, colors.primary) else null,
  ) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .padding(14.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Row(
          modifier = Modifier.weight(1f),
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
          if (isActive) {
            Icon(
              imageVector = Icons.Rounded.CheckCircle,
              contentDescription = "Active model",
              tint = colors.primary,
              modifier = Modifier.size(20.dp),
            )
          }
          Column {
            Text(
              text = model.familyLabel,
              style = MaterialTheme.typography.titleSmall,
              fontWeight = FontWeight.SemiBold,
              maxLines = 1,
              overflow = TextOverflow.Ellipsis,
            )
            Text(
              text = model.fileName,
              style = MaterialTheme.typography.bodySmall,
              color = colors.onSurfaceVariant,
              maxLines = 1,
              overflow = TextOverflow.Ellipsis,
            )
          }
        }
        IconButton(onClick = onDelete, enabled = !transferBusy) {
          Icon(
            imageVector = Icons.Rounded.Delete,
            contentDescription = "Delete model",
          )
        }
      }

      FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
      ) {
        TagBadge(text = model.format.displayName, highlighted = model.format == ModelFormat.AEGON)
        model.quantTag?.let { TagBadge(text = it, highlighted = false) }
        TagBadge(text = ByteFormat.formatBytes(model.sizeBytes), highlighted = false)
        if (model.shardCount > 1) {
          TagBadge(
            text = if (model.completeShards) "${model.shardCount} shards" else "incomplete shards",
            highlighted = false,
          )
        }
        if (isActive) {
          TagBadge(text = "Active", highlighted = true)
        }
      }

      if (model.format == ModelFormat.GGUF && model.shardCount == 1) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          AssistChip(
            onClick = onPack,
            enabled = !transferBusy,
            label = { Text("Pack to .aegon…") },
            leadingIcon = {
              Icon(
                imageVector = Icons.Rounded.Compress,
                contentDescription = null,
                modifier = Modifier.size(16.dp),
              )
            },
          )
        }
      }
    }
  }
}

@Composable
private fun PresetCard(
  preset: ModelPreset,
  packChoice: DownloadPackChoice,
  availableFreeBytes: Long,
  alreadyInstalled: Boolean,
  transferBusy: Boolean,
  onDownload: () -> Unit,
) {
  val requiredBytes = PackNaming.requiredFreeBytesForDownloadAndPack(
    ggufTotalBytes = preset.sizeBytes,
    alreadyDownloadedBytes = 0L,
    profile = packChoice.profile,
    headroomBytes = ByteFormat.DEFAULT_FREE_HEADROOM_BYTES,
  )
  val lowSpace = availableFreeBytes > 0L && availableFreeBytes < requiredBytes

  Card(
    colors = CardDefaults.cardColors(
      containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
    ),
  ) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .padding(14.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
          Text(
            text = preset.displayName,
            style = MaterialTheme.typography.titleSmall,
            fontWeight = FontWeight.SemiBold,
          )
          val packedEstimate = packChoice.profile?.let { prof ->
            val est = PackNaming.estimatePackedBytes(preset.sizeBytes, prof)
            " → ~${ByteFormat.formatBytes(est)} .aegon (${prof.tag})"
          }.orEmpty()
          Text(
            text = "${preset.quant} · ${ByteFormat.formatBytes(preset.sizeBytes)} download$packedEstimate",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
        Spacer(modifier = Modifier.width(8.dp))
        if (alreadyInstalled) {
          TagBadge(text = "Installed", highlighted = true)
        } else {
          FilledTonalButton(
            onClick = onDownload,
            enabled = !transferBusy,
          ) {
            Icon(
              imageVector = Icons.Rounded.Download,
              contentDescription = null,
              modifier = Modifier.size(16.dp),
            )
            Spacer(modifier = Modifier.width(4.dp))
            Text("Download")
          }
        }
      }

      if (lowSpace && !alreadyInstalled) {
        Text(
          text = "Needs ~${ByteFormat.formatBytes(requiredBytes)} free during download + pack.",
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.error,
        )
      }
    }
  }
}

@Composable
private fun TagBadge(
  text: String,
  highlighted: Boolean,
) {
  Surface(
    shape = RoundedCornerShape(6.dp),
    color = if (highlighted) {
      MaterialTheme.colorScheme.primaryContainer
    } else {
      MaterialTheme.colorScheme.surfaceContainerHighest
    },
    contentColor = if (highlighted) {
      MaterialTheme.colorScheme.onPrimaryContainer
    } else {
      MaterialTheme.colorScheme.onSurfaceVariant
    },
  ) {
    Text(
      text = text,
      style = MaterialTheme.typography.labelSmall,
      modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
    )
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CustomUrlDialog(
  initialPackChoice: DownloadPackChoice,
  onDismiss: () -> Unit,
  onConfirm: (DownloadSpec, DownloadPackChoice) -> Unit,
) {
  var rawUrl by rememberSaveable { mutableStateOf("") }
  var packChoice by remember { mutableStateOf(initialPackChoice) }

  val validation = remember(rawUrl) {
    if (rawUrl.isBlank()) null else ModelUrlValidator.validate(rawUrl)
  }
  val validResult = validation as? UrlValidationResult.Valid

  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text("Download from custom URL") },
    text = {
      Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        OutlinedTextField(
          value = rawUrl,
          onValueChange = { rawUrl = it },
          label = { Text("HTTPS .gguf or .aegon URL") },
          placeholder = { Text("https://huggingface.co/.../model.gguf") },
          singleLine = true,
          isError = validation is UrlValidationResult.Invalid,
          supportingText = {
            when (validation) {
              is UrlValidationResult.Invalid -> Text(validation.reason)
              is UrlValidationResult.Valid -> Text("File: ${validation.fileName} (${validation.format.displayName})")
              null -> Text("HTTPS only. Supports direct HuggingFace / resolve links.")
            }
          },
          modifier = Modifier.fillMaxWidth(),
        )

        if (validResult == null || validResult.format == ModelFormat.GGUF) {
          Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(
              text = "On-device packing",
              style = MaterialTheme.typography.labelLarge,
            )
            FlowRow(
              horizontalArrangement = Arrangement.spacedBy(6.dp),
              verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
              DownloadPackChoice.entries.forEach { choice ->
                FilterChip(
                  selected = packChoice == choice,
                  onClick = { packChoice = choice },
                  label = { Text(choice.shortLabel) },
                )
              }
            }
            Text(
              text = packChoice.description,
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
        }
      }
    },
    confirmButton = {
      Button(
        enabled = validResult != null,
        onClick = {
          val spec = ModelUrlValidator.resolveDownloadSpec(rawUrl)
          if (spec != null) {
            onConfirm(spec, packChoice)
          }
        },
      ) {
        Text("Download")
      }
    },
    dismissButton = {
      TextButton(onClick = onDismiss) {
        Text("Cancel")
      }
    },
  )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PackExistingModelDialog(
  model: InstalledModel,
  availableFreeBytes: Long,
  onDismiss: () -> Unit,
  onConfirm: (PackProfile, Boolean) -> Unit,
) {
  var selectedProfile by remember { mutableStateOf(PackProfile.DEFAULT) }
  var deleteSource by remember { mutableStateOf(true) }

  val estOutputBytes = PackNaming.estimatePackedBytes(model.sizeBytes, selectedProfile)
  val neededBytes = estOutputBytes + ByteFormat.DEFAULT_FREE_HEADROOM_BYTES
  val lowSpace = availableFreeBytes > 0L && availableFreeBytes < neededBytes

  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text("Pack to .aegon") },
    text = {
      Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text(
          text = "Pack ${model.fileName} (${ByteFormat.formatBytes(model.sizeBytes)}) into an optimized .aegon archive on this device.",
          style = MaterialTheme.typography.bodySmall,
        )

        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
          PackProfile.entries.forEach { profile ->
            FilterChip(
              selected = selectedProfile == profile,
              onClick = { selectedProfile = profile },
              label = { Text(profile.displayLabel) },
            )
          }
        }
        Text(
          text = "${selectedProfile.description} · est. ~${ByteFormat.formatBytes(estOutputBytes)}",
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        if (lowSpace) {
          Text(
            text = "Not enough free storage (need ~${ByteFormat.formatBytes(neededBytes)}, ${ByteFormat.formatBytes(availableFreeBytes)} free).",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.error,
          )
        }

        Row(
          verticalAlignment = Alignment.CenterVertically,
          modifier = Modifier
            .fillMaxWidth()
            .clickable { deleteSource = !deleteSource },
        ) {
          Checkbox(
            checked = deleteSource,
            onCheckedChange = { deleteSource = it },
          )
          Text(
            text = "Delete original .gguf after packing succeeds",
            style = MaterialTheme.typography.bodySmall,
          )
        }
      }
    },
    confirmButton = {
      Button(
        enabled = !lowSpace,
        onClick = { onConfirm(selectedProfile, deleteSource) },
      ) {
        Text("Pack")
      }
    },
    dismissButton = {
      TextButton(onClick = onDismiss) {
        Text("Cancel")
      }
    },
  )
}
