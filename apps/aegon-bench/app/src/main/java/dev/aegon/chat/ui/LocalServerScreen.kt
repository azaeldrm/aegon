package dev.aegon.chat.ui

import android.content.ClipData
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.R
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.ModelNaming
import dev.aegon.chat.models.shortLabel
import dev.aegon.chat.server.LocalServerState
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonCard
import dev.aegon.chat.ui.components.AegonIconButton
import dev.aegon.chat.ui.components.AegonSwitchRow
import dev.aegon.chat.ui.components.AegonTextField
import dev.aegon.chat.ui.components.AegonTopBar
import dev.aegon.chat.ui.components.ButtonKind
import dev.aegon.chat.ui.components.CardShape
import dev.aegon.chat.ui.components.GroupLabel
import dev.aegon.chat.ui.components.RowLabel
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.components.bottomHairline
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

internal class LocalServerActions(
  val onBack: () -> Unit,
  val onStart: (Int) -> Unit,
  val onStop: () -> Unit,
  val onPortChange: (Int) -> Unit,
  val onOpenModels: () -> Unit,
)

@Composable
internal fun LocalServerScreen(
  serverState: LocalServerState,
  settings: AppSettings,
  models: ModelManagerUiState,
  engineState: EngineState,
  actions: LocalServerActions,
  modifier: Modifier = Modifier,
) {
  val c = Aegon.colors
  val focus = LocalFocusManager.current

  val isRunning = serverState is LocalServerState.Running
  val isStarting = serverState is LocalServerState.Starting
  val isOn = isRunning || isStarting
  val isPortEditable = !isOn
  val hasModels = models.installed.isNotEmpty()

  var portDraft by rememberSaveable { mutableStateOf(settings.localServerPort.toString()) }
  var editedPort by rememberSaveable { mutableStateOf(false) }
  LaunchedEffect(settings.localServerPort, isOn) {
    if (!editedPort || isOn) {
      val shown = (serverState as? LocalServerState.Running)?.port ?: settings.localServerPort
      portDraft = shown.toString()
      editedPort = false
    }
  }

  val parsedPort = LocalServerSnippets.parsePort(portDraft)
  val portError = if (isPortEditable) LocalServerSnippets.portValidationError(portDraft) else null
  val activePort = (serverState as? LocalServerState.Running)?.port
    ?: parsedPort
    ?: settings.localServerPort

  val status = LocalServerSnippets.statusDisplay(serverState)
  val statusColor = when (status.tone) {
    ServerStatusTone.MUTED -> c.textMuted
    ServerStatusTone.ACTIVE -> c.signalText
    ServerStatusTone.OK -> c.ok
    ServerStatusTone.ERROR -> c.err
  }

  val loadedModel = engineState.loadedModelPath?.let { path ->
    models.installed.firstOrNull { it.file.absolutePath == path }
  }
  val loadedLabel = loadedModel?.shortLabel
    ?: engineState.loadedModelPath?.let { ModelNaming.shortNameForFile(it) }
  val activeModel = models.activeModel ?: models.installed.firstOrNull()
  val resolvedBackend = engineState.activeBackend
    ?: activeModel?.let { DeviceFit.resolveChatBackend(it.vulkanOnly, settings.backend) }
    ?: settings.backend
  val showHexagonNote = LocalServerSnippets.shouldShowHexagonContextNote(
    configuredBackend = settings.backend,
    activeModel = activeModel,
    loadedBackend = engineState.activeBackend,
  )
  val effectiveContext = LocalServerSnippets.effectiveContextTokens(
    configuredContext = settings.contextSize,
    configuredBackend = settings.backend,
    activeModel = activeModel,
    loadedBackend = engineState.activeBackend,
  )

  val baseUrl = LocalServerSnippets.baseUrl(activePort)
  val curlSnippet = LocalServerSnippets.curlCommand(activePort)
  val piModel = loadedModel ?: activeModel
  val piSnippet = LocalServerSnippets.piConfig(
    port = activePort,
    modelId = piModel?.id,
    modelName = piModel?.familyLabel,
    contextWindow = effectiveContext,
    maxTokens = settings.maxOutputTokens,
  )

  Column(modifier.fillMaxSize()) {
    AegonTopBar(
      title = "Local server",
      subtitle = "127.0.0.1:$activePort",
      leading = {
        AegonIconButton(
          icon = R.drawable.ic_back,
          contentDescription = "Back",
          onClick = actions.onBack,
        )
      },
    )

    Column(
      modifier = Modifier
        .weight(1f)
        .verticalScroll(rememberScrollState())
        .padding(horizontal = 18.dp)
        .padding(bottom = 24.dp),
    ) {
      AegonSwitchRow(
        title = "Run local server",
        subtitle = when {
          !hasModels -> "Get a model in Models before starting"
          isRunning -> "Listening on 127.0.0.1:${serverState.port}"
          isStarting -> "Starting on 127.0.0.1:$activePort"
          else -> "OpenAI-compatible endpoint for apps on this phone"
        },
        checked = isOn,
        enabled = hasModels && (isOn || portError == null),
        onCheckedChange = { enable ->
          if (enable) {
            val portToUse = parsedPort ?: settings.localServerPort
            actions.onPortChange(portToUse)
            actions.onStart(portToUse)
          } else {
            actions.onStop()
          }
        },
        modifier = Modifier.semantics { stateDescription = status.label },
      )

      StateText(
        text = status.label,
        color = statusColor,
        style = if (status.tone == ServerStatusTone.ERROR) AegonType.small else AegonType.monoValue,
        modifier = Modifier.padding(top = 2.dp, bottom = 10.dp),
      )

      GroupLabel("Model")
      if (!hasModels) {
        AegonCard(modifier = Modifier.padding(top = 10.dp)) {
          Text(
            "No model on this device yet",
            style = AegonType.row,
            color = c.text,
          )
          Text(
            "Download or import a model in Models to turn the local server on.",
            style = AegonType.caption,
            color = c.textMuted,
          )
          AegonButton(
            text = "Open Models",
            onClick = actions.onOpenModels,
            modifier = Modifier.heightIn(min = 48.dp),
            kind = ButtonKind.PRIMARY,
          )
        }
      } else {
        AegonCard(modifier = Modifier.padding(top = 10.dp)) {
          val heading = if (loadedLabel != null) "Loaded now" else "Next request"
          val modelText = loadedLabel ?: activeModel?.shortLabel ?: "None installed"
          Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Text(heading, style = AegonType.caption, color = c.textMuted)
            Text(resolvedBackend.displayLabel, style = AegonType.monoMeta, color = c.textMuted)
          }
          Text(modelText, style = AegonType.monoName, color = c.text)
          Text(
            "Context up to $effectiveContext tokens",
            style = AegonType.monoMeta,
            color = c.textMuted,
          )
        }
        if (showHexagonNote) {
          Text(
            LocalServerSnippets.HEXAGON_CONTEXT_NOTE,
            style = AegonType.caption,
            color = c.textMuted,
            modifier = Modifier.padding(top = 8.dp),
          )
        }
      }

      GroupLabel("Network")
      Column(
        modifier = Modifier.padding(top = 10.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        RowLabel(
          title = "Port",
          subtitle = if (isPortEditable) "1024–65535 on 127.0.0.1" else "Stop the server to change the port",
        )
        AegonTextField(
          value = portDraft,
          onValueChange = { input ->
            val filtered = input.filter { it.isDigit() }.take(5)
            editedPort = true
            portDraft = filtered
            LocalServerSnippets.parsePort(filtered)?.let(actions.onPortChange)
          },
          label = "Port",
          placeholder = AppSettings.DEFAULT_LOCAL_SERVER_PORT.toString(),
          textStyle = AegonType.monoValue,
          enabled = isPortEditable,
          readOnly = !isPortEditable,
          keyboardOptions = KeyboardOptions(
            keyboardType = KeyboardType.Number,
            imeAction = ImeAction.Done,
          ),
          keyboardActions = KeyboardActions(onDone = { focus.clearFocus() }),
        )
        if (portError != null) {
          StateText(portError, c.err, style = AegonType.caption)
        }
        Text(
          LocalServerSnippets.LOOPBACK_NOTE,
          style = AegonType.caption,
          color = c.textMuted,
        )
      }

      GroupLabel("Connect")
      Column(
        modifier = Modifier.padding(top = 10.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        CopySnippetBlock(
          title = "Base URL",
          copyLabel = "Copy base URL",
          clipLabel = "Base URL",
          content = baseUrl,
        )
        CopySnippetBlock(
          title = "curl (Termux)",
          copyLabel = "Copy curl command",
          clipLabel = "curl command",
          content = curlSnippet,
        )
        CopySnippetBlock(
          title = "pi (~/.pi/agent/models.json)",
          copyLabel = "Copy pi config",
          clipLabel = "pi config",
          content = piSnippet,
        )
      }
    }
  }
}

@Composable
private fun CopySnippetBlock(
  title: String,
  copyLabel: String,
  clipLabel: String,
  content: String,
) {
  val c = Aegon.colors
  val clipboard = LocalClipboard.current
  val scope = rememberCoroutineScope()
  var copied by remember { mutableStateOf(false) }

  LaunchedEffect(copied) {
    if (copied) {
      delay(1500)
      copied = false
    }
  }

  Column(
    modifier = Modifier
      .fillMaxWidth()
      .clip(CardShape)
      .background(c.surface)
      .border(1.dp, c.line, CardShape),
  ) {
    Row(
      modifier = Modifier
        .fillMaxWidth()
        .bottomHairline(c.line)
        .padding(start = 12.dp, end = 2.dp),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Text(
        text = title,
        style = AegonType.monoMeta,
        color = c.textMuted,
        modifier = Modifier.weight(1f),
      )
      if (copied) {
        Text(
          text = "Copied",
          style = AegonType.monoTag,
          color = c.ok,
          modifier = Modifier.padding(end = 4.dp),
        )
      }
      AegonIconButton(
        icon = if (copied) R.drawable.ic_check else R.drawable.ic_copy,
        contentDescription = if (copied) "$clipLabel copied" else copyLabel,
        iconSize = 16.dp,
        tint = if (copied) c.ok else c.textMuted,
        onClick = {
          copied = true
          scope.launch {
            clipboard.setClipEntry(ClipEntry(ClipData.newPlainText(clipLabel, content)))
          }
        },
      )
    }
    Box(
      modifier = Modifier
        .fillMaxWidth()
        .horizontalScroll(rememberScrollState())
        .padding(horizontal = 12.dp, vertical = 10.dp),
    ) {
      Text(
        text = content,
        style = AegonType.code,
        color = c.text,
        softWrap = false,
      )
    }
  }
}
