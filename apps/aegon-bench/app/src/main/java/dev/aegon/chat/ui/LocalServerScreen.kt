package dev.aegon.chat.ui

import android.content.ClipData
import android.content.ClipDescription
import android.os.Build
import android.os.PersistableBundle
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
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.R
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.queryModelContextLimit
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.ModelNaming
import dev.aegon.chat.models.lineName
import dev.aegon.chat.server.AddressKind
import dev.aegon.chat.server.LocalServerState
import dev.aegon.chat.server.ReachableAddress
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.LocalServerAccess
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonCard
import dev.aegon.chat.ui.components.AegonDialog
import dev.aegon.chat.ui.components.AegonIconButton
import dev.aegon.chat.ui.components.AegonSwitchRow
import dev.aegon.chat.ui.components.AegonTextField
import dev.aegon.chat.ui.components.AegonTopBar
import dev.aegon.chat.ui.components.ButtonKind
import dev.aegon.chat.ui.components.CardShape
import dev.aegon.chat.ui.components.GroupLabel
import dev.aegon.chat.ui.components.ModelLine
import dev.aegon.chat.ui.components.ModelLineSize
import dev.aegon.chat.ui.components.RowLabel
import dev.aegon.chat.ui.components.SegmentedChoice
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.components.bottomHairline
import dev.aegon.chat.ui.components.topHairline
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

internal class LocalServerActions(
  val onBack: () -> Unit,
  val onStart: (Int) -> Unit,
  val onStop: () -> Unit,
  val onPortChange: (Int) -> Unit,
  val onOpenModels: () -> Unit,
  val onAccessChange: (LocalServerAccess) -> Unit = {},
  val onRegenerateKey: () -> Unit = {},
)

@Composable
internal fun LocalServerScreen(
  serverState: LocalServerState,
  settings: AppSettings,
  models: ModelManagerUiState,
  engineState: EngineState,
  actions: LocalServerActions,
  modifier: Modifier = Modifier,
  addresses: List<ReachableAddress> = emptyList(),
) {
  val c = Aegon.colors
  val focus = LocalFocusManager.current

  val running = serverState as? LocalServerState.Running
  val isRunning = running != null
  val isStarting = serverState is LocalServerState.Starting
  val isOn = isRunning || isStarting
  val isPortEditable = !isOn
  val hasModels = models.installed.isNotEmpty()

  val access = running?.access ?: settings.localServerAccess
  val reachable = when (access) {
    LocalServerAccess.LOOPBACK -> emptyList()
    LocalServerAccess.TAILSCALE -> addresses.filter { it.kind == AddressKind.TAILSCALE }
    LocalServerAccess.LAN -> addresses.sortedBy { it.kind }
  }
  val isNetwork = access != LocalServerAccess.LOOPBACK
  val isMissing = isNetwork && reachable.isEmpty()
  val primaryAddress = reachable.firstOrNull()
  val primaryHost = primaryAddress?.host ?: "127.0.0.1"
  val apiKey = settings.localServerToken.takeIf { it.isNotBlank() }
  val snippetKey = if (reachable.isEmpty()) null else apiKey
  val maskedSnippetKey = snippetKey?.let(LocalServerSnippets::maskApiKey)

  var keyVisible by remember { mutableStateOf(false) }
  var showRegenerateDialog by remember { mutableStateOf(false) }
  var keyRegenerated by remember { mutableStateOf(false) }

  LaunchedEffect(access) {
    keyVisible = false
    showRegenerateDialog = false
  }

  LaunchedEffect(keyRegenerated) {
    if (keyRegenerated) {
      delay(1500)
      keyRegenerated = false
    }
  }

  var portDraft by rememberSaveable { mutableStateOf(settings.localServerPort.toString()) }
  var editedPort by rememberSaveable { mutableStateOf(false) }
  LaunchedEffect(settings.localServerPort, isOn) {
    if (!editedPort || isOn) {
      val shown = running?.port ?: settings.localServerPort
      portDraft = shown.toString()
      editedPort = false
    }
  }

  val parsedPort = LocalServerSnippets.parsePort(portDraft)
  val portError = if (isPortEditable) LocalServerSnippets.portValidationError(portDraft) else null
  val activePort = running?.port
    ?: parsedPort
    ?: settings.localServerPort

  val status = LocalServerSnippets.statusDisplay(serverState)
  val statusColor = when (status.tone) {
    ServerStatusTone.MUTED -> c.textMuted
    ServerStatusTone.ACTIVE -> c.signalText
    ServerStatusTone.OK -> c.ok
    ServerStatusTone.ERROR -> c.err
  }

  val loadedPath = engineState.loadedModelPath?.takeIf { it.isNotBlank() }
  val loadedModel = loadedPath?.let { path ->
    models.installed.firstOrNull { it.file.absolutePath == path }
  }
  val isLoaded = loadedModel != null || loadedPath != null
  val activeModel = models.activeModel ?: models.installed.firstOrNull()
  val piModel = loadedModel ?: activeModel
  val resolvedBackend = engineState.activeBackend
    ?: piModel?.let { DeviceFit.resolveChatBackend(it.vulkanOnly, settings.backend) }
    ?: settings.backend
  val configuredChoice = settings.contextChoice(piModel?.id)
  var queriedModelLimit by remember(piModel?.file?.absolutePath, resolvedBackend) {
    mutableStateOf<Int?>(null)
  }
  LaunchedEffect(piModel?.file?.absolutePath, resolvedBackend, engineState.isLoaded) {
    queriedModelLimit = if (!engineState.isLoaded && piModel != null) {
      withContext(Dispatchers.IO) {
        queryModelContextLimit(piModel.file.absolutePath, resolvedBackend).limit
      }
    } else {
      null
    }
  }
  val contextLimitNote = LocalServerSnippets.contextLimitNote(engineState)
  val modelContextLine = LocalServerSnippets.modelContextLine(configuredChoice, engineState)
  val effectiveContext = LocalServerSnippets.effectiveContextTokens(
    configuredContext = configuredChoice,
    engineState = engineState,
    modelLimit = queriedModelLimit,
  )

  val baseUrl = LocalServerSnippets.baseUrl(activePort, primaryHost)
  val curlSnippet = LocalServerSnippets.curlCommand(activePort, primaryHost, snippetKey)
  val curlDisplay = if (snippetKey != null && !keyVisible) {
    LocalServerSnippets.curlCommand(activePort, primaryHost, maskedSnippetKey)
  } else {
    curlSnippet
  }
  val piSnippet = LocalServerSnippets.piConfig(
    port = activePort,
    modelId = piModel?.id,
    modelName = piModel?.familyLabel,
    contextWindow = effectiveContext,
    maxTokens = settings.maxOutputTokens,
    host = primaryHost,
    apiKey = snippetKey,
  )
  val piDisplay = if (snippetKey != null && !keyVisible) {
    LocalServerSnippets.piConfig(
      port = activePort,
      modelId = piModel?.id,
      modelName = piModel?.familyLabel,
      contextWindow = effectiveContext,
      maxTokens = settings.maxOutputTokens,
      host = primaryHost,
      apiKey = maskedSnippetKey,
    )
  } else {
    piSnippet
  }

  Column(modifier.fillMaxSize()) {
    AegonTopBar(
      title = "Local server",
      subtitle = LocalServerSnippets.topBarSubtitle(
        access = access,
        port = activePort,
        primaryHost = primaryAddress?.host,
        isMissing = isMissing,
      ),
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
          isRunning && isMissing && access == LocalServerAccess.TAILSCALE ->
            "Waiting for Tailscale to connect"
          isRunning && isMissing -> "Waiting for a network connection"
          isRunning -> "Listening on $primaryHost:${running.port}"
          isStarting && isMissing -> "Starting on port $activePort"
          isStarting -> "Starting on $primaryHost:$activePort"
          else -> LocalServerSnippets.stoppedSwitchSubtitle(access)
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
          val heading = if (isLoaded) "Loaded now" else "Next request"
          Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Text(heading, style = AegonType.caption, color = c.textMuted)
            Text(resolvedBackend.displayLabel, style = AegonType.monoMeta, color = c.textMuted)
          }
          when {
            loadedModel != null -> ModelLine(
              name = loadedModel.lineName,
              tier = loadedModel.tier,
              active = true,
              size = ModelLineSize.NAME,
            )
            loadedPath != null -> ModelLine(
              name = ModelNaming.shortNameForFile(loadedPath),
              tier = ModelNaming.tierOfFile(loadedPath),
              active = true,
              size = ModelLineSize.NAME,
            )
            activeModel != null -> ModelLine(
              name = activeModel.lineName,
              tier = activeModel.tier,
              active = false,
              size = ModelLineSize.NAME,
            )
            else -> Text("None installed", style = AegonType.monoName, color = c.text)
          }
          Text(
            modelContextLine,
            style = AegonType.monoMeta,
            color = c.textMuted,
          )
        }
        if (contextLimitNote != null) {
          Text(
            contextLimitNote,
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
          title = "Access",
          subtitle = if (isOn) "Stop the server to change access or port" else "Who can connect to this server",
        )
        SegmentedChoice(
          options = LocalServerAccess.entries,
          selected = access,
          onSelect = actions.onAccessChange,
          label = LocalServerSnippets::segmentLabel,
          modifier = Modifier
            .fillMaxWidth()
            .alpha(if (isOn) 0.55f else 1f),
          fill = true,
          enabled = !isOn,
        )
        Text(
          LocalServerSnippets.accessNote(access),
          style = AegonType.caption,
          color = c.textMuted,
        )
        if (isMissing) {
          LocalServerSnippets.missingAddressNote(access)?.let { note ->
            StateText(note, c.warn, style = AegonType.caption)
          }
        }
        RowLabel(
          title = "Port",
          subtitle = "1024–65535",
          modifier = Modifier.padding(top = 8.dp),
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
      }

      GroupLabel("Connect")
      Column(
        modifier = Modifier.padding(top = 10.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        if (isNetwork) {
          AddressBlock(port = activePort, reachable = reachable)
          if (apiKey != null) {
            ApiKeyBlock(
              apiKey = apiKey,
              visible = keyVisible,
              regenerated = keyRegenerated,
              onToggleVisible = { keyVisible = !keyVisible },
              onRegenerate = { showRegenerateDialog = true },
            )
          }
          LocalServerSnippets.examplesNote(access, primaryAddress)?.let { note ->
            Text(note, style = AegonType.caption, color = c.textMuted)
          }
        } else {
          CopySnippetBlock(
            title = "Base URL",
            copyLabel = "Copy base URL",
            clipLabel = "Base URL",
            content = baseUrl,
          )
        }
        CopySnippetBlock(
          title = if (primaryHost == "127.0.0.1") "curl (Termux)" else "curl",
          copyLabel = "Copy curl command",
          clipLabel = "curl command",
          content = curlSnippet,
          displayContent = curlDisplay,
          sensitive = snippetKey != null,
        )
        CopySnippetBlock(
          title = "pi (~/.pi/agent/models.json)",
          copyLabel = "Copy pi config",
          clipLabel = "pi config",
          content = piSnippet,
          displayContent = piDisplay,
          sensitive = snippetKey != null,
        )
      }
    }
  }

  if (showRegenerateDialog) {
    AegonDialog(
      title = "Regenerate API key?",
      confirmLabel = "Regenerate",
      dismissLabel = "Keep",
      onConfirm = {
        showRegenerateDialog = false
        actions.onRegenerateKey()
        keyRegenerated = true
      },
      onDismiss = { showRegenerateDialog = false },
    ) {
      Text(
        "Devices using the current key lose access until you give them the new one.",
        style = AegonType.row,
        color = c.textMuted,
      )
    }
  }
}

private data class AddressRowEntry(
  val label: String,
  val url: String,
  val copyLabel: String,
  val clipLabel: String,
)

@Composable
private fun AddressBlock(
  port: Int,
  reachable: List<ReachableAddress>,
) {
  val c = Aegon.colors
  val entries = buildList {
    reachable.forEach { addr ->
      when (addr.kind) {
        AddressKind.TAILSCALE -> add(
          AddressRowEntry(
            label = "Tailscale",
            url = LocalServerSnippets.baseUrl(port, addr.host),
            copyLabel = "Copy Tailscale URL",
            clipLabel = "Tailscale URL",
          ),
        )
        AddressKind.LAN -> add(
          AddressRowEntry(
            label = "Local network",
            url = LocalServerSnippets.baseUrl(port, addr.host),
            copyLabel = "Copy local network URL",
            clipLabel = "Local network URL",
          ),
        )
      }
    }
    add(
      AddressRowEntry(
        label = "This phone · no key needed",
        url = LocalServerSnippets.baseUrl(port),
        copyLabel = "Copy this phone’s URL",
        clipLabel = "This phone’s URL",
      ),
    )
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
        .heightIn(min = 36.dp)
        .bottomHairline(c.line)
        .padding(start = 12.dp, end = 12.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Text(
        text = "Base URL",
        style = AegonType.monoMeta,
        color = c.textMuted,
      )
    }
    entries.forEachIndexed { index, entry ->
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .then(if (index > 0) Modifier.topHairline(c.line) else Modifier)
          .padding(start = 12.dp, end = 2.dp, top = 4.dp, bottom = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        Column(
          modifier = Modifier.weight(1f),
          verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
          Text(
            text = entry.label,
            style = AegonType.caption,
            color = c.textMuted,
          )
          Box(modifier = Modifier.horizontalScroll(rememberScrollState())) {
            Text(
              text = entry.url,
              style = AegonType.code,
              color = c.text,
              softWrap = false,
            )
          }
        }
        CopyButton(
          copyLabel = entry.copyLabel,
          clipLabel = entry.clipLabel,
          content = entry.url,
          sensitive = false,
        )
      }
    }
  }
}

@Composable
private fun ApiKeyBlock(
  apiKey: String,
  visible: Boolean,
  regenerated: Boolean,
  onToggleVisible: () -> Unit,
  onRegenerate: () -> Unit,
) {
  val c = Aegon.colors
  val masked = LocalServerSnippets.maskApiKey(apiKey)
  CopySnippetBlock(
    title = "API key",
    copyLabel = "Copy API key",
    clipLabel = "API key",
    content = apiKey,
    displayContent = if (visible) apiKey else masked,
    sensitive = true,
    statusTag = "Regenerated".takeIf { regenerated },
    textContentDescription = if (visible) null else "API key hidden, ends in ${apiKey.takeLast(4)}",
    footer = {
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .topHairline(c.line)
          .padding(horizontal = 2.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
      ) {
        AegonButton(
          text = if (visible) "Hide" else "Show",
          onClick = onToggleVisible,
          modifier = Modifier
            .heightIn(min = 48.dp)
            .semantics {
              contentDescription = if (visible) "Hide API key" else "Show API key"
            },
          kind = ButtonKind.GHOST,
          small = true,
        )
        AegonButton(
          text = "Regenerate",
          onClick = onRegenerate,
          modifier = Modifier.heightIn(min = 48.dp),
          kind = ButtonKind.GHOST,
          icon = R.drawable.ic_regenerate,
          small = true,
        )
      }
    },
  )
}

@Composable
private fun CopySnippetBlock(
  title: String,
  copyLabel: String,
  clipLabel: String,
  content: String,
  displayContent: String = content,
  sensitive: Boolean = false,
  statusTag: String? = null,
  textContentDescription: String? = null,
  footer: (@Composable () -> Unit)? = null,
) {
  val c = Aegon.colors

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
      CopyButton(
        copyLabel = copyLabel,
        clipLabel = clipLabel,
        content = content,
        sensitive = sensitive,
        showCopiedLabel = true,
        statusTag = statusTag,
      )
    }
    Box(
      modifier = Modifier
        .fillMaxWidth()
        .horizontalScroll(rememberScrollState())
        .padding(horizontal = 12.dp, vertical = 10.dp),
    ) {
      Text(
        text = displayContent,
        style = AegonType.code,
        color = c.text,
        softWrap = false,
        modifier = if (textContentDescription != null) {
          Modifier.semantics { contentDescription = textContentDescription }
        } else {
          Modifier
        },
      )
    }
    footer?.invoke()
  }
}

@Composable
private fun CopyButton(
  copyLabel: String,
  clipLabel: String,
  content: String,
  sensitive: Boolean,
  showCopiedLabel: Boolean = false,
  statusTag: String? = null,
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

  LaunchedEffect(statusTag) {
    if (statusTag != null) {
      copied = false
    }
  }

  Row(verticalAlignment = Alignment.CenterVertically) {
    val shownTag = statusTag ?: if (copied && showCopiedLabel) "Copied" else null
    if (shownTag != null) {
      Text(
        text = shownTag,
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
          clipboard.setClipEntry(ClipEntry(buildClipData(clipLabel, content, sensitive)))
        }
      },
    )
  }
}

private fun buildClipData(label: String, content: String, sensitive: Boolean): ClipData {
  val clip = ClipData.newPlainText(label, content)
  if (sensitive) {
    val key = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
      ClipDescription.EXTRA_IS_SENSITIVE
    } else {
      "android.content.extra.IS_SENSITIVE"
    }
    clip.description.extras = PersistableBundle().apply {
      putBoolean(key, true)
    }
  }
  return clip
}
