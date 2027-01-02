package dev.aegon.chat.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.ContextLimit
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.engine.ModelContextLimitInfo
import dev.aegon.chat.engine.queryModelContextLimit
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.lineName
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.contextLabel
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonSwitchRow
import dev.aegon.chat.ui.components.ModelLine
import dev.aegon.chat.ui.components.ModelLineSize
import dev.aegon.chat.ui.components.SegmentedChoice
import dev.aegon.chat.ui.components.SheetBody
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.components.topHairline
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

internal fun contextChoiceDescription(choice: Int): String =
  if (choice == AppSettings.CONTEXT_MAX) "Maximum" else "${contextLabel(choice)} tokens"

internal fun backendShortName(backend: Backend): String = when (backend) {
  Backend.HEXAGON -> "Hexagon"
  Backend.VULKAN -> "Vulkan"
  Backend.CPU -> "CPU"
  Backend.AUTO -> "Auto"
}

@Composable
fun ContextSheetContent(
  model: InstalledModel,
  settings: AppSettings,
  engineState: EngineState,
  reloadPending: Boolean,
  onSetOverride: (Int?) -> Unit,
  onReload: () -> Unit,
  isActive: Boolean = false,
  queryLimit: suspend (InstalledModel, Backend) -> ModelContextLimitInfo = { m, b ->
    withContext(Dispatchers.IO) { queryModelContextLimit(m.file.absolutePath, b) }
  },
) {
  val c = Aegon.colors
  val hasOwn = settings.hasContextOverride(model.id)
  val choice = settings.contextChoice(model.id)
  val lastFit = settings.lastFitContext(model.id)
  val isModelLoaded = engineState.isLoaded && engineState.loadedModelPath == model.file.absolutePath
  val choiceMatchesLoaded = isModelLoaded && engineState.requestedContextLen == choice
  val showMemoryBlock = choiceMatchesLoaded && engineState.contextLimit == ContextLimit.MEMORY
  val targetBackend = if (isModelLoaded && engineState.activeBackend != null) {
    engineState.activeBackend
  } else {
    DeviceFit.resolveChatBackend(model.vulkanOnly, settings.backend)
  }
  val hasLoadedLimit = isModelLoaded && engineState.modelContextLimit != null && engineState.activeBackend != null

  var queriedLimit by remember(model.file.absolutePath, targetBackend) {
    mutableStateOf<ModelContextLimitInfo?>(null)
  }
  var queryFinished by remember(model.file.absolutePath, targetBackend) {
    mutableStateOf(false)
  }

  LaunchedEffect(model.file.absolutePath, targetBackend, hasLoadedLimit, engineState.modelContextLimit) {
    if (!hasLoadedLimit) {
      queriedLimit = queryLimit(model, targetBackend)
      queryFinished = true
    }
  }

  val limitInfo = if (hasLoadedLimit) {
    ModelContextLimitInfo(engineState.modelContextLimit, engineState.activeBackend)
  } else {
    queriedLimit
  }
  val limitResolved = hasLoadedLimit || queryFinished
  val effectiveLimit = limitInfo?.limit?.takeIf { it > 0 }
  val limitBackend = limitInfo?.backend ?: targetBackend

  SheetBody(
    title = "Context length",
    subtitle = null,
    subtitleContent = {
      ModelLine(
        name = model.lineName,
        tier = model.tier,
        active = isActive,
        size = ModelLineSize.META,
      )
    },
  ) {
    if (showMemoryBlock) {
      val isFixed = choice != AppSettings.CONTEXT_MAX
      Column(
        modifier = Modifier
          .fillMaxWidth()
          .topHairline(c.line)
          .padding(top = 12.dp, bottom = 10.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
      ) {
        val titleModifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite }
        if (isFixed) {
          StateText(
            text = "Running at ${engineState.contextLen} instead of ${contextLabel(choice)}",
            color = c.warn,
            modifier = titleModifier,
            style = AegonType.row,
          )
        } else {
          Text(
            text = "Running at ${engineState.contextLen}",
            style = AegonType.row,
            color = c.text,
            modifier = titleModifier,
          )
        }
        Row(
          horizontalArrangement = Arrangement.spacedBy(12.dp),
          verticalAlignment = Alignment.Bottom,
        ) {
          val detailText = when {
            reloadPending -> "The model reloads on the next message."
            isFixed ->
              "That was the most free memory allowed when the model loaded. " +
                "Close other apps and reload to try ${contextLabel(choice)} again."
            else ->
              "That was the most free memory allowed when the model loaded. " +
                "Close other apps and reload to try for more."
          }
          Text(
            text = detailText,
            style = AegonType.caption,
            color = c.textMuted,
            modifier = Modifier.weight(1f),
          )
          AegonButton(
            text = "Reload",
            onClick = onReload,
            small = true,
            enabled = !reloadPending,
          )
        }
      }
    }

    AegonSwitchRow(
      title = "Use default",
      subtitle = "${contextLabel(settings.contextSize)}, set in Settings",
      checked = !hasOwn,
      onCheckedChange = { useDefault ->
        if (useDefault) onSetOverride(null) else onSetOverride(settings.contextSize)
      },
      modifier = Modifier.topHairline(c.line),
    )

    SegmentedChoice(
      options = AppSettings.CONTEXT_CHOICES,
      selected = choice,
      onSelect = { onSetOverride(it) },
      label = ::contextLabel,
      modifier = Modifier.fillMaxWidth(),
      mono = true,
      fill = true,
      description = ::contextChoiceDescription,
    )

    val noteText = when {
      choice == AppSettings.CONTEXT_MAX ->
        "The most this model supports and free memory allows, checked at each load."
      effectiveLimit != null && choice > effectiveLimit ->
        "This model stops at $effectiveLimit on ${backendShortName(limitBackend)}, " +
          "so ${contextLabel(choice)} runs at $effectiveLimit."
      else -> "Longer remembers more of the chat and uses more memory."
    }
    Text(
      text = noteText,
      style = AegonType.caption,
      color = c.textMuted,
      modifier = Modifier.padding(top = 4.dp, bottom = 12.dp),
    )

    if (!limitResolved) {
      val lineHeight = with(LocalDensity.current) { AegonType.monoMeta.lineHeight.toDp() }
      Box(
        modifier = Modifier
          .fillMaxWidth()
          .topHairline(c.line)
          .padding(top = 10.dp, bottom = 2.dp)
          .height(lineHeight),
      )
    } else {
      val upTo = effectiveLimit?.let { "up to $it on ${backendShortName(limitBackend)}" }
      val upToCap = effectiveLimit?.let { "Up to $it on ${backendShortName(limitBackend)}" }
      val factsText = when {
        isModelLoaded && showMemoryBlock -> upToCap
        isModelLoaded -> if (upTo != null) "Loaded at ${engineState.contextLen} · $upTo" else "Loaded at ${engineState.contextLen}"
        choice == AppSettings.CONTEXT_MAX && lastFit != null -> if (upTo != null) "Last fit $lastFit · $upTo" else "Last fit $lastFit"
        else -> upToCap
      }
      if (factsText != null) {
        Text(
          text = factsText,
          style = AegonType.monoMeta,
          color = c.textMuted,
          modifier = Modifier
            .fillMaxWidth()
            .topHairline(c.line)
            .padding(top = 10.dp, bottom = 2.dp),
        )
      }
    }

    Text(
      text = "Changes apply on the next message. The chat stays.",
      style = AegonType.caption,
      color = c.textMuted,
      modifier = Modifier.padding(top = 4.dp),
    )
  }
}
