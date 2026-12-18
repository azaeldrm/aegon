package dev.aegon.chat.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.settings.AppSettings
import java.util.Locale
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun SettingsSheet(
  settings: AppSettings,
  onBackendChange: (Backend) -> Unit,
  onTemperatureChange: (Double) -> Unit,
  onMaxOutputTokensChange: (Int) -> Unit,
  onContextSizeChange: (Int) -> Unit,
  onSpeculativeChange: (Boolean) -> Unit,
  onChatTemplateChange: (ChatTemplateFamily) -> Unit,
  onSystemPromptChange: (String) -> Unit,
  onDismiss: () -> Unit,
) {
  val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
  var tempSlider by remember(settings.temperature) { mutableFloatStateOf(settings.temperature.toFloat()) }
  var promptDraft by remember { mutableStateOf(settings.systemPrompt) }

  LaunchedEffect(settings.systemPrompt) {
    if (promptDraft != settings.systemPrompt) {
      promptDraft = settings.systemPrompt
    }
  }

  ModalBottomSheet(
    onDismissRequest = {
      if (promptDraft != settings.systemPrompt) {
        onSystemPromptChange(promptDraft)
      }
      onDismiss()
    },
    sheetState = sheetState,
  ) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .verticalScroll(rememberScrollState())
        .padding(horizontal = 20.dp)
        .navigationBarsPadding()
        .padding(bottom = 24.dp),
      verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Text(
          text = "Engine & Chat Settings",
          style = MaterialTheme.typography.titleLarge,
        )
        TextButton(
          onClick = {
            if (promptDraft != settings.systemPrompt) {
              onSystemPromptChange(promptDraft)
            }
            onDismiss()
          },
        ) {
          Text("Done")
        }
      }

      // Backend selector
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
          text = "Inference backend",
          style = MaterialTheme.typography.titleSmall,
        )
        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
          Backend.entries.forEach { backend ->
            FilterChip(
              selected = settings.backend == backend,
              onClick = { onBackendChange(backend) },
              label = { Text(backend.displayLabel) },
            )
          }
        }
        Text(
          text = "Auto prefers Hexagon NPU, then Vulkan GPU, then ARM64 CPU. Hybrid uses Vulkan GPU for prefill and Hexagon NPU for decode.",
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }

      HorizontalDivider()

      // Speculative decoding toggle
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
          Text(
            text = "Speculative decoding",
            style = MaterialTheme.typography.titleSmall,
          )
          Text(
            text = "Sets AEGON_SPECULATIVE for lossless N-gram draft acceleration.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
        Switch(
          checked = settings.speculativeDecoding,
          onCheckedChange = onSpeculativeChange,
        )
      }

      HorizontalDivider()

      // Context size
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
          text = "Context size (tokens)",
          style = MaterialTheme.typography.titleSmall,
        )
        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
          AppSettings.PRESET_CONTEXT_SIZES.forEach { ctx ->
            FilterChip(
              selected = settings.contextSize == ctx,
              onClick = { onContextSizeChange(ctx) },
              label = { Text(ctx.toString()) },
            )
          }
        }
      }

      // Max output tokens
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
          text = "Max output tokens",
          style = MaterialTheme.typography.titleSmall,
        )
        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
          AppSettings.PRESET_OUTPUT_LENGTHS.forEach { maxTok ->
            FilterChip(
              selected = settings.maxOutputTokens == maxTok,
              onClick = { onMaxOutputTokensChange(maxTok) },
              label = { Text(maxTok.toString()) },
            )
          }
        }
      }

      // Temperature
      Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          horizontalArrangement = Arrangement.SpaceBetween,
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Text(
            text = "Temperature",
            style = MaterialTheme.typography.titleSmall,
          )
          Text(
            text = if (tempSlider <= 0.001f) {
              "0.00 (greedy)"
            } else {
              String.format(Locale.US, "%.2f", tempSlider)
            },
            style = MaterialTheme.typography.labelLarge,
            color = MaterialTheme.colorScheme.primary,
          )
        }
        Slider(
          value = tempSlider,
          onValueChange = { raw ->
            val stepped = (raw * 20f).roundToInt() / 20f
            tempSlider = stepped.coerceIn(
              AppSettings.MIN_TEMPERATURE.toFloat(),
              AppSettings.MAX_TEMPERATURE.toFloat(),
            )
          },
          onValueChangeFinished = {
            onTemperatureChange(tempSlider.toDouble())
          },
          valueRange = AppSettings.MIN_TEMPERATURE.toFloat()..AppSettings.MAX_TEMPERATURE.toFloat(),
        )
      }

      HorizontalDivider()

      // Chat template override
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
          text = "Chat template",
          style = MaterialTheme.typography.titleSmall,
        )
        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
          ChatTemplateFamily.entries.forEach { family ->
            FilterChip(
              selected = settings.chatTemplate == family,
              onClick = { onChatTemplateChange(family) },
              label = { Text(chatTemplateLabel(family)) },
            )
          }
        }
      }

      // System prompt
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          horizontalArrangement = Arrangement.SpaceBetween,
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Text(
            text = "System prompt",
            style = MaterialTheme.typography.titleSmall,
          )
          if (promptDraft.isNotEmpty()) {
            TextButton(
              onClick = {
                promptDraft = ""
                onSystemPromptChange("")
              },
            ) {
              Text("Clear")
            }
          }
        }
        OutlinedTextField(
          value = promptDraft,
          onValueChange = {
            promptDraft = it
            onSystemPromptChange(it)
          },
          modifier = Modifier.fillMaxWidth(),
          minLines = 2,
          maxLines = 5,
          placeholder = { Text("Optional instructions prepended to every chat") },
        )
      }

      Spacer(modifier = Modifier.height(4.dp))
      Text(
        text = "Changing backend, context size, or speculative decoding reloads the model on the next turn.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
  }
}

private fun chatTemplateLabel(family: ChatTemplateFamily): String = when (family) {
  ChatTemplateFamily.AUTO -> "Auto"
  ChatTemplateFamily.GEMMA4 -> "Gemma 4"
  ChatTemplateFamily.QWEN35 -> "Qwen3.5"
  ChatTemplateFamily.QWEN4 -> "Qwen4"
  ChatTemplateFamily.CHATML -> "ChatML"
}
