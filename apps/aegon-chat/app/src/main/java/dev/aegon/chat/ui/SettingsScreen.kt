package dev.aegon.chat.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.ByteFormat
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.HfAuth
import dev.aegon.chat.settings.ThemeMode
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonNavRow
import dev.aegon.chat.ui.components.AegonSheet
import dev.aegon.chat.ui.components.AegonSwitchRow
import dev.aegon.chat.ui.components.AegonTextField
import dev.aegon.chat.ui.components.AegonTopBar
import dev.aegon.chat.ui.components.ButtonKind
import dev.aegon.chat.ui.components.GroupLabel
import dev.aegon.chat.ui.components.HexDot
import dev.aegon.chat.ui.components.OptionGroup
import dev.aegon.chat.ui.components.OptionRow
import dev.aegon.chat.ui.components.RowLabel
import dev.aegon.chat.ui.components.SegmentedChoice
import dev.aegon.chat.ui.components.SheetBody
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.components.topHairline
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import java.util.Locale
import kotlin.math.roundToInt

class SettingsActions(
  val onThemeChange: (ThemeMode) -> Unit,
  val onProfileChange: (PackProfile) -> Unit,
  val onImportFile: () -> Unit,
  val onOpenBackends: () -> Unit,
  val onOpenModels: () -> Unit,
  val onSpeculativeChange: (Boolean) -> Unit,
  val onContextSizeChange: (Int) -> Unit,
  val onMaxOutputTokensChange: (Int) -> Unit,
  val onTemperatureChange: (Double) -> Unit,
  val onChatTemplateChange: (ChatTemplateFamily) -> Unit,
  val onSystemPromptChange: (String) -> Unit,
  val onHfTokenSave: (String) -> Unit = {},
  val onHfTokenClear: () -> Unit = {},
)

@Composable
fun SettingsScreen(
  settings: AppSettings,
  models: ModelManagerUiState,
  deviceName: String,
  actions: SettingsActions,
  modifier: Modifier = Modifier,
  hasHfToken: Boolean = false,
) {
  var showProfiles by rememberSaveable { mutableStateOf(false) }
  var showTemplates by rememberSaveable { mutableStateOf(false) }

  Column(modifier.fillMaxSize()) {
    AegonTopBar(title = "Settings", subtitle = deviceName)
    Column(
      modifier = Modifier
        .weight(1f)
        .verticalScroll(rememberScrollState())
        .padding(horizontal = 18.dp)
        .padding(bottom = 24.dp),
    ) {
      GroupLabel("Appearance")
      ChoiceRow("Theme", "Dark is the default", divider = false) {
        SegmentedChoice(
          options = ThemeMode.entries,
          selected = settings.theme,
          onSelect = actions.onThemeChange,
          label = { if (it == ThemeMode.DARK) "Dark" else "Light" },
        )
      }

      GroupLabel("Models")
      AegonNavRow(
        title = "Model profile",
        subtitle = "Chooses which version to download when more than one is available",
        value = settings.profile.tag,
        onClick = { showProfiles = true },
      )
      AegonNavRow(
        modifier = Modifier.topHairline(Aegon.colors.line),
        title = "Import local file",
        subtitle = "Your original file is left untouched",
        onClick = actions.onImportFile,
        enabled = !models.isTransferActive,
      )
      HuggingFaceTokenField(
        hasToken = hasHfToken,
        onSave = actions.onHfTokenSave,
        onClear = actions.onHfTokenClear,
      )

      GroupLabel("Inference")
      AegonNavRow(
        title = "Default backend",
        subtitle = "Used when a model loads",
        value = settings.backend.name,
        onClick = actions.onOpenBackends,
      )
      AegonSwitchRow(
        modifier = Modifier.topHairline(Aegon.colors.line),
        title = "Speculative decoding",
        subtitle = "Guesses the next words from the text so far. Faster, same answers",
        checked = settings.speculativeDecoding,
        onCheckedChange = actions.onSpeculativeChange,
      )
      ChoiceRow("Context length", "Tokens the model can look back on") {
        SegmentedChoice(
          options = AppSettings.PRESET_CONTEXT_SIZES,
          selected = settings.contextSize,
          onSelect = actions.onContextSizeChange,
          label = { it.toString() },
          mono = true,
        )
      }
      ChoiceRow("Answer length", "Most tokens in one answer") {
        SegmentedChoice(
          options = AppSettings.PRESET_OUTPUT_LENGTHS,
          selected = settings.maxOutputTokens,
          onSelect = actions.onMaxOutputTokensChange,
          label = { it.toString() },
          mono = true,
        )
      }
      TemperatureRow(settings.temperature, actions.onTemperatureChange)
      Text(
        RELOAD_NOTE,
        style = AegonType.caption,
        color = Aegon.colors.textMuted,
        modifier = Modifier.padding(vertical = 6.dp),
      )

      GroupLabel("Chat")
      AegonNavRow(
        title = "Chat template",
        subtitle = "Auto picks the right one for the model",
        value = templateLabel(settings.chatTemplate),
        onClick = { showTemplates = true },
      )
      SystemPromptField(settings.systemPrompt, actions.onSystemPromptChange)

      GroupLabel("Storage")
      AegonNavRow(
        title = "Models on device",
        subtitle = "${ByteFormat.formatModelSize(models.availableFreeBytes)} free",
        value = "${models.installed.size} · ${ByteFormat.formatModelSize(models.installed.sumOf { it.sizeBytes })}",
        onClick = actions.onOpenModels,
      )
    }
  }

  if (showProfiles) {
    AegonSheet(onDismiss = { showProfiles = false }) {
      ProfileSheetContent(
        selected = settings.profile,
        onSelect = {
          actions.onProfileChange(it)
          showProfiles = false
        },
      )
    }
  }
  if (showTemplates) {
    AegonSheet(onDismiss = { showTemplates = false }) {
      SheetBody(title = "Chat template", subtitle = null) {
        OptionGroup {
          ChatTemplateFamily.entries.forEach { family ->
            OptionRow(
              name = templateLabel(family),
              tag = "default".takeIf { family == ChatTemplateFamily.AUTO },
              description = null,
              selected = family == settings.chatTemplate,
              onClick = {
                actions.onChatTemplateChange(family)
                showTemplates = false
              },
              nameStyle = AegonType.monoName,
            )
          }
        }
      }
    }
  }
}

/** A label with a choice beside it, or below it when both do not fit. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ChoiceRow(title: String, subtitle: String, divider: Boolean = true, control: @Composable () -> Unit) {
  FlowRow(
    modifier = Modifier
      .fillMaxWidth()
      .then(if (divider) Modifier.topHairline(Aegon.colors.line) else Modifier)
      .padding(vertical = 4.dp),
    horizontalArrangement = Arrangement.SpaceBetween,
    itemVerticalAlignment = Alignment.CenterVertically,
  ) {
    RowLabel(title, subtitle, Modifier.padding(top = 4.dp, end = 12.dp))
    control()
  }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun TemperatureRow(temperature: Double, onChange: (Double) -> Unit) {
  val c = Aegon.colors
  val min = AppSettings.MIN_TEMPERATURE.toFloat()
  val max = AppSettings.MAX_TEMPERATURE.toFloat()
  var value by remember(temperature) { mutableFloatStateOf(temperature.toFloat()) }
  val shown = if (value <= 0.001f) "0.00 greedy" else String.format(Locale.US, "%.2f", value)
  Column(Modifier.topHairline(c.line).padding(vertical = 6.dp)) {
    Row(verticalAlignment = Alignment.CenterVertically) {
      RowLabel("Temperature", "Higher is more varied, 0 is repeatable", Modifier.weight(1f))
      Text(shown, style = AegonType.monoValue, color = c.text)
    }
    Slider(
      value = value,
      onValueChange = { value = ((it * 20f).roundToInt() / 20f).coerceIn(min, max) },
      onValueChangeFinished = { onChange(value.toDouble()) },
      valueRange = min..max,
      modifier = Modifier.heightIn(min = 48.dp).semantics {
        contentDescription = "Temperature"
        stateDescription = shown
      },
      thumb = { HexDot(c.signalText, width = 20.dp, height = 23.dp) },
      track = { state ->
        val fraction = ((state.value - min) / (max - min)).coerceIn(0f, 1f)
        Box(Modifier.fillMaxWidth().height(4.dp).background(c.line, RoundedCornerShape(2.dp))) {
          Box(Modifier.fillMaxWidth(fraction).height(4.dp).background(c.signalText, RoundedCornerShape(2.dp)))
        }
      },
    )
  }
}

@Composable
private fun SystemPromptField(saved: String, onChange: (String) -> Unit) {
  var draft by rememberSaveable { mutableStateOf(saved) }
  var edited by rememberSaveable { mutableStateOf(false) }
  // Follow the stored value until the user types: a late write must not replace newer text.
  LaunchedEffect(saved) { if (!edited) draft = saved }
  Column(Modifier.topHairline(Aegon.colors.line).padding(vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
    RowLabel("System prompt", "Added to the start of every chat")
    AegonTextField(
      value = draft,
      onValueChange = {
        edited = true
        draft = it
        onChange(it)
      },
      label = "System prompt",
      placeholder = "Optional",
      singleLine = false,
      minLines = 2,
      maxLines = 5,
      keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Sentences),
    )
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun HuggingFaceTokenField(
  hasToken: Boolean,
  onSave: (String) -> Unit,
  onClear: () -> Unit,
) {
  val c = Aegon.colors
  val focus = LocalFocusManager.current
  var draft by remember { mutableStateOf("") }
  var showToken by remember { mutableStateOf(false) }
  var validationError by remember { mutableStateOf<String?>(null) }

  val save = {
    val trimmed = draft.trim()
    if (trimmed.isNotEmpty()) {
      val error = HfAuth.validateToken(trimmed)
      if (error != null) {
        validationError = error
      } else {
        validationError = null
        onSave(trimmed)
        draft = ""
        showToken = false
        focus.clearFocus()
      }
    }
  }

  Column(
    modifier = Modifier.topHairline(c.line).padding(vertical = 10.dp),
    verticalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    RowLabel(
      title = "Hugging Face token",
      subtitle = "Optional. Sent only to Hugging Face for private or gated models.",
    )
    if (hasToken) {
      StateText("Token saved on this device", c.ok)
    }
    AegonTextField(
      value = draft,
      onValueChange = {
        draft = it
        validationError = null
      },
      label = "Hugging Face token",
      placeholder = if (hasToken) "Enter new token to replace" else "hf_...",
      textStyle = AegonType.monoValue,
      singleLine = true,
      visualTransformation = if (showToken) VisualTransformation.None else PasswordVisualTransformation(),
      keyboardOptions = KeyboardOptions(
        keyboardType = KeyboardType.Password,
        autoCorrectEnabled = false,
        imeAction = ImeAction.Done,
      ),
      keyboardActions = KeyboardActions(onDone = { save() }),
    )
    validationError?.let { error ->
      StateText(error, c.err, style = AegonType.caption)
    }
    FlowRow(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      AegonButton(
        text = if (showToken) "Hide" else "Show",
        onClick = { showToken = !showToken },
        modifier = Modifier.heightIn(min = 48.dp),
        kind = ButtonKind.GHOST,
        enabled = draft.isNotEmpty(),
      )
      AegonButton(
        text = "Clear",
        onClick = {
          draft = ""
          showToken = false
          validationError = null
          onClear()
          focus.clearFocus()
        },
        modifier = Modifier.heightIn(min = 48.dp),
        kind = ButtonKind.GHOST,
        enabled = hasToken || draft.isNotEmpty(),
      )
      AegonButton(
        text = "Save",
        onClick = save,
        modifier = Modifier.heightIn(min = 48.dp),
        kind = ButtonKind.PRIMARY,
        enabled = draft.trim().isNotEmpty(),
      )
    }
  }
}

private fun templateLabel(family: ChatTemplateFamily): String = when (family) {
  ChatTemplateFamily.AUTO -> "Auto"
  ChatTemplateFamily.GEMMA4 -> "Gemma 4"
  ChatTemplateFamily.QWEN35 -> "Qwen3.5"
  ChatTemplateFamily.QWEN4 -> "Qwen4"
  ChatTemplateFamily.LFM3 -> "LFM3"
  ChatTemplateFamily.MINICPM5 -> "MiniCPM5"
  ChatTemplateFamily.GRANITE4 -> "Granite 4.2"
  ChatTemplateFamily.CHATML -> "ChatML"
}
