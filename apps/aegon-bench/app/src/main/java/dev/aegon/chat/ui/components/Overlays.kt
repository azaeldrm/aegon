package dev.aegon.chat.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.BasicAlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.aegon.chat.R
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AegonSheet(
  onDismiss: () -> Unit,
  content: @Composable () -> Unit,
) {
  ModalBottomSheet(
    onDismissRequest = onDismiss,
    sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
    shape = SheetShape,
    containerColor = Aegon.colors.surface,
    contentColor = Aegon.colors.text,
    scrimColor = Aegon.colors.shade,
    dragHandle = null,
  ) {
    content()
  }
}

@Composable
fun SheetBody(
  title: String,
  subtitle: String?,
  modifier: Modifier = Modifier,
  subtitleContent: (@Composable () -> Unit)? = null,
  content: @Composable ColumnScope.() -> Unit,
) {
  val c = Aegon.colors
  Column(
    modifier = modifier
      .fillMaxWidth()
      .verticalScroll(rememberScrollState())
      .navigationBarsPadding()
      .padding(horizontal = 18.dp)
      .padding(top = 10.dp, bottom = 14.dp),
  ) {
    Box(
      Modifier
        .align(Alignment.CenterHorizontally)
        .size(36.dp, 4.dp)
        .background(c.line, RoundedCornerShape(2.dp)),
    )
    FlowRowHeader(title, subtitle, subtitleContent)
    content()
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun FlowRowHeader(
  title: String,
  subtitle: String?,
  subtitleContent: (@Composable () -> Unit)? = null,
) {
  FlowRow(
    modifier = Modifier
      .fillMaxWidth()
      .padding(top = 14.dp, bottom = 8.dp),
    horizontalArrangement = Arrangement.SpaceBetween,
    verticalArrangement = Arrangement.spacedBy(4.dp),
    itemVerticalAlignment = Alignment.CenterVertically,
  ) {
    Text(
      title,
      style = AegonType.sheetTitle,
      color = Aegon.colors.text,
      modifier = Modifier
        .padding(end = 12.dp)
        .semantics { heading() },
    )
    if (subtitleContent != null) {
      subtitleContent()
    } else if (subtitle != null) {
      Text(subtitle, style = AegonType.monoMeta, color = Aegon.colors.textMuted)
    }
  }
}

@Composable
fun OptionRow(
  name: String,
  tag: String?,
  description: String?,
  selected: Boolean,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  nameStyle: TextStyle = AegonType.backend,
  icon: Int? = null,
  enabled: Boolean = true,
) {
  val c = Aegon.colors
  Row(
    modifier = modifier
      .fillMaxWidth()
      .topHairline(c.line)
      .alpha(if (enabled) 1f else 0.45f)
      .selectable(selected = selected, enabled = enabled, role = Role.RadioButton, onClick = onClick)
      .heightIn(min = 52.dp)
      .padding(vertical = 11.dp),
    horizontalArrangement = Arrangement.spacedBy(12.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    HexRadio(selected)
    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(name, style = nameStyle, color = c.text, modifier = Modifier.alignByBaseline())
        if (tag != null) {
          Text(tag, style = AegonType.monoTag, color = c.textMuted, modifier = Modifier.alignByBaseline())
        }
      }
      if (description != null) Text(description, style = AegonType.small, color = c.textMuted)
    }
    if (icon != null) AegonIcon(icon, null, size = 20.dp, tint = if (selected) c.text else c.textMuted)
  }
}

@Composable
private fun HexRadio(selected: Boolean) {
  val c = Aegon.colors
  Box(
    modifier = Modifier
      .size(15.dp, 17.dp)
      .background(if (selected) c.signal else c.textMuted, HexShape),
    contentAlignment = Alignment.Center,
  ) {
    if (selected) {
      Box(Modifier.size(5.dp, 5.7.dp).background(c.onSignal, HexShape))
    } else {
      Box(Modifier.size(12.dp, 13.6.dp).background(c.surface, HexShape))
    }
  }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AegonDialog(
  title: String,
  confirmLabel: String,
  onConfirm: () -> Unit,
  onDismiss: () -> Unit,
  modifier: Modifier = Modifier,
  dismissLabel: String = "Cancel",
  confirmEnabled: Boolean = true,
  confirmKind: ButtonKind = ButtonKind.PRIMARY,
  content: @Composable ColumnScope.() -> Unit,
) {
  BasicAlertDialog(onDismissRequest = onDismiss, modifier = modifier) {
    AegonDialogCard(
      title = title,
      confirmLabel = confirmLabel,
      onConfirm = onConfirm,
      onDismiss = onDismiss,
      dismissLabel = dismissLabel,
      confirmEnabled = confirmEnabled,
      confirmKind = confirmKind,
      content = content,
    )
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun AegonDialogCard(
  title: String,
  confirmLabel: String,
  onConfirm: () -> Unit,
  onDismiss: () -> Unit,
  modifier: Modifier = Modifier,
  dismissLabel: String = "Cancel",
  confirmEnabled: Boolean = true,
  confirmKind: ButtonKind = ButtonKind.PRIMARY,
  content: @Composable ColumnScope.() -> Unit,
) {
  val c = Aegon.colors
  Column(
    modifier = modifier
      .fillMaxWidth()
      .background(c.surface, RoundedCornerShape(12.dp))
      .border(1.dp, c.line, RoundedCornerShape(12.dp))
      .verticalScroll(rememberScrollState())
      .padding(18.dp),
    verticalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    Text(title, style = AegonType.title, color = c.text, modifier = Modifier.semantics { heading() })
    content()
    FlowRow(
      modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
      horizontalArrangement = Arrangement.spacedBy(10.dp, Alignment.End),
    ) {
      AegonButton(dismissLabel, onDismiss, kind = ButtonKind.GHOST)
      AegonButton(confirmLabel, onConfirm, kind = confirmKind, enabled = confirmEnabled)
    }
  }
}

@Composable
fun AegonTextField(
  value: String,
  onValueChange: (String) -> Unit,
  label: String,
  modifier: Modifier = Modifier,
  placeholder: String = label,
  textStyle: TextStyle = AegonType.row,
  leadingIcon: Int? = null,
  singleLine: Boolean = true,
  minLines: Int = 1,
  maxLines: Int = if (singleLine) 1 else 6,
  fill: Color = Aegon.colors.surface,
  enabled: Boolean = true,
  readOnly: Boolean = false,
  keyboardOptions: KeyboardOptions = KeyboardOptions.Default,
  keyboardActions: KeyboardActions = KeyboardActions.Default,
  visualTransformation: VisualTransformation = VisualTransformation.None,
  trailing: (@Composable () -> Unit)? = null,
) {
  val c = Aegon.colors
  BasicTextField(
    value = value,
    onValueChange = onValueChange,
    enabled = enabled,
    readOnly = readOnly,
    modifier = modifier
      .fillMaxWidth()
      .alpha(if (enabled && !readOnly) 1f else 0.55f)
      .semantics { contentDescription = label },
    textStyle = textStyle.copy(color = c.text),
    cursorBrush = SolidColor(c.signalText),
    singleLine = singleLine,
    minLines = minLines,
    maxLines = maxLines,
    keyboardOptions = keyboardOptions,
    keyboardActions = keyboardActions,
    visualTransformation = visualTransformation,
    decorationBox = { field ->
      Row(
        modifier = Modifier
          .background(fill, CardShape)
          .border(1.dp, c.line, CardShape)
          .heightIn(min = 48.dp)
          .padding(start = 12.dp, end = if (trailing == null) 12.dp else 0.dp),
        horizontalArrangement = Arrangement.spacedBy(9.dp),
        verticalAlignment = Alignment.CenterVertically,
      ) {
        if (leadingIcon != null) AegonIcon(leadingIcon, null, size = 18.dp, tint = c.textMuted)
        Box(Modifier.weight(1f).padding(vertical = 8.dp)) {
          if (value.isEmpty()) {
            Text(
              placeholder,
              style = textStyle,
              color = c.textMuted,
              maxLines = if (singleLine) 1 else Int.MAX_VALUE,
              overflow = TextOverflow.Ellipsis,
            )
          }
          field()
        }
        trailing?.invoke()
      }
    },
  )
}

@Composable
fun NoticeRow(
  text: String,
  color: Color,
  onDismiss: () -> Unit,
  modifier: Modifier = Modifier,
) {
  Row(modifier = modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
    StateText(text, color, Modifier.weight(1f), style = AegonType.small)
    AegonIconButton(
      icon = R.drawable.ic_close,
      contentDescription = "Dismiss",
      onClick = onDismiss,
      iconSize = 16.dp,
    )
  }
}

@Composable
fun OptionGroup(content: @Composable ColumnScope.() -> Unit) {
  Column(Modifier.selectableGroup(), content = content)
}
