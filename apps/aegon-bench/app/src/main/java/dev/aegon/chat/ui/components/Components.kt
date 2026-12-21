package dev.aegon.chat.ui.components

import androidx.annotation.DrawableRes
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import dev.aegon.chat.R
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import dev.aegon.chat.ui.theme.LocalReducedMotion
import java.util.Locale

private val HexEase = CubicBezierEasing(0.2f, 0.7f, 0.2f, 1f)

@Composable
fun AegonIcon(
  @DrawableRes id: Int,
  contentDescription: String?,
  modifier: Modifier = Modifier,
  size: Dp = 20.dp,
  tint: Color = Aegon.colors.text,
) {
  Icon(
    painter = painterResource(id),
    contentDescription = contentDescription,
    modifier = modifier.size(size),
    tint = tint,
  )
}

/** The Hex Coil mark. Up to 32 dp it uses the simplified drawing, above that the full one. */
@Composable
fun AegonMark(
  size: Dp,
  modifier: Modifier = Modifier,
  eye: Color = Aegon.colors.signalText,
) {
  val small = size <= 32.dp
  Box(modifier = modifier.size(size)) {
    Image(
      painter = painterResource(if (small) R.drawable.ic_mark_small_body else R.drawable.ic_mark_body),
      contentDescription = null,
      modifier = Modifier.size(size),
      colorFilter = ColorFilter.tint(Aegon.colors.text),
    )
    Image(
      painter = painterResource(if (small) R.drawable.ic_mark_small_eye else R.drawable.ic_mark_eye),
      contentDescription = null,
      modifier = Modifier.size(size),
      colorFilter = ColorFilter.tint(eye),
    )
  }
}

/** Small solid hexagon used as a status marker. */
@Composable
fun HexDot(
  color: Color,
  modifier: Modifier = Modifier,
  width: Dp = 8.dp,
  height: Dp = 9.dp,
) {
  Box(modifier = modifier.size(width, height).background(color, HexShape))
}

enum class ButtonKind { PRIMARY, SECONDARY, GHOST }

@Composable
fun AegonButton(
  text: String,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  kind: ButtonKind = ButtonKind.SECONDARY,
  @DrawableRes icon: Int? = null,
  small: Boolean = false,
  enabled: Boolean = true,
) {
  val c = Aegon.colors
  val shape = if (small) RoundedCornerShape(7.dp) else CardShape
  val fill = when {
    !enabled && kind != ButtonKind.GHOST -> c.surface2
    kind == ButtonKind.PRIMARY -> c.signal
    else -> Color.Transparent
  }
  val ink = when {
    !enabled -> c.textMuted
    kind == ButtonKind.PRIMARY -> c.onSignal
    kind == ButtonKind.GHOST -> c.textMuted
    else -> c.text
  }
  val border = when {
    kind == ButtonKind.SECONDARY && enabled -> BorderStroke(1.dp, c.line)
    kind == ButtonKind.PRIMARY && enabled && !c.isDark -> BorderStroke(1.dp, c.onSignal.copy(alpha = 0.12f))
    else -> null
  }
  Row(
    modifier = modifier
      .clip(shape)
      .background(fill)
      .then(if (border != null) Modifier.border(border, shape) else Modifier)
      .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
      .defaultMinSize(minWidth = 48.dp, minHeight = if (small) 34.dp else 42.dp)
      .padding(horizontal = if (kind == ButtonKind.GHOST) 10.dp else if (small) 12.dp else 16.dp, vertical = 6.dp),
    horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    if (icon != null) AegonIcon(icon, null, size = if (small) 15.dp else 18.dp, tint = ink)
    Text(text = text, style = if (small) AegonType.buttonSmall else AegonType.button, color = ink)
  }
}

/** 48 dp icon button. */
@Composable
fun AegonIconButton(
  @DrawableRes icon: Int,
  contentDescription: String,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  iconSize: Dp = 20.dp,
  enabled: Boolean = true,
  tint: Color = Aegon.colors.textMuted,
) {
  Box(
    modifier = modifier
      .size(48.dp)
      .clip(HexShape)
      .clickable(enabled = enabled, role = Role.Button, onClick = onClick),
    contentAlignment = Alignment.Center,
  ) {
    AegonIcon(icon, contentDescription, size = iconSize, tint = if (enabled) tint else Aegon.colors.line)
  }
}

/** The hexagonal Send button; while the model works it becomes Stop. */
@Composable
fun HexSendButton(
  isBusy: Boolean,
  canSend: Boolean,
  onSend: () -> Unit,
  onStop: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val c = Aegon.colors
  val fill = when {
    isBusy -> c.stopFill
    canSend -> c.signal
    else -> c.surface2
  }
  val ink = when {
    isBusy -> c.stopInk
    canSend -> c.onSignal
    else -> c.textMuted
  }
  Box(
    modifier = modifier
      .size(48.dp)
      .clip(HexShape)
      .clickable(
        enabled = isBusy || canSend,
        role = Role.Button,
        onClick = { if (isBusy) onStop() else onSend() },
      ),
    contentAlignment = Alignment.Center,
  ) {
    Box(
      modifier = Modifier.size(38.dp, 44.dp).background(fill, HexShape),
      contentAlignment = Alignment.Center,
    ) {
      AegonIcon(
        id = if (isBusy) R.drawable.ic_stop else R.drawable.ic_send,
        contentDescription = if (isBusy) "Stop" else "Send",
        size = 18.dp,
        tint = ink,
      )
    }
  }
}

/** Where the model runs, and how fast. The rate is yellow only while it is changing. */
@Composable
fun BackendPill(
  backend: String,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  active: Boolean = false,
  note: String? = null,
  rate: Double? = null,
  rateLive: Boolean = false,
  isError: Boolean = false,
) {
  val c = Aegon.colors
  // On a narrow screen or with large text the unit goes, so the title keeps its room.
  val density = LocalDensity.current
  val widthDp = with(density) { LocalWindowInfo.current.containerSize.width.toDp() }
  val showUnit = widthDp / density.fontScale >= 380.dp
  // The border flashes yellow once when the model moves to another backend.
  val flash = remember { Animatable(0f) }
  var shownBackend by remember { mutableStateOf(backend) }
  val reduced = LocalReducedMotion.current
  LaunchedEffect(backend) {
    if (backend != shownBackend) {
      shownBackend = backend
      if (!reduced) {
        flash.snapTo(1f)
        flash.animateTo(0f, tween(900))
      }
    }
  }
  val rateText = rate?.let { String.format(Locale.US, "%.1f", it) }
  val spoken = buildString {
    append("Backend ").append(backend.lowercase(Locale.US))
    if (rateText != null) append(", ").append(rateText).append(" tokens per second")
    if (note != null) append(", ").append(note)
    append(". Change backend")
  }
  Box(
    modifier = modifier
      .heightIn(min = 48.dp)
      .clickable(role = Role.Button, onClick = onClick)
      .clearAndSetSemantics { contentDescription = spoken },
    contentAlignment = Alignment.Center,
  ) {
    Row(
      modifier = Modifier
        .background(c.bg, PillShape)
        .border(1.dp, lerp(c.line, c.signalText, flash.value), PillShape)
        .defaultMinSize(minHeight = 28.dp)
        .padding(horizontal = 10.dp, vertical = 5.dp),
      horizontalArrangement = Arrangement.spacedBy(7.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      HexDot(
        color = when {
          isError -> c.err
          active -> c.signalText
          else -> c.textMuted
        },
      )
      Text(text = backend, style = AegonType.pill, color = c.text, maxLines = 1, softWrap = false)
      val tail = rateText?.let { if (showUnit) "$it tok/s" else it } ?: note
      if (tail != null) {
        Text(text = "·", style = AegonType.pill, color = c.textMuted)
        Text(
          text = tail,
          style = AegonType.pill,
          color = when {
            isError -> c.err
            rateText != null && rateLive -> c.signalText
            rateText != null -> c.text
            else -> c.textMuted
          },
          maxLines = 1,
          softWrap = false,
        )
      }
    }
  }
}

/** Hexagonal badge: a size tag ("2B") or an icon. */
@Composable
fun HexBadge(
  modifier: Modifier = Modifier,
  highlighted: Boolean = false,
  content: @Composable (ink: Color) -> Unit,
) {
  val c = Aegon.colors
  Box(
    modifier = modifier
      .size(30.dp, 34.dp)
      .background(if (highlighted) c.signal else c.surface2, HexShape),
    contentAlignment = Alignment.Center,
  ) {
    content(if (highlighted) c.onSignal else c.textMuted)
  }
}

/** Model badge text. Its size ignores the font scale so it always stays inside the hexagon. */
@Composable
fun HexBadgeText(text: String, ink: Color) {
  val density = LocalDensity.current
  val style = AegonType.badge
  Text(
    text = text,
    style = style.copy(
      fontSize = style.fontSize / density.fontScale,
      lineHeight = style.lineHeight / density.fontScale,
    ),
    color = ink,
    maxLines = 1,
    softWrap = false,
  )
}

@Composable
fun AegonTag(
  text: String,
  modifier: Modifier = Modifier,
  color: Color = Aegon.colors.textMuted,
) {
  Text(
    text = text,
    style = AegonType.monoTag,
    color = color,
    modifier = modifier
      .border(1.dp, Aegon.colors.line, TagShape)
      .padding(horizontal = 6.dp, vertical = 2.dp),
  )
}

@Composable
fun AegonCard(
  modifier: Modifier = Modifier,
  selected: Boolean = false,
  onClick: (() -> Unit)? = null,
  content: @Composable ColumnScope.() -> Unit,
) {
  val c = Aegon.colors
  Column(
    modifier = modifier
      .fillMaxWidth()
      .clip(CardShape)
      .background(c.surface)
      .border(1.dp, if (selected) c.signalText else Color.Transparent, CardShape)
      .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier)
      .padding(horizontal = 13.dp, vertical = 11.dp),
    verticalArrangement = Arrangement.spacedBy(8.dp),
    content = content,
  )
}

/** Visual part of the switch; the row around it is what the user toggles. */
@Composable
private fun SwitchTrack(checked: Boolean) {
  val c = Aegon.colors
  val reduced = LocalReducedMotion.current
  val x by animateDpAsState(
    targetValue = if (checked) 18.dp else 2.dp,
    animationSpec = if (reduced) snap() else tween(250, easing = HexEase),
    label = "switch",
  )
  Box(
    modifier = Modifier
      .size(36.dp, 20.dp)
      .background(if (checked) c.signal else c.surface2, RoundedCornerShape(5.dp))
      .border(1.dp, if (checked) c.signal else c.line, RoundedCornerShape(5.dp)),
    contentAlignment = Alignment.CenterStart,
  ) {
    Box(
      modifier = Modifier
        .offset(x = x)
        .size(16.dp)
        .background(if (checked) c.onSignal else c.textMuted, RoundedCornerShape(3.dp)),
    )
  }
}

@Composable
fun AegonSwitchRow(
  title: String,
  checked: Boolean,
  onCheckedChange: (Boolean) -> Unit,
  modifier: Modifier = Modifier,
  subtitle: String? = null,
  enabled: Boolean = true,
) {
  Row(
    modifier = modifier
      .alpha(if (enabled) 1f else 0.45f)
      .toggleable(value = checked, enabled = enabled, role = Role.Switch, onValueChange = onCheckedChange)
      .heightIn(min = 48.dp)
      .padding(vertical = 10.dp),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    RowLabel(title, subtitle, Modifier.weight(1f))
    SwitchTrack(checked)
  }
}

/** Switch with its label after it, for tight places such as the browse bar. */
@Composable
fun AegonInlineSwitch(
  label: String,
  checked: Boolean,
  onCheckedChange: (Boolean) -> Unit,
  modifier: Modifier = Modifier,
) {
  Row(
    modifier = modifier
      .toggleable(value = checked, role = Role.Switch, onValueChange = onCheckedChange)
      .heightIn(min = 48.dp),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    SwitchTrack(checked)
    Text(label, style = AegonType.small, color = Aegon.colors.text)
  }
}

@Composable
fun <T> SegmentedChoice(
  options: List<T>,
  selected: T,
  onSelect: (T) -> Unit,
  label: (T) -> String,
  modifier: Modifier = Modifier,
  mono: Boolean = false,
  fill: Boolean = false,
  enabled: Boolean = true,
) {
  val c = Aegon.colors
  // The 48 dp tall box is the touch target; the drawn control keeps the design's height.
  Row(
    modifier = modifier
      .drawBehind {
        val inset = 8.dp.toPx()
        drawRoundRect(
          color = c.line,
          topLeft = Offset(0.5.dp.toPx(), inset),
          size = Size(size.width - 1.dp.toPx(), size.height - 2 * inset),
          cornerRadius = CornerRadius(7.dp.toPx()),
          style = Stroke(1.dp.toPx()),
        )
      }
      .padding(horizontal = 3.dp)
      .selectableGroup(),
    horizontalArrangement = Arrangement.spacedBy(2.dp),
  ) {
    options.forEach { option ->
      val isOn = option == selected
      Box(
        modifier = Modifier
          .then(if (fill) Modifier.weight(1f) else Modifier)
          .selectable(
            selected = isOn,
            enabled = enabled,
            role = Role.RadioButton,
            onClick = { onSelect(option) },
          )
          .defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
          .padding(vertical = 11.dp)
          .background(if (isOn) c.surface2 else Color.Transparent, RoundedCornerShape(5.dp))
          .padding(horizontal = 11.dp, vertical = 5.dp),
        contentAlignment = Alignment.Center,
      ) {
        Text(
          text = label(option),
          style = if (mono) AegonType.monoValue else AegonType.segment,
          color = if (isOn) c.text else c.textMuted,
          maxLines = 1,
          softWrap = false,
        )
      }
    }
  }
}

/** 4 dp progress bar. A null [fraction] means the total is unknown. */
@Composable
fun AegonProgressBar(
  fraction: Float?,
  modifier: Modifier = Modifier,
) {
  val c = Aegon.colors
  val reduced = LocalReducedMotion.current
  val shown by animateFloatAsState(
    targetValue = fraction?.coerceIn(0f, 1f) ?: 0f,
    animationSpec = if (reduced) snap() else tween(400, easing = LinearEasing),
    label = "progress",
  )
  val sweep = if (fraction == null && !reduced) {
    val transition = rememberInfiniteTransition(label = "indeterminate")
    transition.animateFloat(
      initialValue = 0f,
      targetValue = 1f,
      animationSpec = infiniteRepeatable(tween(1400, easing = LinearEasing), RepeatMode.Restart),
      label = "sweep",
    )
  } else {
    null
  }
  Canvas(modifier = modifier.fillMaxWidth().height(4.dp)) {
    val radius = CornerRadius(2.dp.toPx())
    drawRoundRect(c.line, cornerRadius = radius)
    if (fraction != null) {
      drawRoundRect(c.signalText, size = Size(size.width * shown, size.height), cornerRadius = radius)
    } else {
      val w = size.width * 0.3f
      val x = (sweep?.value ?: 0.35f) * (size.width + w) - w
      val start = x.coerceAtLeast(0f)
      val end = (x + w).coerceAtMost(size.width)
      if (end > start) {
        drawRoundRect(c.signalText, Offset(start, 0f), Size(end - start, size.height), radius)
      }
    }
  }
}

/** Three hexagon cells that pulse in turn until the first token; still at 1 / .6 / .35 with reduced motion. */
@Composable
fun ThinkingCells(modifier: Modifier = Modifier) {
  val color = Aegon.colors.signalText
  val phase = if (LocalReducedMotion.current) {
    null
  } else {
    rememberInfiniteTransition(label = "thinking").animateFloat(
      initialValue = 0f,
      targetValue = 1f,
      animationSpec = infiniteRepeatable(tween(THINK_MS, easing = LinearEasing), RepeatMode.Restart),
      label = "phase",
    )
  }
  Canvas(modifier = modifier.size(24.dp)) {
    val unit = size.width / 24f
    for (i in 0..2) {
      val left = 2.9f + i * 6.5f
      val cell = Path().apply {
        moveTo((left + 5.2f) * unit, 12f * unit)
        lineTo((left + 3.9f) * unit, 14.25f * unit)
        lineTo((left + 1.3f) * unit, 14.25f * unit)
        lineTo(left * unit, 12f * unit)
        lineTo((left + 1.3f) * unit, 9.75f * unit)
        lineTo((left + 3.9f) * unit, 9.75f * unit)
        close()
      }
      drawPath(cell, color, alpha = phase?.let { thinkingAlpha(it.value, i) } ?: STILL_ALPHA[i])
    }
  }
}

private const val THINK_MS = 1200
private val STILL_ALPHA = floatArrayOf(1f, 0.6f, 0.35f)
private val PulseEase = CubicBezierEasing(0.42f, 0f, 0.58f, 1f)

/** Opacity of [cell] at [phase] (0..1): .25 to 1 at 40 % and back, each cell 0.2 s after the one before. */
internal fun thinkingAlpha(phase: Float, cell: Int): Float {
  val t = (phase - cell * 200f / THINK_MS + 1f) % 1f
  val k = if (t < 0.4f) PulseEase.transform(t / 0.4f) else 1f - PulseEase.transform((t - 0.4f) / 0.6f)
  return 0.25f + 0.75f * k
}

/** Mark (or custom [leading]), title and a mono subtitle, with an optional trailing slot. */
@Composable
fun AegonTopBar(
  title: String,
  subtitle: String,
  modifier: Modifier = Modifier,
  onTitleClick: (() -> Unit)? = null,
  titleClickLabel: String? = null,
  leading: (@Composable () -> Unit)? = null,
  trailing: @Composable RowScope.() -> Unit = {},
) {
  val c = Aegon.colors
  Row(
    modifier = modifier
      .fillMaxWidth()
      .bottomHairline(c.line)
      .heightIn(min = 58.dp)
      .padding(
        start = if (leading != null) 6.dp else 18.dp,
        end = 18.dp,
      ),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(if (leading != null) 4.dp else 10.dp),
  ) {
    if (leading != null) leading() else AegonMark(22.dp)
    Column(
      modifier = Modifier
        .weight(1f)
        .then(
          if (onTitleClick != null) {
            Modifier.clickable(onClickLabel = titleClickLabel, onClick = onTitleClick)
          } else {
            Modifier
          },
        )
        .heightIn(min = 48.dp)
        .padding(vertical = 5.dp),
      verticalArrangement = Arrangement.Center,
    ) {
      Text(
        text = title,
        style = AegonType.title,
        color = c.text,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
        modifier = Modifier.semantics { heading() },
      )
      Text(
        text = subtitle,
        style = AegonType.monoMeta,
        color = c.textMuted,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
      )
    }
    trailing()
  }
}

data class TabItem<T>(val key: T, val label: String, @param:DrawableRes val icon: Int)

@Composable
fun <T> AegonBottomTabs(
  tabs: List<TabItem<T>>,
  selected: T,
  onSelect: (T) -> Unit,
  modifier: Modifier = Modifier,
) {
  val c = Aegon.colors
  Row(
    modifier = modifier
      .fillMaxWidth()
      .background(c.bg)
      .topHairline(c.line)
      .padding(horizontal = 6.dp)
      .selectableGroup(),
  ) {
    tabs.forEach { tab ->
      val isOn = tab.key == selected
      Box(
        modifier = Modifier
          .weight(1f)
          .selectable(selected = isOn, role = Role.Tab, onClick = { onSelect(tab.key) }),
        contentAlignment = Alignment.TopCenter,
      ) {
        if (isOn) HexDot(c.signalText, Modifier.offset(y = (-1).dp), width = 10.dp, height = 11.dp)
        Column(
          modifier = Modifier.padding(top = 14.dp, bottom = 8.dp),
          horizontalAlignment = Alignment.CenterHorizontally,
          verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
          val ink = if (isOn) c.text else c.textMuted
          AegonIcon(tab.icon, null, size = 22.dp, tint = ink)
          Text(tab.label, style = AegonType.tab, color = ink, maxLines = 1)
        }
      }
    }
  }
}

@Composable
fun GroupLabel(text: String, modifier: Modifier = Modifier) {
  Text(
    text = text.uppercase(Locale.US),
    style = AegonType.label,
    color = Aegon.colors.textMuted,
    modifier = modifier
      .fillMaxWidth()
      .bottomHairline(Aegon.colors.line)
      .padding(top = 14.dp, bottom = 4.dp)
      .semantics { heading() },
  )
}

@Composable
fun RowLabel(
  title: String,
  subtitle: String?,
  modifier: Modifier = Modifier,
  subtitleStyle: TextStyle = AegonType.caption,
) {
  Column(modifier = modifier, verticalArrangement = Arrangement.spacedBy(1.dp)) {
    Text(title, style = AegonType.row, color = Aegon.colors.text)
    if (subtitle != null) Text(subtitle, style = subtitleStyle, color = Aegon.colors.textMuted)
  }
}

/** List row that opens something: a label, an optional mono value and a chevron. */
@Composable
fun AegonNavRow(
  title: String,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  subtitle: String? = null,
  value: String? = null,
  enabled: Boolean = true,
) {
  Row(
    modifier = modifier
      .fillMaxWidth()
      .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
      .heightIn(min = 48.dp)
      .padding(vertical = 10.dp),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    RowLabel(title, subtitle, Modifier.weight(1f))
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
      if (value != null) Text(value, style = AegonType.monoValue, color = Aegon.colors.textMuted)
      AegonIcon(R.drawable.ic_chevron, null, size = 14.dp, tint = Aegon.colors.textMuted)
    }
  }
}

/** A state is a tiny hexagon and a word, never a coloured banner. */
@Composable
fun StateText(
  text: String,
  color: Color,
  modifier: Modifier = Modifier,
  style: TextStyle = AegonType.monoMeta,
) {
  Row(
    modifier = modifier,
    horizontalArrangement = Arrangement.spacedBy(7.dp),
  ) {
    // Centred on the first line, whatever the font scale.
    val firstLine = with(LocalDensity.current) { style.lineHeight.toDp() }
    Box(Modifier.height(firstLine), contentAlignment = Alignment.Center) {
      HexDot(color, width = 7.dp, height = 8.dp)
    }
    Text(text, style = style, color = color)
  }
}

fun Modifier.bottomHairline(color: Color): Modifier = drawBehind {
  val w = 1.dp.toPx()
  drawLine(color, Offset(0f, size.height - w / 2), Offset(size.width, size.height - w / 2), w)
}

fun Modifier.topHairline(color: Color): Modifier = drawBehind {
  val w = 1.dp.toPx()
  drawLine(color, Offset(0f, w / 2), Offset(size.width, w / 2), w)
}
