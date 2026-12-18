package dev.aegon.chat.ui.theme

import android.content.Context
import android.database.ContentObserver
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.ExperimentalTextApi
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import dev.aegon.chat.R

/** "Signal / Hex" colour tokens. Two themes only: dark (default) and paper. No dynamic colour. */
@Immutable
data class AegonColors(
  val isDark: Boolean,
  val bg: Color,
  val surface: Color,
  val surface2: Color,
  val line: Color,
  val text: Color,
  val textMuted: Color,
  /** Yellow as a fill. Anything drawn on it uses [onSignal], never white. */
  val signal: Color,
  /** Yellow as text, small markers or thin lines: darker on paper so it stays readable. */
  val signalText: Color,
  val onSignal: Color,
  val ok: Color,
  val warn: Color,
  val err: Color,
  val shade: Color,
  val stopFill: Color,
  val stopInk: Color,
)

private val Ink = Color(0xFF101113)
private val Paper = Color(0xFFF2F1EB)
private val Signal = Color(0xFFF4D438)
private val SignalOnPaper = Color(0xFF8A7200)

val AegonDarkColors = AegonColors(
  isDark = true,
  bg = Ink,
  surface = Color(0xFF1A1C1F),
  surface2 = Color(0xFF232629),
  line = Color(0xFF2C2F33),
  text = Paper,
  textMuted = Color(0xFFA3A5A7),
  signal = Signal,
  signalText = Signal,
  onSignal = Ink,
  ok = Color(0xFF7BC88F),
  warn = Signal,
  err = Color(0xFFE5675A),
  shade = Color(0x8C000000),
  stopFill = Paper,
  stopInk = Ink,
)

val AegonLightColors = AegonColors(
  isDark = false,
  bg = Paper,
  surface = Color(0xFFE8E7E0),
  surface2 = Color(0xFFDEDDD5),
  line = Color(0xFFCFCDC4),
  text = Ink,
  textMuted = Color(0xFF5D5F62),
  signal = Signal,
  signalText = SignalOnPaper,
  onSignal = Ink,
  ok = Color(0xFF2E7D45),
  warn = SignalOnPaper,
  err = Color(0xFFB3382C),
  shade = Color(0x47101113),
  // A solid ink hexagon is too heavy on paper, so Stop is a quiet surface with an ink square.
  stopFill = Color(0xFFDEDDD5),
  stopInk = Ink,
)

@OptIn(ExperimentalTextApi::class)
private fun inter(weight: FontWeight) = Font(
  resId = R.font.inter_var,
  weight = weight,
  variationSettings = FontVariation.Settings(FontVariation.weight(weight.weight)),
)

/** Prose and interface text. */
val InterFamily = FontFamily(
  inter(FontWeight.Normal),
  inter(FontWeight.Medium),
  inter(FontWeight.SemiBold),
  inter(FontWeight.Bold),
)

/** Everything technical: model names, sizes, tok/s, versions, backends, code. */
val MonoFamily = FontFamily(
  Font(R.font.jetbrains_mono_regular, FontWeight.Normal),
  Font(R.font.jetbrains_mono_medium, FontWeight.Medium),
)

// cv11 (single-storey a) and ss01 (open digits) are part of the identity.
private const val INTER_FEATURES = "cv11, ss01"

private fun ui(
  size: Int,
  line: Int,
  weight: FontWeight = FontWeight.Normal,
  tracking: TextUnit = TextUnit.Unspecified,
) = TextStyle(
  fontFamily = InterFamily,
  fontWeight = weight,
  fontSize = size.sp,
  lineHeight = line.sp,
  letterSpacing = tracking,
  fontFeatureSettings = INTER_FEATURES,
)

private fun mono(
  size: Float,
  line: Float,
  weight: FontWeight = FontWeight.Normal,
  tracking: TextUnit = TextUnit.Unspecified,
) = TextStyle(
  fontFamily = MonoFamily,
  fontWeight = weight,
  fontSize = size.sp,
  lineHeight = line.sp,
  letterSpacing = tracking,
)

/** Type scale from the design system. Names say the role; mono styles are for technical text only. */
object AegonType {
  val heading = ui(20, 26, FontWeight.SemiBold, (-0.01).em)
  val title = ui(17, 21, FontWeight.SemiBold)
  val sheetTitle = ui(15, 20, FontWeight.SemiBold)
  val body = ui(15, 23)
  val bubble = ui(15, 22)
  val row = ui(14, 19)
  val button = ui(14, 18, FontWeight.Medium)
  val buttonSmall = ui(13, 17, FontWeight.Medium)
  val small = ui(13, 18)
  val caption = ui(12, 16)
  val segment = ui(12, 16, FontWeight.Medium)
  val tab = ui(11, 14)

  val monoName = mono(14f, 18f, FontWeight.Medium)
  val monoValue = mono(12f, 16f)
  val monoValueStrong = mono(12f, 16f, FontWeight.Medium)
  val monoMeta = mono(11f, 15f)
  val monoMetaStrong = mono(11f, 15f, FontWeight.Medium)
  val monoTag = mono(10.5f, 14f)
  val pill = mono(11f, 14f, FontWeight.Medium, 0.06.em)
  val badge = mono(10f, 12f, FontWeight.Medium)
  val label = mono(10f, 14f, FontWeight.Medium, 0.12.em)
  val backend = mono(13f, 17f, FontWeight.Medium, 0.04.em)
  val code = mono(12.5f, 19f)
}

private val MaterialType = Typography(
  headlineSmall = AegonType.heading,
  titleLarge = AegonType.heading,
  titleMedium = AegonType.title,
  titleSmall = AegonType.sheetTitle,
  bodyLarge = AegonType.body,
  bodyMedium = AegonType.row,
  bodySmall = AegonType.small,
  labelLarge = AegonType.button,
  labelMedium = AegonType.segment,
  labelSmall = AegonType.monoMeta,
)

private val MaterialShapes = Shapes(
  extraSmall = RoundedCornerShape(4.dp),
  small = RoundedCornerShape(6.dp),
  medium = RoundedCornerShape(8.dp),
  large = RoundedCornerShape(10.dp),
  extraLarge = RoundedCornerShape(12.dp),
)

// The few Material components still used (dialogs, sheet, slider) take their colours from here.
private fun materialColors(c: AegonColors) = (if (c.isDark) darkColorScheme() else lightColorScheme()).copy(
  primary = c.signalText,
  onPrimary = if (c.isDark) c.onSignal else c.bg,
  primaryContainer = c.signal,
  onPrimaryContainer = c.onSignal,
  secondary = c.textMuted,
  onSecondary = c.bg,
  secondaryContainer = c.surface2,
  onSecondaryContainer = c.text,
  tertiary = c.ok,
  onTertiary = c.bg,
  background = c.bg,
  onBackground = c.text,
  surface = c.bg,
  onSurface = c.text,
  surfaceVariant = c.surface2,
  onSurfaceVariant = c.textMuted,
  surfaceTint = Color.Transparent,
  surfaceContainerLowest = c.bg,
  surfaceContainerLow = c.surface,
  surfaceContainer = c.surface,
  surfaceContainerHigh = c.surface,
  surfaceContainerHighest = c.surface2,
  outline = c.textMuted,
  outlineVariant = c.line,
  error = c.err,
  onError = c.bg,
  errorContainer = c.surface,
  onErrorContainer = c.err,
  scrim = Color.Black,
)

val LocalAegonColors = staticCompositionLocalOf { AegonDarkColors }

/** True when the user turned animations off: looping motion then holds still. */
val LocalReducedMotion = staticCompositionLocalOf { false }

object Aegon {
  val colors: AegonColors
    @Composable
    @ReadOnlyComposable
    get() = LocalAegonColors.current
}

@Composable
fun AegonTheme(
  darkTheme: Boolean = true,
  reducedMotion: Boolean = rememberReducedMotion(),
  content: @Composable () -> Unit,
) {
  val colors = if (darkTheme) AegonDarkColors else AegonLightColors
  MaterialTheme(
    colorScheme = remember(colors) { materialColors(colors) },
    typography = MaterialType,
    shapes = MaterialShapes,
  ) {
    CompositionLocalProvider(
      LocalAegonColors provides colors,
      LocalReducedMotion provides reducedMotion,
      LocalContentColor provides colors.text,
      LocalTextSelectionColors provides TextSelectionColors(
        handleColor = colors.signalText,
        backgroundColor = colors.signalText.copy(alpha = 0.32f),
      ),
      content = content,
    )
  }
}

@Composable
private fun rememberReducedMotion(): Boolean {
  val context = LocalContext.current
  var reduced by remember(context) { mutableStateOf(animationsDisabled(context)) }
  DisposableEffect(context) {
    val observer = object : ContentObserver(Handler(Looper.getMainLooper())) {
      override fun onChange(selfChange: Boolean) {
        reduced = animationsDisabled(context)
      }
    }
    context.contentResolver.registerContentObserver(
      Settings.Global.getUriFor(Settings.Global.ANIMATOR_DURATION_SCALE),
      false,
      observer,
    )
    onDispose { context.contentResolver.unregisterContentObserver(observer) }
  }
  return reduced
}

private fun animationsDisabled(context: Context): Boolean =
  Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f
