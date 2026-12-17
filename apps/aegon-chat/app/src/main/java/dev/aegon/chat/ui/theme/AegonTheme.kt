package dev.aegon.chat.ui.theme

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext

private val NeutralLightColorScheme = lightColorScheme(
  primary = Color(0xFF2B5EA7),
  onPrimary = Color(0xFFFFFFFF),
  primaryContainer = Color(0xFFD7E3F8),
  onPrimaryContainer = Color(0xFF0A244D),
  secondary = Color(0xFF535F70),
  onSecondary = Color(0xFFFFFFFF),
  secondaryContainer = Color(0xFFD7E3F7),
  onSecondaryContainer = Color(0xFF101C2B),
  tertiary = Color(0xFF6B5778),
  onTertiary = Color(0xFFFFFFFF),
  background = Color(0xFFF9F9FC),
  onBackground = Color(0xFF1A1C1E),
  surface = Color(0xFFF9F9FC),
  onSurface = Color(0xFF1A1C1E),
  surfaceVariant = Color(0xFFE0E2EC),
  onSurfaceVariant = Color(0xFF44474E),
  outline = Color(0xFF74777F),
  outlineVariant = Color(0xFFC4C6D0),
)

private val NeutralDarkColorScheme = darkColorScheme(
  primary = Color(0xFFACC7FF),
  onPrimary = Color(0xFF002F65),
  primaryContainer = Color(0xFF0F4588),
  onPrimaryContainer = Color(0xFFD7E3F8),
  secondary = Color(0xFFBBC7DB),
  onSecondary = Color(0xFF253140),
  secondaryContainer = Color(0xFF3C4858),
  onSecondaryContainer = Color(0xFFD7E3F7),
  tertiary = Color(0xFFD6BEE4),
  onTertiary = Color(0xFF3B2948),
  background = Color(0xFF121316),
  onBackground = Color(0xFFE2E2E6),
  surface = Color(0xFF121316),
  onSurface = Color(0xFFE2E2E6),
  surfaceVariant = Color(0xFF44474E),
  onSurfaceVariant = Color(0xFFC4C6D0),
  outline = Color(0xFF8E9099),
  outlineVariant = Color(0xFF44474E),
)

@Composable
fun AegonTheme(
  darkTheme: Boolean = isSystemInDarkTheme(),
  dynamicColor: Boolean = true,
  content: @Composable () -> Unit,
) {
  val context = LocalContext.current
  val colorScheme = when {
    dynamicColor && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> {
      if (darkTheme) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
    }
    darkTheme -> NeutralDarkColorScheme
    else -> NeutralLightColorScheme
  }

  MaterialTheme(
    colorScheme = colorScheme,
    typography = Typography(),
    content = content,
  )
}
