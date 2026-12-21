package dev.aegon.chat.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.windowInsetsBottomHeight
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.Layout
import dev.aegon.chat.R
import dev.aegon.chat.ui.components.AegonBottomTabs
import dev.aegon.chat.ui.components.TabItem
import dev.aegon.chat.ui.theme.Aegon

enum class AppTab { BENCH, CHAT, MODELS, SETTINGS }

private val TABS = listOf(
  TabItem(AppTab.BENCH, "Bench", R.drawable.ic_telemetry),
  TabItem(AppTab.CHAT, "Chat", R.drawable.ic_chat),
  TabItem(AppTab.MODELS, "Models", R.drawable.ic_models),
  TabItem(AppTab.SETTINGS, "Settings", R.drawable.ic_settings),
)

/**
 * Edge-to-edge frame with the bottom tabs. The keyboard slides over the tabs and the content then
 * ends at its top edge, so the message bar follows the keyboard without a jump.
 */
@Composable
fun AppShell(
  tab: AppTab,
  onTabChange: (AppTab) -> Unit,
  modifier: Modifier = Modifier,
  content: @Composable (AppTab) -> Unit,
) {
  val bg = Aegon.colors.bg
  val ime = WindowInsets.ime
  // Only one tab is composed at a time; this keeps the typed message and scroll position of the others.
  val tabStates = rememberSaveableStateHolder()
  Layout(
    contents = listOf(
      {
        Column(Modifier.background(bg)) {
          AegonBottomTabs(tabs = TABS, selected = tab, onSelect = onTabChange)
          Spacer(Modifier.windowInsetsBottomHeight(WindowInsets.navigationBars))
        }
      },
      { Box(Modifier.statusBarsPadding()) { tabStates.SaveableStateProvider(tab) { content(tab) } } },
    ),
    modifier = modifier
      .fillMaxSize()
      .background(bg)
      .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Horizontal)),
  ) { (tabMeasurables, contentMeasurables), constraints ->
    val loose = constraints.copy(minHeight = 0)
    val tabs = tabMeasurables.map { it.measure(loose) }
    val tabsHeight = tabs.maxOfOrNull { it.height } ?: 0
    val bottom = maxOf(tabsHeight, ime.getBottom(this))
    val contentHeight = (constraints.maxHeight - bottom).coerceAtLeast(0)
    val body = contentMeasurables.map {
      it.measure(constraints.copy(minHeight = contentHeight, maxHeight = contentHeight))
    }
    layout(constraints.maxWidth, constraints.maxHeight) {
      body.forEach { it.place(0, 0) }
      tabs.forEach { it.place(0, constraints.maxHeight - tabsHeight) }
    }
  }
}
