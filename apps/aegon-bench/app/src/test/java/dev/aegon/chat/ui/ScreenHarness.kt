package dev.aegon.chat.ui

import android.app.Activity
import android.app.Application
import android.content.ComponentName
import android.graphics.Bitmap
import android.graphics.Canvas
import android.view.View
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.isRoot
import androidx.compose.ui.test.junit4.ComposeTestRule
import androidx.compose.ui.text.TextLayoutResult
import androidx.core.graphics.Insets
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import dev.aegon.chat.ui.theme.AegonTheme
import org.junit.Assert.assertTrue
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.shadows.ShadowDialog
import java.io.File
import java.io.FileOutputStream

/** One way of looking at a screen: size, theme, text size and whether the keyboard is open. */
internal data class Look(
  val tag: String,
  val dark: Boolean = true,
  val widthDp: Int = 411,
  val heightDp: Int = 891,
  val fontScale: Float = 1f,
  val keyboard: Boolean = false,
) {
  companion object {
    val DARK = Look("dark")
    val LIGHT = Look("light", dark = false)
    val NARROW = Look("dark-360", widthDp = 360, heightDp = 780)
    val LARGE_TEXT = Look("dark-font130", fontScale = 1.3f)
    val NARROW_LARGE = Look("light-360-font130", dark = false, widthDp = 360, heightDp = 780, fontScale = 1.3f)
    val ALL = listOf(DARK, LIGHT, NARROW, LARGE_TEXT, NARROW_LARGE)
  }
}

/**
 * Renders real screens on the JVM with Robolectric's native graphics, checks that nothing runs past the
 * edge or is too small to tap, and writes PNGs when AEGON_SHOTS_DIR is set.
 */
internal class ScreenHarness(private val rule: ComposeTestRule) {
  private val problems = mutableListOf<String>()

  fun each(name: String, looks: List<Look> = listOf(Look.DARK, Look.LIGHT), content: @Composable () -> Unit) =
    looks.forEach { shoot(name, it, content) }

  fun shoot(name: String, look: Look, content: @Composable () -> Unit) {
    shadowOf(ApplicationProvider.getApplicationContext<Application>().packageManager)
      .addActivityIfNotPresent(ComponentName(ApplicationProvider.getApplicationContext(), ComponentActivity::class.java))
    RuntimeEnvironment.setQualifiers("w${look.widthDp}dp-h${look.heightDp}dp-xhdpi")
    RuntimeEnvironment.setFontScale(look.fontScale)
    rule.mainClock.autoAdvance = false
    ShadowDialog.reset()

    ActivityScenario.launch(ComponentActivity::class.java).use { scenario ->
      scenario.onActivity { activity ->
        activity.enableEdgeToEdge()
        activity.setContent {
          AegonTheme(darkTheme = look.dark, reducedMotion = false) { content() }
        }
        dispatchInsets(activity.window.decorView, look)
      }
      repeat(8) { rule.mainClock.advanceTimeBy(100) }
      scenario.onActivity { activity ->
        dispatchInsets(activity.window.decorView, look)
        ShadowDialog.getLatestDialog()?.window?.decorView?.let { dispatchInsets(it, look) }
      }
      repeat(9) { rule.mainClock.advanceTimeBy(100) }
      check("$name-${look.tag}", look)
      scenario.onActivity { save(it, "$name-${look.tag}") }
    }
  }

  /** Runs [actions] on live [content], for tests that tap and type. */
  fun interact(content: @Composable () -> Unit, actions: () -> Unit) {
    shadowOf(ApplicationProvider.getApplicationContext<Application>().packageManager)
      .addActivityIfNotPresent(ComponentName(ApplicationProvider.getApplicationContext(), ComponentActivity::class.java))
    RuntimeEnvironment.setQualifiers("w411dp-h891dp-xhdpi")
    RuntimeEnvironment.setFontScale(1f)
    rule.mainClock.autoAdvance = true
    ActivityScenario.launch(ComponentActivity::class.java).use { scenario ->
      scenario.onActivity { it.setContent { AegonTheme(darkTheme = true, reducedMotion = true) { content() } } }
      actions()
    }
  }

  fun assertClean() = assertTrue(problems.joinToString("\n", prefix = "Layout problems:\n"), problems.isEmpty())

  private fun dispatchInsets(view: View, look: Look) {
    val d = view.resources.displayMetrics.density
    fun px(dp: Int) = (dp * d).toInt()
    val insets = WindowInsetsCompat.Builder()
      .setInsets(WindowInsetsCompat.Type.statusBars(), Insets.of(0, px(STATUS_DP), 0, 0))
      .setInsets(WindowInsetsCompat.Type.navigationBars(), Insets.of(0, 0, 0, px(NAV_DP)))
      .setInsets(WindowInsetsCompat.Type.ime(), Insets.of(0, 0, 0, if (look.keyboard) px(IME_DP) else 0))
      .setVisible(WindowInsetsCompat.Type.ime(), look.keyboard)
      .build()
    ViewCompat.dispatchApplyWindowInsets(view, insets)
  }

  private fun check(shot: String, look: Look) {
    val roots = rule.onAllNodes(isRoot(), useUnmergedTree = true).fetchSemanticsNodes()
    for (root in roots) {
      val density = root.layoutInfo.density.density
      walk(root) { node ->
        val b = node.boundsInRoot
        if (b.width <= 0f || b.height <= 0f) return@walk
        val label = describe(node)
        if (BANNED.containsMatchIn(spoken(node))) problems += "$shot: internal wording on screen: $label"
        if (b.right > look.widthDp * density + 1f || b.left < -1f) problems += "$shot: past the edge: $label $b"
        if (SemanticsActions.OnClick in node.config) {
          val t = node.touchBoundsInRoot
          // An item cut by its scrolling parent reports a smaller box; only full ones are judged.
          val whole = b.height >= node.size.height - 1f
          if (whole && (t.width < MIN_TOUCH_DP * density - 1f || t.height < MIN_TOUCH_DP * density - 1f)) {
            problems += "$shot: touch target ${t.width / density} x ${t.height / density} dp: $label"
          }
          if (node.config.getOrNull(SemanticsProperties.Role) == Role.Button && spoken(node).isBlank()) {
            problems += "$shot: button without a name at $b"
          }
        }
        val layouts = mutableListOf<TextLayoutResult>()
        node.config.getOrNull(SemanticsActions.GetTextLayoutResult)?.action?.invoke(layouts)
        layouts.firstOrNull()?.let { layout ->
          val ellipsized = (0 until layout.lineCount).any { layout.isLineEllipsized(it) }
          val widest = (0 until layout.lineCount).maxOfOrNull { layout.getLineRight(it) - layout.getLineLeft(it) } ?: 0f
          val bottom = layout.getLineBottom(layout.lineCount - 1)
          val overflows = widest > layout.size.width + SLACK_PX || bottom > layout.size.height + SLACK_PX
          if (overflows && !ellipsized) problems += "$shot: clipped text: $label"
        }
      }
    }
  }

  private fun walk(node: SemanticsNode, visit: (SemanticsNode) -> Unit) {
    visit(node)
    node.children.forEach { walk(it, visit) }
  }

  private fun spoken(node: SemanticsNode): String {
    val own = node.config.getOrNull(SemanticsProperties.ContentDescription).orEmpty() +
      node.config.getOrNull(SemanticsProperties.Text).orEmpty().map { it.text }
    return (own + node.children.map { spoken(it) }).joinToString(" ").trim()
  }

  private fun describe(node: SemanticsNode): String = "\"" + spoken(node).take(40) + "\""

  private fun save(activity: Activity, shot: String) {
    val dir = System.getenv("AEGON_SHOTS_DIR")?.takeIf { it.isNotBlank() } ?: return
    val decor = activity.window.decorView
    val bitmap = Bitmap.createBitmap(decor.width, decor.height, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(bitmap)
    decor.draw(canvas)
    ShadowDialog.getLatestDialog()?.takeIf { it.isShowing }?.window?.decorView?.let { dialog ->
      canvas.save()
      canvas.translate((decor.width - dialog.width) / 2f, (decor.height - dialog.height) / 2f)
      dialog.draw(canvas)
      canvas.restore()
    }
    File(dir).mkdirs()
    FileOutputStream(File(dir, "$shot.png")).use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
  }

  private companion object {
    /** File formats and packing are internals; the app only talks about models and optimizing. */
    val BANNED = Regex("""gguf|\.aegon\b|\bpack(ing|ed|er|s)?\b|keep raw|huggingface""", RegexOption.IGNORE_CASE)
    const val MIN_TOUCH_DP = 48
    const val SLACK_PX = 2f
    const val STATUS_DP = 28
    const val NAV_DP = 24
    const val IME_DP = 300
  }
}
