package dev.aegon.chat.ui

import android.app.Application
import android.provider.Settings
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.test.core.app.ApplicationProvider
import dev.aegon.chat.ModelManagerUiState
import dev.aegon.chat.bench.BenchEntry
import dev.aegon.chat.bench.BenchFakes
import dev.aegon.chat.bench.BenchMeasurement
import dev.aegon.chat.bench.BenchModel
import dev.aegon.chat.bench.BenchProcessor
import dev.aegon.chat.bench.BenchResult
import dev.aegon.chat.bench.BenchRun
import dev.aegon.chat.bench.BenchState
import dev.aegon.chat.bench.BenchStep
import dev.aegon.chat.bench.BenchText
import dev.aegon.chat.bench.BenchTrace
import dev.aegon.chat.bench.LiveBench
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.ui.components.SheetShape
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonTheme
import dev.aegon.chat.ui.theme.BackendInk
import dev.aegon.chat.ui.theme.ink
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.time.LocalDateTime
import java.time.ZoneOffset

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class BenchScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)

  @Before
  fun use24Hours() {
    val resolver = ApplicationProvider.getApplicationContext<Application>().contentResolver
    Settings.System.putString(resolver, Settings.System.TIME_12_24, "24")
  }

  private val looks = listOf(
    Look("dark-412", widthDp = 412, heightDp = 915),
    Look("light-412", dark = false, widthDp = 412, heightDp = 915),
    Look("dark-360", widthDp = 360, heightDp = 800),
    Look("light-360", dark = false, widthDp = 360, heightDp = 800),
    Look("dark-360-font200", widthDp = 360, heightDp = 800, fontScale = 2f),
    Look("light-360-font200-tall", dark = false, widthDp = 360, heightDp = 2400, fontScale = 2f),
  )

  private val second = 1_000_000_000L
  private val start = 100 * second
  private val today = ms("2026-03-02T21:04:00")

  private val hexagon = BenchFakes.measurement(0.91, 2.31, 19.07, 2.31)
  private val vulkan = BenchFakes.measurement(1.36, 2.18, 15.42, 2.64, wave = 9)
  private val cpu = BenchFakes.measurement(0.62, 9.84, 6.31, 2.12, wave = 4)

  private fun ms(text: String) = LocalDateTime.parse(text).toInstant(ZoneOffset.UTC).toEpochMilli()
  private fun done(m: BenchMeasurement) = BenchResult.Done(m)

  private val full = BenchFakes.run(
    today, true,
    BenchProcessor.HEXAGON to done(hexagon),
    BenchProcessor.VULKAN to done(vulkan),
  )
  private val withCpu = full.copy(id = today - 1, entries = full.entries + BenchEntry(BenchProcessor.CPU, done(cpu)))
  private val older = full.copy(id = 5, startedAtMs = ms("2026-03-01T18:30:00"), modelName = "qwen3.5-2b")
  private val partial = BenchFakes.run(
    today - 2, false,
    BenchProcessor.HEXAGON to done(hexagon),
    BenchProcessor.VULKAN to BenchResult.Failed("Not enough memory for this model", "Vulkan allocation failed"),
    BenchProcessor.CPU to BenchResult.NotRun,
  )

  private fun waiting(vararg finished: Pair<BenchProcessor, BenchResult>) = finished.fold(
    full.copy(complete = false, entries = full.entries.map { BenchEntry(it.processor) }),
  ) { run, (p, r) -> run.with(p, r) }

  private fun live(run: BenchRun, processor: BenchProcessor, m: BenchMeasurement, tokens: Int) = LiveBench(
    run = run,
    processor = processor,
    step = BenchStep.Testing(BenchFakes.trace(start, m, tokens).apply { peakMemoryBytes = 1_840_000_000L }),
    batteryTempC = 32.4,
  )

  private fun actions(
    onRun: (BenchModel, Set<BenchProcessor>) -> Unit = { _, _ -> },
    onStop: () -> Unit = {},
    onSkip: () -> Unit = {},
    onFreshRunShown: () -> Unit = {},
    onOpenModels: () -> Unit = {},
  ) = BenchActions(onRun, onStop, onSkip, {}, onFreshRunShown, onOpenModels)

  @Composable
  private fun Bench(
    state: BenchState,
    now: Long = start,
    models: ModelManagerUiState = SampleData.models,
    chat: ChatEngineStatus = ChatEngineStatus.Idle,
    actions: BenchActions = actions(),
  ) = AppShell(tab = AppTab.BENCH, onTabChange = {}) {
    BenchScreen(
      state, models, chat, SampleData.device, actions,
      clockNs = { now },
      wallMs = { today + 60_000 },
      zone = ZoneOffset.UTC,
    )
  }

  private fun shoot(name: String, content: @Composable () -> Unit) {
    harness.each(name, looks, content)
    harness.assertClean()
  }

  private fun running(live: LiveBench) = BenchState(live = live)

  @Test fun newTest() = shoot("bench-set") { Bench(BenchState()) }

  @Test fun noModels() = shoot("bench-empty") { Bench(BenchState(), models = SampleData.noModels) }

  @Test fun stoppedInTheBackground() =
    shoot("bench-notice") { Bench(BenchState(notice = BenchText.BACKGROUND_STOP)) }

  @Test fun loading() = shoot("bench-load") {
    Bench(running(live(waiting(), BenchProcessor.HEXAGON, hexagon, 0).let {
      it.copy(step = BenchStep.Testing(BenchTrace().apply { onStart(start) }))
    }), now = start + second / 2)
  }

  @Test fun reading() = shoot("bench-wait") {
    Bench(running(live(waiting(), BenchProcessor.HEXAGON, hexagon, 0)), now = start + 1_642_000_000L)
  }

  @Test fun firstToken() = shoot("bench-hold") {
    Bench(running(live(waiting(), BenchProcessor.HEXAGON, hexagon, 2)), now = start + 2_400_000_000L)
  }

  @Test fun writing() = shoot("bench-live") {
    Bench(running(live(waiting(), BenchProcessor.HEXAGON, hexagon, 74)), now = start + 7 * second)
  }

  @Test fun cooling() = shoot("bench-cool") {
    val run = waiting(BenchProcessor.HEXAGON to done(hexagon))
    Bench(running(LiveBench(run, BenchProcessor.VULKAN, BenchStep.CoolingDown(start), 33.1)), now = start + 7 * second)
  }

  @Test fun lastProcessor() = shoot("bench-race") {
    val run = waiting(BenchProcessor.HEXAGON to done(hexagon))
    Bench(running(live(run, BenchProcessor.VULKAN, vulkan, 90)), now = start + 9 * second)
  }

  @Test fun stopping() = shoot("bench-stopping") {
    val run = waiting(BenchProcessor.HEXAGON to BenchResult.Failed("Could not load this model"))
    Bench(running(live(run, BenchProcessor.VULKAN, vulkan, 0).copy(stopping = true)), now = start + 2 * second)
  }

  @Test fun results() = shoot("bench-res") { Bench(BenchState(runs = listOf(full), freshRunId = full.id)) }

  @Test fun resultsWithCpu() = shoot("bench-res-cpu") { Bench(BenchState(runs = listOf(withCpu), freshRunId = withCpu.id)) }

  @Test fun incompleteResults() = shoot("bench-res-part") { Bench(BenchState(runs = listOf(partial), freshRunId = partial.id)) }

  @Composable
  private fun Sheet(content: @Composable () -> Unit) =
    Box(Modifier.fillMaxSize().background(Aegon.colors.bg), contentAlignment = Alignment.BottomCenter) {
      Box(Modifier.background(Aegon.colors.surface, SheetShape)) { content() }
    }

  @Test fun detail() = shoot("bench-det") {
    Sheet { BenchDetailSheet(full, full.entries[1], "Galaxy S24 Ultra · 12 GB", "Today 21:04") {} }
  }

  @Test fun detailOfAFailure() = shoot("bench-det-fail") {
    Sheet { BenchDetailSheet(partial, partial.entries[1], "Galaxy S24 Ultra · 12 GB", "Today 21:04", null) }
  }

  @Test fun pastRuns() = shoot("bench-past") {
    Sheet { PastRunsSheet(listOf(full, partial, older), full.id, { if (it == older) "Yesterday 18:30" else "Today 21:04" }) {} }
  }

  @Test fun dialogs() {
    BenchBlocker.entries.forEach { blocker ->
      harness.each("bench-busy-${blocker.name.lowercase()}", looks.take(2) + looks[4]) { BlockerDialog(blocker, {}, {}, {}) }
    }
    harness.each("bench-chat-asks", looks.take(2) + looks[4]) {
      BenchRunningDialog(LiveBench(waiting(), BenchProcessor.HEXAGON), {}, {})
    }
    harness.assertClean()
  }

  @Test
  fun oneModelAndAtLeastOneProcessorAreChosen() {
    var ran: Pair<String, Set<BenchProcessor>>? = null
    harness.interact({ Bench(BenchState(), actions = actions(onRun = { m, p -> ran = m.id to p })) }) {
      rule.onNodeWithText("CPU").assertIsOff()
      rule.onNodeWithText("qwen3.5-2b").performClick()
      listOf("HEXAGON", "VULKAN").forEach { rule.onNodeWithText(it).assertIsOn().performClick() }
      rule.onNodeWithText("Run benchmark").assertIsNotEnabled()
      rule.onNodeWithText("Choose at least one processor.").assertIsDisplayed()
      rule.onNodeWithText("CPU").performClick()
      rule.onNodeWithText("Run benchmark").assertIsEnabled().performClick()
      rule.runOnIdle { assertEquals(SampleData.qwen.id to setOf(BenchProcessor.CPU), ran) }
    }
  }

  @Test
  fun withoutModelsTheButtonOpensModels() {
    var opened = 0
    harness.interact({ Bench(BenchState(), models = SampleData.noModels, actions = actions(onOpenModels = { opened++ })) }) {
      rule.onNodeWithText("Open Models").performClick()
      rule.runOnIdle { assertEquals(1, opened) }
    }
  }

  @Test
  fun aBusyChatIsAskedAboutFirst() {
    var runs = 0
    val busy = ChatEngineStatus.Generating("m", Backend.HEXAGON)
    harness.interact({ Bench(BenchState(), chat = busy, actions = actions(onRun = { _, _ -> runs++ })) }) {
      rule.onNodeWithText("Run benchmark").performClick()
      rule.onNodeWithText("Chat is busy").assertIsDisplayed()
      rule.runOnIdle { assertEquals(0, runs) }
      rule.onNodeWithText("Stop and run").performClick()
      rule.runOnIdle { assertEquals(1, runs) }
    }
  }

  @Test
  fun aFinishedRunOpensItsResultsAndABarOpensTheDetails() {
    var state by mutableStateOf(BenchState(runs = listOf(older)))
    var again: Set<BenchProcessor>? = null
    harness.interact({
      Bench(
        state,
        actions = actions(onRun = { _, p -> again = p }, onFreshRunShown = { state = state.copy(freshRunId = null) }),
      )
    }) {
      rule.onNodeWithText("Run benchmark").assertIsDisplayed()
      state = BenchState(runs = listOf(full, older), freshRunId = full.id)
      rule.onNodeWithText("Today 21:04 · q4").assertIsDisplayed()
      rule.onNodeWithContentDescription("Vulkan, decode: 15.42 tokens per second").performScrollTo().performClick()
      rule.onNodeWithText("Copy numbers").assertIsDisplayed()
      rule.onNodeWithText("Run again").performClick()
      rule.runOnIdle { assertEquals(setOf(BenchProcessor.VULKAN), again) }
    }
  }

  @Test
  fun aPastRunCanBeOpened() {
    harness.interact({ Bench(BenchState(runs = listOf(full, older))) }) {
      rule.onNodeWithText("Results").performClick()
      rule.onNodeWithText("Past runs").performClick()
      rule.onNodeWithText("Yesterday 18:30 · 2 processors").performClick()
      rule.onNodeWithText("Yesterday 18:30 · q4").assertIsDisplayed()
    }
  }

  @Test
  fun chartsAreReadAsWordsAndTheRunningClockIsNot() {
    harness.interact({
      Bench(running(live(waiting(), BenchProcessor.HEXAGON, hexagon, 0)), now = start + 1_642_000_000L)
    }) {
      rule.onNodeWithContentDescription("Hexagon, prefill").assertExists()
      rule.onNodeWithContentDescription("Hexagon: being tested").assertExists()
      rule.onNodeWithContentDescription("Vulkan: waiting for its turn").assertExists()
      rule.onAllNodes(hasContentDescription("1.642", substring = true)).fetchSemanticsNodes().let { assertEquals(0, it.size) }
    }
  }

  @Test
  fun processorsHaveTheColoursOfTheWebsite() {
    var seen = emptyMap<BenchProcessor, BackendInk>()
    var autoInk: BackendInk? = null
    var lineColor = Color.Unspecified

    @Composable fun Look(dark: Boolean) = AegonTheme(darkTheme = dark) {
      seen = BenchProcessor.entries.associateWith { it.ink }
      autoInk = Backend.AUTO.ink
      lineColor = Aegon.colors.line
    }
    var dark by mutableStateOf(true)
    harness.interact({ Look(dark) }) {
      rule.runOnIdle {
        assertEquals(BackendInk(Color(0xFFF4D438), Color(0xFFF4D438), null), seen[BenchProcessor.HEXAGON])
        assertEquals(BackendInk(Color(0xFFF2F1EB), Color(0xFFF2F1EB), null), seen[BenchProcessor.VULKAN])
        assertEquals(BackendInk(Color(0xFF85888B), Color(0xFF85888B), null), seen[BenchProcessor.CPU])
        assertEquals(BackendInk(lineColor, lineColor, null), autoInk)
        assertNull(seen[BenchProcessor.HEXAGON]?.edge)
        dark = false
      }
      rule.runOnIdle {
        assertEquals(BackendInk(Color(0xFF8A7200), Color(0xFFF4D438), Color(0xFF8A7200)), seen[BenchProcessor.HEXAGON])
        assertEquals(BackendInk(Color(0xFF101113), Color(0xFF101113), null), seen[BenchProcessor.VULKAN])
        assertEquals(BackendInk(Color(0xFF85867F), Color(0xFF85867F), null), seen[BenchProcessor.CPU])
        assertEquals(BackendInk(lineColor, lineColor, null), autoInk)
      }
    }
  }

  @Test
  fun prefillIsLeftOfDecode() {
    fun left(matcher: SemanticsMatcher) = rule.onNode(matcher).fetchSemanticsNode().boundsInRoot
    fun inOrder(prefill: SemanticsMatcher, decode: SemanticsMatcher, sameRow: Boolean = true) {
      val (a, b) = left(prefill) to left(decode)
      assertTrue("$a $b", a.left < b.left && (!sameRow || a.top == b.top))
    }
    harness.interact({ Bench(BenchState(runs = listOf(full), freshRunId = full.id)) }) {
      inOrder(
        hasContentDescription("Vulkan, prefill:", substring = true),
        hasContentDescription("Vulkan, decode:", substring = true),
      )
    }
    harness.interact({ Bench(running(live(waiting(), BenchProcessor.VULKAN, vulkan, 74)), now = start + 7 * second) }) {
      inOrder(
        hasContentDescription("Prefill ", substring = true),
        hasContentDescription("Vulkan, decode"),
        sameRow = false,
      )
    }
    harness.interact({ Sheet { BenchDetailSheet(full, full.entries[1], "", "") {} } }) {
      inOrder(hasText("Prefill"), hasText("Decode"))
    }
  }

  @Test
  fun stopAndSkipReachTheRun() {
    var stops = 0
    var skips = 0
    val live = LiveBench(waiting(), BenchProcessor.VULKAN, BenchStep.CoolingDown(start), 33.1)
    harness.interact({ Bench(running(live), actions = actions(onStop = { stops++ }, onSkip = { skips++ })) }) {
      rule.onNodeWithText("Skip cooling").performClick()
      rule.onNodeWithText("Stop").performClick()
      rule.runOnIdle { assertEquals(1 to 1, stops to skips) }
    }
  }

  @Test
  fun aMessageThatHasToWaitStaysInTheInput() {
    var sent = 0
    var free by mutableStateOf(false)
    harness.interact({
      ChatScreen(
        messages = emptyList(),
        engineStatus = ChatEngineStatus.Idle,
        activeModel = SampleData.gemma,
        settings = AppSettings(),
        onSend = { sent++ },
        onStop = {},
        onNewChat = {},
        onRegenerate = {},
        onOpenModels = {},
        onOpenBackends = {},
        canSendNow = { free },
      )
    }) {
      rule.onNodeWithTag("chat_input").performTextInput("hello there")
      rule.onNodeWithContentDescription("Send").performClick()
      rule.onNodeWithText("hello there").assertIsDisplayed()
      rule.runOnIdle { assertEquals(0, sent) }
      free = true
      rule.onNodeWithContentDescription("Send").performClick()
      rule.runOnIdle { assertEquals(1, sent) }
    }
  }

  @Test
  fun theModelUnderTestCannotBeDeleted() {
    val state = SampleData.models.copy(benchModelId = SampleData.gemma.id)
    assertEquals(listOf(true, false), listOf(SampleData.gemma, SampleData.qwen).map { state.isInUse(it.id) })
  }

  @Test
  fun vulkanOnlyModelDisablesHexagonInBench() {
    val granite8b = SampleData.model(
      family = "Granite 4.2 8B",
      fileName = "granite-4.2-8b-q4.aegon",
      size = 4_948_584_448L,
      quant = "q4",
    ).copy(vulkanOnly = true)
    val state = SampleData.noModels.copy(installed = listOf(granite8b), activeModel = granite8b)
    var ran: Set<BenchProcessor>? = null
    harness.interact({ Bench(BenchState(), models = state, actions = actions(onRun = { _, p -> ran = p })) }) {
      rule.onNodeWithText("HEXAGON").assertIsNotEnabled()
      rule.onNodeWithText("VULKAN").assertIsEnabled().assertIsOn()
      rule.onNodeWithText("Run benchmark").assertIsEnabled().performClick()
      rule.runOnIdle { assertEquals(setOf(BenchProcessor.VULKAN), ran) }
    }
  }
}
