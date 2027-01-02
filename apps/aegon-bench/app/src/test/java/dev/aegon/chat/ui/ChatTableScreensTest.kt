package dev.aegon.chat.ui

import android.app.Application
import androidx.compose.runtime.Composable
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.chat.ChatRole
import dev.aegon.chat.chat.ChatUiMessage
import dev.aegon.chat.chat.TurnStats
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.settings.AppSettings
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class ChatTableScreensTest {
  @get:Rule
  val rule = createEmptyComposeRule()

  private val harness = ScreenHarness(rule)
  private val ready = ChatEngineStatus.Ready("m", Backend.HEXAGON, loadMs = 420)
  private val stats = TurnStats(
    backendLabel = Backend.HEXAGON.badgeLabel,
    ttftMs = 230.0,
    prefillTokensPerSec = 612.4,
    decodeTokensPerSec = 24.1,
    promptTokens = 48,
    outputTokens = 212,
    contextTokens = 260,
  )

  private val hasHorizontalScroll = SemanticsMatcher.keyIsDefined(SemanticsProperties.HorizontalScrollAxisRange)

  @Composable
  private fun Chat(
    messages: List<ChatUiMessage>,
    status: ChatEngineStatus = ready,
    model: InstalledModel? = SampleData.gemma,
  ) = AppShell(tab = AppTab.CHAT, onTabChange = {}) {
    ChatScreen(
      messages = messages,
      engineStatus = status,
      activeModel = model,
      settings = AppSettings(),
      engineState = EngineState(),
      onSend = {},
      onStop = {},
      onNewChat = {},
      onRegenerate = {},
      onOpenModels = {},
      onOpenBackends = {},
      onOpenContext = {},
      noModelContent = { modifier -> FirstRunPane(SampleData.device, {}, {}, modifier) },
    )
  }

  private fun conversation(
    question: String,
    answer: String,
    isStreaming: Boolean = false,
  ): List<ChatUiMessage> = listOf(
    ChatUiMessage(1, ChatRole.USER, question),
    ChatUiMessage(
      id = 2,
      role = ChatRole.ASSISTANT,
      content = answer,
      isStreaming = isStreaming,
      stats = if (isStreaming) null else stats,
    ),
  )

  @Test
  fun fittedTablesNeverScrollAcrossAllLooks() {
    val cases = listOf(
      "chat-table-2col" to conversation(
        question = "Pros and cons of running an LLM on my phone?",
        answer = """
          Here are the main trade-offs:

          | Pros | Cons |
          |---|---|
          | Works offline, even in airplane mode | Smaller models know less |
          | Prompts never leave the device | Long answers warm up the phone |
          | No per-token cost | Uses several GB of storage |
          | No sign-up or rate limits | Battery drains faster while generating |

          For short, private tasks the phone is usually enough.
        """.trimIndent(),
      ),
      "chat-table-3col" to conversation(
        question = "Compare TCP and UDP in a compact table",
        answer = """
          | Feature | TCP | UDP |
          |---|---|---|
          | **Connection** | Connection-oriented (3-way handshake) | Connectionless |
          | **Reliability** | Guaranteed, ordered delivery | Best effort, packets may be lost |
          | **Speed** | Slower, more overhead | Faster, minimal overhead |
          | **Header size** | 20–60 bytes | 8 bytes |
          | **Flow control** | Yes, sliding window | No |
          | **Use cases** | Web, email, file transfer | Video streaming, DNS, gaming |

          Use **TCP** when every byte matters, and **UDP** when speed matters more than a lost packet.
        """.trimIndent(),
      ),
      "chat-table-4col" to conversation(
        question = "Which local model should I pick? Use a table",
        answer = """
          These all run on a recent phone:

          | Model | Size | Speed | Best for |
          |---|---:|---:|---|
          | Gemma 4 E2B | 2.6 GB | 24 tok/s | Everyday questions and quick rewrites |
          | Qwen3.5-4B | 2.9 GB | 15 tok/s | Coding help, longer reasoning |
          | LFM3-1.7B | 1.1 GB | 38 tok/s | Short replies on older phones |
          | Granite 4.2 3B | 2.1 GB | 19 tok/s | Summaries and data extraction |

          Start with the 2B model and move up if answers feel thin.
        """.trimIndent(),
      ),
      "chat-table-tokens" to conversation(
        question = "Which release files do I need?",
        answer = """
          | File | Use it for | Where |
          |---|---|---|
          | `aegon-android-v0.3.1-maven.zip` | Adding the library to an Android app | `https://example.com/releases/v0.3.1` |
          | `libaegon_dsp_skel.so` | Hexagon support, already inside the AAR | `assets/dsp/` |
          | `aegon.h` | Calling the engine from C or C++ | `include/` |
        """.trimIndent(),
      ),
    )

    for ((name, messages) in cases) {
      for (look in Look.ALL) {
        harness.shoot(
          name = name,
          look = look,
          content = { Chat(messages) },
          extraCheck = {
            val scrollers = rule.onAllNodes(hasHorizontalScroll, useUnmergedTree = true).fetchSemanticsNodes()
            assertTrue(
              "$name-${look.tag} unexpectedly has horizontal scroll node(s): ${scrollers.size}",
              scrollers.isEmpty(),
            )
          },
        )
      }
    }
    harness.assertClean()
  }

  @Test
  fun wideAndStreamingTablesRenderCleanlyAndSixColScrollsWhenNarrowOrLarge() {
    val sixMessages = conversation(
      question = "Show the full benchmark as a table",
      answer = """
        Full results:

        | Model | Backend | Prefill | Decode | Load time | Peak memory |
        |---|---|---:|---:|---:|---:|
        | Gemma 4 E2B | Hexagon | 812 tok/s | 24.1 tok/s | 1.8 s | 2,910 MiB |
        | Qwen3.5-4B | Hexagon | 430 tok/s | 15.3 tok/s | 2.4 s | 3,320 MiB |
        | Granite 4.2 8B | Vulkan | 96 tok/s | 6.2 tok/s | 5.1 s | 5,480 MiB |

        Gemma 4 E2B is the quickest of the three.
      """.trimIndent(),
    )
    for (look in Look.ALL) {
      val shouldScroll = look == Look.NARROW || look == Look.LARGE_TEXT || look == Look.NARROW_LARGE
      harness.shoot(
        name = "chat-table-6col",
        look = look,
        content = { Chat(sixMessages) },
        extraCheck = {
          val scrollers = rule.onAllNodes(hasHorizontalScroll, useUnmergedTree = true).fetchSemanticsNodes()
          if (shouldScroll) {
            assertTrue(
              "chat-table-6col-${look.tag} should have a horizontal scroll node",
              scrollers.isNotEmpty(),
            )
            val hasScrollRange = scrollers.any {
              it.config[SemanticsProperties.HorizontalScrollAxisRange].maxValue() > 0f
            }
            assertTrue(
              "chat-table-6col-${look.tag} should be horizontally scrollable (maxValue > 0)",
              hasScrollRange,
            )
          } else {
            assertTrue(
              "chat-table-6col-${look.tag} should fit without horizontal scroll, got ${scrollers.size}",
              scrollers.isEmpty(),
            )
          }
        },
      )
    }

    val streamingMessages = conversation(
      question = "Compare TCP and UDP in a compact table",
      answer = """
        | Feature | TCP | UDP |
        |---|---|---|
        | **Connection** | Connection-oriented (3-way handshake) | Connectionless |
        | **Reliability** | Guaranteed, ordered delivery | Best effort, packets may be lost |
        | **Speed** | Slower, more over
      """.trimIndent(),
      isStreaming = true,
    )
    harness.each("chat-table-streaming", Look.ALL) {
      Chat(streamingMessages, ChatEngineStatus.Generating("m", Backend.HEXAGON, 22, 19.0))
    }

    val edgeMessages = conversation(
      question = "Show edge cases",
      answer = """
        | Note |
        |---|
        | Single column table fills the full text column. |

        > | Key | Value |
        > |---|---|
        > | Short | row |
        > | Missing |
      """.trimIndent(),
    )
    harness.each("chat-table-edges", Look.ALL) { Chat(edgeMessages) }
    harness.assertClean()
  }
}
