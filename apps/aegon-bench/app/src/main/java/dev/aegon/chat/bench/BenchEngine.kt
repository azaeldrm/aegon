package dev.aegon.chat.bench

import android.content.Context
import android.util.Log
import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.AegonNative
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.DraftModelAttachment
import dev.aegon.chat.engine.DspAssets
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.Executors

interface BenchEngine {
  /**
   * Loads the model fresh, reads the prompt, writes the answer and frees everything again, noting the
   * times in [trace]. Returns false when [isStopped] ended it early. Throws when the processor cannot do it.
   */
  suspend fun test(
    modelPath: String,
    processor: BenchProcessor,
    trace: BenchTrace,
    isStopped: () -> Boolean,
  ): Boolean
}

/**
 * Runs tests on the real engine, on a thread of its own. It takes the steps `aegon_generate` takes (prompt,
 * then one token at a time) but never ends early, so every processor writes the same number of tokens.
 * Loading and reading are single native calls; a stop takes effect when the current one returns.
 * A model with a downloaded draft model is tested with it, as Chat runs it.
 */
class NativeBenchEngine(context: Context) : BenchEngine {
  private val appContext = context.applicationContext ?: context

  override suspend fun test(
    modelPath: String,
    processor: BenchProcessor,
    trace: BenchTrace,
    isStopped: () -> Boolean,
  ): Boolean {
    val thread = Executors.newSingleThreadExecutor { Thread(null, it, "aegon-bench", STACK_BYTES) }
    return thread.asCoroutineDispatcher().use { dispatcher ->
      withContext(dispatcher) { runTest(modelPath, processor, trace, isStopped) }
    }
  }

  private fun runTest(
    modelPath: String,
    processor: BenchProcessor,
    trace: BenchTrace,
    isStopped: () -> Boolean,
  ): Boolean {
    val modelFile = File(modelPath)
    if (!modelFile.isFile) throw FileNotFoundException("Model file not found")
    val backend = processor.backend
    val dspDir = if (DspAssets.isRequiredFor(backend)) DspAssets.extract(appContext) else null
    val hasDraftModel = DraftModelAttachment.resolveCompleteDir(modelFile, backend) != null
    val vkCachePath = AegonEngine.vkCachePath(appContext)

    var engine = 0L
    var model = 0L
    var session = 0L
    try {
      if (isStopped()) return false
      trace.onStart(System.nanoTime())
      engine = AegonNative.nativeCreateEngine(
        backend = backend.nativeCode,
        numThreads = 0,
        dspLibDir = dspDir?.absolutePath,
        vkCachePath = vkCachePath,
        maxContextLen = BenchPlan.CONTEXT_TOKENS,
        speculativeMode = AegonEngine.speculativeMode(hasDraftModel),
      )
      model = AegonNative.nativeLoadModel(engine, modelPath)
      val opened = openBenchSession(
        hasDraftModel = hasDraftModel,
        create = { speculative ->
          AegonNative.nativeCreateSession(
            modelPtr = model,
            maxContextLen = BenchPlan.CONTEXT_TOKENS,
            temperature = 0f, // Always the most likely token.
            topP = 1f,
            topK = 0,
            seed = BenchPlan.SEED,
            speculativeMode = AegonEngine.speculativeMode(speculative),
          )
        },
        attach = { DraftModelAttachment.attachIfAvailable(it, modelFile, speculative = true, backend = backend) },
        destroy = AegonNative::nativeDestroySession,
      )
      session = opened.handle
      trace.onLoaded(System.nanoTime())
      if (isStopped()) return false

      val prompt = BenchPrompt.tokens { AegonNative.nativeTokenize(model, it.toByteArray(), true) }
      trace.onPromptStart(System.nanoTime())
      AegonNative.nativePrefill(session, prompt)
      // Reading the prompt also picks the first token of the answer.
      trace.onToken(System.nanoTime())
      for (i in 1 until trace.outputTokens) {
        if (isStopped()) return false
        AegonNative.nativeDecodeStep(session)
        trace.onToken(System.nanoTime())
      }

      val stats = AegonNative.nativeGetStats(session)
      check(
        stats.prefillTokens == BenchPlan.PROMPT_TOKENS &&
          stats.decodeTokens == trace.outputTokens - 1 &&
          Backend.fromNativeCode(stats.activeBackend) == backend,
      ) { "The engine reports a different test: $stats" }
      Log.i(
        TAG,
        "${processor.id}: engine reports prompt ${stats.prefillMs} ms, answer ${stats.decodeMs} ms, " +
          "draft model ${if (opened.drafted) "on" else "off"}",
      )
      return true
    } finally {
      if (session != 0L) runCatching { AegonNative.nativeDestroySession(session) }
      if (model != 0L) runCatching { AegonNative.nativeFreeModel(model) }
      if (engine != 0L) runCatching { AegonNative.nativeDestroyEngine(engine) }
    }
  }

  private companion object {
    const val TAG = "AegonBench"
    const val STACK_BYTES = 8L * 1024L * 1024L
  }
}

internal class BenchSession(val handle: Long, val drafted: Boolean)

/**
 * Opens a session with the model's draft model, or a plain one when there is none or it cannot be used.
 * A draft model that fails gives way to a new session, because the first one would still guess ahead
 * from the text alone, and then one processor would be tested differently from the others.
 */
internal fun openBenchSession(
  hasDraftModel: Boolean,
  create: (speculative: Boolean) -> Long,
  attach: (Long) -> Boolean,
  destroy: (Long) -> Unit,
): BenchSession {
  if (hasDraftModel) {
    val session = create(true)
    if (attach(session)) return BenchSession(session, drafted = true)
    destroy(session)
  }
  return BenchSession(create(false), drafted = false)
}
