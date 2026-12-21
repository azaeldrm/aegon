package dev.aegon.chat.server

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.MiniJsonValue
import java.math.BigDecimal

internal data class KvLoadConfig(
  val modelPath: String,
  val requestedBackend: Backend,
  val contextLen: Int,
  val speculative: Boolean,
)

internal data class KvSampling(
  val temperature: Float,
  val topP: Float,
  val topK: Int,
  val seed: Long,
)

internal enum class KvMissReason {
  EMPTY,
  GATE_USED_BY_OTHER,
  ENGINE_NOT_LOADED,
  LOAD_CONFIG_CHANGED,
  TEMPLATE_CHANGED,
  TOOL_CHOICE_NONE_CHANGED,
  TOOLS_CHANGED,
  SAMPLING_CHANGED,
  PREFIX_MISMATCH,
  ANSWER_MISMATCH,
  NO_NEW_MESSAGES,
  NEW_SYSTEM_MESSAGE,
}

internal sealed interface KvDecision {
  data class Reuse(
    val answer: ApiMessage,
    val added: List<ApiMessage>,
    val cachedTokens: Int,
  ) : KvDecision

  data class Reset(val reason: KvMissReason) : KvDecision
}

/**
 * Tracks what sits in the engine's KV cache after a naturally finished server turn and decides
 * whether the next request can continue incrementally or must reset and re-prefill.
 */
internal class KvPrefix {
  private data class Snapshot(
    val loadConfig: KvLoadConfig,
    val templateFamily: ChatTemplateFamily,
    val tools: List<ApiTool>,
    val toolChoiceNone: Boolean,
    val sampling: KvSampling,
    val messages: List<ApiMessage>,
    val answer: ApiMessage,
    val cachedTokens: Int,
    var gateUseCount: Long,
  )

  private var saved: Snapshot? = null

  fun clear() {
    saved = null
  }

  /** Keeps [saved] valid when a server request acquired the gate but failed before touching the engine. */
  fun advanceGateUseCount(currentUseCount: Long) {
    val snap = saved ?: return
    if (currentUseCount == snap.gateUseCount + 1L) {
      snap.gateUseCount = currentUseCount
    }
  }

  fun record(
    loadConfig: KvLoadConfig,
    templateFamily: ChatTemplateFamily,
    tools: List<ApiTool>,
    toolChoiceNone: Boolean,
    sampling: KvSampling,
    messages: List<ApiMessage>,
    answer: ApiMessage,
    cachedTokens: Int,
    gateUseCount: Long,
  ) {
    saved = Snapshot(
      loadConfig = loadConfig,
      templateFamily = templateFamily,
      tools = tools.toList(),
      toolChoiceNone = toolChoiceNone,
      sampling = sampling,
      messages = messages.toList(),
      answer = answer,
      cachedTokens = cachedTokens,
      gateUseCount = gateUseCount,
    )
  }

  fun decide(
    engineLoaded: Boolean,
    gateUseCount: Long,
    loadConfig: KvLoadConfig,
    templateFamily: ChatTemplateFamily,
    tools: List<ApiTool>,
    toolChoice: ApiToolChoice,
    sampling: KvSampling,
    messages: List<ApiMessage>,
  ): KvDecision {
    val snap = saved ?: return KvDecision.Reset(KvMissReason.EMPTY)
    if (!engineLoaded) return KvDecision.Reset(KvMissReason.ENGINE_NOT_LOADED)
    if (gateUseCount != snap.gateUseCount + 1L) return KvDecision.Reset(KvMissReason.GATE_USED_BY_OTHER)
    if (snap.loadConfig != loadConfig) return KvDecision.Reset(KvMissReason.LOAD_CONFIG_CHANGED)
    if (snap.templateFamily != templateFamily) return KvDecision.Reset(KvMissReason.TEMPLATE_CHANGED)
    val choiceNone = toolChoice is ApiToolChoice.None
    if (snap.toolChoiceNone != choiceNone) return KvDecision.Reset(KvMissReason.TOOL_CHOICE_NONE_CHANGED)
    if (!toolsEqual(snap.tools, tools)) return KvDecision.Reset(KvMissReason.TOOLS_CHANGED)
    if (snap.sampling != sampling) return KvDecision.Reset(KvMissReason.SAMPLING_CHANGED)

    val priorCount = snap.messages.size
    if (messages.size < priorCount) return KvDecision.Reset(KvMissReason.PREFIX_MISMATCH)
    for (i in 0 until priorCount) {
      if (!messagesEqual(snap.messages[i], messages[i])) {
        return KvDecision.Reset(KvMissReason.PREFIX_MISMATCH)
      }
    }
    if (messages.size == priorCount) return KvDecision.Reset(KvMissReason.ANSWER_MISMATCH)

    val echoedAnswer = messages[priorCount]
    if (!messagesEqual(snap.answer, echoedAnswer)) {
      return KvDecision.Reset(KvMissReason.ANSWER_MISMATCH)
    }

    if (messages.size == priorCount + 1) {
      return KvDecision.Reset(KvMissReason.NO_NEW_MESSAGES)
    }

    val added = messages.subList(priorCount + 1, messages.size)
    // A full prompt moves every system message to the start, which a warm cache cannot do any more.
    if (added.any { it.role == ApiRole.SYSTEM }) return KvDecision.Reset(KvMissReason.NEW_SYSTEM_MESSAGE)

    return KvDecision.Reuse(
      answer = echoedAnswer,
      added = added,
      cachedTokens = snap.cachedTokens,
    )
  }

  companion object {
    internal fun messagesEqual(a: ApiMessage, b: ApiMessage): Boolean {
      if (a.role != b.role) return false
      if (a.content.trim() != b.content.trim()) return false
      if (a.name != b.name) return false
      if (a.toolCalls.size != b.toolCalls.size) return false
      for (i in a.toolCalls.indices) {
        val ca = a.toolCalls[i]
        val cb = b.toolCalls[i]
        if (ca.name != cb.name) return false
        if (!jsonEquals(ca.arguments, cb.arguments)) return false
      }
      return true
    }

    internal fun toolsEqual(a: List<ApiTool>, b: List<ApiTool>): Boolean {
      if (a.size != b.size) return false
      for (i in a.indices) {
        val ta = a[i]
        val tb = b[i]
        if (ta.name != tb.name) return false
        if (ta.description != tb.description) return false
        if (!jsonEquals(ta.parameters, tb.parameters)) return false
        if (!jsonEquals(ta.raw, tb.raw)) return false
      }
      return true
    }

    internal fun jsonEquals(a: MiniJsonValue?, b: MiniJsonValue?): Boolean {
      if (a === b) return true
      if (a == null || b == null) return false
      return when {
        a is MiniJsonValue.Obj && b is MiniJsonValue.Obj -> {
          if (a.entries.size != b.entries.size) return false
          a.entries.all { (k, v) -> b.entries.containsKey(k) && jsonEquals(v, b.entries[k]) }
        }
        a is MiniJsonValue.Arr && b is MiniJsonValue.Arr -> {
          if (a.items.size != b.items.size) return false
          a.items.indices.all { i -> jsonEquals(a.items[i], b.items[i]) }
        }
        a is MiniJsonValue.Str && b is MiniJsonValue.Str -> a.value == b.value
        a is MiniJsonValue.Bool && b is MiniJsonValue.Bool -> a.value == b.value
        a is MiniJsonValue.Null && b is MiniJsonValue.Null -> true
        a is MiniJsonValue.Num && b is MiniJsonValue.Num -> numbersEqual(a.raw, b.raw)
        else -> false
      }
    }

    private fun numbersEqual(a: String, b: String): Boolean {
      if (a == b) return true
      return try {
        BigDecimal(a).compareTo(BigDecimal(b)) == 0
      } catch (_: NumberFormatException) {
        false
      }
    }
  }
}
