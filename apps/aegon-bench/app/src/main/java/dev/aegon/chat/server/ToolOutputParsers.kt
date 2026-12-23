package dev.aegon.chat.server

import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonException
import dev.aegon.chat.models.MiniJsonValue

internal enum class CallFormat {
  XML_TOOL_CALL,
  MINICPM_XML,
  GEMMA,
  HERMES_JSON,
}

internal enum class ReasoningStyle {
  THINK_TAG,
  GEMMA_CHANNEL,
}

/**
 * Streaming parser for model output across all supported tool-call and reasoning formats.
 * Holds back only bytes that can still complete a marker (or trailing whitespace before a possible
 * call when tools are enabled), never loses text on malformed/truncated calls, and never throws.
 */
internal class StreamingToolOutputParser(
  private val format: CallFormat,
  private val reasoningStyle: ReasoningStyle,
  tools: List<ApiTool>,
  choice: ApiToolChoice,
  initialPrefix: String = "",
) : ToolOutputParser {

  private enum class State {
    NORMAL,
    GEMMA_THOUGHT_NEWLINE,
    REASONING,
    IN_CALL,
    AFTER_OPTIONAL_TOOL_CALL_CLOSE,
  }

  private val toolsEnabled: Boolean = tools.isNotEmpty() && choice !is ApiToolChoice.None
  private val toolsByName: Map<String, ApiTool> = tools.associateBy { it.name }

  private val endTokens = listOf("<|im_end|>", "<turn|>", "<|tool_response>")
  private val reasoningOpen: String = when (reasoningStyle) {
    ReasoningStyle.THINK_TAG -> "<think>"
    ReasoningStyle.GEMMA_CHANNEL -> "<|channel>thought"
  }
  private val reasoningClose: String = when (reasoningStyle) {
    ReasoningStyle.THINK_TAG -> "</think>"
    ReasoningStyle.GEMMA_CHANNEL -> "<channel|>"
  }

  private val callOpeners: List<String> = if (!toolsEnabled) {
    emptyList()
  } else {
    when (format) {
      CallFormat.XML_TOOL_CALL -> listOf("<tool_call>", "<function=")
      CallFormat.MINICPM_XML -> listOf("<function")
      CallFormat.GEMMA -> listOf("<|tool_call>")
      CallFormat.HERMES_JSON -> listOf("<tool_call>")
    }
  }

  private val normalMarkers: List<String> = buildList {
    addAll(endTokens)
    add(reasoningOpen)
    add(reasoningClose)
    addAll(callOpeners)
  }

  private var state: State = State.NORMAL
  private val buf = StringBuilder()
  private val pendingWs = StringBuilder()
  private var afterCall = false

  // Reasoning buffering: holds leading whitespace until non-whitespace arrives so empty blocks emit nothing.
  private val reasoningLeadWs = StringBuilder()
  private var reasoningEmitted = false

  // Call buffering: stores the opening whitespace (to restore on fallback) and raw call bytes.
  private val callLeadingWs = StringBuilder()
  private val callBuf = StringBuilder()
  private var callOpenerLen = 0

  init {
    if (initialPrefix.isNotEmpty()) {
      feed(initialPrefix)
    }
  }

  override fun feed(text: String): List<ParsedPart> {
    if (text.isEmpty()) return emptyList()
    buf.append(text)
    val out = ArrayList<ParsedPart>()
    process(out, eof = false)
    return out
  }

  override fun finish(): List<ParsedPart> {
    val out = ArrayList<ParsedPart>()
    process(out, eof = true)
    return out
  }

  private fun process(out: MutableList<ParsedPart>, eof: Boolean) {
    var progress = true
    while (progress) {
      progress = when (state) {
        State.NORMAL -> processNormal(out, eof)
        State.GEMMA_THOUGHT_NEWLINE -> processGemmaThoughtNewline(eof)
        State.REASONING -> processReasoning(out, eof)
        State.IN_CALL -> processInCall(out, eof)
        State.AFTER_OPTIONAL_TOOL_CALL_CLOSE -> processAfterOptionalClose(out, eof)
      }
    }
  }

  private fun processNormal(out: MutableList<ParsedPart>, eof: Boolean): Boolean {
    if (buf.isEmpty()) {
      if (eof && pendingWs.isNotEmpty()) {
        if (!afterCall) {
          emitContent(out, pendingWs.toString())
        }
        pendingWs.setLength(0)
      }
      return false
    }

    val lt = buf.indexOf("<")
    if (lt < 0) {
      val chunk = buf.toString()
      buf.setLength(0)
      handleNormalPlainText(out, chunk, eof)
      return false
    }

    if (lt > 0) {
      val chunk = buf.substring(0, lt)
      buf.delete(0, lt)
      handleNormalPlainText(out, chunk, eof = false)
      return true
    }

    // buf starts with '<'
    val cur = buf.toString()

    // 1. Check exact end tokens
    for (endTok in endTokens) {
      if (cur.startsWith(endTok)) {
        buf.delete(0, endTok.length)
        if (afterCall) {
          pendingWs.setLength(0)
        } else if (pendingWs.isNotEmpty()) {
          emitContent(out, pendingWs.toString())
          pendingWs.setLength(0)
        }
        return true
      }
    }

    // A stray closer (the model reasoned without opening a block) is never content.
    if (cur.startsWith(reasoningClose)) {
      buf.delete(0, reasoningClose.length)
      return true
    }

    // 2. Check reasoning opener
    if (cur.startsWith(reasoningOpen)) {
      buf.delete(0, reasoningOpen.length)
      if (!afterCall && pendingWs.isNotEmpty()) {
        emitContent(out, pendingWs.toString())
      }
      pendingWs.setLength(0)
      afterCall = false
      reasoningLeadWs.setLength(0)
      reasoningEmitted = false
      state = if (reasoningStyle == ReasoningStyle.GEMMA_CHANNEL) {
        State.GEMMA_THOUGHT_NEWLINE
      } else {
        State.REASONING
      }
      return true
    }

    // 3. Check call openers (longest match doesn't matter since they don't prefix each other)
    for (opener in callOpeners) {
      if (cur.startsWith(opener)) {
        buf.delete(0, opener.length)
        callLeadingWs.setLength(0)
        callLeadingWs.append(pendingWs)
        pendingWs.setLength(0)
        callBuf.setLength(0)
        callBuf.append(opener)
        callOpenerLen = opener.length
        state = State.IN_CALL
        return true
      }
    }

    // 4. If not EOF and cur could still be a prefix of any active marker, wait for more input.
    if (!eof && normalMarkers.any { it.startsWith(cur) }) {
      return false
    }

    // 5. Not a marker: emit '<' as ordinary content.
    buf.deleteCharAt(0)
    handleNormalPlainText(out, "<", eof = false)
    return true
  }

  private fun handleNormalPlainText(out: MutableList<ParsedPart>, text: String, eof: Boolean) {
    if (text.isEmpty()) return
    if (!toolsEnabled && !afterCall) {
      emitContent(out, text)
      return
    }
    var lastNonWs = text.length - 1
    while (lastNonWs >= 0 && text[lastNonWs].isWhitespace()) {
      lastNonWs--
    }
    if (lastNonWs < 0) {
      // Pure whitespace chunk.
      pendingWs.append(text)
      if (eof && pendingWs.isNotEmpty()) {
        if (!afterCall) {
          emitContent(out, pendingWs.toString())
        }
        pendingWs.setLength(0)
      }
      return
    }

    val nonWsPrefix = text.substring(0, lastNonWs + 1)
    val trailingWs = text.substring(lastNonWs + 1)
    val combined = if (pendingWs.isNotEmpty()) {
      val prefix = pendingWs.toString()
      pendingWs.setLength(0)
      prefix + nonWsPrefix
    } else {
      nonWsPrefix
    }
    afterCall = false
    emitContent(out, combined)
    if (trailingWs.isNotEmpty()) {
      if (eof) {
        emitContent(out, trailingWs)
      } else {
        pendingWs.append(trailingWs)
      }
    }
  }

  private fun processGemmaThoughtNewline(eof: Boolean): Boolean {
    if (buf.isEmpty()) {
      if (eof) {
        state = State.REASONING
        return true
      }
      return false
    }
    if (buf[0] == '\n') {
      buf.deleteCharAt(0)
    } else if (buf[0] == '\r') {
      if (buf.length == 1 && !eof) return false
      if (buf.length >= 2 && buf[1] == '\n') {
        buf.delete(0, 2)
      } else {
        buf.deleteCharAt(0)
      }
    }
    state = State.REASONING
    return true
  }

  private fun processReasoning(out: MutableList<ParsedPart>, eof: Boolean): Boolean {
    if (buf.isEmpty()) {
      if (eof) {
        // Unclosed reasoning block at EOF stays reasoning (empty blocks produce nothing).
        reasoningLeadWs.setLength(0)
        reasoningEmitted = false
        state = State.NORMAL
      }
      return false
    }

    val stopMarkers = endTokens + reasoningClose
    val lt = buf.indexOf("<")
    if (lt < 0) {
      val chunk = buf.toString()
      buf.setLength(0)
      emitReasoningText(out, chunk)
      if (eof) {
        reasoningLeadWs.setLength(0)
        reasoningEmitted = false
        state = State.NORMAL
      }
      return false
    }

    if (lt > 0) {
      val chunk = buf.substring(0, lt)
      buf.delete(0, lt)
      emitReasoningText(out, chunk)
      return true
    }

    val cur = buf.toString()
    if (cur.startsWith(reasoningClose)) {
      buf.delete(0, reasoningClose.length)
      reasoningLeadWs.setLength(0)
      reasoningEmitted = false
      state = State.NORMAL
      return true
    }
    for (endTok in endTokens) {
      if (cur.startsWith(endTok)) {
        buf.delete(0, endTok.length)
        return true
      }
    }

    if (!eof && stopMarkers.any { it.startsWith(cur) }) {
      return false
    }

    buf.deleteCharAt(0)
    emitReasoningText(out, "<")
    return true
  }

  private fun emitReasoningText(out: MutableList<ParsedPart>, text: String) {
    if (text.isEmpty()) return
    if (reasoningEmitted) {
      emitReasoning(out, text)
      return
    }
    if (text.all { it.isWhitespace() }) {
      reasoningLeadWs.append(text)
      return
    }
    val combined = if (reasoningLeadWs.isNotEmpty()) {
      val lead = reasoningLeadWs.toString()
      reasoningLeadWs.setLength(0)
      lead + text
    } else {
      text
    }
    reasoningEmitted = true
    emitReasoning(out, combined)
  }

  private fun processAfterOptionalClose(out: MutableList<ParsedPart>, eof: Boolean): Boolean {
    // Consume optional whitespace + `</tool_call>` right after a completed XML/Hermes call.
    var wsEnd = 0
    while (wsEnd < buf.length && buf[wsEnd].isWhitespace()) wsEnd++
    if (wsEnd > 0) {
      pendingWs.append(buf.substring(0, wsEnd))
      buf.delete(0, wsEnd)
    }
    if (buf.isEmpty()) {
      if (eof) {
        pendingWs.setLength(0)
        state = State.NORMAL
      }
      return false
    }
    val cur = buf.toString()
    val closeTag = "</tool_call>"
    if (cur.startsWith(closeTag)) {
      buf.delete(0, closeTag.length)
      pendingWs.setLength(0)
      afterCall = true
      state = State.NORMAL
      return true
    }
    if (!eof && closeTag.startsWith(cur)) {
      return false
    }
    // Missing `</tool_call>`: return to NORMAL (preserving pendingWs for next token).
    state = State.NORMAL
    return true
  }

  private fun processInCall(out: MutableList<ParsedPart>, eof: Boolean): Boolean {
    if (buf.isNotEmpty()) {
      callBuf.append(buf)
      buf.setLength(0)
    }

    val result = when (format) {
      CallFormat.XML_TOOL_CALL -> parseXmlToolCall(callBuf.toString())
      CallFormat.MINICPM_XML -> parseMiniCpmCall(callBuf.toString())
      CallFormat.GEMMA -> parseGemmaCall(callBuf.toString())
      CallFormat.HERMES_JSON -> parseHermesCall(callBuf.toString())
    }

    return when (result) {
      is CallParseResult.Complete -> {
        val remainder = callBuf.substring(result.consumed)
        callBuf.setLength(0)
        callLeadingWs.setLength(0)
        pendingWs.setLength(0)
        out.add(ParsedPart.Call(result.name, result.arguments))
        afterCall = true
        if (remainder.isNotEmpty()) {
          buf.insert(0, remainder)
        }
        state = if (result.expectOptionalToolCallClose) {
          State.AFTER_OPTIONAL_TOOL_CALL_CLOSE
        } else {
          State.NORMAL
        }
        true
      }
      CallParseResult.Invalid -> {
        // Degrade opener to content and re-scan the rest in NORMAL so later valid calls still parse.
        val raw = callBuf.toString()
        val opener = raw.substring(0, callOpenerLen.coerceAtMost(raw.length))
        val rest = raw.substring(opener.length)
        val lead = callLeadingWs.toString()
        callBuf.setLength(0)
        callLeadingWs.setLength(0)
        afterCall = false
        emitContent(out, lead + opener)
        if (rest.isNotEmpty()) {
          buf.insert(0, rest)
        }
        state = State.NORMAL
        true
      }
      CallParseResult.Incomplete -> {
        if (eof) {
          val raw = stripEndTokens(callBuf.toString())
          val lead = callLeadingWs.toString()
          callBuf.setLength(0)
          callLeadingWs.setLength(0)
          afterCall = false
          emitContent(out, lead + raw)
          state = State.NORMAL
          return false
        }
        false
      }
    }
  }

  private sealed interface CallParseResult {
    data class Complete(
      val name: String,
      val arguments: MiniJsonValue.Obj,
      val consumed: Int,
      val expectOptionalToolCallClose: Boolean,
    ) : CallParseResult

    data object Incomplete : CallParseResult
    data object Invalid : CallParseResult
  }

  // -------------------------------------------------------------------------
  // Format 1: XML_TOOL_CALL (<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>)
  // -------------------------------------------------------------------------

  private fun parseXmlToolCall(s: String): CallParseResult {
    var pos = 0
    if (s.startsWith("<tool_call>")) {
      pos = "<tool_call>".length
      pos = skipWs(s, pos)
      if (pos >= s.length) return CallParseResult.Incomplete
    }

    val fnPrefix = "<function="
    if (!s.startsWith(fnPrefix, pos)) {
      return if (fnPrefix.startsWith(s.substring(pos))) {
        CallParseResult.Incomplete
      } else {
        CallParseResult.Invalid
      }
    }
    pos += fnPrefix.length
    val nameEnd = s.indexOf('>', pos)
    if (nameEnd < 0) {
      val partialName = s.substring(pos)
      if ('<' in partialName || '\n' in partialName || '\r' in partialName) {
        return CallParseResult.Invalid
      }
      return CallParseResult.Incomplete
    }
    val fnName = s.substring(pos, nameEnd).trim()
    if (fnName.isEmpty() || '<' in fnName || '\n' in fnName || '\r' in fnName) {
      return CallParseResult.Invalid
    }
    pos = nameEnd + 1

    val tool = toolsByName[fnName]
    val args = LinkedHashMap<String, MiniJsonValue>()
    val paramPrefix = "<parameter="
    val paramClose = "</parameter>"
    val fnClose = "</function>"

    while (true) {
      pos = skipWs(s, pos)
      if (pos >= s.length) return CallParseResult.Incomplete

      if (s.startsWith(fnClose, pos)) {
        pos += fnClose.length
        return CallParseResult.Complete(
          name = fnName,
          arguments = MiniJsonValue.Obj(args),
          consumed = pos,
          expectOptionalToolCallClose = true,
        )
      }

      if (s.startsWith(paramPrefix, pos)) {
        pos += paramPrefix.length
        val keyEnd = s.indexOf('>', pos)
        if (keyEnd < 0) {
          val partialKey = s.substring(pos)
          if ('<' in partialKey || '\n' in partialKey || '\r' in partialKey) {
            return CallParseResult.Invalid
          }
          return CallParseResult.Incomplete
        }
        val paramName = s.substring(pos, keyEnd).trim()
        if (paramName.isEmpty() || '<' in paramName || '\n' in paramName || '\r' in paramName) {
          return CallParseResult.Invalid
        }
        pos = keyEnd + 1
        val closeIdx = s.indexOf(paramClose, pos)
        if (closeIdx < 0) return CallParseResult.Incomplete
        val rawValue = stripOneBoundaryNewline(s.substring(pos, closeIdx))
        args[paramName] = convertXmlValue(tool, paramName, rawValue)
        pos = closeIdx + paramClose.length
        continue
      }

      val rem = s.substring(pos)
      if (fnClose.startsWith(rem) || paramPrefix.startsWith(rem)) {
        return CallParseResult.Incomplete
      }
      return CallParseResult.Invalid
    }
  }

  // -------------------------------------------------------------------------
  // Format 2: MINICPM_XML (<function name="..."><param name="...">...</param></function>)
  // -------------------------------------------------------------------------

  private fun parseMiniCpmCall(s: String): CallParseResult {
    if (!s.startsWith("<function")) return CallParseResult.Invalid
    var pos = "<function".length
    if (pos >= s.length) return CallParseResult.Incomplete
    if (!s[pos].isWhitespace()) return CallParseResult.Invalid
    pos = skipWs(s, pos)
    if (pos >= s.length) return CallParseResult.Incomplete

    val fnNameRes = parseXmlNameAttr(s, pos)
    if (fnNameRes is AttrResult.Incomplete) return CallParseResult.Incomplete
    if (fnNameRes is AttrResult.Invalid) return CallParseResult.Invalid
    fnNameRes as AttrResult.Parsed
    val fnName = fnNameRes.value
    if (fnName.isEmpty()) return CallParseResult.Invalid
    pos = skipWs(s, fnNameRes.nextPos)
    if (pos >= s.length) return CallParseResult.Incomplete
    if (s[pos] != '>') return CallParseResult.Invalid
    pos++

    val tool = toolsByName[fnName]
    val args = LinkedHashMap<String, MiniJsonValue>()
    val fnClose = "</function>"
    val paramOpen = "<param"
    val paramClose = "</param>"
    val cdataOpen = "<![CDATA["
    val cdataClose = "]]>"

    while (true) {
      pos = skipWs(s, pos)
      if (pos >= s.length) return CallParseResult.Incomplete

      if (s.startsWith(fnClose, pos)) {
        pos += fnClose.length
        return CallParseResult.Complete(
          name = fnName,
          arguments = MiniJsonValue.Obj(args),
          consumed = pos,
          expectOptionalToolCallClose = false,
        )
      }

      if (s.startsWith(paramOpen, pos)) {
        pos += paramOpen.length
        if (pos >= s.length) return CallParseResult.Incomplete
        if (!s[pos].isWhitespace()) return CallParseResult.Invalid
        pos = skipWs(s, pos)
        if (pos >= s.length) return CallParseResult.Incomplete

        val paramNameRes = parseXmlNameAttr(s, pos)
        if (paramNameRes is AttrResult.Incomplete) return CallParseResult.Incomplete
        if (paramNameRes is AttrResult.Invalid) return CallParseResult.Invalid
        paramNameRes as AttrResult.Parsed
        val paramName = paramNameRes.value
        if (paramName.isEmpty()) return CallParseResult.Invalid
        pos = skipWs(s, paramNameRes.nextPos)
        if (pos >= s.length) return CallParseResult.Incomplete
        if (s[pos] != '>') return CallParseResult.Invalid
        pos++

        if (pos >= s.length) return CallParseResult.Incomplete
        val rawValue: String
        if (s.startsWith(cdataOpen, pos)) {
          val cdataStart = pos + cdataOpen.length
          val cdataEnd = s.indexOf(cdataClose, cdataStart)
          if (cdataEnd < 0) return CallParseResult.Incomplete
          rawValue = s.substring(cdataStart, cdataEnd)
          pos = skipWs(s, cdataEnd + cdataClose.length)
          if (pos >= s.length) return CallParseResult.Incomplete
          if (!s.startsWith(paramClose, pos)) {
            return if (paramClose.startsWith(s.substring(pos))) {
              CallParseResult.Incomplete
            } else {
              CallParseResult.Invalid
            }
          }
          pos += paramClose.length
        } else if (cdataOpen.startsWith(s.substring(pos))) {
          return CallParseResult.Incomplete
        } else {
          val closeIdx = s.indexOf(paramClose, pos)
          if (closeIdx < 0) return CallParseResult.Incomplete
          rawValue = s.substring(pos, closeIdx)
          pos = closeIdx + paramClose.length
        }

        args[paramName] = convertXmlValue(tool, paramName, rawValue)
        continue
      }

      val rem = s.substring(pos)
      if (fnClose.startsWith(rem) || paramOpen.startsWith(rem)) {
        return CallParseResult.Incomplete
      }
      return CallParseResult.Invalid
    }
  }

  private sealed interface AttrResult {
    data class Parsed(val value: String, val nextPos: Int) : AttrResult
    data object Incomplete : AttrResult
    data object Invalid : AttrResult
  }

  private fun parseXmlNameAttr(s: String, startPos: Int): AttrResult {
    var pos = startPos
    val attrName = "name"
    if (!s.startsWith(attrName, pos)) {
      return if (attrName.startsWith(s.substring(pos))) AttrResult.Incomplete else AttrResult.Invalid
    }
    pos = skipWs(s, pos + attrName.length)
    if (pos >= s.length) return AttrResult.Incomplete
    if (s[pos] != '=') return AttrResult.Invalid
    pos = skipWs(s, pos + 1)
    if (pos >= s.length) return AttrResult.Incomplete
    val quote = s[pos]
    if (quote != '"' && quote != '\'') return AttrResult.Invalid
    pos++
    val endQuote = s.indexOf(quote, pos)
    if (endQuote < 0) {
      val partial = s.substring(pos)
      if ('<' in partial || '>' in partial || '\n' in partial || '\r' in partial) {
        return AttrResult.Invalid
      }
      return AttrResult.Incomplete
    }
    val value = s.substring(pos, endQuote)
    if ('<' in value || '>' in value || '\n' in value || '\r' in value) {
      return AttrResult.Invalid
    }
    return AttrResult.Parsed(value, endQuote + 1)
  }

  // -------------------------------------------------------------------------
  // Format 3: GEMMA (<|tool_call>call:NAME{k:v}<tool_call|>)
  // -------------------------------------------------------------------------

  private fun parseGemmaCall(s: String): CallParseResult {
    val open = "<|tool_call>"
    if (!s.startsWith(open)) return CallParseResult.Invalid
    var pos = skipWs(s, open.length)
    if (pos >= s.length) return CallParseResult.Incomplete

    val callPrefix = "call:"
    if (!s.startsWith(callPrefix, pos)) {
      return if (callPrefix.startsWith(s.substring(pos))) {
        CallParseResult.Incomplete
      } else {
        CallParseResult.Invalid
      }
    }
    pos += callPrefix.length

    val braceIdx = s.indexOf('{', pos)
    if (braceIdx < 0) {
      val partialName = s.substring(pos)
      if (partialName.any { it.isWhitespace() || it == '<' || it == '>' || it == '}' }) {
        return CallParseResult.Invalid
      }
      return CallParseResult.Incomplete
    }
    val fnName = s.substring(pos, braceIdx).trim()
    if (fnName.isEmpty() || fnName.any { it.isWhitespace() || it == '<' || it == '>' || it == '}' }) {
      return CallParseResult.Invalid
    }

    val parser = GemmaValueParser(s, braceIdx)
    val obj = when (val res = parser.parseObject(0)) {
      GemmaValResult.Incomplete -> return CallParseResult.Incomplete
      GemmaValResult.Invalid -> return CallParseResult.Invalid
      is GemmaValResult.Parsed -> res.value as MiniJsonValue.Obj
    }

    pos = skipWs(s, parser.pos)
    if (pos >= s.length) return CallParseResult.Incomplete
    val closeTag = "<tool_call|>"
    if (s.startsWith(closeTag, pos)) {
      return CallParseResult.Complete(
        name = fnName,
        arguments = obj,
        consumed = pos + closeTag.length,
        expectOptionalToolCallClose = false,
      )
    }
    return if (closeTag.startsWith(s.substring(pos))) {
      CallParseResult.Incomplete
    } else {
      CallParseResult.Invalid
    }
  }

  private sealed interface GemmaValResult {
    data class Parsed(val value: MiniJsonValue) : GemmaValResult
    data object Incomplete : GemmaValResult
    data object Invalid : GemmaValResult
  }

  private class GemmaValueParser(private val s: String, var pos: Int) {
    private val strDelim = "<|\"|>"
    private val maxDepth = 64

    fun parseObject(depth: Int): GemmaValResult {
      if (depth > maxDepth) return GemmaValResult.Invalid
      if (pos >= s.length) return GemmaValResult.Incomplete
      if (s[pos] != '{') return GemmaValResult.Invalid
      pos++
      skipWs()
      if (pos >= s.length) return GemmaValResult.Incomplete
      val map = LinkedHashMap<String, MiniJsonValue>()
      if (s[pos] == '}') {
        pos++
        return GemmaValResult.Parsed(MiniJsonValue.Obj(map))
      }
      while (true) {
        skipWs()
        if (pos >= s.length) return GemmaValResult.Incomplete
        val key = when (val kRes = parseKey()) {
          GemmaValResult.Incomplete -> return GemmaValResult.Incomplete
          GemmaValResult.Invalid -> return GemmaValResult.Invalid
          is GemmaValResult.Parsed -> (kRes.value as MiniJsonValue.Str).value
        }
        skipWs()
        if (pos >= s.length) return GemmaValResult.Incomplete
        if (s[pos] != ':') return GemmaValResult.Invalid
        pos++
        skipWs()
        val valRes = parseValue(depth + 1)
        if (valRes !is GemmaValResult.Parsed) return valRes
        map[key] = valRes.value
        skipWs()
        if (pos >= s.length) return GemmaValResult.Incomplete
        when (s[pos]) {
          ',' -> pos++
          '}' -> {
            pos++
            return GemmaValResult.Parsed(MiniJsonValue.Obj(map))
          }
          else -> return GemmaValResult.Invalid
        }
      }
    }

    private fun parseKey(): GemmaValResult {
      if (s.startsWith(strDelim, pos)) return parseString()
      if (strDelim.startsWith(s.substring(pos))) return GemmaValResult.Incomplete
      val start = pos
      while (pos < s.length) {
        val ch = s[pos]
        if (ch == ':') break
        if (ch == '{' || ch == '}' || ch == '[' || ch == ']' || ch == ',' || ch == '<' || ch == '\n' || ch == '\r') {
          return GemmaValResult.Invalid
        }
        pos++
      }
      if (pos >= s.length) return GemmaValResult.Incomplete
      val key = s.substring(start, pos).trim()
      if (key.isEmpty()) return GemmaValResult.Invalid
      return GemmaValResult.Parsed(MiniJsonValue.Str(key))
    }

    private fun parseValue(depth: Int): GemmaValResult {
      if (depth > maxDepth) return GemmaValResult.Invalid
      skipWs()
      if (pos >= s.length) return GemmaValResult.Incomplete
      val ch = s[pos]
      return when {
        ch == '{' -> parseObject(depth)
        ch == '[' -> parseArray(depth)
        ch == '<' -> parseString()
        ch == 't' -> parseKeyword("true", MiniJsonValue.Bool(true))
        ch == 'f' -> parseKeyword("false", MiniJsonValue.Bool(false))
        ch == 'n' -> parseKeyword("null", MiniJsonValue.Null)
        ch == '-' || ch in '0'..'9' -> parseNumber()
        else -> GemmaValResult.Invalid
      }
    }

    private fun parseArray(depth: Int): GemmaValResult {
      if (depth > maxDepth) return GemmaValResult.Invalid
      pos++ // '['
      skipWs()
      if (pos >= s.length) return GemmaValResult.Incomplete
      val items = ArrayList<MiniJsonValue>()
      if (s[pos] == ']') {
        pos++
        return GemmaValResult.Parsed(MiniJsonValue.Arr(items))
      }
      while (true) {
        val elem = parseValue(depth + 1)
        if (elem !is GemmaValResult.Parsed) return elem
        items.add(elem.value)
        skipWs()
        if (pos >= s.length) return GemmaValResult.Incomplete
        when (s[pos]) {
          ',' -> pos++
          ']' -> {
            pos++
            return GemmaValResult.Parsed(MiniJsonValue.Arr(items))
          }
          else -> return GemmaValResult.Invalid
        }
      }
    }

    private fun parseString(): GemmaValResult {
      if (!s.startsWith(strDelim, pos)) {
        return if (strDelim.startsWith(s.substring(pos))) {
          GemmaValResult.Incomplete
        } else {
          GemmaValResult.Invalid
        }
      }
      val start = pos + strDelim.length
      val end = s.indexOf(strDelim, start)
      if (end < 0) return GemmaValResult.Incomplete
      pos = end + strDelim.length
      return GemmaValResult.Parsed(MiniJsonValue.Str(s.substring(start, end)))
    }

    private fun parseKeyword(word: String, value: MiniJsonValue): GemmaValResult {
      if (!s.startsWith(word, pos)) {
        return if (word.startsWith(s.substring(pos))) {
          GemmaValResult.Incomplete
        } else {
          GemmaValResult.Invalid
        }
      }
      val after = pos + word.length
      if (after >= s.length) return GemmaValResult.Incomplete
      val next = s[after]
      if (!isValueDelimiter(next)) return GemmaValResult.Invalid
      pos = after
      return GemmaValResult.Parsed(value)
    }

    private fun parseNumber(): GemmaValResult {
      val start = pos
      if (s[pos] == '-') pos++
      if (pos >= s.length) return GemmaValResult.Incomplete
      if (s[pos] == '0') {
        pos++
      } else if (s[pos] in '1'..'9') {
        while (pos < s.length && s[pos] in '0'..'9') pos++
      } else {
        return GemmaValResult.Invalid
      }
      if (pos < s.length && s[pos] == '.') {
        pos++
        if (pos >= s.length) return GemmaValResult.Incomplete
        if (s[pos] !in '0'..'9') return GemmaValResult.Invalid
        while (pos < s.length && s[pos] in '0'..'9') pos++
      }
      if (pos < s.length && (s[pos] == 'e' || s[pos] == 'E')) {
        pos++
        if (pos >= s.length) return GemmaValResult.Incomplete
        if (s[pos] == '+' || s[pos] == '-') pos++
        if (pos >= s.length) return GemmaValResult.Incomplete
        if (s[pos] !in '0'..'9') return GemmaValResult.Invalid
        while (pos < s.length && s[pos] in '0'..'9') pos++
      }
      if (pos >= s.length) return GemmaValResult.Incomplete
      if (!isValueDelimiter(s[pos])) return GemmaValResult.Invalid
      return GemmaValResult.Parsed(MiniJsonValue.Num(s.substring(start, pos)))
    }

    private fun isValueDelimiter(ch: Char): Boolean =
      ch == ',' || ch == '}' || ch == ']' || ch.isWhitespace()

    private fun skipWs() {
      while (pos < s.length && s[pos].isWhitespace()) pos++
    }
  }

  // -------------------------------------------------------------------------
  // Format 4: HERMES_JSON (<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>)
  // -------------------------------------------------------------------------

  private fun parseHermesCall(s: String): CallParseResult {
    val open = "<tool_call>"
    if (!s.startsWith(open)) return CallParseResult.Invalid
    val start = skipWs(s, open.length)
    if (start >= s.length) return CallParseResult.Incomplete
    if (s[start] != '{') return CallParseResult.Invalid

    var depth = 0
    var inStr = false
    var escaped = false
    var endObj = -1
    var i = start
    while (i < s.length) {
      val ch = s[i]
      if (inStr) {
        if (escaped) {
          escaped = false
        } else if (ch == '\\') {
          escaped = true
        } else if (ch == '"') {
          inStr = false
        } else if (ch.code < 0x20) {
          return CallParseResult.Invalid
        }
      } else {
        when (ch) {
          '"' -> inStr = true
          '{' -> {
            depth++
            if (depth > 64) return CallParseResult.Invalid
          }
          '}' -> {
            depth--
            if (depth == 0) {
              endObj = i + 1
              break
            }
          }
        }
      }
      i++
    }
    if (endObj < 0) return CallParseResult.Incomplete

    val parsed = try {
      MiniJson.parse(s.substring(start, endObj))
    } catch (_: MiniJsonException) {
      return CallParseResult.Invalid
    }
    if (parsed !is MiniJsonValue.Obj) return CallParseResult.Invalid
    val nameVal = parsed.entries["name"] as? MiniJsonValue.Str ?: return CallParseResult.Invalid
    if (nameVal.value.isEmpty()) return CallParseResult.Invalid

    val rawArgs = parsed.entries["arguments"]
    val argsObj: MiniJsonValue.Obj = when (rawArgs) {
      null, MiniJsonValue.Null -> MiniJsonValue.Obj(emptyMap())
      is MiniJsonValue.Obj -> rawArgs
      is MiniJsonValue.Str -> {
        val inner = try {
          MiniJson.parse(rawArgs.value)
        } catch (_: MiniJsonException) {
          return CallParseResult.Invalid
        }
        inner as? MiniJsonValue.Obj ?: return CallParseResult.Invalid
      }
      else -> return CallParseResult.Invalid
    }

    return CallParseResult.Complete(
      name = nameVal.value,
      arguments = argsObj,
      consumed = endObj,
      expectOptionalToolCallClose = true,
    )
  }

  // -------------------------------------------------------------------------
  // Schema-guided XML value conversion and helpers
  // -------------------------------------------------------------------------

  private fun convertXmlValue(tool: ApiTool?, paramName: String, rawText: String): MiniJsonValue {
    val props = tool?.parameters?.entries?.get("properties") as? MiniJsonValue.Obj
    val propSchema = props?.entries?.get(paramName) as? MiniJsonValue.Obj
    val schemaType = propSchema?.entries?.get("type")

    if (schemaType is MiniJsonValue.Str) {
      return when (schemaType.value.lowercase()) {
        "string" -> MiniJsonValue.Str(rawText)
        "integer" -> parseJsonOrNull(rawText)
          ?.takeIf { it is MiniJsonValue.Num && it.toExactLongOrNull() != null }
          ?: MiniJsonValue.Str(rawText)
        "number" -> parseJsonOrNull(rawText)
          ?.takeIf { it is MiniJsonValue.Num }
          ?: MiniJsonValue.Str(rawText)
        "boolean" -> parseBooleanCaseInsensitive(rawText) ?: MiniJsonValue.Str(rawText)
        "object" -> parseJsonOrNull(rawText)
          ?.takeIf { it is MiniJsonValue.Obj }
          ?: MiniJsonValue.Str(rawText)
        "array" -> parseJsonOrNull(rawText)
          ?.takeIf { it is MiniJsonValue.Arr }
          ?: MiniJsonValue.Str(rawText)
        "null" -> parseNullCaseInsensitive(rawText) ?: MiniJsonValue.Str(rawText)
        else -> parseNonStringJsonOrText(rawText)
      }
    }

    // Union type (`type: [...]`) or missing type: parse as JSON (plus exact Python True/False/None)
    // if non-string, else keep as text.
    return parseNonStringJsonOrText(rawText)
  }

  private fun parseBooleanCaseInsensitive(rawText: String): MiniJsonValue.Bool? =
    when (rawText.trim().lowercase()) {
      "true" -> MiniJsonValue.Bool(true)
      "false" -> MiniJsonValue.Bool(false)
      else -> null
    }

  private fun parseNullCaseInsensitive(rawText: String): MiniJsonValue.Null? =
    when (rawText.trim().lowercase()) {
      "null", "none" -> MiniJsonValue.Null
      else -> null
    }

  private fun parseNonStringJsonOrText(rawText: String): MiniJsonValue {
    when (rawText.trim()) {
      "True" -> return MiniJsonValue.Bool(true)
      "False" -> return MiniJsonValue.Bool(false)
      "None" -> return MiniJsonValue.Null
    }
    val parsed = parseJsonOrNull(rawText)
    return if (parsed != null && parsed !is MiniJsonValue.Str) {
      parsed
    } else {
      MiniJsonValue.Str(rawText)
    }
  }

  private fun parseJsonOrNull(text: String): MiniJsonValue? {
    val trimmed = text.trim()
    if (trimmed.isEmpty()) return null
    return try {
      MiniJson.parse(trimmed)
    } catch (_: MiniJsonException) {
      null
    }
  }

  private fun stripOneBoundaryNewline(s: String): String {
    var start = 0
    var end = s.length
    if (start < end && s[start] == '\r' && start + 1 < end && s[start + 1] == '\n') {
      start += 2
    } else if (start < end && s[start] == '\n') {
      start += 1
    }
    if (end > start && s[end - 1] == '\n') {
      end -= 1
      if (end > start && s[end - 1] == '\r') {
        end -= 1
      }
    }
    return s.substring(start, end)
  }

  private fun stripEndTokens(text: String): String {
    var out = text
    for (tok in endTokens) {
      if (tok in out) out = out.replace(tok, "")
    }
    return out
  }

  private fun skipWs(s: String, start: Int): Int {
    var i = start
    while (i < s.length && s[i].isWhitespace()) i++
    return i
  }

  private fun emitContent(out: MutableList<ParsedPart>, text: String) {
    if (text.isEmpty()) return
    val last = out.lastOrNull()
    if (last is ParsedPart.Content) {
      out[out.lastIndex] = ParsedPart.Content(last.text + text)
    } else {
      out.add(ParsedPart.Content(text))
    }
  }

  private fun emitReasoning(out: MutableList<ParsedPart>, text: String) {
    if (text.isEmpty()) return
    val last = out.lastOrNull()
    if (last is ParsedPart.Reasoning) {
      out[out.lastIndex] = ParsedPart.Reasoning(last.text + text)
    } else {
      out.add(ParsedPart.Reasoning(text))
    }
  }
}
