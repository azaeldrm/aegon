package dev.aegon.chat.models

/**
 * Minimal pure-Kotlin RFC 8259 JSON parser and string escaper (zero dependencies, works identically
 * on JVM unit tests and Android without `org.json` stubs).
 */
internal sealed interface MiniJsonValue {
  data class Obj(val entries: Map<String, MiniJsonValue>) : MiniJsonValue
  data class Arr(val items: List<MiniJsonValue>) : MiniJsonValue
  data class Str(val value: String) : MiniJsonValue
  data class Num(val raw: String) : MiniJsonValue {
    fun toExactLongOrNull(): Long? {
      if (raw.contains('.') || raw.contains('e') || raw.contains('E')) return null
      return raw.toLongOrNull()
    }
  }
  data class Bool(val value: Boolean) : MiniJsonValue
  data object Null : MiniJsonValue
}

internal class MiniJsonException(message: String) : IllegalArgumentException(message)

internal object MiniJson {
  private const val MAX_DEPTH = 64

  fun parse(text: String): MiniJsonValue {
    val parser = Parser(text)
    val value = parser.parseValue(0)
    parser.skipWs()
    if (!parser.isEof()) {
      throw MiniJsonException("Trailing data at offset ${parser.pos}.")
    }
    return value
  }

  fun quoteString(value: String): String {
    val sb = StringBuilder(value.length + 2)
    sb.append('"')
    for (ch in value) {
      when (ch) {
        '"' -> sb.append("\\\"")
        '\\' -> sb.append("\\\\")
        '\b' -> sb.append("\\b")
        '\u000C' -> sb.append("\\f")
        '\n' -> sb.append("\\n")
        '\r' -> sb.append("\\r")
        '\t' -> sb.append("\\t")
        else -> {
          if (ch.code < 0x20) {
            sb.append(String.format("\\u%04x", ch.code))
          } else {
            sb.append(ch)
          }
        }
      }
    }
    sb.append('"')
    return sb.toString()
  }

  private class Parser(private val s: String) {
    var pos: Int = 0

    fun isEof(): Boolean = pos >= s.length

    fun skipWs() {
      while (pos < s.length) {
        when (s[pos]) {
          ' ', '\t', '\r', '\n' -> pos++
          else -> return
        }
      }
    }

    fun parseValue(depth: Int): MiniJsonValue {
      if (depth > MAX_DEPTH) throw MiniJsonException("JSON nesting too deep.")
      skipWs()
      if (isEof()) throw MiniJsonException("Unexpected end of JSON.")
      return when (s[pos]) {
        '{' -> parseObject(depth + 1)
        '[' -> parseArray(depth + 1)
        '"' -> MiniJsonValue.Str(parseString())
        't' -> {
          expectLiteral("true")
          MiniJsonValue.Bool(true)
        }
        'f' -> {
          expectLiteral("false")
          MiniJsonValue.Bool(false)
        }
        'n' -> {
          expectLiteral("null")
          MiniJsonValue.Null
        }
        '-', in '0'..'9' -> parseNumber()
        else -> throw MiniJsonException("Unexpected character '${s[pos]}' at offset $pos.")
      }
    }

    private fun parseObject(depth: Int): MiniJsonValue.Obj {
      pos++ // '{'
      skipWs()
      val map = LinkedHashMap<String, MiniJsonValue>()
      if (!isEof() && s[pos] == '}') {
        pos++
        return MiniJsonValue.Obj(map)
      }
      while (true) {
        skipWs()
        if (isEof() || s[pos] != '"') {
          throw MiniJsonException("Expected string key at offset $pos.")
        }
        val key = parseString()
        skipWs()
        if (isEof() || s[pos] != ':') {
          throw MiniJsonException("Expected ':' at offset $pos.")
        }
        pos++
        val value = parseValue(depth)
        map[key] = value
        skipWs()
        if (isEof()) throw MiniJsonException("Unterminated JSON object.")
        when (s[pos]) {
          ',' -> pos++
          '}' -> {
            pos++
            return MiniJsonValue.Obj(map)
          }
          else -> throw MiniJsonException("Expected ',' or '}' at offset $pos.")
        }
      }
    }

    private fun parseArray(depth: Int): MiniJsonValue.Arr {
      pos++ // '['
      skipWs()
      val list = ArrayList<MiniJsonValue>()
      if (!isEof() && s[pos] == ']') {
        pos++
        return MiniJsonValue.Arr(list)
      }
      while (true) {
        list.add(parseValue(depth))
        skipWs()
        if (isEof()) throw MiniJsonException("Unterminated JSON array.")
        when (s[pos]) {
          ',' -> pos++
          ']' -> {
            pos++
            return MiniJsonValue.Arr(list)
          }
          else -> throw MiniJsonException("Expected ',' or ']' at offset $pos.")
        }
      }
    }

    private fun parseString(): String {
      pos++ // '"'
      val sb = StringBuilder()
      while (pos < s.length) {
        val ch = s[pos++]
        when {
          ch == '"' -> return sb.toString()
          ch == '\\' -> {
            if (pos >= s.length) throw MiniJsonException("Unterminated escape in string.")
            when (val esc = s[pos++]) {
              '"' -> sb.append('"')
              '\\' -> sb.append('\\')
              '/' -> sb.append('/')
              'b' -> sb.append('\b')
              'f' -> sb.append('\u000C')
              'n' -> sb.append('\n')
              'r' -> sb.append('\r')
              't' -> sb.append('\t')
              'u' -> {
                if (pos + 4 > s.length) throw MiniJsonException("Incomplete \\u escape.")
                val hex = s.substring(pos, pos + 4)
                val code = hex.toIntOrNull(16)
                  ?: throw MiniJsonException("Invalid \\u escape: $hex.")
                sb.append(code.toChar())
                pos += 4
              }
              else -> throw MiniJsonException("Invalid escape '\\$esc'.")
            }
          }
          ch.code < 0x20 -> throw MiniJsonException("Unescaped control character in string.")
          else -> sb.append(ch)
        }
      }
      throw MiniJsonException("Unterminated string.")
    }

    private fun parseNumber(): MiniJsonValue.Num {
      val start = pos
      if (s[pos] == '-') pos++
      if (pos >= s.length) throw MiniJsonException("Malformed number at $start.")
      if (s[pos] == '0') {
        pos++
      } else if (s[pos] in '1'..'9') {
        while (pos < s.length && s[pos] in '0'..'9') pos++
      } else {
        throw MiniJsonException("Malformed number at $start.")
      }
      if (pos < s.length && s[pos] == '.') {
        pos++
        if (pos >= s.length || s[pos] !in '0'..'9') {
          throw MiniJsonException("Malformed fraction at $start.")
        }
        while (pos < s.length && s[pos] in '0'..'9') pos++
      }
      if (pos < s.length && (s[pos] == 'e' || s[pos] == 'E')) {
        pos++
        if (pos < s.length && (s[pos] == '+' || s[pos] == '-')) pos++
        if (pos >= s.length || s[pos] !in '0'..'9') {
          throw MiniJsonException("Malformed exponent at $start.")
        }
        while (pos < s.length && s[pos] in '0'..'9') pos++
      }
      return MiniJsonValue.Num(s.substring(start, pos))
    }

    private fun expectLiteral(lit: String) {
      if (!s.startsWith(lit, pos)) {
        throw MiniJsonException("Expected '$lit' at offset $pos.")
      }
      pos += lit.length
    }
  }
}
