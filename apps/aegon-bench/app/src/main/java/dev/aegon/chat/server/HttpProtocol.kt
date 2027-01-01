package dev.aegon.chat.server

import dev.aegon.chat.settings.LocalServerAccess
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.security.MessageDigest

internal data class HttpLimits(
  val maxConnections: Int = 8,
  val maxHeaderBytes: Int = 16 * 1024,
  val maxBodyBytes: Int = 8 * 1024 * 1024,
  val readTimeoutMs: Int = 30_000,
  val writeStallMs: Int = 30_000,
  val maxSseConnections: Int = 4,
  val sseKeepAliveMs: Long = 15_000L,
)

internal sealed interface BodyFraming {
  data object None : BodyFraming
  data class FixedLength(val length: Int) : BodyFraming
  data object Chunked : BodyFraming
}

internal data class HttpRequestHead(
  val method: String,
  val rawTarget: String,
  val path: String,
  val version: String,
  val headers: Map<String, List<String>>,
  val framing: BodyFraming,
  val expectContinue: Boolean,
) {
  fun firstHeader(name: String): String? = headers[name.lowercase()]?.firstOrNull()
  fun headerValues(name: String): List<String> = headers[name.lowercase()].orEmpty()
}

internal data class HttpRequest(
  val head: HttpRequestHead,
  val body: ByteArray,
)

internal object HttpProtocol {
  private const val MAX_CHUNK_LINE_BYTES = 4096

  fun readRequestHead(input: InputStream, limits: HttpLimits = HttpLimits()): HttpRequestHead? {
    val counter = ByteCounter(limits.maxHeaderBytes)
    val requestLine = readCrlfLine(
      input = input,
      counter = counter,
      allowInitialEof = true,
      limitStatus = 431,
      limitCode = "request_header_fields_too_large",
      limitMessage = "Request headers exceed ${limits.maxHeaderBytes} bytes.",
    ) ?: return null

    if (requestLine.isEmpty()) {
      throw badRequest("Empty HTTP request line.")
    }

    val parts = requestLine.split(' ')
    if (parts.size != 3) {
      throw badRequest("Malformed HTTP request line.")
    }
    val method = parts[0]
    val rawTarget = parts[1]
    val version = parts[2]

    if (!isValidToken(method)) {
      throw badRequest("Invalid HTTP method.")
    }
    if (rawTarget.isEmpty() || !rawTarget.startsWith('/') || hasControlOrWhitespace(rawTarget)) {
      throw badRequest("Invalid HTTP request target.")
    }
    if (version != "HTTP/1.1" && version != "HTTP/1.0") {
      throw badRequest("Unsupported HTTP version.")
    }

    val qIdx = rawTarget.indexOf('?')
    val path = if (qIdx >= 0) rawTarget.substring(0, qIdx) else rawTarget

    val headers = LinkedHashMap<String, MutableList<String>>()
    while (true) {
      val line = readCrlfLine(
        input = input,
        counter = counter,
        allowInitialEof = false,
        limitStatus = 431,
        limitCode = "request_header_fields_too_large",
        limitMessage = "Request headers exceed ${limits.maxHeaderBytes} bytes.",
      ) ?: throw badRequest("Unexpected end of HTTP headers.")

      if (line.isEmpty()) break

      val colon = line.indexOf(':')
      if (colon <= 0) {
        throw badRequest("Malformed HTTP header.")
      }
      val rawName = line.substring(0, colon)
      if (!isValidToken(rawName)) {
        throw badRequest("Invalid HTTP header name.")
      }
      val rawValue = trimOws(line.substring(colon + 1))
      if (hasInvalidHeaderValueChar(rawValue)) {
        throw badRequest("Invalid HTTP header value.")
      }
      val lowerName = rawName.lowercase()
      headers.getOrPut(lowerName) { ArrayList(2) }.add(rawValue)
    }

    val framing = parseFraming(headers, limits.maxBodyBytes)
    val expectContinue = parseExpect(headers, version)

    return HttpRequestHead(
      method = method,
      rawTarget = rawTarget,
      path = path,
      version = version,
      headers = headers,
      framing = framing,
      expectContinue = expectContinue,
    )
  }

  fun readRequestBody(
    head: HttpRequestHead,
    input: InputStream,
    output: OutputStream? = null,
    limits: HttpLimits = HttpLimits(),
  ): ByteArray {
    if (head.expectContinue && output != null) {
      output.write("HTTP/1.1 100 Continue\r\n\r\n".toByteArray(Charsets.US_ASCII))
      output.flush()
    }
    return when (val framing = head.framing) {
      BodyFraming.None -> ByteArray(0)
      is BodyFraming.FixedLength -> readFixedBody(input, framing.length)
      BodyFraming.Chunked -> readChunkedBody(input, limits)
    }
  }

  fun readRequest(
    input: InputStream,
    output: OutputStream? = null,
    limits: HttpLimits = HttpLimits(),
  ): HttpRequest? {
    val head = readRequestHead(input, limits) ?: return null
    val body = readRequestBody(head, input, output, limits)
    return HttpRequest(head, body)
  }

  fun validateHostAndOrigin(
    head: HttpRequestHead,
    access: LocalServerAccess = LocalServerAccess.LOOPBACK,
  ) {
    val hosts = head.headerValues("host")
    if (hosts.isEmpty()) {
      throw forbidden("Missing Host header.")
    }
    for (host in hosts) {
      if (!isAllowedHostPort(host, access)) {
        throw forbidden("Invalid Host header.")
      }
    }
    if (hosts.size > 1) {
      throw badRequest("Multiple Host headers are not allowed.")
    }

    val origins = head.headerValues("origin")
    for (origin in origins) {
      if (!isLoopbackOrigin(origin)) {
        throw forbidden("Origin not allowed.")
      }
    }
  }

  fun validateAuthorization(
    head: HttpRequestHead,
    isLoopbackPeer: Boolean,
    expectedToken: String,
  ) {
    if (isLoopbackPeer) return
    if (expectedToken.isEmpty()) {
      throw unauthorized()
    }
    val headers = head.headerValues("authorization")
    if (headers.size != 1) {
      throw unauthorized()
    }
    val raw = headers[0]
    val space = raw.indexOf(' ')
    if (space <= 0) {
      throw unauthorized()
    }
    val scheme = raw.substring(0, space)
    if (!scheme.equals("Bearer", ignoreCase = true)) {
      throw unauthorized()
    }
    val presented = raw.substring(space + 1).trimStart(' ')
    if (presented.isEmpty()) {
      throw unauthorized()
    }
    for (ch in presented) {
      if (ch.code <= 0x20 || ch.code >= 0x7F) {
        throw unauthorized()
      }
    }
    val ok = MessageDigest.isEqual(
      presented.toByteArray(Charsets.UTF_8),
      expectedToken.toByteArray(Charsets.UTF_8),
    )
    if (!ok) {
      throw unauthorized()
    }
  }

  fun percentDecode(encoded: String): String? {
    val out = ByteArrayOutputStream(encoded.length)
    var i = 0
    while (i < encoded.length) {
      val ch = encoded[i]
      if (ch == '%') {
        if (i + 2 >= encoded.length) return null
        val hi = hexDigit(encoded[i + 1])
        val lo = hexDigit(encoded[i + 2])
        if (hi < 0 || lo < 0) return null
        out.write((hi shl 4) or lo)
        i += 3
      } else {
        if (ch.code < 0x20 || ch.code == 0x7F) return null
        val bytes = ch.toString().toByteArray(Charsets.UTF_8)
        out.write(bytes)
        i++
      }
    }
    return try {
      decodeUtf8StrictBytes(out.toByteArray())
    } catch (_: CharacterCodingException) {
      null
    }
  }

  fun parseQueryParams(rawTarget: String): Map<String, String> {
    val qIdx = rawTarget.indexOf('?')
    if (qIdx < 0 || qIdx == rawTarget.lastIndex) return emptyMap()
    val query = rawTarget.substring(qIdx + 1)
    val result = LinkedHashMap<String, String>()
    for (pair in query.split('&')) {
      if (pair.isEmpty()) continue
      val eq = pair.indexOf('=')
      val rawKey = if (eq >= 0) pair.substring(0, eq) else pair
      val rawVal = if (eq >= 0) pair.substring(eq + 1) else ""
      val key = percentDecode(rawKey.replace('+', ' '))
        ?: throw badRequest("Invalid percent-encoding in query string.")
      val value = percentDecode(rawVal.replace('+', ' '))
        ?: throw badRequest("Invalid percent-encoding in query string.")
      if (key !in result) {
        result[key] = value
      }
    }
    return result
  }

  fun decodeUtf8Strict(bytes: ByteArray): String {
    return try {
      decodeUtf8StrictBytes(bytes)
    } catch (_: CharacterCodingException) {
      throw badRequest("Request body must be valid UTF-8.")
    }
  }

  fun writeJsonResponse(
    output: OutputStream,
    status: Int,
    jsonBody: String,
    headOnly: Boolean = false,
    extraHeaders: List<Pair<String, String>> = emptyList(),
  ) {
    val bodyBytes = jsonBody.toByteArray(Charsets.UTF_8)
    val sb = StringBuilder(256)
    sb.append("HTTP/1.1 ").append(status).append(' ').append(statusReason(status)).append("\r\n")
    sb.append("Content-Type: application/json; charset=utf-8\r\n")
    sb.append("Content-Length: ").append(bodyBytes.size).append("\r\n")
    for ((k, v) in extraHeaders) {
      sb.append(k).append(": ").append(v).append("\r\n")
    }
    sb.append("Connection: close\r\n")
    sb.append("\r\n")
    output.write(sb.toString().toByteArray(Charsets.US_ASCII))
    if (!headOnly && bodyBytes.isNotEmpty()) {
      output.write(bodyBytes)
    }
    output.flush()
  }

  fun writeSseHeaders(output: OutputStream) {
    val head =
      "HTTP/1.1 200 OK\r\n" +
        "Content-Type: text/event-stream\r\n" +
        "Cache-Control: no-cache\r\n" +
        "Connection: close\r\n" +
        "\r\n"
    output.write(head.toByteArray(Charsets.US_ASCII))
    output.flush()
  }

  fun writeSseEvent(output: OutputStream, data: String) {
    val payload = "data: $data\n\n".toByteArray(Charsets.UTF_8)
    output.write(payload)
    output.flush()
  }

  fun writeSseComment(output: OutputStream, comment: String) {
    val payload = ": $comment\n\n".toByteArray(Charsets.UTF_8)
    output.write(payload)
    output.flush()
  }

  fun statusReason(status: Int): String = when (status) {
    200 -> "OK"
    400 -> "Bad Request"
    401 -> "Unauthorized"
    403 -> "Forbidden"
    404 -> "Not Found"
    405 -> "Method Not Allowed"
    413 -> "Payload Too Large"
    417 -> "Expectation Failed"
    429 -> "Too Many Requests"
    431 -> "Request Header Fields Too Large"
    500 -> "Internal Server Error"
    501 -> "Not Implemented"
    503 -> "Service Unavailable"
    else -> "Error"
  }

  private fun parseFraming(headers: Map<String, List<String>>, maxBodyBytes: Int): BodyFraming {
    val teValues = headers["transfer-encoding"]
    val clValues = headers["content-length"]

    if (teValues != null && clValues != null) {
      throw badRequest("Request must not contain both Transfer-Encoding and Content-Length.")
    }

    if (teValues != null) {
      val codings = ArrayList<String>(2)
      for (raw in teValues) {
        for (part in raw.split(',')) {
          val token = trimOws(part).lowercase()
          if (token.isEmpty()) {
            throw badRequest("Malformed Transfer-Encoding header.")
          }
          codings.add(token)
        }
      }
      if (codings.size != 1 || codings[0] != "chunked") {
        throw badRequest("Only Transfer-Encoding: chunked is supported.")
      }
      return BodyFraming.Chunked
    }

    if (clValues != null) {
      var resolved: Long? = null
      for (raw in clValues) {
        for (part in raw.split(',')) {
          val trimmed = trimOws(part)
          if (trimmed.isEmpty() || !trimmed.all { it in '0'..'9' }) {
            throw badRequest("Malformed Content-Length header.")
          }
          val value = trimmed.toLongOrNull()
            ?: throw badRequest("Malformed Content-Length header.")
          if (resolved == null) {
            resolved = value
          } else if (resolved != value) {
            throw badRequest("Conflicting Content-Length headers.")
          }
        }
      }
      val len = resolved ?: throw badRequest("Malformed Content-Length header.")
      if (len > maxBodyBytes.toLong()) {
        throw payloadTooLarge(maxBodyBytes)
      }
      return BodyFraming.FixedLength(len.toInt())
    }

    return BodyFraming.None
  }

  private fun parseExpect(headers: Map<String, List<String>>, version: String): Boolean {
    val values = headers["expect"] ?: return false
    var sawContinue = false
    for (v in values) {
      if (v.equals("100-continue", ignoreCase = true)) {
        sawContinue = true
      } else {
        throw ApiException(
          status = 417,
          type = "invalid_request_error",
          message = "Unsupported Expect header.",
          code = "expectation_failed",
        )
      }
    }
    return sawContinue && version == "HTTP/1.1"
  }

  private fun readFixedBody(input: InputStream, length: Int): ByteArray {
    if (length == 0) return ByteArray(0)
    val out = ByteArrayOutputStream(minOf(length, 8192))
    val buf = ByteArray(minOf(length, 8192))
    var remaining = length
    while (remaining > 0) {
      val n = input.read(buf, 0, minOf(buf.size, remaining))
      if (n < 0) {
        throw badRequest("Incomplete HTTP request body.")
      }
      out.write(buf, 0, n)
      remaining -= n
    }
    return out.toByteArray()
  }

  private fun readChunkedBody(input: InputStream, limits: HttpLimits): ByteArray {
    val out = ByteArrayOutputStream()
    val buf = ByteArray(8192)
    while (true) {
      val lineCounter = ByteCounter(minOf(MAX_CHUNK_LINE_BYTES, limits.maxHeaderBytes))
      val sizeLine = readCrlfLine(
        input = input,
        counter = lineCounter,
        allowInitialEof = false,
        limitStatus = 400,
        limitCode = null,
        limitMessage = "Chunk size line is too long.",
      ) ?: throw badRequest("Unexpected end of chunked body.")

      val semi = sizeLine.indexOf(';')
      val sizePart = if (semi >= 0) {
        val ext = sizeLine.substring(semi + 1)
        if (hasInvalidHeaderValueChar(ext)) {
          throw badRequest("Invalid chunk extension.")
        }
        trimTrailingOws(sizeLine.substring(0, semi))
      } else {
        sizeLine
      }

      if (sizePart.isEmpty() || !sizePart.all { hexDigit(it) >= 0 }) {
        throw badRequest("Malformed chunk size.")
      }
      val stripped = sizePart.trimStart('0')
      val chunkSize: Long = if (stripped.isEmpty()) {
        0L
      } else if (stripped.length > 15) {
        throw payloadTooLarge(limits.maxBodyBytes)
      } else {
        stripped.toLong(16)
      }

      if (chunkSize == 0L) {
        val trailerCounter = ByteCounter(limits.maxHeaderBytes)
        while (true) {
          val trailer = readCrlfLine(
            input = input,
            counter = trailerCounter,
            allowInitialEof = false,
            limitStatus = 431,
            limitCode = "request_header_fields_too_large",
            limitMessage = "Chunked trailers exceed ${limits.maxHeaderBytes} bytes.",
          ) ?: throw badRequest("Unterminated chunked trailer section.")
          if (trailer.isEmpty()) break
          val colon = trailer.indexOf(':')
          if (colon <= 0 || !isValidToken(trailer.substring(0, colon))) {
            throw badRequest("Malformed chunked trailer header.")
          }
        }
        return out.toByteArray()
      }

      val maxRemaining = limits.maxBodyBytes.toLong() - out.size().toLong()
      if (chunkSize > maxRemaining) {
        throw payloadTooLarge(limits.maxBodyBytes)
      }

      var remaining = chunkSize.toInt()
      while (remaining > 0) {
        val n = input.read(buf, 0, minOf(buf.size, remaining))
        if (n < 0) {
          throw badRequest("Truncated chunk data.")
        }
        out.write(buf, 0, n)
        remaining -= n
      }

      val cr = input.read()
      val lf = input.read()
      if (cr != '\r'.code || lf != '\n'.code) {
        throw badRequest("Missing CRLF after chunk data.")
      }
    }
  }

  private class ByteCounter(val max: Int) {
    var count: Int = 0
  }

  private fun readCrlfLine(
    input: InputStream,
    counter: ByteCounter,
    allowInitialEof: Boolean,
    limitStatus: Int,
    limitCode: String?,
    limitMessage: String,
  ): String? {
    val line = ByteArrayOutputStream(64)
    var sawCr = false
    var firstByte = true
    while (true) {
      val b = input.read()
      if (b < 0) {
        if (firstByte && allowInitialEof) return null
        throw badRequest("Unexpected end of HTTP message.")
      }
      firstByte = false
      counter.count++
      if (counter.count > counter.max) {
        throw ApiException(
          status = limitStatus,
          type = "invalid_request_error",
          message = limitMessage,
          code = limitCode,
        )
      }
      if (sawCr) {
        if (b == '\n'.code) {
          return String(line.toByteArray(), Charsets.ISO_8859_1)
        }
        throw badRequest("Bare CR in HTTP headers.")
      }
      if (b == '\r'.code) {
        sawCr = true
      } else if (b == '\n'.code) {
        throw badRequest("Bare LF in HTTP headers.")
      } else {
        line.write(b)
      }
    }
  }

  private fun isAllowedHostPort(hostPort: String, access: LocalServerAccess): Boolean {
    if (access == LocalServerAccess.LOOPBACK) {
      return isLoopbackHostPort(hostPort)
    }
    if (isLoopbackHostPort(hostPort)) return true
    if (hostPort.isEmpty()) return false
    if (hostPort.startsWith('[')) {
      val close = hostPort.indexOf(']')
      if (close <= 1) return false
      val addr = hostPort.substring(1, close)
      val rest = hostPort.substring(close + 1)
      if (rest.isNotEmpty()) {
        if (!rest.startsWith(':') || !isValidPort(rest.substring(1))) return false
      }
      val bytes = ServerNetworkPolicy.parseIpv6Literal(addr) ?: return false
      return isAllowedLiteralAddress(bytes, access)
    }
    val colon = hostPort.indexOf(':')
    val host: String
    if (colon < 0) {
      host = hostPort
    } else {
      if (hostPort.indexOf(':', colon + 1) >= 0) return false
      host = hostPort.substring(0, colon)
      if (!isValidPort(hostPort.substring(colon + 1))) return false
    }
    val ipv4 = ServerNetworkPolicy.parseIpv4Literal(host)
    if (ipv4 != null) {
      return isAllowedLiteralAddress(ipv4, access)
    }
    return ServerNetworkPolicy.isTailscaleMagicDnsHost(host)
  }

  private fun isAllowedLiteralAddress(bytes: ByteArray, access: LocalServerAccess): Boolean {
    val unwrapped = ServerNetworkPolicy.unwrapIpv4Mapped(bytes)
    if (ServerNetworkPolicy.isLoopbackRaw(unwrapped)) {
      return if (unwrapped.size == 4) {
        ServerNetworkPolicy.isStrictIpv4LoopbackRaw(unwrapped)
      } else {
        true
      }
    }
    return ServerNetworkPolicy.isRawAddressAllowed(unwrapped, access)
  }

  private fun isLoopbackHostPort(hostPort: String): Boolean {
    if (hostPort.isEmpty()) return false
    if (hostPort.startsWith('[')) {
      if (hostPort == "[::1]") return true
      if (!hostPort.startsWith("[::1]:")) return false
      return isValidPort(hostPort.substring(6))
    }
    val colon = hostPort.indexOf(':')
    val host: String
    if (colon < 0) {
      host = hostPort
    } else {
      if (hostPort.indexOf(':', colon + 1) >= 0) return false
      host = hostPort.substring(0, colon)
      if (!isValidPort(hostPort.substring(colon + 1))) return false
    }
    return host == "127.0.0.1" || host.equals("localhost", ignoreCase = true)
  }

  private fun isLoopbackOrigin(origin: String): Boolean {
    val sep = origin.indexOf("://")
    if (sep <= 0) return false
    val scheme = origin.substring(0, sep)
    if (!scheme.equals("http", ignoreCase = true) && !scheme.equals("https", ignoreCase = true)) {
      return false
    }
    val authority = origin.substring(sep + 3)
    if (authority.isEmpty()) return false
    for (ch in authority) {
      if (ch == '/' || ch == '?' || ch == '#' || ch == '@' || ch <= ' ') return false
    }
    return isLoopbackHostPort(authority)
  }

  private fun isValidPort(portStr: String): Boolean {
    if (portStr.isEmpty() || portStr.length > 5) return false
    if (!portStr.all { it in '0'..'9' }) return false
    val n = portStr.toIntOrNull() ?: return false
    return n in 1..65535
  }

  private fun isValidToken(s: String): Boolean {
    if (s.isEmpty()) return false
    for (ch in s) {
      val ok = (ch in '0'..'9') || (ch in 'A'..'Z') || (ch in 'a'..'z') ||
        ch == '!' || ch == '#' || ch == '$' || ch == '%' || ch == '&' || ch == '\'' ||
        ch == '*' || ch == '+' || ch == '-' || ch == '.' || ch == '^' || ch == '_' ||
        ch == '`' || ch == '|' || ch == '~'
      if (!ok) return false
    }
    return true
  }

  private fun hasControlOrWhitespace(s: String): Boolean {
    for (ch in s) {
      if (ch.code <= 0x20 || ch.code >= 0x7F) return true
    }
    return false
  }

  private fun hasInvalidHeaderValueChar(s: String): Boolean {
    for (ch in s) {
      val c = ch.code
      if (c == 0x7F || (c < 0x20 && c != 0x09)) return true
    }
    return false
  }

  private fun trimOws(s: String): String {
    var start = 0
    var end = s.length
    while (start < end && (s[start] == ' ' || s[start] == '\t')) start++
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t')) end--
    return s.substring(start, end)
  }

  private fun trimTrailingOws(s: String): String {
    var end = s.length
    while (end > 0 && (s[end - 1] == ' ' || s[end - 1] == '\t')) end--
    return s.substring(0, end)
  }

  private fun hexDigit(ch: Char): Int = when (ch) {
    in '0'..'9' -> ch - '0'
    in 'a'..'f' -> ch - 'a' + 10
    in 'A'..'F' -> ch - 'A' + 10
    else -> -1
  }

  private fun decodeUtf8StrictBytes(bytes: ByteArray): String {
    val decoder = Charsets.UTF_8.newDecoder()
      .onMalformedInput(CodingErrorAction.REPORT)
      .onUnmappableCharacter(CodingErrorAction.REPORT)
    return decoder.decode(ByteBuffer.wrap(bytes)).toString()
  }

  private fun badRequest(message: String): ApiException =
    ApiException(status = 400, type = "invalid_request_error", message = message)

  private fun forbidden(message: String): ApiException =
    ApiException(status = 403, type = "invalid_request_error", message = message, code = "forbidden")

  private fun unauthorized(): ApiException = ApiException(
    status = 401,
    type = "authentication_error",
    message = "Invalid or missing API key.",
    code = "invalid_api_key",
    wwwAuthenticate = "Bearer realm=\"aegon-bench\"",
  )

  private fun payloadTooLarge(maxBodyBytes: Int): ApiException =
    ApiException(
      status = 413,
      type = "invalid_request_error",
      message = "Request body exceeds $maxBodyBytes bytes.",
      code = "payload_too_large",
    )
}
