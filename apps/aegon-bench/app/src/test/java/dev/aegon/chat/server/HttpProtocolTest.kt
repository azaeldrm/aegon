package dev.aegon.chat.server

import dev.aegon.chat.settings.LocalServerAccess
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.InputStream

class HttpProtocolTest {
  private class OneByteInputStream(private val data: ByteArray) : InputStream() {
    private var pos = 0

    override fun read(): Int = if (pos < data.size) data[pos++].toInt() and 0xFF else -1

    override fun read(b: ByteArray, off: Int, len: Int): Int {
      if (pos >= data.size) return -1
      if (len == 0) return 0
      b[off] = data[pos++]
      return 1
    }
  }

  private fun parse(raw: String, byteByByte: Boolean = false, limits: HttpLimits = HttpLimits()): HttpRequest? {
    val bytes = raw.toByteArray(Charsets.ISO_8859_1)
    val stream: InputStream = if (byteByByte) OneByteInputStream(bytes) else ByteArrayInputStream(bytes)
    return HttpProtocol.readRequest(stream, limits = limits)
  }

  private fun expectStatus(expectedStatus: Int, block: () -> Unit): ApiException {
    try {
      block()
      fail("Expected ApiException($expectedStatus), but succeeded")
      error("unreachable")
    } catch (e: ApiException) {
      assertEquals("Unexpected status for error: ${e.message}", expectedStatus, e.status)
      return e
    }
  }

  @Test
  fun cleanEofReturnsNull() {
    assertNull(parse(""))
  }

  @Test
  fun parsesGetByteByByteWithQueryAndCaseInsensitiveHeaders() {
    val raw =
      "GET /v1/models?foo=bar&x=1 HTTP/1.1\r\n" +
        "HoSt: 127.0.0.1:8080\r\n" +
        "X-Custom:   first value  \t\r\n" +
        "x-custom: second\r\n" +
        "\r\n"
    val req = parse(raw, byteByByte = true)!!
    assertEquals("GET", req.head.method)
    assertEquals("/v1/models?foo=bar&x=1", req.head.rawTarget)
    assertEquals("/v1/models", req.head.path)
    assertEquals("HTTP/1.1", req.head.version)
    assertEquals("127.0.0.1:8080", req.head.firstHeader("host"))
    assertEquals(listOf("first value", "second"), req.head.headerValues("X-CUSTOM"))
    assertEquals(0, req.body.size)
  }

  @Test
  fun parsesContentLengthBodyByteByByte() {
    val body = "{\"hello\":\"world\"}"
    val raw =
      "POST /v1/chat/completions HTTP/1.1\r\n" +
        "Host: localhost\r\n" +
        "Content-Length: ${body.length}\r\n" +
        "\r\n" +
        body
    val req = parse(raw, byteByByte = true)!!
    assertEquals(body, String(req.body, Charsets.UTF_8))
  }

  @Test
  fun acceptsIdenticalDuplicateContentLengthHeaders() {
    val raw =
      "POST /v1/chat/completions HTTP/1.1\r\n" +
        "Host: localhost\r\n" +
        "Content-Length: 4\r\n" +
        "Content-Length: 4\r\n" +
        "\r\n" +
        "abcd"
    val req = parse(raw)!!
    assertEquals("abcd", String(req.body, Charsets.UTF_8))
  }

  @Test
  fun rejectsConflictingOrMalformedContentLengthAndCombinedTransferEncoding() {
    expectStatus(400) {
      parse(
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: localhost\r\n" +
          "Content-Length: 4\r\n" +
          "Content-Length: 5\r\n\r\nabcde",
      )
    }
    expectStatus(400) {
      parse(
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: localhost\r\n" +
          "Content-Length: 4, 5\r\n\r\nabcde",
      )
    }
    expectStatus(400) {
      parse(
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: localhost\r\n" +
          "Content-Length: -1\r\n\r\n",
      )
    }
    expectStatus(400) {
      parse(
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: localhost\r\n" +
          "Content-Length: +5\r\n\r\n12345",
      )
    }
    expectStatus(400) {
      parse(
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: localhost\r\n" +
          "Content-Length: abc\r\n\r\n",
      )
    }
    expectStatus(400) {
      parse(
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: localhost\r\n" +
          "Content-Length: 5\r\n" +
          "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
      )
    }
    expectStatus(400) {
      parse(
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: localhost\r\n" +
          "Content-Length: 10\r\n\r\nshort",
      )
    }
  }

  @Test
  fun parsesChunkedBodyByteByByteWithExtensionsAndTrailers() {
    val raw =
      "POST /v1/chat/completions HTTP/1.1\r\n" +
        "Host: 127.0.0.1\r\n" +
        "Transfer-Encoding: CHUNKED\r\n" +
        "\r\n" +
        "5;ext=1\r\nHello\r\n" +
        "0006\r\n world\r\n" +
        "0\r\n" +
        "X-Trailer: done\r\n" +
        "\r\n"
    val req = parse(raw, byteByByte = true)!!
    assertEquals("Hello world", String(req.body, Charsets.UTF_8))
  }

  @Test
  fun rejectsMalformedChunkedInput() {
    expectStatus(400) {
      parse("POST /x HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n")
    }
    expectStatus(400) {
      parse("POST /x HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\nab\r\n0\r\n\r\n")
    }
    expectStatus(400) {
      parse("POST /x HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcXX0\r\n\r\n")
    }
    expectStatus(400) {
      parse("POST /x HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nabc")
    }
  }

  @Test
  fun enforcesHeaderAndBodyLimits() {
    val smallHeaders = HttpLimits(maxHeaderBytes = 64, maxBodyBytes = 10)
    expectStatus(431) {
      parse(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: " + "a".repeat(60) + "\r\n\r\n",
        limits = smallHeaders,
      )
    }

    val smallBody = HttpLimits(maxHeaderBytes = 256, maxBodyBytes = 10)
    expectStatus(413) {
      parse(
        "POST /x HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 11\r\n\r\n12345678901",
        limits = smallBody,
      )
    }
    expectStatus(413) {
      parse(
        "POST /x HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n6\r\n123456\r\n5\r\n12345\r\n0\r\n\r\n",
        limits = smallBody,
      )
    }
    expectStatus(413) {
      parse(
        "POST /x HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n",
        limits = smallBody,
      )
    }
  }

  @Test
  fun sends100ContinueBeforeReadingBody() {
    val raw =
      "POST /v1/chat/completions HTTP/1.1\r\n" +
        "Host: 127.0.0.1\r\n" +
        "Expect: 100-continue\r\n" +
        "Content-Length: 2\r\n" +
        "\r\n" +
        "{}"
    val out = ByteArrayOutputStream()
    val req = HttpProtocol.readRequest(
      input = ByteArrayInputStream(raw.toByteArray(Charsets.US_ASCII)),
      output = out,
    )!!
    assertEquals("HTTP/1.1 100 Continue\r\n\r\n", out.toString(Charsets.US_ASCII.name()))
    assertEquals("{}", String(req.body, Charsets.UTF_8))
  }

  @Test
  fun rejectsMalformedRequestLinesAndHeaders() {
    val badRequests = listOf(
      "\r\n",
      "GET /health\r\nHost: localhost\r\n\r\n",
      "GET /health extra HTTP/1.1\r\nHost: localhost\r\n\r\n",
      "GET http://localhost/health HTTP/1.1\r\nHost: localhost\r\n\r\n",
      "GET /health HTTP/2.0\r\nHost: localhost\r\n\r\n",
      "GET /health HTTP/1.1\nHost: localhost\n\n",
      "GET /health HTTP/1.1\rHost: localhost\r\n\r\n",
      "GET /health HTTP/1.1\r\nBad Header: 1\r\n\r\n",
      "GET /health HTTP/1.1\r\nMissingColon\r\n\r\n",
      "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Ctrl: bad\u0007val\r\n\r\n",
    )
    for (raw in badRequests) {
      expectStatus(400) { parse(raw) }
    }
  }

  @Test
  fun validatesHostAndOriginAgainstDnsRebindingAndBrowserAttacks() {
    fun check(headers: String) {
      val head = HttpProtocol.readRequestHead(
        ByteArrayInputStream("GET /health HTTP/1.1\r\n$headers\r\n".toByteArray(Charsets.US_ASCII)),
      )!!
      HttpProtocol.validateHostAndOrigin(head)
    }

    check("Host: 127.0.0.1\r\n")
    check("Host: 127.0.0.1:8080\r\n")
    check("Host: localhost\r\n")
    check("Host: LOCALHOST:11434\r\n")
    check("Host: [::1]\r\n")
    check("Host: [::1]:8080\r\n")
    check("Host: 127.0.0.1:8080\r\nOrigin: http://127.0.0.1:3000\r\n")
    check("Host: localhost\r\nOrigin: https://LOCALHOST\r\n")
    check("Host: [::1]\r\nOrigin: http://[::1]:8080\r\n")

    val badHosts = listOf(
      "",
      "Host: evil.com\r\n",
      "Host: 127.0.0.1.evil.com\r\n",
      "Host: localhost.evil.com\r\n",
      "Host: 127.0.0.2\r\n",
      "Host: 0.0.0.0:8080\r\n",
      "Host: ::1\r\n",
      "Host: localhost:0\r\n",
      "Host: localhost:99999\r\n",
      "Host: localhost:abc\r\n",
    )
    for (h in badHosts) {
      expectStatus(403) { check(h) }
    }

    expectStatus(400) { check("Host: localhost\r\nHost: 127.0.0.1\r\n") }

    val badOrigins = listOf(
      "Origin: null\r\n",
      "Origin: https://evil.com\r\n",
      "Origin: http://127.0.0.1.evil.com\r\n",
      "Origin: http://127.0.0.1@evil.com\r\n",
      "Origin: http://127.0.0.1/path\r\n",
      "Origin: file://localhost\r\n",
      "Origin: http://127.0.0.2\r\n",
    )
    for (o in badOrigins) {
      expectStatus(403) { check("Host: 127.0.0.1\r\n$o") }
    }
  }

  @Test
  fun percentDecodePreservesPlusAndValidatesUtf8() {
    assertEquals("qwen3+4b/instruct v1", HttpProtocol.percentDecode("qwen3+4b%2Finstruct%20v1"))
    assertEquals("café", HttpProtocol.percentDecode("caf%C3%A9"))
    assertNull(HttpProtocol.percentDecode("bad%2"))
    assertNull(HttpProtocol.percentDecode("bad%ZZ"))
    assertNull(HttpProtocol.percentDecode("bad%FF"))
  }

  @Test
  fun writesJsonAndHeadAndSseWithoutCorsHeaders() {
    val getOut = ByteArrayOutputStream()
    HttpProtocol.writeJsonResponse(getOut, 200, "{\"ok\":true}", headOnly = false)
    val getText = getOut.toString(Charsets.UTF_8.name())
    assertTrue(getText.startsWith("HTTP/1.1 200 OK\r\n"))
    assertTrue(getText.contains("Connection: close\r\n"))
    assertTrue(getText.contains("Content-Length: 11\r\n"))
    assertTrue(getText.endsWith("\r\n\r\n{\"ok\":true}"))
    assertFalse(getText.contains("Access-Control-Allow", ignoreCase = true))

    val headOut = ByteArrayOutputStream()
    HttpProtocol.writeJsonResponse(headOut, 200, "{\"ok\":true}", headOnly = true)
    val headText = headOut.toString(Charsets.UTF_8.name())
    assertTrue(headText.contains("Content-Length: 11\r\n"))
    assertTrue(headText.endsWith("\r\n\r\n"))

    val sseOut = ByteArrayOutputStream()
    HttpProtocol.writeSseHeaders(sseOut)
    HttpProtocol.writeSseEvent(sseOut, "{\"a\":1}")
    HttpProtocol.writeSseComment(sseOut, "ping")
    val sseText = sseOut.toString(Charsets.UTF_8.name())
    assertTrue(sseText.contains("Content-Type: text/event-stream\r\n"))
    assertTrue(sseText.contains("Cache-Control: no-cache\r\n"))
    assertFalse(sseText.contains("Content-Length", ignoreCase = true))
    assertFalse(sseText.contains("Transfer-Encoding", ignoreCase = true))
    assertTrue(sseText.contains("data: {\"a\":1}\n\n"))
    assertTrue(sseText.endsWith(": ping\n\n"))
    assertEquals("Unauthorized", HttpProtocol.statusReason(401))
    assertEquals("Not Implemented", HttpProtocol.statusReason(501))
  }

  @Test
  fun validatesHostAndOriginForTailscaleAndLanModes() {
    fun check(access: LocalServerAccess, headers: String) {
      val head = HttpProtocol.readRequestHead(
        ByteArrayInputStream("GET /health HTTP/1.1\r\n$headers\r\n".toByteArray(Charsets.US_ASCII)),
      )!!
      HttpProtocol.validateHostAndOrigin(head, access)
    }

    check(LocalServerAccess.TAILSCALE, "Host: 127.0.0.1:8080\r\n")
    check(LocalServerAccess.TAILSCALE, "Host: localhost\r\n")
    check(LocalServerAccess.TAILSCALE, "Host: [::1]:8080\r\n")
    check(LocalServerAccess.TAILSCALE, "Host: 100.64.0.1:8080\r\n")
    check(LocalServerAccess.TAILSCALE, "Host: 100.127.255.255\r\n")
    check(LocalServerAccess.TAILSCALE, "Host: [fd7a:115c:a1e0::1]:8080\r\n")
    check(LocalServerAccess.TAILSCALE, "Host: [::ffff:100.64.1.2]:8080\r\n")
    check(LocalServerAccess.TAILSCALE, "Host: s24-ultra.tail12345.ts.net:8080\r\n")

    val rejectedTailscale = listOf(
      "Host: 192.168.1.20:8080\r\n",
      "Host: 10.0.0.5:8080\r\n",
      "Host: 8.8.8.8:8080\r\n",
      "Host: 127.0.0.2:8080\r\n",
      "Host: [::ffff:127.0.0.2]:8080\r\n",
      "Host: evil.com\r\n",
      "Host: evil.ts.net.attacker.com\r\n",
      "Host: ts.net\r\n",
      "Host: .ts.net\r\n",
      "Host: 100.64.0.1:0\r\n",
      "Host: 100.64.0.1:99999\r\n",
      "Host: fd7a:115c:a1e0::1\r\n",
      "Host: 100.64.0.1:8080\r\nOrigin: http://100.64.0.1:8080\r\n",
    )
    for (h in rejectedTailscale) {
      expectStatus(403) { check(LocalServerAccess.TAILSCALE, h) }
    }

    check(LocalServerAccess.LAN, "Host: 192.168.1.20:8080\r\n")
    check(LocalServerAccess.LAN, "Host: 10.0.0.5\r\n")
    check(LocalServerAccess.LAN, "Host: 172.16.0.9:8080\r\n")
    check(LocalServerAccess.LAN, "Host: [fd00::1]:8080\r\n")
    check(LocalServerAccess.LAN, "Host: [fe80::1]:8080\r\n")
    check(LocalServerAccess.LAN, "Host: [::ffff:192.168.1.10]:8080\r\n")
    check(LocalServerAccess.LAN, "Host: 100.64.0.1:8080\r\n")
    check(LocalServerAccess.LAN, "Host: phone.tailnet.ts.net\r\n")

    val rejectedLan = listOf(
      "Host: 8.8.8.8:8080\r\n",
      "Host: 172.32.0.1:8080\r\n",
      "Host: 127.0.0.2\r\n",
      "Host: [::ffff:8.8.8.8]\r\n",
      "Host: 192.168.1.20:8080\r\nOrigin: http://192.168.1.20:3000\r\n",
    )
    for (h in rejectedLan) {
      expectStatus(403) { check(LocalServerAccess.LAN, h) }
    }
  }

  @Test
  fun validatesBearerAuthorizationForNonLoopbackPeers() {
    val secret = "aegon_test_token_123456"
    fun headOf(headers: String): HttpRequestHead = HttpProtocol.readRequestHead(
      ByteArrayInputStream("GET /health HTTP/1.1\r\nHost: 100.64.0.1:8080\r\n$headers\r\n".toByteArray(Charsets.US_ASCII)),
    )!!

    HttpProtocol.validateAuthorization(headOf(""), isLoopbackPeer = true, expectedToken = "")
    HttpProtocol.validateAuthorization(headOf(""), isLoopbackPeer = true, expectedToken = secret)
    HttpProtocol.validateAuthorization(headOf("Authorization: Bearer $secret\r\n"), isLoopbackPeer = false, expectedToken = secret)
    HttpProtocol.validateAuthorization(headOf("Authorization: bearer   $secret\r\n"), isLoopbackPeer = false, expectedToken = secret)
    HttpProtocol.validateAuthorization(headOf("Authorization: BEARER $secret\r\n"), isLoopbackPeer = false, expectedToken = secret)

    val rejected = listOf(
      "" to secret,
      "Authorization: Bearer $secret\r\n" to "",
      "Authorization: Basic $secret\r\n" to secret,
      "Authorization: Bearer\r\n" to secret,
      "Authorization: Bearer   \r\n" to secret,
      "Authorization: Bearer wrong_token\r\n" to secret,
      "Authorization: Bearer $secret extra\r\n" to secret,
      "Authorization: Bearer $secret\r\nAuthorization: Bearer $secret\r\n" to secret,
    )
    for ((headers, expected) in rejected) {
      val err = expectStatus(401) {
        HttpProtocol.validateAuthorization(headOf(headers), isLoopbackPeer = false, expectedToken = expected)
      }
      assertEquals("authentication_error", err.type)
      assertEquals("invalid_api_key", err.code)
      assertEquals("Bearer realm=\"aegon-bench\"", err.wwwAuthenticate)
    }
  }

  @Test
  fun parsesQueryParamsWithFormDecodingAndRejectsBadPercentEncoding() {
    assertEquals(emptyMap<String, String>(), HttpProtocol.parseQueryParams("/props"))
    assertEquals(emptyMap<String, String>(), HttpProtocol.parseQueryParams("/props?"))
    assertEquals(
      mapOf("model" to "org/model v1+2", "autoload" to "false", "flag" to ""),
      HttpProtocol.parseQueryParams("/props?model=org%2Fmodel+v1%2B2&autoload=false&flag"),
    )
    expectStatus(400) {
      HttpProtocol.parseQueryParams("/props?model=bad%ZZ")
    }
  }
}
