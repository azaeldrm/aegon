package dev.aegon.chat.server

import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import dev.aegon.chat.settings.LocalServerAccess
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.net.Inet4Address
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.Socket
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class LocalApiServerTest {
  private var server: LocalApiServer? = null

  @After
  fun tearDown() {
    server?.stop()
    server = null
  }

  private class FakeBackend(
    var healthProvider: () -> ApiHealth = { ApiHealth(model = "qwen3-4b", backend = "hexagon", generating = false) },
    var modelsProvider: suspend () -> List<ApiModel> = {
      listOf(
        ApiModel(id = "qwen3-4b", createdSec = 1700000000L, loaded = true),
        ApiModel(id = "org/model+v1 2", createdSec = 1700000100L, loaded = false),
      )
    },
    var chatHandler: (ApiChatRequest) -> Flow<ApiChatEvent> = {
      flow {
        emit(ApiChatEvent.Started("qwen3-4b"))
        emit(ApiChatEvent.Content("hello"))
        emit(ApiChatEvent.Finished(ApiFinishReason.STOP, ApiUsage(10, 5, 2)))
      }
    },
  ) : ApiBackend {
    override fun health(): ApiHealth = healthProvider()
    override suspend fun models(): List<ApiModel> = modelsProvider()
    override fun chat(request: ApiChatRequest): Flow<ApiChatEvent> = chatHandler(request)
  }

  private data class RawResponse(
    val statusLine: String,
    val statusCode: Int,
    val headers: Map<String, List<String>>,
    val body: String,
  ) {
    fun header(name: String): String? = headers[name.lowercase()]?.firstOrNull()
    fun json(): MiniJsonValue.Obj = MiniJson.parse(body) as MiniJsonValue.Obj
  }

  private fun startServer(
    backend: ApiBackend,
    limits: HttpLimits = HttpLimits(),
    port: Int = 0,
    access: LocalServerAccess = LocalServerAccess.LOOPBACK,
    tokenProvider: () -> String = { "" },
    nowSec: () -> Long = { 1700000500L },
    newId: () -> String = { "chatcmpl-test-1" },
    isLoopbackPeerCheck: (java.net.InetAddress?) -> Boolean = ServerNetworkPolicy::isLoopbackPeer,
    acceptedSocketCheck: (java.net.InetAddress?, java.net.InetAddress?, LocalServerAccess) -> Boolean = { remote, local, mode ->
      NetworkAddresses.isAcceptedSocketAllowed(remote, local, mode)
    },
  ): Int {
    val srv = LocalApiServer(
      backend = backend,
      limits = limits,
      access = access,
      tokenProvider = tokenProvider,
      nowSec = nowSec,
      newId = newId,
      isLoopbackPeerCheck = isLoopbackPeerCheck,
      acceptedSocketCheck = acceptedSocketCheck,
    )
    server = srv
    return srv.start(port)
  }

  private fun sendRaw(port: Int, rawRequest: String, timeoutMs: Int = 5000): RawResponse {
    Socket().use { socket ->
      socket.soTimeout = timeoutMs
      socket.connect(InetSocketAddress("127.0.0.1", port), 2000)
      val out = socket.getOutputStream()
      out.write(rawRequest.toByteArray(Charsets.UTF_8))
      out.flush()
      return readFullResponse(BufferedInputStream(socket.getInputStream()))
    }
  }

  private fun readFullResponse(input: BufferedInputStream): RawResponse {
    val (statusLine, headers) = readResponseHead(input)
    val bodyOut = ByteArrayOutputStream()
    val buf = ByteArray(4096)
    while (true) {
      val n = input.read(buf)
      if (n < 0) break
      bodyOut.write(buf, 0, n)
    }
    val code = statusLine.split(' ')[1].toInt()
    return RawResponse(statusLine, code, headers, bodyOut.toString(Charsets.UTF_8.name()))
  }

  private fun readResponseHead(input: BufferedInputStream): Pair<String, Map<String, List<String>>> {
    val statusLine = readLineCrlf(input)
    val headers = LinkedHashMap<String, MutableList<String>>()
    while (true) {
      val line = readLineCrlf(input)
      if (line.isEmpty()) break
      val colon = line.indexOf(':')
      val key = line.substring(0, colon).trim().lowercase()
      val value = line.substring(colon + 1).trim()
      headers.getOrPut(key) { ArrayList() }.add(value)
    }
    return statusLine to headers
  }

  private fun readLineCrlf(input: BufferedInputStream): String {
    val out = ByteArrayOutputStream()
    while (true) {
      val b = input.read()
      if (b < 0) break
      if (b == '\n'.code) break
      if (b != '\r'.code) out.write(b)
    }
    return out.toString(Charsets.UTF_8.name())
  }

  private fun readNextSseEvent(input: BufferedInputStream): String? {
    val lines = ArrayList<String>()
    while (true) {
      val out = ByteArrayOutputStream()
      var sawAny = false
      while (true) {
        val b = input.read()
        if (b < 0) {
          return if (!sawAny && lines.isEmpty()) null else lines.joinToString("\n")
        }
        sawAny = true
        if (b == '\n'.code) break
        if (b != '\r'.code) out.write(b)
      }
      val line = out.toString(Charsets.UTF_8.name())
      if (line.isEmpty()) {
        if (lines.isNotEmpty()) return lines.joinToString("\n")
      } else {
        lines.add(line)
      }
    }
  }

  private fun postChat(port: Int, jsonBody: String, extraHeaders: String = ""): RawResponse {
    val bodyBytes = jsonBody.toByteArray(Charsets.UTF_8)
    val req =
      "POST /v1/chat/completions HTTP/1.1\r\n" +
        "Host: 127.0.0.1:$port\r\n" +
        "Content-Type: application/json\r\n" +
        "Content-Length: ${bodyBytes.size}\r\n" +
        extraHeaders +
        "\r\n" +
        jsonBody
    return sendRaw(port, req)
  }

  @Test
  fun routesHealthModelsHeadOptions404And405() {
    val port = startServer(FakeBackend())

    val rootRes = sendRaw(port, "GET /?x=1 HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(200, rootRes.statusCode)
    assertEquals("close", rootRes.header("connection"))
    val rootJson = rootRes.json()
    assertEquals("ok", (rootJson.entries["status"] as MiniJsonValue.Str).value)
    assertEquals("qwen3-4b", (rootJson.entries["model"] as MiniJsonValue.Str).value)
    assertEquals("hexagon", (rootJson.entries["backend"] as MiniJsonValue.Str).value)
    assertEquals(false, (rootJson.entries["generating"] as MiniJsonValue.Bool).value)

    val healthSlash = sendRaw(port, "GET /health/?ping=1 HTTP/1.1\r\nHost: localhost:$port\r\n\r\n")
    assertEquals(200, healthSlash.statusCode)

    val headHealth = sendRaw(port, "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(200, headHealth.statusCode)
    assertTrue((headHealth.header("content-length")?.toInt() ?: 0) > 0)
    assertEquals("", headHealth.body)

    val modelsRes = sendRaw(port, "GET /v1/models/ HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(200, modelsRes.statusCode)
    val data = (modelsRes.json().entries["data"] as MiniJsonValue.Arr).items
    assertEquals(2, data.size)

    val headModels = sendRaw(port, "HEAD /v1/models HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(200, headModels.statusCode)
    assertEquals("", headModels.body)

    val modelRes = sendRaw(port, "GET /v1/models/org%2Fmodel+v1%202 HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(200, modelRes.statusCode)
    assertEquals("org/model+v1 2", (modelRes.json().entries["id"] as MiniJsonValue.Str).value)
    assertEquals("aegon", (modelRes.json().entries["owned_by"] as MiniJsonValue.Str).value)
    assertEquals(false, (modelRes.json().entries["loaded"] as MiniJsonValue.Bool).value)

    val missingModel = sendRaw(port, "GET /v1/models/nope HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(404, missingModel.statusCode)
    val missingErr = missingModel.json().entries["error"] as MiniJsonValue.Obj
    assertEquals("model_not_found", (missingErr.entries["code"] as MiniJsonValue.Str).value)

    val unknownPath = sendRaw(port, "GET /v1/does-not-exist HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(404, unknownPath.statusCode)
    assertNotNull(unknownPath.json().entries["error"])

    val optionsChat = sendRaw(port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(405, optionsChat.statusCode)
    assertEquals("POST", optionsChat.header("allow"))
    assertFalse(optionsChat.headers.keys.any { it.startsWith("access-control-allow") })
    assertNotNull(optionsChat.json().entries["error"])

    val postHealth = sendRaw(port, "POST /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nContent-Length: 0\r\n\r\n")
    assertEquals(405, postHealth.statusCode)
    assertEquals("GET, HEAD", postHealth.header("allow"))
  }

  @Test
  fun nonStreamingChatSupports100ContinueToolCallsReasoningAndStrayBytes() {
    val backend = FakeBackend(
      chatHandler = {
        flow {
          emit(ApiChatEvent.Started("qwen3-4b"))
          emit(ApiChatEvent.Reasoning("step 1"))
          emit(ApiChatEvent.Content("Hi \uD83D"))
          emit(ApiChatEvent.Content("\uDE00"))
          emit(
            ApiChatEvent.ToolCall(
              0,
              ApiToolCall(
                id = "call_0",
                name = "sum",
                arguments = MiniJsonValue.Obj(linkedMapOf("x" to MiniJsonValue.Num("1"), "y" to MiniJsonValue.Num("2"))),
              ),
            ),
          )
          emit(ApiChatEvent.Finished(ApiFinishReason.TOOL_CALLS, ApiUsage(15, 7, 3)))
        }
      },
    )
    val port = startServer(backend)

    val body = """{"messages":[{"role":"user","content":"add"}]}"""
    Socket().use { socket ->
      socket.soTimeout = 5000
      socket.connect(InetSocketAddress("127.0.0.1", port), 2000)
      val out = socket.getOutputStream()
      val input = BufferedInputStream(socket.getInputStream())

      val headers =
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: 127.0.0.1:$port\r\n" +
          "Expect: 100-continue\r\n" +
          "Content-Length: ${body.toByteArray(Charsets.UTF_8).size}\r\n" +
          "\r\n"
      out.write(headers.toByteArray(Charsets.US_ASCII))
      out.flush()

      val interim = readLineCrlf(input)
      assertEquals("HTTP/1.1 100 Continue", interim)
      assertEquals("", readLineCrlf(input))

      out.write((body + "STRAY_IGNORED_BYTES").toByteArray(Charsets.UTF_8))
      out.flush()

      val res = readFullResponse(input)
      assertEquals(200, res.statusCode)
      val root = res.json()
      assertEquals("chatcmpl-test-1", (root.entries["id"] as MiniJsonValue.Str).value)
      assertEquals("chat.completion", (root.entries["object"] as MiniJsonValue.Str).value)
      val choice = (root.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj
      val msg = choice.entries["message"] as MiniJsonValue.Obj
      assertEquals("Hi \uD83D\uDE00", (msg.entries["content"] as MiniJsonValue.Str).value)
      assertEquals("step 1", (msg.entries["reasoning_content"] as MiniJsonValue.Str).value)
      val tc = (msg.entries["tool_calls"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj
      val fn = tc.entries["function"] as MiniJsonValue.Obj
      assertEquals("""{"x":1,"y":2}""", (fn.entries["arguments"] as MiniJsonValue.Str).value)
    }
  }

  @Test
  fun streamingArrivesBeforeFlowFinishesJoinsSurrogatesAndIncludesUsage() {
    val releaseSecondHalf = CompletableDeferred<Unit>()
    val backend = FakeBackend(
      chatHandler = {
        flow {
          emit(ApiChatEvent.Started("qwen3-4b"))
          emit(ApiChatEvent.Reasoning("plan"))
          emit(ApiChatEvent.Content("Hi \uD83D"))
          releaseSecondHalf.await()
          emit(ApiChatEvent.Content("\uDE00"))
          emit(
            ApiChatEvent.ToolCall(
              0,
              ApiToolCall(
                id = "call_a",
                name = "ping",
                arguments = MiniJsonValue.Obj(linkedMapOf("k" to MiniJsonValue.Str("v"))),
              ),
            ),
          )
          emit(ApiChatEvent.Finished(ApiFinishReason.TOOL_CALLS, ApiUsage(20, 10, 4)))
        }
      },
    )
    val port = startServer(backend)

    val body = """{"messages":[{"role":"user","content":"go"}],"stream":true,"stream_options":{"include_usage":true}}"""
    Socket().use { socket ->
      socket.soTimeout = 5000
      socket.connect(InetSocketAddress("127.0.0.1", port), 2000)
      val out = socket.getOutputStream()
      val input = BufferedInputStream(socket.getInputStream())
      val req =
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: 127.0.0.1:$port\r\n" +
          "Content-Length: ${body.toByteArray(Charsets.UTF_8).size}\r\n" +
          "\r\n" +
          body
      out.write(req.toByteArray(Charsets.UTF_8))
      out.flush()

      val (statusLine, headers) = readResponseHead(input)
      assertTrue(statusLine.startsWith("HTTP/1.1 200"))
      assertEquals("text/event-stream", headers["content-type"]?.firstOrNull())
      assertEquals("no-cache", headers["cache-control"]?.firstOrNull())
      assertEquals("close", headers["connection"]?.firstOrNull())
      assertNull(headers["content-length"])
      assertNull(headers["transfer-encoding"])

      val e1 = readNextSseEvent(input)!!
      val e2 = readNextSseEvent(input)!!
      val e3 = readNextSseEvent(input)!!

      val c1 = MiniJson.parse(e1.removePrefix("data: ")) as MiniJsonValue.Obj
      val c2 = MiniJson.parse(e2.removePrefix("data: ")) as MiniJsonValue.Obj
      val c3 = MiniJson.parse(e3.removePrefix("data: ")) as MiniJsonValue.Obj

      assertEquals(MiniJsonValue.Null, c1.entries["usage"])
      val d1 = (((c1.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj).entries["delta"] as MiniJsonValue.Obj)
      assertEquals("assistant", (d1.entries["role"] as MiniJsonValue.Str).value)
      assertEquals("", (d1.entries["content"] as MiniJsonValue.Str).value)

      val d2 = (((c2.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj).entries["delta"] as MiniJsonValue.Obj)
      assertEquals("plan", (d2.entries["reasoning_content"] as MiniJsonValue.Str).value)

      val d3 = (((c3.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj).entries["delta"] as MiniJsonValue.Obj)
      assertEquals("Hi ", (d3.entries["content"] as MiniJsonValue.Str).value)

      releaseSecondHalf.complete(Unit)

      val remaining = ArrayList<String>()
      while (true) {
        val ev = readNextSseEvent(input) ?: break
        remaining.add(ev)
      }

      assertEquals(5, remaining.size)
      val cEmoji = MiniJson.parse(remaining[0].removePrefix("data: ")) as MiniJsonValue.Obj
      val dEmoji = (((cEmoji.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj).entries["delta"] as MiniJsonValue.Obj)
      assertEquals("\uD83D\uDE00", (dEmoji.entries["content"] as MiniJsonValue.Str).value)

      val cTool = MiniJson.parse(remaining[1].removePrefix("data: ")) as MiniJsonValue.Obj
      val dTool = (((cTool.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj).entries["delta"] as MiniJsonValue.Obj)
      val tc0 = ((dTool.entries["tool_calls"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj)
      assertEquals("0", (tc0.entries["index"] as MiniJsonValue.Num).raw)

      val cFinish = MiniJson.parse(remaining[2].removePrefix("data: ")) as MiniJsonValue.Obj
      val chFinish = (cFinish.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj
      assertEquals("tool_calls", (chFinish.entries["finish_reason"] as MiniJsonValue.Str).value)
      assertEquals(MiniJsonValue.Null, cFinish.entries["usage"])

      val cUsage = MiniJson.parse(remaining[3].removePrefix("data: ")) as MiniJsonValue.Obj
      assertEquals(0, (cUsage.entries["choices"] as MiniJsonValue.Arr).items.size)
      val usage = cUsage.entries["usage"] as MiniJsonValue.Obj
      assertEquals("30", (usage.entries["total_tokens"] as MiniJsonValue.Num).raw)

      assertEquals("data: [DONE]", remaining[4])

      for (chunk in listOf(c1, c2, c3, cEmoji, cTool, cFinish, cUsage)) {
        assertEquals("chatcmpl-test-1", (chunk.entries["id"] as MiniJsonValue.Str).value)
        assertEquals("1700000500", (chunk.entries["created"] as MiniJsonValue.Num).raw)
        assertEquals("qwen3-4b", (chunk.entries["model"] as MiniJsonValue.Str).value)
      }
    }
  }

  @Test
  fun errorBeforeStartedBecomesHttpStatusWithRetryAfterAndGeneric500() {
    val backend = FakeBackend(
      chatHandler = { req ->
        if (req.model == "busy") {
          flow {
            throw ApiException(
              status = 429,
              type = "rate_limit_error",
              message = "Model is busy.",
              code = "server_busy",
              retryAfterSec = 7,
            )
          }
        } else {
          flow { throw IllegalStateException("SECRET_PROMPT_LEAK") }
        }
      },
    )
    val port = startServer(backend)

    val r429 = postChat(port, """{"model":"busy","messages":[{"role":"user","content":"hi"}],"stream":true}""")
    assertEquals(429, r429.statusCode)
    assertEquals("7", r429.header("retry-after"))
    val e429 = r429.json().entries["error"] as MiniJsonValue.Obj
    assertEquals("rate_limit_error", (e429.entries["type"] as MiniJsonValue.Str).value)

    val r500 = postChat(port, """{"model":"boom","messages":[{"role":"user","content":"hi"}]}""")
    assertEquals(500, r500.statusCode)
    assertFalse(r500.body.contains("SECRET_PROMPT_LEAK"))
    val e500 = r500.json().entries["error"] as MiniJsonValue.Obj
    assertEquals("server_error", (e500.entries["type"] as MiniJsonValue.Str).value)
  }

  @Test
  fun errorMidStreamEmitsSseErrorAndClosesWithoutDone() {
    val backend = FakeBackend(
      chatHandler = {
        flow {
          emit(ApiChatEvent.Started("qwen3-4b"))
          emit(ApiChatEvent.Content("partial"))
          throw ApiException(status = 500, type = "server_error", message = "Engine crashed.", code = "engine_error")
        }
      },
    )
    val port = startServer(backend)

    val res = postChat(port, """{"messages":[{"role":"user","content":"hi"}],"stream":true}""")
    assertEquals(200, res.statusCode)
    assertEquals("text/event-stream", res.header("content-type"))
    assertFalse(res.body.contains("[DONE]"))
    assertTrue(res.body.contains("\"error\""))
    assertTrue(res.body.contains("Engine crashed."))
  }

  @Test
  fun healthAnswersImmediatelyWhileChatIsRunning() {
    val chatRunning = CountDownLatch(1)
    val finishChat = CompletableDeferred<Unit>()
    val backend = FakeBackend(
      healthProvider = { ApiHealth(model = "qwen3-4b", backend = "vulkan", generating = true) },
      chatHandler = {
        flow {
          emit(ApiChatEvent.Started("qwen3-4b"))
          chatRunning.countDown()
          finishChat.await()
          emit(ApiChatEvent.Finished(ApiFinishReason.STOP, ApiUsage(1, 1)))
        }
      },
    )
    val port = startServer(backend)

    val chatThread = Thread {
      runCatching { postChat(port, """{"messages":[{"role":"user","content":"slow"}]}""") }
    }
    chatThread.start()
    assertTrue("Chat did not start in time", chatRunning.await(2, TimeUnit.SECONDS))

    val health = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n", timeoutMs = 1500)
    assertEquals(200, health.statusCode)
    assertEquals(true, (health.json().entries["generating"] as MiniJsonValue.Bool).value)

    finishChat.complete(Unit)
    chatThread.join(2000)
  }

  @Test
  fun disconnectCancelsStreamingNonStreamingAndQueuedSilentModel() {
    data class Case(val name: String, val stream: Boolean, val emitStarted: Boolean)

    val cases = listOf(
      Case("streaming", stream = true, emitStarted = true),
      Case("non-streaming-silent", stream = false, emitStarted = true),
      Case("queued-before-started", stream = true, emitStarted = false),
    )

    for (c in cases) {
      val entered = CountDownLatch(1)
      val cancelled = CountDownLatch(1)
      val backend = FakeBackend(
        chatHandler = {
          flow {
            try {
              if (c.emitStarted) {
                emit(ApiChatEvent.Started("qwen3-4b"))
              }
              entered.countDown()
              awaitCancellation()
            } catch (e: CancellationException) {
              cancelled.countDown()
              throw e
            }
          }
        },
      )
      val port = startServer(backend)
      try {
        val body = """{"messages":[{"role":"user","content":"wait"}],"stream":${c.stream}}"""
        val socket = Socket()
        socket.connect(InetSocketAddress("127.0.0.1", port), 2000)
        val req =
          "POST /v1/chat/completions HTTP/1.1\r\n" +
            "Host: 127.0.0.1:$port\r\n" +
            "Content-Length: ${body.length}\r\n\r\n" +
            body
        socket.getOutputStream().write(req.toByteArray(Charsets.UTF_8))
        socket.getOutputStream().flush()

        assertTrue("${c.name}: backend never entered", entered.await(2, TimeUnit.SECONDS))
        if (c.stream && c.emitStarted) {
          val input = BufferedInputStream(socket.getInputStream())
          readResponseHead(input)
          assertNotNull(readNextSseEvent(input))
        }
        socket.close()
        assertTrue("${c.name}: backend flow was not cancelled promptly", cancelled.await(2, TimeUnit.SECONDS))
      } finally {
        server?.stop()
        server = null
      }
    }
  }

  @Test
  fun rejectsBadHostAndBadOriginWith403AndNeverSendsCorsHeaders() {
    val port = startServer(FakeBackend())

    val missingHost = sendRaw(port, "GET /health HTTP/1.1\r\n\r\n")
    assertEquals(403, missingHost.statusCode)
    assertNotNull(missingHost.json().entries["error"])

    val badHost = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1.evil.com\r\n\r\n")
    assertEquals(403, badHost.statusCode)
    assertNotNull(badHost.json().entries["error"])

    val badOrigin = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nOrigin: https://evil.com\r\n\r\n")
    assertEquals(403, badOrigin.statusCode)
    assertFalse(badOrigin.headers.keys.any { it.startsWith("access-control-allow") })

    val nullOrigin = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nOrigin: null\r\n\r\n")
    assertEquals(403, nullOrigin.statusCode)

    val okOrigin = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nOrigin: http://localhost:3000\r\n\r\n")
    assertEquals(200, okOrigin.statusCode)
    assertFalse(okOrigin.headers.keys.any { it.startsWith("access-control-allow") })
  }

  @Test
  fun enforcesMaxConnectionsWith503() {
    val bothInBackend = CountDownLatch(2)
    val release = CompletableDeferred<Unit>()
    val backend = FakeBackend(
      chatHandler = {
        flow {
          emit(ApiChatEvent.Started("qwen3-4b"))
          bothInBackend.countDown()
          release.await()
          emit(ApiChatEvent.Finished(ApiFinishReason.STOP, ApiUsage(1, 1)))
        }
      },
    )
    val port = startServer(backend, limits = HttpLimits(maxConnections = 2))

    val t1 = Thread { runCatching { postChat(port, """{"messages":[{"role":"user","content":"1"}]}""") } }
    val t2 = Thread { runCatching { postChat(port, """{"messages":[{"role":"user","content":"2"}]}""") } }
    t1.start()
    t2.start()
    assertTrue("First two connections did not reach backend", bothInBackend.await(2, TimeUnit.SECONDS))

    val third = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(503, third.statusCode)
    assertNotNull(third.json().entries["error"])

    release.complete(Unit)
    t1.join(2000)
    t2.join(2000)

    val after = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(200, after.statusCode)
  }

  @Test
  fun stopDuringStreamCancelsRequestIsIdempotentAndAllowsImmediateRebind() {
    val streaming = CountDownLatch(1)
    val cancelled = CountDownLatch(1)
    val backend = FakeBackend(
      chatHandler = {
        flow {
          try {
            emit(ApiChatEvent.Started("qwen3-4b"))
            streaming.countDown()
            awaitCancellation()
          } catch (e: CancellationException) {
            cancelled.countDown()
            throw e
          }
        }
      },
    )
    val port = startServer(backend)

    val conflicting = LocalApiServer(FakeBackend())
    try {
      conflicting.start(port)
      fail("Expected IOException when port is already taken")
    } catch (_: IOException) {
      assertNull(conflicting.port)
    }

    val clientSocket = Socket()
    clientSocket.connect(InetSocketAddress("127.0.0.1", port), 2000)
    val body = """{"messages":[{"role":"user","content":"stream"}],"stream":true}"""
    clientSocket.getOutputStream().write(
      ("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nContent-Length: ${body.length}\r\n\r\n$body")
        .toByteArray(Charsets.UTF_8),
    )
    clientSocket.getOutputStream().flush()
    assertTrue(streaming.await(2, TimeUnit.SECONDS))

    val srv = server!!
    srv.stop()
    srv.stop()
    assertNull(srv.port)
    assertTrue("Stream was not cancelled on stop()", cancelled.await(2, TimeUnit.SECONDS))
    runCatching { clientSocket.close() }

    val rebound = LocalApiServer(FakeBackend())
    server = rebound
    assertEquals(port, rebound.start(port))
    val health = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
    assertEquals(200, health.statusCode)
  }

  @Test
  fun bindsStrictlyToIpv4LoopbackAndRefusesNonLoopbackInterfaces() {
    val port = startServer(FakeBackend())
    val bound = server!!.boundAddress
    assertNotNull(bound)
    assertTrue(bound is Inet4Address)
    assertTrue(bound!!.isLoopbackAddress)
    assertEquals("127.0.0.1", bound.hostAddress)

    val nonLoopback = ArrayList<java.net.InetAddress>()
    val ifaces = NetworkInterface.getNetworkInterfaces()
    while (ifaces != null && ifaces.hasMoreElements()) {
      val iface = ifaces.nextElement()
      if (!iface.isUp || iface.isLoopback) continue
      val addrs = iface.inetAddresses
      while (addrs.hasMoreElements()) {
        val addr = addrs.nextElement()
        if (!addr.isLoopbackAddress && !addr.isAnyLocalAddress && !addr.isLinkLocalAddress) {
          nonLoopback.add(addr)
        }
      }
    }

    for (addr in nonLoopback) {
      val failed = AtomicReference<Throwable?>()
      try {
        Socket().use { s ->
          s.connect(InetSocketAddress(addr, port), 1000)
        }
      } catch (e: IOException) {
        failed.set(e)
      }
      assertNotNull("Connection via non-loopback address ${addr.hostAddress} must be refused", failed.get())
    }
  }

  @Test
  fun startMethodNeverExposesNonLoopbackBindParameter() {
    val startMethods = LocalApiServer::class.java.declaredMethods.filter { it.name == "start" }
    assertEquals("LocalApiServer must expose only start(port: Int)", 1, startMethods.size)
    assertEquals(
      "LocalApiServer.start must never accept a bind host or address parameter",
      listOf(Int::class.javaPrimitiveType),
      startMethods[0].parameterTypes.toList(),
    )
  }

  @Test
  fun slowOrIdleClientDoesNotBlockOtherClientsAndChunkedPostWorks() {
    val port = startServer(FakeBackend(), limits = HttpLimits(readTimeoutMs = 5000))

    Socket().use { idle ->
      idle.connect(InetSocketAddress("127.0.0.1", port), 2000)
      idle.getOutputStream().write("GET /he".toByteArray(Charsets.US_ASCII))
      idle.getOutputStream().flush()

      val health = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n", timeoutMs = 1500)
      assertEquals(200, health.statusCode)

      val body = """{"messages":[{"role":"user","content":"hi"}],"stream":true}"""
      val chunked =
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: 127.0.0.1:$port\r\n" +
          "Transfer-Encoding: chunked\r\n\r\n" +
          Integer.toHexString(body.length) + "\r\n" + body + "\r\n0\r\n\r\n"
      val streamRes = sendRaw(port, chunked, timeoutMs = 2000)
      assertEquals(200, streamRes.statusCode)
      val events = streamRes.body.trim().split("\n\n")
      assertEquals(4, events.size)
      assertEquals("data: [DONE]", events.last())
      for (i in 0 until 3) {
        val obj = MiniJson.parse(events[i].removePrefix("data: ")) as MiniJsonValue.Obj
        assertFalse("usage should be omitted when include_usage is false", obj.entries.containsKey("usage"))
      }
    }
  }

  @Test
  fun stalledClientWriteCancelsFlowAndAllowsNextRequest() {
    val cancelled = CountDownLatch(1)
    val modelInUse = java.util.concurrent.atomic.AtomicBoolean(false)
    val chunk = "x".repeat(16 * 1024)
    val backend = FakeBackend(
      chatHandler = { req ->
        flow {
          if (!modelInUse.compareAndSet(false, true)) {
            throw ApiException(status = 429, type = "rate_limit_error", message = "Model locked.")
          }
          try {
            if (req.model == "flood") {
              emit(ApiChatEvent.Started("qwen3-4b"))
              while (true) {
                emit(ApiChatEvent.Content(chunk))
              }
            } else {
              emit(ApiChatEvent.Started("qwen3-4b"))
              emit(ApiChatEvent.Content("recovered"))
              emit(ApiChatEvent.Finished(ApiFinishReason.STOP, ApiUsage(4, 2)))
            }
          } finally {
            modelInUse.set(false)
            if (req.model == "flood") {
              cancelled.countDown()
            }
          }
        }
      },
    )
    val port = startServer(backend, limits = HttpLimits(writeStallMs = 200))

    val stalled = Socket()
    try {
      stalled.receiveBufferSize = 4096
      stalled.connect(InetSocketAddress("127.0.0.1", port), 2000)
      val body = """{"model":"flood","messages":[{"role":"user","content":"go"}],"stream":true}"""
      val req =
        "POST /v1/chat/completions HTTP/1.1\r\n" +
          "Host: 127.0.0.1:$port\r\n" +
          "Content-Length: ${body.length}\r\n\r\n" +
          body
      stalled.getOutputStream().write(req.toByteArray(Charsets.UTF_8))
      stalled.getOutputStream().flush()

      assertTrue("Stalled stream was not cancelled within timeout", cancelled.await(4, TimeUnit.SECONDS))

      val next = postChat(port, """{"model":"ok","messages":[{"role":"user","content":"ping"}]}""")
      assertEquals(200, next.statusCode)
      val choice = (next.json().entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj
      val msg = choice.entries["message"] as MiniJsonValue.Obj
      assertEquals("recovered", (msg.entries["content"] as MiniJsonValue.Str).value)
    } finally {
      runCatching { stalled.close() }
    }
  }

  @Test
  fun earlyErrorsWithLargePostBodyReturnResponseWithoutReset() {
    val port = startServer(FakeBackend())
    val largeBody = "a".repeat(100 * 1024)

    val req404 =
      "POST /v1/unknown-endpoint HTTP/1.1\r\n" +
        "Host: 127.0.0.1:$port\r\n" +
        "Content-Length: ${largeBody.length}\r\n\r\n" +
        largeBody
    val res404 = sendRaw(port, req404, timeoutMs = 5000)
    assertEquals(404, res404.statusCode)
    val err404 = res404.json().entries["error"] as MiniJsonValue.Obj
    assertEquals("not_found", (err404.entries["code"] as MiniJsonValue.Str).value)

    val req405 =
      "POST /health HTTP/1.1\r\n" +
        "Host: 127.0.0.1:$port\r\n" +
        "Content-Length: ${largeBody.length}\r\n\r\n" +
        largeBody
    val res405 = sendRaw(port, req405, timeoutMs = 5000)
    assertEquals(405, res405.statusCode)
    assertEquals("GET, HEAD", res405.header("allow"))
    val err405 = res405.json().entries["error"] as MiniJsonValue.Obj
    assertEquals("method_not_allowed", (err405.entries["code"] as MiniJsonValue.Str).value)
  }

  @Test
  fun tailscaleAndLanModesBindWildcardAndKeepLoopbackAuthFree() {
    for (mode in listOf(LocalServerAccess.TAILSCALE, LocalServerAccess.LAN)) {
      val port = startServer(
        backend = FakeBackend(),
        access = mode,
        tokenProvider = { "aegon_secret_token" },
      )
      try {
        val bound = server!!.boundAddress
        assertNotNull(bound)
        assertTrue("Expected wildcard bind for $mode, got $bound", bound!!.isAnyLocalAddress)

        val health = sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n")
        assertEquals(200, health.statusCode)
      } finally {
        server?.stop()
        server = null
      }
    }
  }

  @Test
  fun nonLoopbackPeerRequiresBearerTokenAcrossAllRoutesAndHonorsLiveRotation() {
    val token = AtomicReference("aegon_first_token")
    val port = startServer(
      backend = FakeBackend(),
      access = LocalServerAccess.TAILSCALE,
      tokenProvider = { token.get() },
      isLoopbackPeerCheck = { false },
    )

    val routes = listOf(
      "GET /",
      "GET /health",
      "GET /models",
      "POST /models/load",
      "POST /models/unload",
      "GET /models/sse",
      "GET /props",
      "GET /v1/models",
      "GET /v1/models/qwen3-4b",
      "POST /v1/chat/completions",
      "POST /chat/completions",
      "GET /unknown",
    )

    for (route in routes) {
      val missing = sendRaw(port, "$route HTTP/1.1\r\nHost: 100.64.0.1:$port\r\n\r\n")
      assertEquals("Route $route must reject missing token", 401, missing.statusCode)
      assertEquals("Bearer realm=\"aegon-bench\"", missing.header("www-authenticate"))
      val err = missing.json().entries["error"] as MiniJsonValue.Obj
      assertEquals("authentication_error", (err.entries["type"] as MiniJsonValue.Str).value)
      assertEquals("invalid_api_key", (err.entries["code"] as MiniJsonValue.Str).value)
    }

    val continueDenied = sendRaw(
      port,
      "POST /v1/chat/completions HTTP/1.1\r\n" +
        "Host: 100.64.0.1:$port\r\n" +
        "Expect: 100-continue\r\n" +
        "Content-Length: 2\r\n\r\n",
    )
    assertEquals(401, continueDenied.statusCode)
    assertFalse(continueDenied.statusLine.contains("100 Continue"))

    val okFirst = sendRaw(
      port,
      "GET /health HTTP/1.1\r\nHost: 100.64.0.1:$port\r\nAuthorization: Bearer aegon_first_token\r\n\r\n",
    )
    assertEquals(200, okFirst.statusCode)

    token.set("aegon_second_token")
    val staleDenied = sendRaw(
      port,
      "GET /health HTTP/1.1\r\nHost: 100.64.0.1:$port\r\nAuthorization: Bearer aegon_first_token\r\n\r\n",
    )
    assertEquals(401, staleDenied.statusCode)

    val okSecond = sendRaw(
      port,
      "GET /health HTTP/1.1\r\nHost: s24.tail123.ts.net:$port\r\nAuthorization: Bearer aegon_second_token\r\n\r\n",
    )
    assertEquals(200, okSecond.statusCode)

    token.set("")
    val emptyTokenDenied = sendRaw(
      port,
      "GET /health HTTP/1.1\r\nHost: 100.64.0.1:$port\r\nAuthorization: Bearer aegon_second_token\r\n\r\n",
    )
    assertEquals(401, emptyTokenDenied.statusCode)
  }

  @Test
  fun streamingChatEmitsKeepAlivePingWithoutCorruptingChunks() {
    val release = CompletableDeferred<Unit>()
    val backend = FakeBackend(
      chatHandler = {
        flow {
          emit(ApiChatEvent.Started("qwen3-4b"))
          release.await()
          emit(ApiChatEvent.Content("ok"))
          emit(ApiChatEvent.Finished(ApiFinishReason.STOP, ApiUsage(4, 1)))
        }
      },
    )
    val port = startServer(backend, limits = HttpLimits(sseKeepAliveMs = 80L))
    val body = """{"messages":[{"role":"user","content":"hi"}],"stream":true}"""

    Socket().use { socket ->
      socket.soTimeout = 5000
      socket.connect(InetSocketAddress("127.0.0.1", port), 2000)
      val out = socket.getOutputStream()
      val input = BufferedInputStream(socket.getInputStream())
      out.write(
        (
          "POST /v1/chat/completions HTTP/1.1\r\n" +
            "Host: 127.0.0.1:$port\r\n" +
            "Content-Length: ${body.length}\r\n\r\n" +
            body
          ).toByteArray(Charsets.UTF_8),
      )
      out.flush()

      val (statusLine, _) = readResponseHead(input)
      assertTrue(statusLine.startsWith("HTTP/1.1 200"))

      val roleEvent = readNextSseEvent(input)!!
      assertTrue(roleEvent.startsWith("data: "))

      val pingEvent = readNextSseEvent(input)!!
      assertEquals(": ping", pingEvent)

      release.complete(Unit)

      val rest = ArrayList<String>()
      while (true) {
        val ev = readNextSseEvent(input) ?: break
        if (ev != ": ping") rest.add(ev)
      }
      assertEquals(3, rest.size)
      val contentObj = MiniJson.parse(rest[0].removePrefix("data: ")) as MiniJsonValue.Obj
      val delta = ((contentObj.entries["choices"] as MiniJsonValue.Arr).items[0] as MiniJsonValue.Obj).entries["delta"] as MiniJsonValue.Obj
      assertEquals("ok", (delta.entries["content"] as MiniJsonValue.Str).value)
      assertEquals("data: [DONE]", rest.last())
    }
  }

  @Test
  fun dropsAcceptedSocketWhenAcceptedSocketCheckRejectsIt() {
    val rejectedCount = java.util.concurrent.atomic.AtomicInteger(0)
    val port = startServer(
      backend = FakeBackend(),
      access = LocalServerAccess.TAILSCALE,
      tokenProvider = { "aegon_token" },
      acceptedSocketCheck = { _, _, _ ->
        rejectedCount.incrementAndGet()
        false
      },
    )

    Socket().use { socket ->
      socket.soTimeout = 2000
      socket.connect(InetSocketAddress("127.0.0.1", port), 2000)
      socket.getOutputStream().write("GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n".toByteArray(Charsets.UTF_8))
      socket.getOutputStream().flush()
      val n = try {
        socket.getInputStream().read()
      } catch (_: IOException) {
        -1
      }
      assertEquals(-1, n)
    }
    assertTrue(rejectedCount.get() >= 1)
  }

  @Test
  fun slowDripHeadersTimeOutByTotalDeadlineAndReleaseSlot() {
    val port = startServer(
      backend = FakeBackend(),
      limits = HttpLimits(maxConnections = 1, readTimeoutMs = 150),
    )

    val slowSocket = Socket()
    try {
      slowSocket.soTimeout = 1000
      slowSocket.connect(InetSocketAddress("127.0.0.1", port), 2000)
      val out = slowSocket.getOutputStream()
      val drip = "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nX-Slow: ".toByteArray(Charsets.US_ASCII)
      out.write(drip)
      out.flush()

      val startMs = System.currentTimeMillis()
      while (System.currentTimeMillis() - startMs < 400) {
        try {
          out.write('a'.code)
          out.flush()
        } catch (_: IOException) {
          break
        }
        Thread.sleep(30)
      }

      val deadline = System.currentTimeMillis() + 2000
      var health: RawResponse? = null
      while (System.currentTimeMillis() < deadline) {
        val attempt = runCatching {
          sendRaw(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:$port\r\n\r\n", timeoutMs = 1000)
        }.getOrNull()
        if (attempt != null && attempt.statusCode == 200) {
          health = attempt
          break
        }
        Thread.sleep(25)
      }
      assertNotNull("Expected server to close slow-drip header connection and accept next request", health)
      assertEquals(200, health!!.statusCode)
    } finally {
      runCatching { slowSocket.close() }
    }
  }
}
