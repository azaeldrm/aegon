package dev.aegon.chat.server

import java.io.BufferedInputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketTimeoutException
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Pure-Kotlin HTTP/1.1 + SSE server bound strictly to IPv4 loopback (`127.0.0.1`).
 * Never exposes a parameter or overload to bind to any other address.
 */
internal class LocalApiServer(
  private val backend: ApiBackend,
  private val limits: HttpLimits = HttpLimits(),
  private val nowSec: () -> Long = { System.currentTimeMillis() / 1000L },
  private val newId: () -> String = { "chatcmpl-${UUID.randomUUID().toString().replace("-", "")}" },
) {
  private class RunState(
    val serverSocket: ServerSocket,
    val scope: CoroutineScope,
    val acceptThread: Thread,
    val activeSockets: MutableSet<Socket> = ConcurrentHashMap.newKeySet(),
    val activeConnections: AtomicInteger = AtomicInteger(0),
  )

  private val lock = Any()
  private var runState: RunState? = null

  val port: Int?
    get() = synchronized(lock) { runState?.serverSocket?.localPort }

  internal val boundAddress: InetAddress?
    get() = synchronized(lock) { runState?.serverSocket?.inetAddress }

  /** Binds to `127.0.0.1:<port>` (0 for ephemeral) and starts accepting connections. */
  fun start(port: Int): Int {
    synchronized(lock) {
      if (runState != null) {
        throw IllegalStateException("LocalApiServer is already running.")
      }
      // Explicitly IPv4 127.0.0.1; InetAddress.getLoopbackAddress() can resolve to ::1 on Android.
      val loopback = InetAddress.getByAddress("localhost", byteArrayOf(127, 0, 0, 1))
      val ss = ServerSocket()
      try {
        ss.reuseAddress = true
        ss.bind(InetSocketAddress(loopback, port), 50)
      } catch (e: Throwable) {
        runCatching { ss.close() }
        throw e
      }

      val serverScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
      lateinit var state: RunState
      val thread = Thread({ acceptLoop(state) }, "aegon-local-api-accept").apply {
        isDaemon = true
      }
      state = RunState(serverSocket = ss, scope = serverScope, acceptThread = thread)
      runState = state
      thread.start()
      return ss.localPort
    }
  }

  /** Closes the listener and all active connections, cancelling in-flight requests. Idempotent. */
  fun stop() {
    val state = synchronized(lock) {
      val current = runState
      runState = null
      current
    } ?: return

    runCatching { state.serverSocket.close() }
    state.scope.cancel(CancellationException("Server stopped"))
    for (socket in state.activeSockets) {
      runCatching { socket.close() }
    }
    state.activeSockets.clear()
    if (state.acceptThread !== Thread.currentThread()) {
      runCatching { state.acceptThread.join(1000L) }
    }
  }

  private fun acceptLoop(state: RunState) {
    val ss = state.serverSocket
    val serverScope = state.scope
    while (!ss.isClosed && serverScope.isActive) {
      val socket = try {
        ss.accept()
      } catch (_: IOException) {
        break
      }

      val remoteAddr = socket.inetAddress
      if (remoteAddr == null || !remoteAddr.isLoopbackAddress) {
        runCatching { socket.close() }
        continue
      }

      if (!tryAcquireConnectionSlot(state.activeConnections)) {
        serverScope.launch { rejectOverloaded(socket) }
        continue
      }

      state.activeSockets.add(socket)
      try {
        serverScope.launch {
          try {
            handleConnection(socket)
          } finally {
            state.activeSockets.remove(socket)
            state.activeConnections.decrementAndGet()
            runCatching { socket.close() }
          }
        }
      } catch (_: Throwable) {
        state.activeSockets.remove(socket)
        state.activeConnections.decrementAndGet()
        runCatching { socket.close() }
      }
    }
  }

  private fun tryAcquireConnectionSlot(counter: AtomicInteger): Boolean {
    while (true) {
      val current = counter.get()
      if (current >= limits.maxConnections) return false
      if (counter.compareAndSet(current, current + 1)) return true
    }
  }

  private fun rejectOverloaded(socket: Socket) {
    try {
      socket.tcpNoDelay = true
      val body = OpenAiJson.encodeError(
        message = "Too many concurrent connections.",
        type = "server_error",
        code = "server_overloaded",
      )
      HttpProtocol.writeJsonResponse(socket.getOutputStream(), status = 503, jsonBody = body)
      drainAndCloseWrite(socket, socket.getInputStream())
    } catch (_: IOException) {
      // Peer already closed.
    } finally {
      runCatching { socket.close() }
    }
  }

  private suspend fun handleConnection(socket: Socket) {
    val input = try {
      socket.soTimeout = limits.readTimeoutMs
      socket.tcpNoDelay = true
      BufferedInputStream(socket.getInputStream(), 8192)
    } catch (_: IOException) {
      return
    }

    try {
      val output = socket.getOutputStream()

      val head = try {
        HttpProtocol.readRequestHead(input, limits) ?: return
      } catch (e: ApiException) {
        writeApiError(output, e, headOnly = false)
        drainAndCloseWrite(socket, input)
        return
      } catch (_: SocketTimeoutException) {
        return
      }

      val headOnly = head.method == "HEAD"

      try {
        HttpProtocol.validateHostAndOrigin(head)
      } catch (e: ApiException) {
        writeApiError(output, e, headOnly = headOnly)
        drainAndCloseWrite(socket, input)
        return
      }

      val normalizedPath = if (head.path.length > 1 && head.path.endsWith('/')) {
        head.path.dropLast(1)
      } else {
        head.path
      }

      when {
        normalizedPath == "/" || normalizedPath == "/health" -> {
          if (!requireMethods(head, output, headOnly, "GET", "HEAD")) {
            drainAndCloseWrite(socket, input)
            return
          }
          val health = backend.health()
          HttpProtocol.writeJsonResponse(
            output = output,
            status = 200,
            jsonBody = OpenAiJson.encodeHealth(health),
            headOnly = headOnly,
          )
          if (head.framing != BodyFraming.None) drainAndCloseWrite(socket, input)
        }

        normalizedPath == "/v1/models" -> {
          if (!requireMethods(head, output, headOnly, "GET", "HEAD")) {
            drainAndCloseWrite(socket, input)
            return
          }
          val models = backend.models()
          HttpProtocol.writeJsonResponse(
            output = output,
            status = 200,
            jsonBody = OpenAiJson.encodeModelList(models),
            headOnly = headOnly,
          )
          if (head.framing != BodyFraming.None) drainAndCloseWrite(socket, input)
        }

        normalizedPath.startsWith("/v1/models/") -> {
          val encodedId = normalizedPath.removePrefix("/v1/models/")
          if (encodedId.isEmpty() || encodedId.contains('/')) {
            writeNotFound(output, headOnly)
            drainAndCloseWrite(socket, input)
            return
          }
          if (!requireMethods(head, output, headOnly, "GET", "HEAD")) {
            drainAndCloseWrite(socket, input)
            return
          }
          val modelId = HttpProtocol.percentDecode(encodedId)
          if (modelId == null) {
            writeApiError(
              output,
              ApiException(400, "invalid_request_error", "Invalid percent-encoding in model id."),
              headOnly = headOnly,
            )
            drainAndCloseWrite(socket, input)
            return
          }
          val model = backend.models().firstOrNull { it.id == modelId }
          if (model == null) {
            writeApiError(
              output,
              ApiException(404, "invalid_request_error", "Model '$modelId' not found.", code = "model_not_found"),
              headOnly = headOnly,
            )
            drainAndCloseWrite(socket, input)
            return
          }
          HttpProtocol.writeJsonResponse(
            output = output,
            status = 200,
            jsonBody = OpenAiJson.encodeModel(model),
            headOnly = headOnly,
          )
          if (head.framing != BodyFraming.None) drainAndCloseWrite(socket, input)
        }

        normalizedPath == "/v1/chat/completions" -> {
          if (!requireMethods(head, output, headOnly, "POST")) {
            drainAndCloseWrite(socket, input)
            return
          }
          val bodyBytes = try {
            HttpProtocol.readRequestBody(head, input, output, limits)
          } catch (e: ApiException) {
            writeApiError(output, e, headOnly = false)
            drainAndCloseWrite(socket, input)
            return
          } catch (_: SocketTimeoutException) {
            return
          }

          val chatRequest = try {
            val bodyText = HttpProtocol.decodeUtf8Strict(bodyBytes)
            OpenAiJson.decodeChatRequest(bodyText)
          } catch (e: ApiException) {
            writeApiError(output, e, headOnly = false)
            drainAndCloseWrite(socket, input)
            return
          }

          handleChatWithDisconnectWatch(socket, input, output, chatRequest)
        }

        else -> {
          writeNotFound(output, headOnly)
          drainAndCloseWrite(socket, input)
        }
      }
    } catch (e: CancellationException) {
      throw e
    } catch (e: ApiException) {
      runCatching {
        writeApiError(socket.getOutputStream(), e, headOnly = false)
        drainAndCloseWrite(socket, input)
      }
    } catch (_: IOException) {
      // Client disconnected or socket closed during shutdown.
    } catch (_: Throwable) {
      runCatching {
        writeInternalError(socket.getOutputStream(), headOnly = false)
        drainAndCloseWrite(socket, input)
      }
    }
  }

  private suspend fun handleChatWithDisconnectWatch(
    socket: Socket,
    input: BufferedInputStream,
    output: OutputStream,
    request: ApiChatRequest,
  ) {
    val writeStartNanos = AtomicLong(0L)
    val trackedOutput = StallTrackingOutputStream(output, writeStartNanos)
    coroutineScope {
      val chatJob = launch {
        runChatRequest(trackedOutput, request)
      }
      val watcher = launch(Dispatchers.IO) {
        watchForDisconnectOrStall(socket, input, writeStartNanos, isActive = { isActive }) { reason ->
          chatJob.cancel(CancellationException(reason))
          // Close immediately so any blocked socket.write unblocks right away.
          runCatching { socket.close() }
        }
      }
      try {
        chatJob.join()
      } finally {
        watcher.cancel()
        // Close socket immediately after the response is flushed so the watcher unblocks right away.
        runCatching { socket.close() }
      }
    }
  }

  private fun watchForDisconnectOrStall(
    socket: Socket,
    input: BufferedInputStream,
    writeStartNanos: AtomicLong,
    isActive: () -> Boolean,
    onAbort: (String) -> Unit,
  ) {
    val stallLimitNanos = limits.writeStallMs.toLong() * 1_000_000L
    val pollMs = minOf(DISCONNECT_POLL_MS, maxOf(20, limits.writeStallMs / 2))
    try {
      socket.soTimeout = pollMs
      val discard = ByteArray(256)
      while (isActive() && !socket.isClosed) {
        val started = writeStartNanos.get()
        if (started != 0L && stallLimitNanos > 0L && System.nanoTime() - started >= stallLimitNanos) {
          onAbort("Client write stalled")
          return
        }
        try {
          val n = input.read(discard)
          if (n < 0) {
            onAbort("Client disconnected")
            return
          }
          // Ignore stray extra bytes sent by the client.
        } catch (_: SocketTimeoutException) {
          // Periodic wakeup to check for write stalls or normal chat completion.
        }
      }
    } catch (_: IOException) {
      if (isActive() && !socket.isClosed) {
        onAbort("Client disconnected")
      }
    }
  }

  private class StallTrackingOutputStream(
    private val delegate: OutputStream,
    private val writeStartNanos: AtomicLong,
  ) : OutputStream() {
    private inline fun tracked(block: () -> Unit) {
      val now = System.nanoTime()
      writeStartNanos.set(if (now == 0L) 1L else now)
      try {
        block()
      } finally {
        writeStartNanos.set(0L)
      }
    }

    override fun write(b: Int) = tracked { delegate.write(b) }
    override fun write(b: ByteArray) = tracked { delegate.write(b) }
    override fun write(b: ByteArray, off: Int, len: Int) = tracked { delegate.write(b, off, len) }
    override fun flush() = tracked { delegate.flush() }
    override fun close() = delegate.close()
  }

  private suspend fun runChatRequest(output: OutputStream, request: ApiChatRequest) {
    val id = newId()
    val created = nowSec()
    var startedModel: String? = null
    var headersSent = false

    val contentBuf = SurrogateBuffer()
    val reasoningBuf = SurrogateBuffer()
    val fullContent = StringBuilder()
    val fullReasoning = StringBuilder()
    val toolCalls = ArrayList<ApiToolCall>()
    var finished: ApiChatEvent.Finished? = null

    fun writeStream(block: () -> Unit) {
      try {
        block()
      } catch (e: IOException) {
        // Convert broken/stalled socket writes into CancellationException so upstream flows cancel cleanly.
        throw CancellationException("Client write failed", e)
      }
    }

    try {
      backend.chat(request).collect { event ->
        when (event) {
          is ApiChatEvent.Started -> {
            startedModel = event.modelId
            if (request.stream) {
              writeStream {
                HttpProtocol.writeSseHeaders(output)
                headersSent = true
                HttpProtocol.writeSseEvent(
                  output,
                  OpenAiJson.encodeStreamRoleChunk(id, created, event.modelId, request.includeUsage),
                )
              }
            }
          }

          is ApiChatEvent.Content -> {
            val safe = contentBuf.push(event.text)
            if (safe.isNotEmpty()) {
              if (request.stream) {
                val modelId = startedModel ?: return@collect
                writeStream {
                  HttpProtocol.writeSseEvent(
                    output,
                    OpenAiJson.encodeStreamContentChunk(id, created, modelId, safe, request.includeUsage),
                  )
                }
              } else {
                fullContent.append(safe)
              }
            }
          }

          is ApiChatEvent.Reasoning -> {
            val safe = reasoningBuf.push(event.text)
            if (safe.isNotEmpty()) {
              if (request.stream) {
                val modelId = startedModel ?: return@collect
                writeStream {
                  HttpProtocol.writeSseEvent(
                    output,
                    OpenAiJson.encodeStreamReasoningChunk(id, created, modelId, safe, request.includeUsage),
                  )
                }
              } else {
                fullReasoning.append(safe)
              }
            }
          }

          is ApiChatEvent.ToolCall -> {
            if (request.stream) {
              val modelId = startedModel ?: return@collect
              writeStream {
                HttpProtocol.writeSseEvent(
                  output,
                  OpenAiJson.encodeStreamToolCallChunk(
                    id = id,
                    createdSec = created,
                    modelId = modelId,
                    index = event.index,
                    call = event.call,
                    includeUsage = request.includeUsage,
                  ),
                )
              }
            } else {
              toolCalls.add(event.call)
            }
          }

          is ApiChatEvent.Finished -> {
            finished = event
            val trailingReasoning = reasoningBuf.flush()
            val trailingContent = contentBuf.flush()
            if (request.stream) {
              val modelId = startedModel ?: return@collect
              writeStream {
                if (trailingReasoning.isNotEmpty()) {
                  HttpProtocol.writeSseEvent(
                    output,
                    OpenAiJson.encodeStreamReasoningChunk(id, created, modelId, trailingReasoning, request.includeUsage),
                  )
                }
                if (trailingContent.isNotEmpty()) {
                  HttpProtocol.writeSseEvent(
                    output,
                    OpenAiJson.encodeStreamContentChunk(id, created, modelId, trailingContent, request.includeUsage),
                  )
                }
                HttpProtocol.writeSseEvent(
                  output,
                  OpenAiJson.encodeStreamFinishChunk(id, created, modelId, event.reason, request.includeUsage),
                )
                if (request.includeUsage) {
                  HttpProtocol.writeSseEvent(
                    output,
                    OpenAiJson.encodeStreamUsageChunk(id, created, modelId, event.usage),
                  )
                }
                HttpProtocol.writeSseEvent(output, "[DONE]")
              }
            } else {
              fullReasoning.append(trailingReasoning)
              fullContent.append(trailingContent)
            }
          }
        }
      }
    } catch (e: CancellationException) {
      throw e
    } catch (_: IOException) {
      // Peer closed connection while writing.
      return
    } catch (e: ApiException) {
      if (headersSent) {
        runCatching { HttpProtocol.writeSseEvent(output, OpenAiJson.encodeError(e)) }
      } else {
        writeApiError(output, e, headOnly = false)
      }
      return
    } catch (_: Throwable) {
      val errJson = OpenAiJson.encodeError(
        message = "Internal server error.",
        type = "server_error",
      )
      if (headersSent) {
        runCatching { HttpProtocol.writeSseEvent(output, errJson) }
      } else {
        HttpProtocol.writeJsonResponse(output, status = 500, jsonBody = errJson)
      }
      return
    }

    val modelId = startedModel
    val done = finished
    if (modelId == null || done == null) {
      val errJson = OpenAiJson.encodeError(
        message = "Internal server error.",
        type = "server_error",
      )
      if (headersSent) {
        runCatching { HttpProtocol.writeSseEvent(output, errJson) }
      } else {
        HttpProtocol.writeJsonResponse(output, status = 500, jsonBody = errJson)
      }
      return
    }

    if (!request.stream) {
      val json = OpenAiJson.encodeChatCompletion(
        id = id,
        createdSec = created,
        modelId = modelId,
        content = fullContent.toString(),
        reasoning = fullReasoning.toString(),
        toolCalls = toolCalls,
        finishReason = done.reason,
        usage = done.usage,
      )
      HttpProtocol.writeJsonResponse(output, status = 200, jsonBody = json)
    }
  }

  private fun requireMethods(
    head: HttpRequestHead,
    output: OutputStream,
    headOnly: Boolean,
    vararg allowed: String,
  ): Boolean {
    if (allowed.contains(head.method)) return true
    val allowHeader = allowed.joinToString(", ")
    val body = OpenAiJson.encodeError(
      message = "Method ${head.method} not allowed.",
      type = "invalid_request_error",
      code = "method_not_allowed",
    )
    HttpProtocol.writeJsonResponse(
      output = output,
      status = 405,
      jsonBody = body,
      headOnly = headOnly,
      extraHeaders = listOf("Allow" to allowHeader),
    )
    return false
  }

  private fun writeNotFound(output: OutputStream, headOnly: Boolean) {
    val body = OpenAiJson.encodeError(
      message = "Unknown endpoint.",
      type = "invalid_request_error",
      code = "not_found",
    )
    HttpProtocol.writeJsonResponse(output, status = 404, jsonBody = body, headOnly = headOnly)
  }

  private fun writeApiError(output: OutputStream, e: ApiException, headOnly: Boolean) {
    val extra = if (e.retryAfterSec != null) {
      listOf("Retry-After" to e.retryAfterSec.toString())
    } else {
      emptyList()
    }
    HttpProtocol.writeJsonResponse(
      output = output,
      status = e.status,
      jsonBody = OpenAiJson.encodeError(e),
      headOnly = headOnly,
      extraHeaders = extra,
    )
  }

  private fun writeInternalError(output: OutputStream, headOnly: Boolean) {
    val body = OpenAiJson.encodeError(
      message = "Internal server error.",
      type = "server_error",
    )
    HttpProtocol.writeJsonResponse(output, status = 500, jsonBody = body, headOnly = headOnly)
  }

  /**
   * Half-closes the write side and drains unread request bytes (bounded in both bytes and wall time)
   * so closing the socket after an early error response does not trigger a TCP RST that discards it.
   */
  private fun drainAndCloseWrite(socket: Socket, input: InputStream) {
    runCatching { socket.shutdownOutput() }
    val deadlineNanos = System.nanoTime() + DRAIN_MAX_MS * 1_000_000L
    val buf = ByteArray(8192)
    var drained = 0
    runCatching {
      while (drained < DRAIN_MAX_BYTES) {
        val remainingMs = (deadlineNanos - System.nanoTime()) / 1_000_000L
        if (remainingMs <= 0L) break
        socket.soTimeout = remainingMs.coerceAtMost(DRAIN_SLICE_MS.toLong()).toInt().coerceAtLeast(1)
        val n = try {
          input.read(buf)
        } catch (_: SocketTimeoutException) {
          break
        }
        if (n < 0) break
        drained += n
      }
    }
  }

  private companion object {
    const val DISCONNECT_POLL_MS = 200
    const val DRAIN_MAX_BYTES = 1024 * 1024
    const val DRAIN_MAX_MS = 500L
    const val DRAIN_SLICE_MS = 100
  }
}
