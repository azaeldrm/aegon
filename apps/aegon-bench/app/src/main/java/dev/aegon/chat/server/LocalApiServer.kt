package dev.aegon.chat.server

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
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
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

internal class LocalApiServer(
  private val backend: ApiBackend,
  private val limits: HttpLimits = HttpLimits(),
  private val nowSec: () -> Long = { System.currentTimeMillis() / 1000L },
  private val newId: () -> String = { "chatcmpl-${UUID.randomUUID().toString().replace("-", "")}" },
) {
  private class RunState(
    val serverSocket: ServerSocket,
    val serverSocketV6: ServerSocket?,
    val scope: CoroutineScope,
    val acceptThread: Thread,
    val acceptThreadV6: Thread?,
    val activeSockets: MutableSet<Socket> = ConcurrentHashMap.newKeySet(),
    val activeConnections: AtomicInteger = AtomicInteger(0),
    val activeSseConnections: AtomicInteger = AtomicInteger(0),
  )

  private val lock = Any()
  private var runState: RunState? = null

  val port: Int?
    get() = synchronized(lock) { runState?.serverSocket?.localPort }

  internal val boundAddress: InetAddress?
    get() = synchronized(lock) { runState?.serverSocket?.inetAddress }

  internal val boundIpv6Address: InetAddress?
    get() = synchronized(lock) { runState?.serverSocketV6?.inetAddress }

  fun start(port: Int): Int {
    synchronized(lock) {
      if (runState != null) {
        throw IllegalStateException("LocalApiServer is already running.")
      }
      val loopback = InetAddress.getByAddress("localhost", byteArrayOf(127, 0, 0, 1))
      val ss = ServerSocket()
      try {
        ss.reuseAddress = true
        ss.bind(InetSocketAddress(loopback, port), 50)
      } catch (e: Throwable) {
        runCatching { ss.close() }
        throw e
      }

      val actualPort = ss.localPort
      val ssV6 = bindIpv6LoopbackBestEffort(actualPort)

      val serverScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
      lateinit var state: RunState
      val thread = Thread({ acceptLoop(state, ss) }, "aegon-local-api-accept").apply {
        isDaemon = true
      }
      val threadV6 = if (ssV6 != null) {
        Thread({ acceptLoop(state, ssV6) }, "aegon-local-api-accept-v6").apply {
          isDaemon = true
        }
      } else {
        null
      }
      state = RunState(
        serverSocket = ss,
        serverSocketV6 = ssV6,
        scope = serverScope,
        acceptThread = thread,
        acceptThreadV6 = threadV6,
      )
      runState = state
      thread.start()
      threadV6?.start()
      return actualPort
    }
  }

  fun stop() {
    val state = synchronized(lock) {
      val current = runState
      runState = null
      current
    } ?: return

    runCatching { state.serverSocket.close() }
    runCatching { state.serverSocketV6?.close() }
    state.scope.cancel(CancellationException("Server stopped"))
    for (socket in state.activeSockets) {
      runCatching { socket.close() }
    }
    state.activeSockets.clear()
    if (state.acceptThread !== Thread.currentThread()) {
      runCatching { state.acceptThread.join(1000L) }
    }
    val v6Thread = state.acceptThreadV6
    if (v6Thread != null && v6Thread !== Thread.currentThread()) {
      runCatching { v6Thread.join(1000L) }
    }
  }

  private fun bindIpv6LoopbackBestEffort(port: Int): ServerSocket? {
    val loopbackV6 = try {
      InetAddress.getByAddress(
        "localhost",
        byteArrayOf(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1),
      )
    } catch (_: Throwable) {
      return null
    }
    val ss = ServerSocket()
    return try {
      ss.reuseAddress = true
      ss.bind(InetSocketAddress(loopbackV6, port), 50)
      ss
    } catch (_: Throwable) {
      runCatching { ss.close() }
      null
    }
  }

  private fun acceptLoop(state: RunState, ss: ServerSocket) {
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

      if (!tryAcquireSlot(state.activeConnections, limits.maxConnections)) {
        serverScope.launch { rejectOverloaded(socket, "Too many concurrent connections.") }
        continue
      }

      state.activeSockets.add(socket)
      try {
        serverScope.launch {
          val transferredToSse = AtomicBoolean(false)
          try {
            handleConnection(state, socket, transferredToSse)
          } finally {
            state.activeSockets.remove(socket)
            if (transferredToSse.get()) {
              state.activeSseConnections.decrementAndGet()
            } else {
              state.activeConnections.decrementAndGet()
            }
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

  private fun tryAcquireSlot(counter: AtomicInteger, limit: Int): Boolean {
    while (true) {
      val current = counter.get()
      if (current >= limit) return false
      if (counter.compareAndSet(current, current + 1)) return true
    }
  }

  private fun rejectOverloaded(socket: Socket, message: String) {
    try {
      socket.tcpNoDelay = true
      val body = OpenAiJson.encodeError(
        message = message,
        type = "server_error",
        code = "server_overloaded",
      )
      HttpProtocol.writeJsonResponse(socket.getOutputStream(), status = 503, jsonBody = body)
      drainAndCloseWrite(socket, socket.getInputStream())
    } catch (_: IOException) {
    } finally {
      runCatching { socket.close() }
    }
  }

  private suspend fun handleConnection(
    state: RunState,
    socket: Socket,
    transferredToSse: AtomicBoolean,
  ) {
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

        normalizedPath == "/models" -> {
          if (head.method == "POST") {
            val err = ApiException(
              status = 501,
              type = "invalid_request_error",
              message = "Model downloads are not supported via this endpoint. Download models in Aegon Bench.",
              code = "not_implemented",
            )
            writeApiError(output, err, headOnly = false)
            drainAndCloseWrite(socket, input)
            return
          }
          if (!requireMethods(head, output, headOnly, "GET", "HEAD")) {
            drainAndCloseWrite(socket, input)
            return
          }
          val query = HttpProtocol.parseQueryParams(head.rawTarget)
          val reload = query["reload"]?.let { it == "1" || it.equals("true", ignoreCase = true) } ?: false
          val models = backend.models(reload)
          HttpProtocol.writeJsonResponse(
            output = output,
            status = 200,
            jsonBody = OpenAiJson.encodeModelList(models),
            headOnly = headOnly,
          )
          if (head.framing != BodyFraming.None) drainAndCloseWrite(socket, input)
        }

        normalizedPath == "/models/load" -> {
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

          val modelId = try {
            val bodyText = HttpProtocol.decodeUtf8Strict(bodyBytes)
            OpenAiJson.decodeModelActionRequest(bodyText)
          } catch (e: ApiException) {
            writeApiError(output, e, headOnly = false)
            drainAndCloseWrite(socket, input)
            return
          }

          backend.loadModel(modelId)
          HttpProtocol.writeJsonResponse(
            output = output,
            status = 200,
            jsonBody = OpenAiJson.encodeModelActionSuccess(),
          )
        }

        normalizedPath == "/models/unload" -> {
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

          val modelId = try {
            val bodyText = HttpProtocol.decodeUtf8Strict(bodyBytes)
            OpenAiJson.decodeModelActionRequest(bodyText)
          } catch (e: ApiException) {
            writeApiError(output, e, headOnly = false)
            drainAndCloseWrite(socket, input)
            return
          }

          backend.unloadModel(modelId)
          HttpProtocol.writeJsonResponse(
            output = output,
            status = 200,
            jsonBody = OpenAiJson.encodeModelActionSuccess(),
          )
        }

        normalizedPath == "/models/sse" -> {
          if (!requireMethods(head, output, headOnly, "GET")) {
            drainAndCloseWrite(socket, input)
            return
          }
          if (!tryAcquireSlot(state.activeSseConnections, limits.maxSseConnections)) {
            writeApiError(
              output,
              ApiException(
                status = 503,
                type = "server_error",
                message = "Too many concurrent SSE connections.",
                code = "server_overloaded",
              ),
              headOnly = false,
            )
            drainAndCloseWrite(socket, input)
            return
          }
          transferredToSse.set(true)
          state.activeConnections.decrementAndGet()
          handleModelSse(socket, input, output)
        }

        normalizedPath == "/props" -> {
          if (!requireMethods(head, output, headOnly, "GET", "HEAD")) {
            drainAndCloseWrite(socket, input)
            return
          }
          val query = HttpProtocol.parseQueryParams(head.rawTarget)
          val modelId = query["model"]?.takeIf { it.isNotEmpty() }
          val props = backend.props(modelId)
          HttpProtocol.writeJsonResponse(
            output = output,
            status = 200,
            jsonBody = OpenAiJson.encodeProps(props),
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

        normalizedPath == "/v1/chat/completions" || normalizedPath == "/chat/completions" -> {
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
    } catch (_: Throwable) {
      runCatching {
        writeInternalError(socket.getOutputStream(), headOnly = false)
        drainAndCloseWrite(socket, input)
      }
    }
  }

  private suspend fun handleModelSse(
    socket: Socket,
    input: BufferedInputStream,
    output: OutputStream,
  ) {
    try {
      HttpProtocol.writeSseHeaders(output)
    } catch (_: IOException) {
      return
    }
    val writeLock = Any()
    val writeStartNanos = AtomicLong(0L)
    val trackedOutput = StallTrackingOutputStream(output, writeStartNanos)

    coroutineScope {
      val sseJob = launch {
        try {
          backend.modelEvents().collect { event ->
            val payload = OpenAiJson.encodeModelStatusEvent(event)
            synchronized(writeLock) {
              HttpProtocol.writeSseEvent(trackedOutput, payload)
            }
          }
          awaitCancellation()
        } catch (_: IOException) {
        }
      }
      val keepAliveJob = if (limits.sseKeepAliveMs > 0L) {
        launch(Dispatchers.IO) {
          try {
            while (isActive) {
              delay(limits.sseKeepAliveMs)
              synchronized(writeLock) {
                HttpProtocol.writeSseComment(trackedOutput, "ping")
              }
            }
          } catch (_: IOException) {
            sseJob.cancel(CancellationException("SSE write failed"))
          }
        }
      } else {
        null
      }
      val watcher = launch(Dispatchers.IO) {
        watchForDisconnectOrStall(socket, input, writeStartNanos, isActive = { isActive }) { reason ->
          sseJob.cancel(CancellationException(reason))
          keepAliveJob?.cancel(CancellationException(reason))
          runCatching { socket.close() }
        }
      }
      try {
        sseJob.join()
      } finally {
        keepAliveJob?.cancel()
        watcher.cancel()
        runCatching { socket.close() }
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
          runCatching { socket.close() }
        }
      }
      try {
        chatJob.join()
      } finally {
        watcher.cancel()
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
        } catch (_: SocketTimeoutException) {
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
