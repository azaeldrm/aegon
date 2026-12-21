package dev.aegon.chat.models

import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.BufferedReader
import java.io.ByteArrayInputStream
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.InputStreamReader
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.URL
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

private data class FakeHttpRequest(
  val method: String,
  val path: String,
  val headers: Map<String, String>,
) {
  fun header(name: String): String? =
    headers.entries.firstOrNull { it.key.equals(name, ignoreCase = true) }?.value
}

private class LocalHttpServer(
  private val handler: (FakeHttpRequest, OutputStream) -> Unit,
) : Closeable {
  private val socket = ServerSocket(0, 16, InetAddress.getByName("127.0.0.1"))
  private val executor = Executors.newCachedThreadPool()
  private val running = AtomicBoolean(true)

  val baseUrl: String = "http://127.0.0.1:${socket.localPort}"

  init {
    executor.execute {
      while (running.get()) {
        val client = try {
          socket.accept()
        } catch (_: IOException) {
          break
        }
        executor.execute {
          client.use { sock ->
            runCatching {
              val reader = BufferedReader(InputStreamReader(sock.getInputStream(), StandardCharsets.US_ASCII))
              val requestLine = reader.readLine() ?: return@runCatching
              val parts = requestLine.split(" ")
              val method = parts.getOrElse(0) { "GET" }
              val path = parts.getOrElse(1) { "/" }
              val headers = linkedMapOf<String, String>()
              while (true) {
                val line = reader.readLine() ?: break
                if (line.isEmpty()) break
                val colon = line.indexOf(':')
                if (colon > 0) {
                  headers[line.substring(0, colon).trim()] = line.substring(colon + 1).trim()
                }
              }
              handler(FakeHttpRequest(method, path, headers), sock.getOutputStream())
              sock.getOutputStream().flush()
            }
          }
        }
      }
    }
  }

  override fun close() {
    running.set(false)
    runCatching { socket.close() }
    executor.shutdownNow()
  }
}

class ModelDownloaderTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  private lateinit var modelsDir: File
  private var server: LocalHttpServer? = null

  private val payload: ByteArray = ByteArray(1_048_576) { i -> ((i * 31 + 17) and 0xFF).toByte() }
  private val payloadSha256: String = sha256Hex(payload)
  private val testFileName = "Qwen3.5-2B-Q4_K_M.gguf"

  private val loopbackUrlValidator: (String) -> String? = { raw ->
    (ModelUrlValidator.validateInternal(raw, allowHttp = true) as? UrlValidationResult.Invalid)?.reason
  }

  @Before
  fun setUp() {
    modelsDir = tempFolder.newFolder("models")
  }

  @After
  fun tearDown() {
    server?.close()
    server = null
  }

  private fun startServer(handler: (FakeHttpRequest, OutputStream) -> Unit): String {
    val srv = LocalHttpServer(handler)
    server = srv
    return srv.baseUrl
  }

  private fun newDownloader(
    httpClient: HttpFetchClient = HttpUrlConnectionFetchClient(),
    freeSpaceProvider: () -> Long = { payload.size.toLong() + 10_000_000L },
    headroomBytes: Long = 1_000_000L,
    progressIntervalNanos: Long = 0L,
    clockNanos: () -> Long = { System.nanoTime() },
  ): ModelDownloader = ModelDownloader(
    modelsDir = modelsDir,
    httpClient = httpClient,
    freeSpaceProvider = freeSpaceProvider,
    headroomBytes = headroomBytes,
    progressIntervalNanos = progressIntervalNanos,
    clockNanos = clockNanos,
    urlValidator = loopbackUrlValidator,
  )

  private fun serveRangePayload(
    request: FakeHttpRequest,
    out: OutputStream,
    data: ByteArray,
    ignoreRange: Boolean = false,
    truncateAfterBytes: Int? = null,
    overrideContentRangeStart: Long? = null,
    sendUnsatisfiedHeaderOn416: Boolean = true,
    etag: String? = "\"v1\"",
  ) {
    val rangeHeader = request.header("Range")
    if (!ignoreRange && rangeHeader != null && rangeHeader.startsWith("bytes=")) {
      val start = rangeHeader.removePrefix("bytes=").substringBefore("-").toLong()
      if (start >= data.size.toLong()) {
        val headers = buildString {
          append("HTTP/1.0 416 Requested Range Not Satisfiable\r\n")
          if (sendUnsatisfiedHeaderOn416) {
            append("Content-Range: bytes */${data.size}\r\n")
          }
          append("Content-Length: 0\r\n")
          append("\r\n")
        }
        out.write(headers.toByteArray(StandardCharsets.US_ASCII))
        out.flush()
        return
      }
      val sliceLen = data.size - start.toInt()
      val reportedStart = overrideContentRangeStart ?: start
      val headers = buildString {
        append("HTTP/1.0 206 Partial Content\r\n")
        append("Accept-Ranges: bytes\r\n")
        if (etag != null) append("ETag: $etag\r\n")
        append("Content-Range: bytes $reportedStart-${data.size - 1}/${data.size}\r\n")
        append("Content-Length: $sliceLen\r\n")
        append("\r\n")
      }
      out.write(headers.toByteArray(StandardCharsets.US_ASCII))
      val toWrite = truncateAfterBytes?.coerceAtMost(sliceLen) ?: sliceLen
      writeChunked(out, data, start.toInt(), toWrite)
    } else {
      val headers = buildString {
        append("HTTP/1.0 200 OK\r\n")
        append("Accept-Ranges: bytes\r\n")
        if (etag != null) append("ETag: $etag\r\n")
        append("Content-Length: ${data.size}\r\n")
        append("\r\n")
      }
      out.write(headers.toByteArray(StandardCharsets.US_ASCII))
      val toWrite = truncateAfterBytes?.coerceAtMost(data.size) ?: data.size
      writeChunked(out, data, 0, toWrite)
    }
  }

  private fun writeChunked(out: OutputStream, data: ByteArray, offset: Int, length: Int) {
    var written = 0
    val chunk = 32 * 1024
    while (written < length) {
      val n = minOf(chunk, length - written)
      out.write(data, offset + written, n)
      out.flush()
      written += n
    }
  }

  @Test
  fun freshDownloadVerifiesSha256RenamesAtomicallyAndKeepsSiblingModels() {
    val sibling = File(modelsDir, "existing-model.aegon").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }
    val receivedRanges = CopyOnWriteArrayList<String?>()
    val baseUrl = startServer { req, out ->
      receivedRanges.add(req.header("Range"))
      serveRangePayload(req, out, payload)
    }
    val url = "$baseUrl/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)
    val phases = CopyOnWriteArrayList<DownloadPhase>()

    val downloader = newDownloader()
    val result = downloader.download(spec) { phases.add(it.phase) }

    assertTrue("Expected Success, got $result", result is DownloadResult.Success)
    val success = result as DownloadResult.Success
    assertEquals(payload.size.toLong(), success.sizeBytes)
    assertEquals(payloadSha256, success.sha256)
    assertArrayEquals(payload, success.modelFile.readBytes())
    assertFalse(downloader.partFileFor(testFileName).exists())
    assertFalse(downloader.metaFileFor(testFileName).exists())
    assertTrue("Sibling model must not be deleted", sibling.exists())
    assertEquals(listOf<String?>(null), receivedRanges)
    assertTrue(phases.contains(DownloadPhase.DOWNLOADING))
    assertTrue(phases.contains(DownloadPhase.VERIFYING))
  }

  @Test
  fun resumesFromPartialFileWith206AndMatchingContentRange() {
    val receivedRanges = CopyOnWriteArrayList<String?>()
    val receivedIfRanges = CopyOnWriteArrayList<String?>()
    val baseUrl = startServer { req, out ->
      receivedRanges.add(req.header("Range"))
      receivedIfRanges.add(req.header("If-Range"))
      serveRangePayload(req, out, payload, etag = "\"etag-1\"")
    }
    val url = "$baseUrl/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)

    val partialLen = 300_000
    val downloader = newDownloader()
    downloader.partFileFor(testFileName).writeBytes(payload.copyOfRange(0, partialLen))
    downloader.metaFileFor(testFileName).writeText(
      "url=$url\nfilename=$testFileName\nexpectedBytes=${payload.size}\netag=\"etag-1\"\n",
    )

    val result = downloader.download(spec)

    assertTrue("Expected Success, got $result", result is DownloadResult.Success)
    assertEquals(listOf("bytes=$partialLen-"), receivedRanges)
    assertEquals(listOf("\"etag-1\""), receivedIfRanges)
    assertArrayEquals(payload, File(modelsDir, testFileName).readBytes())
  }

  @Test
  fun restartsFromZeroWhenServerIgnoresRangeWith200() {
    val receivedRanges = CopyOnWriteArrayList<String?>()
    val baseUrl = startServer { req, out ->
      receivedRanges.add(req.header("Range"))
      serveRangePayload(req, out, payload, ignoreRange = true)
    }
    val url = "$baseUrl/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)

    val downloader = newDownloader()
    val stalePart = ByteArray(200_000) { 0x55 }
    downloader.partFileFor(testFileName).writeBytes(stalePart)
    downloader.metaFileFor(testFileName).writeText(
      "url=$url\nfilename=$testFileName\nexpectedBytes=${payload.size}\n",
    )

    val result = downloader.download(spec)

    assertTrue("Expected Success, got $result", result is DownloadResult.Success)
    assertEquals(listOf("bytes=${stalePart.size}-"), receivedRanges)
    assertArrayEquals(payload, File(modelsDir, testFileName).readBytes())
  }

  @Test
  fun restartsFromZeroWhen206ReturnsDifferentEtagValidator() {
    val receivedRanges = CopyOnWriteArrayList<String?>()
    val baseUrl = startServer { req, out ->
      receivedRanges.add(req.header("Range"))
      serveRangePayload(req, out, payload, etag = "\"v2-updated\"")
    }
    val url = "$baseUrl/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)

    val downloader = newDownloader()
    downloader.partFileFor(testFileName).writeBytes(ByteArray(150_000) { 0x22 })
    downloader.metaFileFor(testFileName).writeText(
      "url=$url\nfilename=$testFileName\nexpectedBytes=${payload.size}\netag=\"v1-stale\"\n",
    )

    val result = downloader.download(spec)

    assertTrue("Expected Success after ETag restart, got $result", result is DownloadResult.Success)
    assertEquals(listOf("bytes=150000-", null), receivedRanges)
    assertArrayEquals(payload, File(modelsDir, testFileName).readBytes())
  }

  @Test
  fun keepsRangeHeaderAcrossRedirectToCdnAndCompletes() {
    val paths = CopyOnWriteArrayList<String>()
    val ranges = CopyOnWriteArrayList<String?>()
    val baseUrl = startServer { req, out ->
      paths.add(req.path)
      ranges.add(req.header("Range"))
      if (req.path == "/resolve/$testFileName") {
        val headers = buildString {
          append("HTTP/1.0 302 Found\r\n")
          append("Location: /cdn/blobs/$testFileName\r\n")
          append("X-Linked-ETag: \"hf-sha\"\r\n")
          append("Content-Length: 0\r\n")
          append("\r\n")
        }
        out.write(headers.toByteArray(StandardCharsets.US_ASCII))
        out.flush()
      } else {
        serveRangePayload(req, out, payload, etag = "\"cdn-etag\"")
      }
    }
    val url = "$baseUrl/resolve/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)

    val downloader = newDownloader()
    val partialLen = 250_000
    downloader.partFileFor(testFileName).writeBytes(payload.copyOfRange(0, partialLen))
    downloader.metaFileFor(testFileName).writeText(
      "url=$url\nfilename=$testFileName\nexpectedBytes=${payload.size}\netag=\"cdn-etag\"\n",
    )

    val result = downloader.download(spec)

    assertTrue("Expected Success across redirect, got $result", result is DownloadResult.Success)
    assertEquals(listOf("/resolve/$testFileName", "/cdn/blobs/$testFileName"), paths)
    assertEquals(listOf("bytes=$partialLen-", "bytes=$partialLen-"), ranges)
    assertArrayEquals(payload, File(modelsDir, testFileName).readBytes())
  }

  @Test
  fun refusesHttpsToHttpDowngradeRedirect() {
    val client = HttpUrlConnectionFetchClient(
      connectionFactory = { requestedUrl ->
        object : HttpURLConnection(requestedUrl) {
          override fun getResponseCode(): Int = 302
          override fun getHeaderField(name: String?): String? =
            if (name.equals("Location", ignoreCase = true)) "http://insecure.example.com/$testFileName" else null
          override fun disconnect() {}
          override fun usingProxy(): Boolean = false
          override fun connect() {}
        }
      },
    )
    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = client,
      freeSpaceProvider = { Long.MAX_VALUE / 2 },
    )
    val spec = DownloadSpec("https://secure.example.com/$testFileName", testFileName)
    val result = downloader.download(spec)

    assertTrue("Expected Failed, got $result", result is DownloadResult.Failed)
    val failed = result as DownloadResult.Failed
    assertEquals(DownloadFailureKind.NETWORK_ERROR, failed.kind)
    assertTrue(failed.message.contains("https://", ignoreCase = true))
  }

  @Test
  fun handles416BothWhenAlreadyCompleteAndWhenStalePartNeedsRestart() {
    val requestCount = AtomicInteger(0)
    val baseUrl = startServer { req, out ->
      requestCount.incrementAndGet()
      serveRangePayload(req, out, payload, sendUnsatisfiedHeaderOn416 = false)
    }
    val url = "$baseUrl/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)

    val downloader = newDownloader()
    downloader.partFileFor(testFileName).writeBytes(payload)
    downloader.metaFileFor(testFileName).writeText(
      "url=$url\nfilename=$testFileName\nexpectedBytes=${payload.size}\n",
    )

    val completeResult = downloader.download(spec)
    assertTrue("Expected Success on exact-size 416, got $completeResult", completeResult is DownloadResult.Success)
    assertEquals(1, requestCount.get())
    assertArrayEquals(payload, File(modelsDir, testFileName).readBytes())

    // Now test 416 with oversized stale part -> restarts from byte 0.
    server?.close()
    val receivedRanges = CopyOnWriteArrayList<String?>()
    val smaller = payload.copyOfRange(0, 200_000)
    val smallerSha = sha256Hex(smaller)
    val baseUrl2 = startServer { req, out ->
      receivedRanges.add(req.header("Range"))
      serveRangePayload(req, out, smaller, sendUnsatisfiedHeaderOn416 = true)
    }
    val url2 = "$baseUrl2/custom.aegon"
    val spec2 = DownloadSpec(url2, "custom.aegon", expectedBytes = null, expectedSha256 = smallerSha)
    downloader.partFileFor("custom.aegon").writeBytes(ByteArray(350_000) { 0x11 })
    downloader.metaFileFor("custom.aegon").writeText("url=$url2\nfilename=custom.aegon\n")

    val restartResult = downloader.download(spec2)
    assertTrue("Expected Success after 416 restart, got $restartResult", restartResult is DownloadResult.Success)
    assertEquals(listOf("bytes=350000-", null), receivedRanges)
    assertArrayEquals(smaller, File(modelsDir, "custom.aegon").readBytes())
  }

  @Test
  fun pauseKeepsPartAndSubsequentResumeCompletes() {
    val receivedRanges = CopyOnWriteArrayList<String?>()
    val baseUrl = startServer { req, out ->
      receivedRanges.add(req.header("Range"))
      serveRangePayload(req, out, payload)
    }
    val url = "$baseUrl/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)
    val downloader = newDownloader()

    val pauseControl = DownloadControl()
    val paused = downloader.download(spec, pauseControl) { progress ->
      if (progress.bytesDone >= 256 * 1024) {
        pauseControl.pause()
      }
    }
    assertTrue("Expected Paused, got $paused", paused is DownloadResult.Paused)
    val part = downloader.partFileFor(testFileName)
    assertTrue(part.exists())
    val pausedLen = part.length()
    assertTrue(pausedLen in (256L * 1024L) until payload.size.toLong())

    val pending = downloader.readPendingDownload(testFileName, url)
    assertNotNull(pending)
    assertEquals(pausedLen, pending!!.partBytes)

    val resumed = downloader.download(spec)
    assertTrue("Expected Success after resume, got $resumed", resumed is DownloadResult.Success)
    assertArrayEquals(payload, File(modelsDir, testFileName).readBytes())
    assertEquals(listOf(null, "bytes=$pausedLen-"), receivedRanges)
  }

  @Test
  fun cancelMidDownloadDeletesPartAndMeta() {
    val baseUrl = startServer { req, out ->
      serveRangePayload(req, out, payload)
    }
    val url = "$baseUrl/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)
    val downloader = newDownloader()

    val cancelControl = DownloadControl()
    val cancelled = downloader.download(spec, cancelControl) { progress ->
      if (progress.bytesDone >= 128 * 1024) {
        cancelControl.cancel()
      }
    }
    assertEquals(DownloadResult.Cancelled, cancelled)
    assertFalse(downloader.partFileFor(testFileName).exists())
    assertFalse(downloader.metaFileFor(testFileName).exists())
    assertNull(downloader.readPendingDownload(testFileName, url))
  }

  @Test
  fun midStreamTruncationPreservesPartAndRetryResumes() {
    val attempt = AtomicInteger(0)
    val receivedRanges = CopyOnWriteArrayList<String?>()
    val baseUrl = startServer { req, out ->
      val currentAttempt = attempt.getAndIncrement()
      receivedRanges.add(req.header("Range"))
      if (currentAttempt == 0) {
        serveRangePayload(req, out, payload, truncateAfterBytes = 400_000)
      } else {
        serveRangePayload(req, out, payload)
      }
    }
    val url = "$baseUrl/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)
    val downloader = newDownloader()

    val first = downloader.download(spec)
    assertTrue("Expected Failed(NETWORK_ERROR), got $first", first is DownloadResult.Failed)
    val failed = first as DownloadResult.Failed
    assertEquals(DownloadFailureKind.NETWORK_ERROR, failed.kind)
    assertTrue(failed.canResume)
    assertEquals(400_000L, downloader.partFileFor(testFileName).length())

    val second = downloader.download(spec)
    assertTrue("Expected Success on retry, got $second", second is DownloadResult.Success)
    assertEquals(listOf(null, "bytes=400000-"), receivedRanges)
    assertArrayEquals(payload, File(modelsDir, testFileName).readBytes())
  }

  @Test
  fun freeSpaceRefusalBlocksDownloadBeforeHttpAndAccountsForResumedBytes() {
    val httpCalled = AtomicInteger(0)
    val fakeClient = HttpFetchClient { _, rangeStart, _ ->
      httpCalled.incrementAndGet()
      val start = (rangeStart ?: 0L).toInt()
      val slice = payload.copyOfRange(start, payload.size)
      object : HttpResponse {
        override val statusCode = if (start > 0) 206 else 200
        override val contentLength = slice.size.toLong()
        override val contentRange = if (start > 0) {
          ContentRange.ByteRange(start.toLong(), payload.size - 1L, payload.size.toLong())
        } else {
          null
        }
        override val etag = "\"v1\""
        override val body: InputStream = ByteArrayInputStream(slice)
        override fun close() {}
      }
    }
    val url = "https://example.com/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), payloadSha256)

    val tooSmall = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = fakeClient,
      freeSpaceProvider = { payload.size.toLong() + 500_000L },
      headroomBytes = 1_000_000L,
    )
    val fail = tooSmall.download(spec)
    assertTrue(fail is DownloadResult.Failed)
    assertEquals(DownloadFailureKind.NOT_ENOUGH_SPACE, (fail as DownloadResult.Failed).kind)
    assertEquals(0, httpCalled.get())

    tooSmall.partFileFor(testFileName).writeBytes(payload.copyOfRange(0, 600_000))
    tooSmall.metaFileFor(testFileName).writeText(
      "url=$url\nfilename=$testFileName\nexpectedBytes=${payload.size}\netag=\"v1\"\n",
    )
    val remaining = payload.size - 600_000L
    val enoughForRemaining = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = fakeClient,
      freeSpaceProvider = { remaining + 1_000_000L },
      headroomBytes = 1_000_000L,
    )
    val ok = enoughForRemaining.download(spec)
    assertTrue("Expected Success with enough free space for remaining bytes, got $ok", ok is DownloadResult.Success)
    assertEquals(1, httpCalled.get())
  }

  @Test
  fun sha256MismatchDeletesCorruptedPartAndMeta() {
    val baseUrl = startServer { req, out ->
      serveRangePayload(req, out, payload)
    }
    val url = "$baseUrl/$testFileName"
    val spec = DownloadSpec(url, testFileName, payload.size.toLong(), "0".repeat(64))
    val downloader = newDownloader()

    val result = downloader.download(spec)
    assertTrue("Expected Failed(HASH_MISMATCH), got $result", result is DownloadResult.Failed)
    val failed = result as DownloadResult.Failed
    assertEquals(DownloadFailureKind.HASH_MISMATCH, failed.kind)
    assertFalse(failed.canResume)
    assertFalse(downloader.partFileFor(testFileName).exists())
    assertFalse(downloader.metaFileFor(testFileName).exists())
    assertFalse(File(modelsDir, testFileName).exists())
  }

  @Test
  fun defaultDownloaderRejectsCleartextHttpUrls() {
    val defaultDownloader = ModelDownloader(modelsDir = modelsDir)
    val result = defaultDownloader.download(
      DownloadSpec(
        url = "http://example.com/$testFileName",
        fileName = testFileName,
      ),
    )
    assertTrue(result is DownloadResult.Failed)
    assertEquals(DownloadFailureKind.INVALID_URL, (result as DownloadResult.Failed).kind)
  }

  @Test
  fun reportsSmoothedSpeedAndPercentUsingInjectedClock() {
    val nowNs = AtomicLong(1_000_000_000L)
    val client = HttpFetchClient { _, _, _ ->
      object : HttpResponse {
        override val statusCode = 200
        override val contentLength = payload.size.toLong()
        override val contentRange: ContentRange? = null
        override val etag = "\"v1\""
        override val body: InputStream = object : InputStream() {
          private var pos = 0
          override fun read(): Int = if (pos < payload.size) payload[pos++].toInt() and 0xFF else -1
          override fun read(b: ByteArray, off: Int, len: Int): Int {
            if (pos >= payload.size) return -1
            val n = minOf(len, 256 * 1024, payload.size - pos)
            System.arraycopy(payload, pos, b, off, n)
            pos += n
            nowNs.addAndGet(500_000_000L) // 0.5s per 256 KiB chunk -> ~524 KB/s
            return n
          }
        }
        override fun close() {}
      }
    }
    val progressEvents = mutableListOf<DownloadProgress>()
    val downloader = newDownloader(
      httpClient = client,
      progressIntervalNanos = 0L,
      clockNanos = { nowNs.get() },
    )
    val result = downloader.download(
      DownloadSpec("https://example.com/$testFileName", testFileName, payload.size.toLong(), payloadSha256),
    ) { progressEvents += it }

    assertTrue(result is DownloadResult.Success)
    val downloadEvents = progressEvents.filter { it.phase == DownloadPhase.DOWNLOADING }
    assertTrue(downloadEvents.any { it.bytesPerSec > 0L })
    assertEquals(100, downloadEvents.last().percent)
  }

  @Test
  fun parsesContentRangeHeaders() {
    assertEquals(
      ContentRange.ByteRange(0L, 15L, 1_280_835_840L),
      ContentRange.parse("bytes 0-15/1280835840"),
    )
    assertEquals(
      ContentRange.ByteRange(100L, 199L, null),
      ContentRange.parse("bytes 100-199/*"),
    )
    assertEquals(
      ContentRange.Unsatisfied(1_280_835_840L),
      ContentRange.parse("bytes */1280835840"),
    )
    assertNull(ContentRange.parse(null))
    assertNull(ContentRange.parse("bytes 200-100/500"))
    assertNull(ContentRange.parse("bytes 0-500/500"))
    assertNull(ContentRange.parse("items 0-10/20"))
  }

  @Test
  fun finishedVisionFileWithoutMainFileShowsAsResumableAndDiscardablePausedDownload() {
    val vision = VisionFileSpec(
      url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf",
      fileName = "Qwen3.5-2B-mmproj-F16.gguf",
      expectedBytes = 668_227_264L,
      expectedSha256 = "a".repeat(64),
    )
    val preset = ModelPreset(
      id = "qwen35-2b-gguf-legacy",
      displayName = "Qwen3.5-2B",
      family = dev.aegon.chat.chat.ChatTemplateFamily.QWEN35,
      quant = "Q4_K_M",
      fileName = "Qwen3.5-2B-Q4_K_M.gguf",
      url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
      sizeBytes = 1_280_835_840L,
      format = ModelFormat.GGUF,
      vision = vision,
    )
    val legacyCatalog = listOf(preset)
    val downloader = newDownloader()

    // Simulate process death or network drop after vision finished and before main wrote any bytes.
    val visionFile = File(modelsDir, vision.fileName)
    java.io.RandomAccessFile(visionFile, "rw").use { it.setLength(vision.expectedBytes) }

    val pendingList = downloader.listCombinedPendingDownloads(catalog = legacyCatalog)
    assertEquals(1, pendingList.size)
    val pending = pendingList.single()
    assertEquals(preset.url, pending.url)
    assertEquals(preset.fileName, pending.fileName)
    assertEquals(vision.expectedBytes, pending.partBytes)
    assertEquals(preset.totalDownloadBytes, pending.expectedBytes)

    // If a pack .aegon.tmp is in progress, it must not be reported as a paused download.
    val packTmp = File(modelsDir, "Qwen3.5-2B-q3_m.aegon.tmp").apply { writeBytes(byteArrayOf(1)) }
    assertTrue(downloader.listCombinedPendingDownloads(catalog = legacyCatalog).isEmpty())
    assertTrue(packTmp.delete())

    // If the main .gguf already exists (waiting to be optimized), it must not show as a paused download.
    val mainFile = File(modelsDir, preset.fileName).apply { writeBytes(byteArrayOf(1, 2, 3)) }
    assertTrue(downloader.listCombinedPendingDownloads(catalog = legacyCatalog).isEmpty())
    assertTrue(mainFile.delete())

    // Discarding removes the finished vision file so ~1 GB is never left hidden.
    downloader.clearCompanionDownload(pending.fileName, catalog = legacyCatalog)
    assertFalse(visionFile.exists())
    assertTrue(downloader.listCombinedPendingDownloads(catalog = legacyCatalog).isEmpty())
  }

  @Test
  fun stagedDrafterCountsTowardCombinedPendingAndClearRespectsSharedStaging() {
    val preset = ModelCatalog.QWEN_35_2B
    val drafter = requireNotNull(preset.drafter)
    val downloader = newDownloader()

    val stage = DrafterStorage.stagingDir(modelsDir, drafter.id).apply { mkdirs() }
    File(stage, DrafterStorage.CONFIG_FILE_NAME).writeBytes(ByteArray(drafter.configExpectedBytes.toInt()))
    File(stage, "${drafter.weightsFileName}${ModelDownloader.PART_SUFFIX}").writeBytes(ByteArray(50_000))
    File(stage, "${drafter.weightsFileName}${ModelDownloader.META_SUFFIX}").writeText("url=${drafter.weightsUrl}\n")

    // Raw listPendingDownloads must NEVER expose anything inside .drafters.
    assertTrue(downloader.listPendingDownloads().isEmpty())

    // Combined pending list surfaces the preset with staged drafter bytes included.
    val combined = downloader.listCombinedPendingDownloads()
    assertEquals(1, combined.size)
    assertEquals(preset.fileName, combined.single().fileName)
    assertEquals(drafter.configExpectedBytes + 50_000L, combined.single().partBytes)
    assertEquals(preset.totalDownloadBytes, combined.single().expectedBytes)

    // If the sibling profile artifact (q4.aegon) has a .part file in progress sharing the same
    // drafterId, clearCompanionDownload for q3_m.aegon must keep staging.
    val q4Artifact = requireNotNull(preset.artifacts[dev.aegon.chat.engine.PackProfile.Q4])
    val q4Part = File(modelsDir, "${q4Artifact.fileName}${ModelDownloader.PART_SUFFIX}").apply {
      writeBytes(ByteArray(16))
    }
    downloader.clearCompanionDownload(preset.fileName)
    assertTrue("Shared staging must not be deleted while sibling profile download needs it", stage.exists())

    // Once sibling download is gone, clearCompanionDownload cleans up staging completely.
    assertTrue(q4Part.delete())
    downloader.clearCompanionDownload(preset.fileName)
    assertFalse("Unshared staging must be deleted on discard", stage.exists())
  }

  companion object {
    private fun sha256Hex(bytes: ByteArray): String {
      val md = MessageDigest.getInstance("SHA-256")
      return md.digest(bytes).joinToString("") { "%02x".format(it) }
    }
  }
}
