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
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.InputStreamReader
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

private data class MockReq(
  val method: String,
  val path: String,
  val headers: Map<String, String>,
) {
  fun header(name: String): String? =
    headers.entries.firstOrNull { it.key.equals(name, ignoreCase = true) }?.value
}

private class MockDrafterServer(
  private val handler: (MockReq, OutputStream) -> Unit,
) : Closeable {
  private val socket = ServerSocket(0, 32, InetAddress.getByName("127.0.0.1"))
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
              handler(MockReq(method, path, headers), sock.getOutputStream())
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

class DrafterDownloaderTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  private lateinit var modelsDir: File
  private var server: MockDrafterServer? = null

  private val loopbackValidator: (String) -> String? = { raw ->
    DrafterUrlValidator.validateInternal(raw, allowHttp = true)
  }

  private val loopbackRedirectValidator: (java.net.URL) -> String? = { target ->
    if (target.host.equals("127.0.0.1", ignoreCase = true) || target.host.equals("localhost", ignoreCase = true)) {
      null
    } else {
      DownloadSource.validateRedirectUrl(target)
    }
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

  private fun startServer(handler: (MockReq, OutputStream) -> Unit): String {
    val srv = MockDrafterServer(handler)
    server = srv
    return srv.baseUrl
  }

  private fun newDownloader(
    freeSpaceProvider: () -> Long = { 500_000_000L },
    headroomBytes: Long = 10_000L,
  ): DrafterDownloader = DrafterDownloader(
    modelsDir = modelsDir,
    httpClient = HttpUrlConnectionFetchClient(
      requestUrlValidator = loopbackValidator,
      redirectUrlValidator = loopbackRedirectValidator,
    ),
    freeSpaceProvider = freeSpaceProvider,
    headroomBytes = headroomBytes,
    progressIntervalNanos = 0L,
    urlValidator = loopbackValidator,
  )

  private data class SyntheticTensor(
    val name: String,
    val dtype: String,
    val shape: List<Long>,
    val bytes: ByteArray,
  )

  private fun buildSafetensorsFile(tensors: List<SyntheticTensor>): ByteArray {
    var offset = 0L
    val sb = StringBuilder("{")
    tensors.forEachIndexed { idx, t ->
      if (idx > 0) sb.append(", ")
      sb.append("\"${t.name}\": {\"dtype\": \"${t.dtype}\", \"shape\": [${t.shape.joinToString(", ")}], ")
      sb.append("\"data_offsets\": [$offset, ${offset + t.bytes.size}]}")
      offset += t.bytes.size
    }
    sb.append("}")
    val rawHdr = sb.toString().toByteArray(StandardCharsets.UTF_8)
    val pad = (8 - (rawHdr.size % 8)) % 8
    val hdr = rawHdr + ByteArray(pad) { ' '.code.toByte() }
    val out = ByteArrayOutputStream()
    val lenBuf = ByteArray(8)
    ByteBuffer.wrap(lenBuf).order(ByteOrder.LITTLE_ENDIAN).putLong(hdr.size.toLong())
    out.write(lenBuf)
    out.write(hdr)
    for (t in tensors) out.write(t.bytes)
    return out.toByteArray()
  }

  private fun parseSafetensorsFile(bytes: ByteArray): Map<String, Pair<List<Long>, ByteArray>> {
    assertTrue(bytes.size >= 8)
    val hdrLen = ByteBuffer.wrap(bytes, 0, 8).order(ByteOrder.LITTLE_ENDIAN).long.toInt()
    assertTrue(hdrLen > 0 && 8 + hdrLen <= bytes.size)
    val hdrJson = String(bytes, 8, hdrLen, StandardCharsets.UTF_8)
    val obj = MiniJson.parse(hdrJson) as MiniJsonValue.Obj
    val dataStart = 8 + hdrLen
    val result = linkedMapOf<String, Pair<List<Long>, ByteArray>>()
    for ((name, v) in obj.entries) {
      if (name == "__metadata__") continue
      val tObj = v as MiniJsonValue.Obj
      val shape = (tObj.entries["shape"] as MiniJsonValue.Arr).items.map {
        (it as MiniJsonValue.Num).toExactLongOrNull()!!
      }
      val offsets = (tObj.entries["data_offsets"] as MiniJsonValue.Arr).items.map {
        (it as MiniJsonValue.Num).toExactLongOrNull()!!.toInt()
      }
      result[name] = shape to bytes.copyOfRange(dataStart + offsets[0], dataStart + offsets[1])
    }
    return result
  }

  private fun serveFile(
    req: MockReq,
    out: OutputStream,
    data: ByteArray,
    truncateAfterBytes: Int? = null,
    force200OnRange: Boolean = false,
  ) {
    val range = req.header("Range")
    if (range != null && range.startsWith("bytes=") && !force200OnRange) {
      val spec = range.removePrefix("bytes=")
      val startStr = spec.substringBefore('-')
      val endStr = spec.substringAfter('-', "")
      val start = startStr.toLong()
      val end = if (endStr.isEmpty()) data.size - 1L else endStr.toLong().coerceAtMost(data.size - 1L)
      val len = (end - start + 1L).toInt()
      val headers = buildString {
        append("HTTP/1.0 206 Partial Content\r\n")
        append("Accept-Ranges: bytes\r\n")
        append("ETag: \"v1\"\r\n")
        append("Content-Range: bytes $start-$end/${data.size}\r\n")
        append("Content-Length: $len\r\n")
        append("\r\n")
      }
      out.write(headers.toByteArray(StandardCharsets.US_ASCII))
      val toWrite = truncateAfterBytes?.coerceAtMost(len) ?: len
      writeChunked(out, data, start.toInt(), toWrite)
    } else {
      val headers = buildString {
        append("HTTP/1.0 200 OK\r\n")
        append("Accept-Ranges: bytes\r\n")
        append("ETag: \"v1\"\r\n")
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
    val chunk = 16 * 1024
    while (written < length) {
      val n = minOf(chunk, length - written)
      out.write(data, offset + written, n)
      out.flush()
      written += n
    }
  }

  private fun sha256Hex(bytes: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

  private data class QwenFixture(
    val configBytes: ByteArray,
    val indexBytes: ByteArray,
    val shard1Name: String,
    val shard1Bytes: ByteArray,
    val shard1HeaderLen: Long,
    val nonMtp1Range: LongRange,
    val shard2Name: String,
    val shard2Bytes: ByteArray,
    val shard2HeaderLen: Long,
    val shard3Name: String,
    val shard3Bytes: ByteArray,
    val expectedMtpSafetensors: ByteArray,
    val expectedMtpTensors: List<SyntheticTensor>,
  )

  private fun buildQwenFixture(): QwenFixture {
    val configBytes = """{"model_type":"qwen3_5","hidden_size":16}""".toByteArray(StandardCharsets.UTF_8)

    // Shard 1 has: mtp.a -> NON-MTP tensor in between -> mtp.z
    val mtpA = SyntheticTensor("mtp.a.weight", "BF16", listOf(16, 16), ByteArray(512) { (it * 3 + 1).toByte() })
    val nonMtpBetween = SyntheticTensor("model.layers.0.weight", "BF16", listOf(64, 64), ByteArray(8192) { 0x7A })
    val mtpZ = SyntheticTensor("mtp.z.weight", "BF16", listOf(8, 16), ByteArray(256) { (it * 7 + 5).toByte() })
    val shard1Bytes = buildSafetensorsFile(listOf(mtpA, nonMtpBetween, mtpZ))
    val shard1HeaderLen = ByteBuffer.wrap(shard1Bytes, 0, 8).order(ByteOrder.LITTLE_ENDIAN).long
    val nonMtp1Start = 8L + shard1HeaderLen + mtpA.bytes.size
    val nonMtp1Range = nonMtp1Start until (nonMtp1Start + nonMtpBetween.bytes.size)

    // Shard 2 has: non-mtp before, then mtp.mid (large enough for mid-tensor resume testing)
    val nonMtp2 = SyntheticTensor("model.layers.1.weight", "BF16", listOf(32, 32), ByteArray(2048) { 0x3C })
    val mtpMid = SyntheticTensor("mtp.mid.weight", "BF16", listOf(256, 256), ByteArray(131_072) { ((it * 13 + 9) and 0xFF).toByte() })
    val shard2Bytes = buildSafetensorsFile(listOf(nonMtp2, mtpMid))
    val shard2HeaderLen = ByteBuffer.wrap(shard2Bytes, 0, 8).order(ByteOrder.LITTLE_ENDIAN).long

    // Shard 3 has ONLY non-mtp tensors -> must NEVER be requested.
    val nonMtp3 = SyntheticTensor("model.lm_head.weight", "BF16", listOf(32, 32), ByteArray(2048) { 0x55 })
    val shard3Bytes = buildSafetensorsFile(listOf(nonMtp3))

    val shard1Name = "model-00001-of-00003.safetensors"
    val shard2Name = "model-00002-of-00003.safetensors"
    val shard3Name = "model-00003-of-00003.safetensors"

    val indexJson = """
      {
        "metadata": {"total_size": 144896},
        "weight_map": {
          "mtp.a.weight": "$shard1Name",
          "model.layers.0.weight": "$shard1Name",
          "mtp.z.weight": "$shard1Name",
          "model.layers.1.weight": "$shard2Name",
          "mtp.mid.weight": "$shard2Name",
          "model.lm_head.weight": "$shard3Name"
        }
      }
    """.trimIndent().toByteArray(StandardCharsets.UTF_8)

    val expectedMtpTensors = listOf(mtpA, mtpZ, mtpMid)
    val expectedMtpSafetensors = buildSafetensorsFile(expectedMtpTensors)
    return QwenFixture(
      configBytes = configBytes,
      indexBytes = indexJson,
      shard1Name = shard1Name,
      shard1Bytes = shard1Bytes,
      shard1HeaderLen = shard1HeaderLen,
      nonMtp1Range = nonMtp1Range,
      shard2Name = shard2Name,
      shard2Bytes = shard2Bytes,
      shard2HeaderLen = shard2HeaderLen,
      shard3Name = shard3Name,
      shard3Bytes = shard3Bytes,
      expectedMtpSafetensors = expectedMtpSafetensors,
      expectedMtpTensors = expectedMtpTensors,
    )
  }

  private fun qwenSpec(baseUrl: String, fixture: QwenFixture, id: String = "qwen-test-mtp"): DrafterSpec =
    DrafterSpec(
      id = id,
      format = DrafterFormat.QWEN_MTP,
      repoBaseUrl = "$baseUrl/repo",
      configUrl = "$baseUrl/repo/config.json",
      configExpectedBytes = fixture.configBytes.size.toLong(),
      configExpectedSha256 = sha256Hex(fixture.configBytes),
      weightsUrl = "$baseUrl/repo/model.safetensors.index.json",
      weightsExpectedBytes = fixture.expectedMtpSafetensors.size.toLong(),
      weightsExpectedSha256 = sha256Hex(fixture.expectedMtpSafetensors),
      indexExpectedBytes = fixture.indexBytes.size.toLong(),
      indexExpectedSha256 = sha256Hex(fixture.indexBytes),
    )

  @Test
  fun qwenFetchRequestsOnlyHeadersAndMtpRangesAcrossTwoShardsAndProducesExactFile() {
    val fx = buildQwenFixture()
    val requests = CopyOnWriteArrayList<Pair<String, String?>>()
    val files = mapOf(
      "/repo/config.json" to fx.configBytes,
      "/repo/model.safetensors.index.json" to fx.indexBytes,
      "/repo/${fx.shard1Name}" to fx.shard1Bytes,
      "/repo/${fx.shard2Name}" to fx.shard2Bytes,
      "/repo/${fx.shard3Name}" to fx.shard3Bytes,
    )
    val baseUrl = startServer { req, out ->
      requests.add(req.path to req.header("Range"))
      val data = files[req.path] ?: error("Unexpected path ${req.path}")
      serveFile(req, out, data)
    }

    val spec = qwenSpec(baseUrl, fx)
    val result = newDownloader().download(spec, DownloadControl()) {}
    assertTrue("Expected Success, got $result", result is DrafterDownloadResult.Success)
    val stageDir = (result as DrafterDownloadResult.Success).stageDir
    assertTrue(DrafterStorage.isCompleteStagingDir(stageDir, spec))

    // Shard 3 (no mtp.* tensors) must never be requested.
    assertTrue(
      "Non-mtp shard 3 should never be requested, got $requests",
      requests.none { it.first.endsWith(fx.shard3Name) },
    )

    // Every request to shard 1 and shard 2 must be a bounded Range request, and shard 1 requests
    // must NEVER overlap the non-mtp tensor sandwiched between mtp.a and mtp.z.
    val shard1Ranges = requests.filter { it.first.endsWith(fx.shard1Name) }.map { it.second }
    assertEquals(4, shard1Ranges.size) // 8-byte len, header, mtp.a, mtp.z
    assertEquals("bytes=0-7", shard1Ranges[0])
    assertEquals("bytes=8-${7L + fx.shard1HeaderLen}", shard1Ranges[1])
    for (rangeHeader in shard1Ranges.drop(2)) {
      assertNotNull(rangeHeader)
      val bounds = rangeHeader!!.removePrefix("bytes=").split("-").map { it.toLong() }
      val requested = bounds[0]..bounds[1]
      val overlapsNonMtp = requested.first <= fx.nonMtp1Range.last && requested.last >= fx.nonMtp1Range.first
      assertFalse("Range $rangeHeader overlapped non-mtp tensor ${fx.nonMtp1Range}", overlapsNonMtp)
    }

    val shard2Ranges = requests.filter { it.first.endsWith(fx.shard2Name) }.map { it.second }
    assertEquals(3, shard2Ranges.size) // 8-byte len, header, mtp.mid
    assertEquals("bytes=0-7", shard2Ranges[0])
    assertEquals("bytes=8-${7L + fx.shard2HeaderLen}", shard2Ranges[1])

    // Verify exact output bytes and parsed safetensors contents.
    val assembled = File(stageDir, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).readBytes()
    assertArrayEquals(fx.expectedMtpSafetensors, assembled)
    val parsed = parseSafetensorsFile(assembled)
    assertEquals(fx.expectedMtpTensors.map { it.name }, parsed.keys.toList())
    for (t in fx.expectedMtpTensors) {
      assertEquals(t.shape, parsed[t.name]!!.first)
      assertArrayEquals(t.bytes, parsed[t.name]!!.second)
    }
    assertArrayEquals(fx.configBytes, File(stageDir, DrafterStorage.CONFIG_FILE_NAME).readBytes())
  }

  @Test
  fun qwenInterruptedThenResumedProducesIdenticalOutputAndSkipsCompletedTensors() {
    val fx = buildQwenFixture()
    val shard2TensorReqCount = AtomicInteger(0)
    val requestsAfterInterrupt = CopyOnWriteArrayList<Pair<String, String?>>()
    val interrupted = AtomicBoolean(false)

    val files = mapOf(
      "/repo/config.json" to fx.configBytes,
      "/repo/model.safetensors.index.json" to fx.indexBytes,
      "/repo/${fx.shard1Name}" to fx.shard1Bytes,
      "/repo/${fx.shard2Name}" to fx.shard2Bytes,
    )
    val baseUrl = startServer { req, out ->
      if (interrupted.get()) {
        requestsAfterInterrupt.add(req.path to req.header("Range"))
      }
      val data = files[req.path]!!
      val range = req.header("Range")
      // Truncate the large mtp.mid tensor in shard 2 on the first download attempt.
      val isShard2Tensor = req.path.endsWith(fx.shard2Name) &&
        range != null &&
        !range.startsWith("bytes=0-7") &&
        !range.startsWith("bytes=8-")
      if (isShard2Tensor && shard2TensorReqCount.getAndIncrement() == 0) {
        serveFile(req, out, data, truncateAfterBytes = 40_000)
      } else {
        serveFile(req, out, data)
      }
    }

    val spec = qwenSpec(baseUrl, fx, id = "qwen-resume-mtp")
    val downloader = newDownloader()

    val first = downloader.download(spec, DownloadControl()) {}
    assertTrue("Expected Failed(NETWORK_ERROR), got $first", first is DrafterDownloadResult.Failed)
    assertEquals(DownloadFailureKind.NETWORK_ERROR, (first as DrafterDownloadResult.Failed).kind)
    val stageDir = DrafterStorage.stagingDir(modelsDir, spec.id)
    assertFalse("Half-written staging must never look complete", DrafterStorage.isCompleteStagingDir(stageDir, spec))

    interrupted.set(true)
    val second = downloader.download(spec, DownloadControl()) {}
    assertTrue("Expected Success on resume, got $second", second is DrafterDownloadResult.Success)
    assertTrue(DrafterStorage.isCompleteStagingDir(stageDir, spec))
    assertArrayEquals(fx.expectedMtpSafetensors, File(stageDir, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).readBytes())

    // Shard 1 tensors were already finished, so resume must NOT re-request shard 1's mtp tensor ranges.
    val shard1After = requestsAfterInterrupt.filter { it.first.endsWith(fx.shard1Name) }.map { it.second }
    assertEquals(listOf("bytes=0-7", "bytes=8-${7L + fx.shard1HeaderLen}"), shard1After)
    // Shard 2's tensor request must start 40_000 bytes into mtp.mid (not from the beginning of mtp.mid).
    val shard2TensorRange = requestsAfterInterrupt
      .filter { it.first.endsWith(fx.shard2Name) }
      .last()
      .second!!
    val bounds = shard2TensorRange.removePrefix("bytes=").split("-").map { it.toLong() }
    val requestedLen = bounds[1] - bounds[0] + 1L
    assertEquals(131_072L - 40_000L, requestedLen)
  }

  @Test
  fun qwen200InsteadOf206FailsCleanlyWithoutReadingWholeShard() {
    val fx = buildQwenFixture()
    val shardBytesSent = AtomicInteger(0)
    val files = mapOf(
      "/repo/config.json" to fx.configBytes,
      "/repo/model.safetensors.index.json" to fx.indexBytes,
      "/repo/${fx.shard1Name}" to fx.shard1Bytes,
      "/repo/${fx.shard2Name}" to fx.shard2Bytes,
    )
    val baseUrl = startServer { req, out ->
      val data = files[req.path]!!
      if (req.path.endsWith(fx.shard1Name)) {
        // Answer 200 OK instead of 206 Partial Content!
        val bigShard = ByteArray(4 * 1024 * 1024) { 0x11 }
        val headers = "HTTP/1.0 200 OK\r\nContent-Length: ${bigShard.size}\r\n\r\n"
        out.write(headers.toByteArray(StandardCharsets.US_ASCII))
        out.flush()
        runCatching {
          var written = 0
          val chunk = ByteArray(16 * 1024) { 0x11 }
          while (written < bigShard.size) {
            out.write(chunk)
            out.flush()
            written += chunk.size
            shardBytesSent.set(written)
          }
        }
      } else {
        serveFile(req, out, data)
      }
    }

    val spec = qwenSpec(baseUrl, fx, id = "qwen-200-fail")
    val result = newDownloader().download(spec, DownloadControl()) {}
    assertTrue("Expected Failed(HTTP_ERROR), got $result", result is DrafterDownloadResult.Failed)
    val failed = result as DrafterDownloadResult.Failed
    assertEquals(DownloadFailureKind.HTTP_ERROR, failed.kind)
    assertTrue("Expected 206 error message, got: ${failed.message}", failed.message.contains("206"))
    assertTrue("Must not read the whole 4 MiB shard body (sent ${shardBytesSent.get()})", shardBytesSent.get() < 4 * 1024 * 1024)
    assertFalse(DrafterStorage.isCompleteStagingDir(DrafterStorage.stagingDir(modelsDir, spec.id), spec))
  }

  @Test
  fun qwenMalformedHeadersFailCleanly() {
    val fx = buildQwenFixture()

    fun runWithBrokenShard1(brokenShard1: ByteArray, id: String): DrafterDownloadResult {
      server?.close()
      val files = mapOf(
        "/repo/config.json" to fx.configBytes,
        "/repo/model.safetensors.index.json" to fx.indexBytes,
        "/repo/${fx.shard1Name}" to brokenShard1,
        "/repo/${fx.shard2Name}" to fx.shard2Bytes,
      )
      val baseUrl = startServer { req, out -> serveFile(req, out, files[req.path]!!) }
      return newDownloader().download(qwenSpec(baseUrl, fx, id = id), DownloadControl()) {}
    }

    // 1) Absurd header length (100 MiB)
    val hugeLen = ByteArray(64).apply {
      ByteBuffer.wrap(this, 0, 8).order(ByteOrder.LITTLE_ENDIAN).putLong(100L * 1024L * 1024L)
    }
    assertTrue(runWithBrokenShard1(hugeLen, "bad-huge-len") is DrafterDownloadResult.Failed)

    // 2) Header length exceeding shard file size
    val overShardLen = ByteArray(32).apply {
      ByteBuffer.wrap(this, 0, 8).order(ByteOrder.LITTLE_ENDIAN).putLong(1000L)
    }
    assertTrue(runWithBrokenShard1(overShardLen, "bad-over-shard") is DrafterDownloadResult.Failed)

    // 3) Out-of-bounds data_offsets (end > shard length)
    val oobJson = """{"mtp.a.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[0,512]},"mtp.z.weight":{"dtype":"BF16","shape":[8,16],"data_offsets":[512,768]}}"""
      .toByteArray(StandardCharsets.UTF_8)
    val oobShard = ByteArray(8 + oobJson.size + 100).apply { // data section only 100 bytes, not 768
      ByteBuffer.wrap(this, 0, 8).order(ByteOrder.LITTLE_ENDIAN).putLong(oobJson.size.toLong())
      System.arraycopy(oobJson, 0, this, 8, oobJson.size)
    }
    assertTrue(runWithBrokenShard1(oobShard, "bad-oob") is DrafterDownloadResult.Failed)

    // 4) Length mismatch between data_offsets and shape * dtype
    val mismatchJson = """{"mtp.a.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[0,510]},"mtp.z.weight":{"dtype":"BF16","shape":[8,16],"data_offsets":[510,766]}}"""
      .toByteArray(StandardCharsets.UTF_8)
    val mismatchShard = ByteArray(8 + mismatchJson.size + 2048).apply {
      ByteBuffer.wrap(this, 0, 8).order(ByteOrder.LITTLE_ENDIAN).putLong(mismatchJson.size.toLong())
      System.arraycopy(mismatchJson, 0, this, 8, mismatchJson.size)
    }
    assertTrue(runWithBrokenShard1(mismatchShard, "bad-len-mismatch") is DrafterDownloadResult.Failed)

    // 5) Malformed JSON in header
    val badJson = "{not valid json!!!".toByteArray(StandardCharsets.UTF_8)
    val badJsonShard = ByteArray(8 + badJson.size + 100).apply {
      ByteBuffer.wrap(this, 0, 8).order(ByteOrder.LITTLE_ENDIAN).putLong(badJson.size.toLong())
      System.arraycopy(badJson, 0, this, 8, badJson.size)
    }
    assertTrue(runWithBrokenShard1(badJsonShard, "bad-json") is DrafterDownloadResult.Failed)
  }

  @Test
  fun gemmaFetchSuccessCancelCleanupAndPauseResume() {
    val configBytes = """{"model_type":"gemma4_assistant","hidden_size":64}""".toByteArray(StandardCharsets.UTF_8)
    val weightsBytes = ByteArray(600_000) { ((it * 29 + 7) and 0xFF).toByte() }
    val ranges = CopyOnWriteArrayList<Pair<String, String?>>()

    val baseUrl = startServer { req, out ->
      ranges.add(req.path to req.header("Range"))
      val data = when (req.path) {
        "/gemma/config.json" -> configBytes
        "/gemma/model.safetensors" -> weightsBytes
        else -> error("Unexpected path: ${req.path}")
      }
      serveFile(req, out, data)
    }

    fun gemmaSpec(id: String) = DrafterSpec(
      id = id,
      format = DrafterFormat.GEMMA_ASSISTANT,
      repoBaseUrl = "$baseUrl/gemma",
      configUrl = "$baseUrl/gemma/config.json",
      configExpectedBytes = configBytes.size.toLong(),
      configExpectedSha256 = sha256Hex(configBytes),
      weightsUrl = "$baseUrl/gemma/model.safetensors",
      weightsExpectedBytes = weightsBytes.size.toLong(),
      weightsExpectedSha256 = sha256Hex(weightsBytes),
    )

    val downloader = newDownloader()

    // 1) Success
    val okSpec = gemmaSpec("gemma-ok")
    val okRes = downloader.download(okSpec, DownloadControl()) {}
    assertTrue("Expected Success, got $okRes", okRes is DrafterDownloadResult.Success)
    val okDir = (okRes as DrafterDownloadResult.Success).stageDir
    assertTrue(DrafterStorage.isCompleteStagingDir(okDir, okSpec))
    assertArrayEquals(configBytes, File(okDir, DrafterStorage.CONFIG_FILE_NAME).readBytes())
    assertArrayEquals(weightsBytes, File(okDir, DrafterStorage.GEMMA_WEIGHTS_FILE_NAME).readBytes())

    // 2) Cancel mid-download cleans up staging completely
    val cancelSpec = gemmaSpec("gemma-cancel")
    val cancelControl = DownloadControl()
    val cancelRes = downloader.download(cancelSpec, cancelControl) { p ->
      if (p.bytesDone >= 100_000L) cancelControl.cancel()
    }
    assertEquals(DrafterDownloadResult.Cancelled, cancelRes)
    assertFalse(
      "Cancel must remove staging dir",
      DrafterStorage.stagingDir(modelsDir, cancelSpec.id).exists(),
    )

    // 3) Pause then resume uses HTTP Range and completes with exact bytes
    ranges.clear()
    val pauseSpec = gemmaSpec("gemma-pause")
    val pauseControl = DownloadControl()
    val pausedRes = downloader.download(pauseSpec, pauseControl) { p ->
      if (p.bytesDone >= 150_000L) pauseControl.pause()
    }
    assertTrue("Expected Paused, got $pausedRes", pausedRes is DrafterDownloadResult.Paused)
    val pauseStage = DrafterStorage.stagingDir(modelsDir, pauseSpec.id)
    assertFalse("Paused staging must not look complete", DrafterStorage.isCompleteStagingDir(pauseStage, pauseSpec))
    assertTrue(DrafterStorage.stagedBytes(modelsDir, pauseSpec) >= 150_000L)

    val beforeResumeCount = ranges.size
    val resumedRes = downloader.download(pauseSpec, DownloadControl()) {}
    assertTrue("Expected Success after resume, got $resumedRes", resumedRes is DrafterDownloadResult.Success)
    assertTrue(DrafterStorage.isCompleteStagingDir(pauseStage, pauseSpec))
    assertArrayEquals(weightsBytes, File(pauseStage, DrafterStorage.GEMMA_WEIGHTS_FILE_NAME).readBytes())
    val resumeRequests = ranges.drop(beforeResumeCount)
    // config.json was already verified, so only model.safetensors should be resumed with a Range header.
    assertEquals(1, resumeRequests.size)
    assertEquals("/gemma/model.safetensors", resumeRequests.single().first)
    assertTrue(resumeRequests.single().second?.startsWith("bytes=") == true)
  }

  @Test
  fun drafterUrlValidatorRestrictsToHttpsAegonInferWhileModelUrlValidatorRejectsDrafterFiles() {
    assertNull(DrafterUrlValidator.validate("https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json"))
    assertNull(DrafterUrlValidator.validate("https://huggingface.co/AegonInfer/gemma-4-E2B-it-aegon/resolve/main/drafter/model.safetensors"))

    assertNotNull(DrafterUrlValidator.validate("https://huggingface.co/Qwen/Qwen3.5-2B/resolve/abc/config.json"))
    assertNotNull(DrafterUrlValidator.validate("https://huggingface.co/google/gemma-4-E2B-it-assistant/resolve/abc/model.safetensors"))
    assertNotNull(DrafterUrlValidator.validate("http://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json"))
    assertNotNull(DrafterUrlValidator.validate("https://example.com/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json"))
    assertNotNull(DrafterUrlValidator.validate("https://evilhuggingface.co/AegonInfer/repo/resolve/main/config.json"))
    assertNotNull(DrafterUrlValidator.validate("https://huggingface.co/AegonInfer/../etc/passwd"))

    // ModelUrlValidator stays restricted to .aegon for user-typed links.
    assertTrue(
      ModelUrlValidator.validate("https://huggingface.co/AegonInfer/gemma-4-E2B-it-aegon/resolve/main/drafter/model.safetensors")
        is UrlValidationResult.Invalid,
    )
    assertTrue(
      ModelUrlValidator.validate("https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json")
        is UrlValidationResult.Invalid,
    )
  }

  @Test
  fun qwenDirectFileMtpFetchDownloadsConfigAndMtpSafetensorsWithoutIndex() {
    val configBytes = """{"model_type":"qwen3_5","hidden_size":2048}""".toByteArray(StandardCharsets.UTF_8)
    val mtpBytes = ByteArray(200_000) { ((it * 19 + 3) and 0xFF).toByte() }
    val requestedPaths = CopyOnWriteArrayList<String>()

    val baseUrl = startServer { req, out ->
      requestedPaths.add(req.path)
      val data = when (req.path) {
        "/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json" -> configBytes
        "/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/mtp.safetensors" -> mtpBytes
        else -> error("Unexpected path: ${req.path}")
      }
      serveFile(req, out, data)
    }

    val spec = DrafterSpec(
      id = "qwen35-2b-direct-mtp",
      format = DrafterFormat.QWEN_MTP,
      repoBaseUrl = "$baseUrl/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter",
      configUrl = "$baseUrl/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json",
      configExpectedBytes = configBytes.size.toLong(),
      configExpectedSha256 = sha256Hex(configBytes),
      weightsUrl = "$baseUrl/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/mtp.safetensors",
      weightsExpectedBytes = mtpBytes.size.toLong(),
      weightsExpectedSha256 = sha256Hex(mtpBytes),
    )
    assertTrue(spec.isDirectWeightsFile)

    val result = newDownloader().download(spec, DownloadControl()) {}
    assertTrue("Expected Success, got $result", result is DrafterDownloadResult.Success)
    val stageDir = (result as DrafterDownloadResult.Success).stageDir
    assertTrue(DrafterStorage.isCompleteStagingDir(stageDir, spec))
    assertArrayEquals(configBytes, File(stageDir, DrafterStorage.CONFIG_FILE_NAME).readBytes())
    assertArrayEquals(mtpBytes, File(stageDir, DrafterStorage.QWEN_WEIGHTS_FILE_NAME).readBytes())
    assertEquals(
      listOf(
        "/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json",
        "/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/mtp.safetensors",
      ),
      requestedPaths,
    )
  }

  @Test
  fun lfm3DsparkDirectFileFetchDownloadsConfigAndModelSafetensorsAndDetectsDsparkDir() {
    val configBytes = """{"architectures":["Lfm2DSparkDraftModel"],"hidden_size":2048,"block_size":9,"markov_rank":256}"""
      .toByteArray(StandardCharsets.UTF_8)
    val weightsBytes = ByteArray(180_000) { ((it * 23 + 7) and 0xFF).toByte() }
    val requestedPaths = CopyOnWriteArrayList<String>()

    val baseUrl = startServer { req, out ->
      requestedPaths.add(req.path)
      val data = when (req.path) {
        "/AegonInfer/LFM3-1.7B-aegon/resolve/main/drafter/config.json" -> configBytes
        "/AegonInfer/LFM3-1.7B-aegon/resolve/main/drafter/model.safetensors" -> weightsBytes
        else -> error("Unexpected path: ${req.path}")
      }
      serveFile(req, out, data)
    }

    val spec = DrafterSpec(
      id = "lfm3-1.7b-dspark",
      format = DrafterFormat.LFM3_DSPARK,
      repoBaseUrl = "$baseUrl/AegonInfer/LFM3-1.7B-aegon/resolve/main/drafter",
      configUrl = "$baseUrl/AegonInfer/LFM3-1.7B-aegon/resolve/main/drafter/config.json",
      configExpectedBytes = configBytes.size.toLong(),
      configExpectedSha256 = sha256Hex(configBytes),
      weightsUrl = "$baseUrl/AegonInfer/LFM3-1.7B-aegon/resolve/main/drafter/model.safetensors",
      weightsExpectedBytes = weightsBytes.size.toLong(),
      weightsExpectedSha256 = sha256Hex(weightsBytes),
    )
    assertTrue(spec.isDirectWeightsFile)
    assertTrue(spec.vulkanOnly)
    assertEquals(DrafterStorage.DSPARK_WEIGHTS_FILE_NAME, spec.weightsFileName)

    val result = newDownloader().download(spec, DownloadControl()) {}
    assertTrue("Expected Success, got $result", result is DrafterDownloadResult.Success)
    val stageDir = (result as DrafterDownloadResult.Success).stageDir
    assertTrue(DrafterStorage.isCompleteStagingDir(stageDir, spec))
    assertTrue(DrafterStorage.isDsparkDir(stageDir))
    assertArrayEquals(configBytes, File(stageDir, DrafterStorage.CONFIG_FILE_NAME).readBytes())
    assertArrayEquals(weightsBytes, File(stageDir, DrafterStorage.DSPARK_WEIGHTS_FILE_NAME).readBytes())
    assertEquals(
      listOf(
        "/AegonInfer/LFM3-1.7B-aegon/resolve/main/drafter/config.json",
        "/AegonInfer/LFM3-1.7B-aegon/resolve/main/drafter/model.safetensors",
      ),
      requestedPaths,
    )

    // Catalog LFM3-1.7B DSpark URLs pass AegonInfer-only DrafterUrlValidator.
    val catalogDrafter = requireNotNull(ModelCatalog.LFM3_1_7B.drafter)
    assertNull(DrafterUrlValidator.validate(catalogDrafter.repoBaseUrl))
    assertNull(DrafterUrlValidator.validate(catalogDrafter.configUrl))
    assertNull(DrafterUrlValidator.validate(catalogDrafter.weightsUrl))
  }
}
