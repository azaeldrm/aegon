package dev.aegoninfer.aegon

import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import java.io.BufferedInputStream
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.nio.file.Files
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class AegonModelStoreTest {
    private class TestRequest(
        val path: String,
        private val headers: Map<String, String>,
    ) {
        fun header(name: String): String? = headers[name.lowercase(Locale.US)]
    }

    private class TestResponse(private val out: OutputStream) {
        val headers: LinkedHashMap<String, String> = linkedMapOf()

        fun sendStatus(status: Int, reason: String = "OK") {
            val head = buildString {
                append("HTTP/1.1 ").append(status).append(' ').append(reason).append("\r\n")
                append("Connection: close\r\n")
                for ((k, v) in headers) {
                    append(k).append(": ").append(v).append("\r\n")
                }
                append("\r\n")
            }
            out.write(head.toByteArray(Charsets.ISO_8859_1))
            out.flush()
        }

        fun send(status: Int, body: ByteArray, contentLength: Long? = body.size.toLong()) {
            if (contentLength != null) {
                headers["Content-Length"] = contentLength.toString()
            }
            sendStatus(status, reasonFor(status))
            if (body.isNotEmpty()) {
                out.write(body)
                out.flush()
            }
        }

        fun sendStream(status: Int, contentLength: Long? = null, write: (OutputStream) -> Unit) {
            if (contentLength != null) {
                headers["Content-Length"] = contentLength.toString()
            }
            sendStatus(status, reasonFor(status))
            write(out)
            out.flush()
        }

        private fun reasonFor(status: Int): String = when (status) {
            200 -> "OK"
            206 -> "Partial Content"
            302 -> "Found"
            404 -> "Not Found"
            416 -> "Range Not Satisfiable"
            else -> "Status"
        }
    }

    private class TestHttpServer {
        private val serverSocket = ServerSocket(0, 32, InetAddress.getByName("127.0.0.1"))
        private val executor = Executors.newCachedThreadPool()
        private val handlers = ConcurrentHashMap<String, (TestRequest, TestResponse) -> Unit>()
        private val running = AtomicBoolean(true)

        val port: Int get() = serverSocket.localPort
        val baseUrl: String get() = "http://127.0.0.1:$port"

        fun route(path: String, handler: (TestRequest, TestResponse) -> Unit) {
            handlers[path] = handler
        }

        fun start() {
            executor.execute {
                while (running.get()) {
                    val socket = try {
                        serverSocket.accept()
                    } catch (_: IOException) {
                        break
                    }
                    executor.execute { handle(socket) }
                }
            }
        }

        private fun handle(socket: Socket) {
            socket.use { s ->
                try {
                    val input = BufferedInputStream(s.getInputStream())
                    val requestLine = readLine(input) ?: return
                    val parts = requestLine.split(' ')
                    if (parts.size < 2) return
                    val path = parts[1].substringBefore('?')
                    val headers = linkedMapOf<String, String>()
                    while (true) {
                        val line = readLine(input) ?: break
                        if (line.isEmpty()) break
                        val idx = line.indexOf(':')
                        if (idx > 0) {
                            headers[line.substring(0, idx).trim().lowercase(Locale.US)] =
                                line.substring(idx + 1).trim()
                        }
                    }
                    val resp = TestResponse(s.getOutputStream())
                    val handler = handlers[path]
                    if (handler == null) {
                        resp.send(404, ByteArray(0))
                    } else {
                        handler(TestRequest(path, headers), resp)
                    }
                } catch (_: IOException) {
                }
            }
        }

        private fun readLine(input: InputStream): String? {
            val buf = ByteArrayOutputStream()
            while (true) {
                val b = input.read()
                if (b < 0) {
                    return if (buf.size() == 0) null else buf.toString("ISO-8859-1")
                }
                if (b == '\n'.code) {
                    return buf.toString("ISO-8859-1").trimEnd('\r')
                }
                buf.write(b)
            }
        }

        fun stop() {
            running.set(false)
            runCatching { serverSocket.close() }
            executor.shutdownNow()
        }
    }

    private lateinit var tempDir: File
    private lateinit var server: TestHttpServer
    private lateinit var baseUrl: String

    @Before
    fun setUp() {
        tempDir = Files.createTempDirectory("aegon-model-store-test").toFile()
        server = TestHttpServer()
        server.start()
        baseUrl = server.baseUrl
    }

    @After
    fun tearDown() {
        server.stop()
        tempDir.deleteRecursively()
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun specFor(
        fileName: String = "model.aegon",
        bytes: ByteArray,
        url: String = "$baseUrl/$fileName",
        sha: String = sha256(bytes),
        id: String = "test-model",
        drafter: AegonDrafterSpec? = null,
    ): AegonModelSpec = AegonModelSpec(
        id = id,
        name = "Test Model",
        family = "qwen35",
        repo = "AegonInfer/test",
        fileName = fileName,
        url = url,
        sizeBytes = bytes.size.toLong(),
        sha256 = sha,
        quant = "q4",
        archId = 2,
        minRamGb = 6,
        defaultMaxCtx = 4096,
        hasVision = false,
        isMoE = false,
        vulkanOnly = false,
        supportsLoops = false,
        tier = "S",
        published = true,
        drafter = drafter,
    )

    private fun serveBytes(
        path: String,
        bytes: ByteArray,
        honorRange: Boolean = true,
        counter: AtomicInteger? = null,
        ranges: MutableList<String?>? = null,
    ) {
        server.route(path) { req, resp ->
            counter?.incrementAndGet()
            val range = req.header("Range")
            ranges?.add(range)
            if (honorRange && range != null && range.startsWith("bytes=")) {
                val start = range.removePrefix("bytes=").substringBefore('-').toIntOrNull()
                if (start == null || start < 0 || start >= bytes.size) {
                    resp.headers["Content-Range"] = "bytes */${bytes.size}"
                    resp.send(416, ByteArray(0))
                    return@route
                }
                val slice = bytes.copyOfRange(start, bytes.size)
                resp.headers["Content-Range"] = "bytes $start-${bytes.size - 1}/${bytes.size}"
                resp.send(206, slice)
            } else {
                resp.send(200, bytes)
            }
        }
    }

    private fun assertProgressMonotonicAndComplete(events: List<AegonDownloadProgress>, expectedTotal: Long) {
        assertTrue(events.isNotEmpty())
        var maxDownloading = -1L
        var maxVerifying = -1L
        for (ev in events) {
            assertEquals(expectedTotal, ev.totalBytes)
            when (ev.phase) {
                AegonDownloadPhase.DOWNLOADING -> {
                    assertTrue("downloading went backwards: $ev after $maxDownloading", ev.bytesDone >= maxDownloading)
                    maxDownloading = ev.bytesDone
                }
                AegonDownloadPhase.VERIFYING -> {
                    assertTrue("verifying went backwards: $ev after $maxVerifying", ev.bytesDone >= maxVerifying)
                    maxVerifying = ev.bytesDone
                }
            }
        }
        assertTrue(events.any { it.phase == AegonDownloadPhase.DOWNLOADING })
        assertTrue(events.any { it.phase == AegonDownloadPhase.VERIFYING })
        assertEquals(1f, events.last().fraction, 0.0001f)
        assertEquals(expectedTotal, events.last().bytesDone)
    }

    @Test
    fun freshDownloadVerifiesHashWritesMarkerAndEmitsProgress() {
        val payload = ByteArray(100_000) { (it % 251).toByte() }
        val requests = AtomicInteger(0)
        serveBytes("/model.aegon", payload, counter = requests)
        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = payload)
        val events = mutableListOf<AegonDownloadProgress>()

        val result = store.download(spec, onProgress = { events += it })

        assertEquals(1, requests.get())
        assertEquals(File(tempDir, "model.aegon"), result.modelFile)
        assertNull(result.drafterDir)
        assertArrayEquals(payload, result.modelFile.readBytes())
        assertTrue(File(tempDir, "model.aegon.verified").isFile)
        assertFalse(File(tempDir, "model.aegon.part").exists())
        assertTrue(store.isDownloaded(spec))
        assertProgressMonotonicAndComplete(events, payload.size.toLong())
    }

    @Test
    fun resumeUsesRangeHeaderAndCompletes() {
        val payload = ByteArray(40_000) { (it * 7 % 256).toByte() }
        val prefixLen = 15_000
        File(tempDir, "model.aegon.part").writeBytes(payload.copyOfRange(0, prefixLen))
        val ranges = CopyOnWriteArrayList<String?>()
        serveBytes("/model.aegon", payload, ranges = ranges)

        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = payload)
        val result = store.download(spec)

        assertEquals(listOf("bytes=$prefixLen-"), ranges)
        assertArrayEquals(payload, result.modelFile.readBytes())
        assertTrue(store.isDownloaded(spec))
    }

    @Test
    fun serverIgnoringRangeRestartsFromZero() {
        val payload = ByteArray(20_000) { (it % 199).toByte() }
        File(tempDir, "model.aegon.part").writeBytes(ByteArray(5_000) { 0x7F })
        val ranges = CopyOnWriteArrayList<String?>()
        serveBytes("/model.aegon", payload, honorRange = false, ranges = ranges)

        val store = AegonModelStore(tempDir)
        val events = mutableListOf<AegonDownloadProgress>()
        val result = store.download(specFor(bytes = payload), onProgress = { events += it })

        assertEquals(listOf("bytes=5000-"), ranges)
        assertArrayEquals(payload, result.modelFile.readBytes())
        assertProgressMonotonicAndComplete(events, payload.size.toLong())
    }

    @Test
    fun wrongContentRangeDeletesPartAndRetriesOnce() {
        val payload = ByteArray(10_000) { (it % 173).toByte() }
        File(tempDir, "model.aegon.part").writeBytes(ByteArray(3_000) { 0x55 })
        val attempt = AtomicInteger(0)
        server.route("/model.aegon") { _, resp ->
            if (attempt.incrementAndGet() == 1) {
                resp.headers["Content-Range"] = "bytes 0-${payload.size - 1}/${payload.size}"
                resp.send(206, payload)
            } else {
                resp.send(200, payload)
            }
        }

        val store = AegonModelStore(tempDir)
        val result = store.download(specFor(bytes = payload))

        assertEquals(2, attempt.get())
        assertArrayEquals(payload, result.modelFile.readBytes())
    }

    @Test
    fun http416DeletesPartAndRetriesOnce() {
        val payload = ByteArray(8_000) { (it % 151).toByte() }
        File(tempDir, "model.aegon.part").writeBytes(ByteArray(2_000) { 0x11 })
        val attempt = AtomicInteger(0)
        server.route("/model.aegon") { _, resp ->
            if (attempt.incrementAndGet() == 1) {
                resp.headers["Content-Range"] = "bytes */${payload.size}"
                resp.send(416, ByteArray(0))
            } else {
                resp.send(200, payload)
            }
        }

        val store = AegonModelStore(tempDir)
        val result = store.download(specFor(bytes = payload))

        assertEquals(2, attempt.get())
        assertArrayEquals(payload, result.modelFile.readBytes())
    }

    @Test
    fun hashMismatchOnFreshDownloadDeletesPartAndNeverFinalizes() {
        val good = ByteArray(4_096) { 1 }
        val bad = ByteArray(4_096) { 2 }
        serveBytes("/model.aegon", bad)
        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = good)

        val err = try {
            store.download(spec)
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_IO, err.status)
        assertFalse(File(tempDir, "model.aegon").exists())
        assertFalse(File(tempDir, "model.aegon.part").exists())
        assertFalse(File(tempDir, "model.aegon.verified").exists())
    }

    @Test
    fun hashMismatchOnResumedDownloadRestartsOnceFromZero() {
        val good = ByteArray(10_000) { (it % 233).toByte() }
        File(tempDir, "model.aegon.part").writeBytes(ByteArray(4_000) { 0xAA.toByte() })
        val requests = AtomicInteger(0)
        serveBytes("/model.aegon", good, counter = requests)

        val store = AegonModelStore(tempDir)
        val result = store.download(specFor(bytes = good))

        assertEquals(2, requests.get())
        assertArrayEquals(good, result.modelFile.readBytes())
    }

    @Test
    fun wrongContentLengthRefused() {
        val expected = ByteArray(5_000) { 3 }
        val actual = ByteArray(4_000) { 3 }
        serveBytes("/model.aegon", actual)
        val store = AegonModelStore(tempDir)

        val err = try {
            store.download(specFor(bytes = expected))
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_IO, err.status)
        assertFalse(File(tempDir, "model.aegon").exists())
    }

    @Test
    fun extraBytesRefusedAndPartDeleted() {
        val expected = ByteArray(4_096) { 5 }
        val longer = ByteArray(5_000) { 5 }
        server.route("/model.aegon") { _, resp ->
            resp.send(200, longer, contentLength = null)
        }
        val store = AegonModelStore(tempDir)

        val err = try {
            store.download(specFor(bytes = expected))
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_IO, err.status)
        assertFalse(File(tempDir, "model.aegon").exists())
        assertFalse(File(tempDir, "model.aegon.part").exists())
    }

    @Test
    fun truncatedBodyKeepsPartThenResumes() {
        val payload = ByteArray(16_000) { (it % 211).toByte() }
        val attempt = AtomicInteger(0)
        val ranges = CopyOnWriteArrayList<String?>()
        server.route("/model.aegon") { req, resp ->
            ranges.add(req.header("Range"))
            if (attempt.incrementAndGet() == 1) {
                resp.sendStream(200, contentLength = null) { out ->
                    out.write(payload, 0, 6_000)
                }
            } else {
                val start = req.header("Range")!!.removePrefix("bytes=").substringBefore('-').toInt()
                resp.headers["Content-Range"] = "bytes $start-${payload.size - 1}/${payload.size}"
                resp.send(206, payload.copyOfRange(start, payload.size))
            }
        }

        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = payload)

        val err = try {
            store.download(spec)
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_IO, err.status)
        assertTrue(File(tempDir, "model.aegon.part").exists())
        assertEquals(6_000L, File(tempDir, "model.aegon.part").length())

        val result = store.download(spec)
        assertEquals(listOf(null, "bytes=6000-"), ranges)
        assertArrayEquals(payload, result.modelFile.readBytes())
    }

    @Test
    fun drafterFilesDownloadAndCombineProgress() {
        val modelBytes = ByteArray(12_000) { (it % 127).toByte() }
        val cfgBytes = """{"draft":true}""".toByteArray()
        val weightBytes = ByteArray(8_000) { (it % 97).toByte() }
        serveBytes("/model.aegon", modelBytes)
        serveBytes("/drafter/config.json", cfgBytes)
        serveBytes("/drafter/model.safetensors", weightBytes)

        val drafter = AegonDrafterSpec(
            kind = "gemma_assistant",
            dirName = "drafter",
            files = listOf(
                AegonDrafterFile("config.json", "$baseUrl/drafter/config.json", cfgBytes.size.toLong(), sha256(cfgBytes)),
                AegonDrafterFile("model.safetensors", "$baseUrl/drafter/model.safetensors", weightBytes.size.toLong(), sha256(weightBytes)),
            ),
        )
        val spec = specFor(bytes = modelBytes, drafter = drafter)
        val store = AegonModelStore(tempDir)
        val events = mutableListOf<AegonDownloadProgress>()

        val result = store.download(spec, includeDrafter = true, onProgress = { events += it })

        assertNotNull(result.drafterDir)
        assertEquals(File(tempDir, "test-model-drafter"), result.drafterDir)
        assertArrayEquals(modelBytes, result.modelFile.readBytes())
        assertArrayEquals(cfgBytes, File(result.drafterDir, "config.json").readBytes())
        assertArrayEquals(weightBytes, File(result.drafterDir, "model.safetensors").readBytes())
        assertTrue(store.isDownloaded(spec, includeDrafter = true))
        val total = modelBytes.size.toLong() + cfgBytes.size.toLong() + weightBytes.size.toLong()
        assertProgressMonotonicAndComplete(events, total)
    }

    @Test
    fun oneBadDrafterFileFailsWithoutFinalizingIt() {
        val modelBytes = ByteArray(4_000) { 7 }
        val cfgBytes = """{"ok":true}""".toByteArray()
        val goodWeight = ByteArray(2_000) { 9 }
        val badWeight = ByteArray(2_000) { 8 }
        serveBytes("/model.aegon", modelBytes)
        serveBytes("/drafter/config.json", cfgBytes)
        serveBytes("/drafter/model.safetensors", badWeight)

        val drafter = AegonDrafterSpec(
            kind = "dflash",
            dirName = "drafter",
            files = listOf(
                AegonDrafterFile("config.json", "$baseUrl/drafter/config.json", cfgBytes.size.toLong(), sha256(cfgBytes)),
                AegonDrafterFile("model.safetensors", "$baseUrl/drafter/model.safetensors", goodWeight.size.toLong(), sha256(goodWeight)),
            ),
        )
        val spec = specFor(bytes = modelBytes, drafter = drafter)
        val store = AegonModelStore(tempDir)

        val err = try {
            store.download(spec, includeDrafter = true)
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_IO, err.status)
        assertFalse(File(tempDir, "test-model-drafter/model.safetensors").exists())
        assertFalse(store.isDownloaded(spec, includeDrafter = true))
        assertTrue(store.isDownloaded(spec, includeDrafter = false))
    }

    @Test
    fun includeDrafterFalseSkipsDrafter() {
        val modelBytes = ByteArray(3_000) { 4 }
        val drafterRequests = AtomicInteger(0)
        serveBytes("/model.aegon", modelBytes)
        serveBytes("/drafter/model.safetensors", ByteArray(1_000), counter = drafterRequests)

        val drafter = AegonDrafterSpec(
            kind = "dflash",
            dirName = "drafter",
            files = listOf(
                AegonDrafterFile("model.safetensors", "$baseUrl/drafter/model.safetensors", 1_000L, sha256(ByteArray(1_000))),
            ),
        )
        val spec = specFor(bytes = modelBytes, drafter = drafter)
        val store = AegonModelStore(tempDir)

        val result = store.download(spec, includeDrafter = false)

        assertEquals(0, drafterRequests.get())
        assertNull(result.drafterDir)
        assertTrue(store.isDownloaded(spec, includeDrafter = false))
        assertFalse(store.isDownloaded(spec, includeDrafter = true))
    }

    @Test
    fun cancelKeepsPartAndLaterResumeSucceeds() {
        val payload = ByteArray(128_000) { (it % 251).toByte() }
        val sentFirstChunk = CountDownLatch(1)
        val allowFinish = CountDownLatch(1)
        val ranges = CopyOnWriteArrayList<String?>()
        val attempt = AtomicInteger(0)
        server.route("/model.aegon") { req, resp ->
            ranges.add(req.header("Range"))
            if (attempt.incrementAndGet() == 1) {
                resp.sendStream(200, contentLength = payload.size.toLong()) { out ->
                    out.write(payload, 0, 16_384)
                    out.flush()
                    sentFirstChunk.countDown()
                    allowFinish.await(5, TimeUnit.SECONDS)
                }
            } else {
                val start = req.header("Range")!!.removePrefix("bytes=").substringBefore('-').toInt()
                resp.headers["Content-Range"] = "bytes $start-${payload.size - 1}/${payload.size}"
                resp.send(206, payload.copyOfRange(start, payload.size))
            }
        }

        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = payload)
        val control = AegonDownloadControl()
        val caught = AtomicReference<Throwable?>()
        val worker = Thread {
            try {
                store.download(spec, control = control)
            } catch (t: Throwable) {
                caught.set(t)
            }
        }
        worker.start()
        assertTrue(sentFirstChunk.await(5, TimeUnit.SECONDS))
        Thread.sleep(100)
        control.cancel()
        allowFinish.countDown()
        worker.join(5_000)

        assertTrue("Expected AegonCancelledException, got ${caught.get()}", caught.get() is AegonCancelledException)
        val part = File(tempDir, "model.aegon.part")
        assertTrue(part.exists())
        assertTrue(part.length() > 0L)
        assertFalse(File(tempDir, "model.aegon").exists())

        val result = store.download(spec)
        assertEquals(2, ranges.size)
        assertTrue(ranges[1]!!.startsWith("bytes="))
        assertArrayEquals(payload, result.modelFile.readBytes())
    }

    @Test
    fun threadInterruptCancelsAndKeepsPart() {
        val payload = ByteArray(64_000) { (it % 197).toByte() }
        val sentChunk = CountDownLatch(1)
        val release = CountDownLatch(1)
        server.route("/model.aegon") { _, resp ->
            resp.sendStream(200, contentLength = payload.size.toLong()) { out ->
                out.write(payload, 0, 8_192)
                out.flush()
                sentChunk.countDown()
                release.await(5, TimeUnit.SECONDS)
            }
        }

        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = payload)
        val caught = AtomicReference<Throwable?>()
        val worker = Thread {
            try {
                store.download(spec)
            } catch (t: Throwable) {
                caught.set(t)
            }
        }
        worker.start()
        assertTrue(sentChunk.await(5, TimeUnit.SECONDS))
        Thread.sleep(100)
        worker.interrupt()
        release.countDown()
        worker.join(5_000)

        assertTrue("Expected AegonCancelledException, got ${caught.get()}", caught.get() is AegonCancelledException)
        assertTrue(File(tempDir, "model.aegon.part").exists())
        assertTrue(File(tempDir, "model.aegon.part").length() > 0L)
    }

    @Test
    fun fastPathSkipsNetworkWithZeroRequests() {
        val payload = ByteArray(4_096) { 12 }
        val requests = AtomicInteger(0)
        serveBytes("/model.aegon", payload, counter = requests)
        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = payload)

        store.download(spec)
        assertEquals(1, requests.get())

        val events = mutableListOf<AegonDownloadProgress>()
        val result = store.download(spec, onProgress = { events += it })
        assertEquals(1, requests.get())
        assertArrayEquals(payload, result.modelFile.readBytes())
        assertEquals(1f, events.last().fraction, 0.0001f)
    }

    @Test
    fun validExistingFileWithoutMarkerSkipsNetworkAndWritesMarker() {
        val payload = ByteArray(4_096) { 19 }
        File(tempDir, "model.aegon").writeBytes(payload)
        val requests = AtomicInteger(0)
        serveBytes("/model.aegon", payload, counter = requests)
        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = payload)

        assertFalse(store.isDownloaded(spec))
        store.download(spec)

        assertEquals(0, requests.get())
        assertTrue(File(tempDir, "model.aegon.verified").isFile)
        assertTrue(store.isDownloaded(spec))
    }

    @Test
    fun corruptedExistingFileIsReplaced() {
        val good = ByteArray(4_096) { 21 }
        val corrupt = ByteArray(4_096) { 99 }
        File(tempDir, "model.aegon").writeBytes(corrupt)
        val requests = AtomicInteger(0)
        serveBytes("/model.aegon", good, counter = requests)
        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = good)

        val result = store.download(spec)

        assertEquals(1, requests.get())
        assertArrayEquals(good, result.modelFile.readBytes())
        assertTrue(store.isDownloaded(spec))
    }

    @Test
    fun deleteRemovesModelDrafterMarkersAndParts() {
        val modelBytes = ByteArray(2_048) { 6 }
        val cfgBytes = """{"a":1}""".toByteArray()
        serveBytes("/model.aegon", modelBytes)
        serveBytes("/drafter/config.json", cfgBytes)
        val drafter = AegonDrafterSpec(
            kind = "dflash",
            dirName = "drafter",
            files = listOf(AegonDrafterFile("config.json", "$baseUrl/drafter/config.json", cfgBytes.size.toLong(), sha256(cfgBytes))),
        )
        val spec = specFor(bytes = modelBytes, drafter = drafter)
        val store = AegonModelStore(tempDir)
        store.download(spec)
        File(tempDir, "model.aegon.part").writeBytes(ByteArray(10))

        assertTrue(store.delete(spec))
        assertFalse(File(tempDir, "model.aegon").exists())
        assertFalse(File(tempDir, "model.aegon.part").exists())
        assertFalse(File(tempDir, "model.aegon.verified").exists())
        assertFalse(File(tempDir, "test-model-drafter").exists())
        assertFalse(store.delete(spec))
    }

    @Test
    fun httpToRemoteHostRefused() {
        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = ByteArray(16), url = "http://example.com/model.aegon")

        val err = try {
            store.download(spec)
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_INVALID_ARG, err.status)
    }

    @Test
    fun httpsToHttpRedirectRefused() {
        val payload = ByteArray(16)
        val store = AegonModelStore(
            dir = tempDir,
            context = null,
            connectionFactory = { url ->
                FakeHttpURLConnection(
                    url = url,
                    status = 302,
                    headers = mapOf("Location" to "http://example.com/model.aegon"),
                    body = ByteArray(0),
                )
            },
        )
        val spec = specFor(bytes = payload, url = "https://example.com/model.aegon")

        val err = try {
            store.download(spec)
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_INVALID_ARG, err.status)
        assertTrue(err.message.orEmpty().contains("redirect", ignoreCase = true))
    }

    @Test
    fun tooManyRedirectsRefused() {
        val store = AegonModelStore(
            dir = tempDir,
            context = null,
            connectionFactory = { url ->
                FakeHttpURLConnection(
                    url = url,
                    status = 302,
                    headers = mapOf("Location" to "https://example.com/next"),
                    body = ByteArray(0),
                )
            },
        )
        val spec = specFor(bytes = ByteArray(16), url = "https://example.com/start")

        val err = try {
            store.download(spec)
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_IO, err.status)
    }

    @Test
    fun validLocalRedirectIsFollowed() {
        val payload = ByteArray(2_048) { (it % 89).toByte() }
        server.route("/start") { _, resp ->
            resp.headers["Location"] = "$baseUrl/model.aegon"
            resp.send(302, ByteArray(0))
        }
        serveBytes("/model.aegon", payload)

        val store = AegonModelStore(tempDir)
        val result = store.download(specFor(bytes = payload, url = "$baseUrl/start"))

        assertArrayEquals(payload, result.modelFile.readBytes())
    }

    @Test
    fun pathTraversalNamesRefused() {
        val store = AegonModelStore(tempDir)
        for (badName in listOf("../evil.aegon", "sub/model.aegon", "sub\\model.aegon", "..", ".", "")) {
            val spec = specFor(fileName = badName, bytes = ByteArray(16), url = "$baseUrl/model.aegon")
            val err = try {
                store.download(spec)
                fail("Expected AegonException for $badName")
                return
            } catch (e: AegonException) {
                e
            }
            assertEquals(badName, AegonStatus.ERR_INVALID_ARG, err.status)
        }

        val badDrafter = AegonDrafterSpec(
            kind = "dflash",
            dirName = "drafter",
            files = listOf(AegonDrafterFile("../cfg.json", "$baseUrl/cfg.json", 4L, sha256(ByteArray(4)))),
        )
        val specWithBadDrafter = specFor(bytes = ByteArray(16), drafter = badDrafter)
        val err = try {
            store.download(specWithBadDrafter)
            fail("Expected AegonException for drafter path traversal")
            return
        } catch (e: AegonException) {
            e
        }
        assertEquals(AegonStatus.ERR_INVALID_ARG, err.status)
    }

    @Test
    fun insufficientFreeSpaceFailsBeforeRequest() {
        val requests = AtomicInteger(0)
        val payload = ByteArray(1_024)
        serveBytes("/model.aegon", payload, counter = requests)
        val store = AegonModelStore(
            dir = tempDir,
            context = null,
            connectionFactory = { it.openConnection() as HttpURLConnection },
            freeSpaceProvider = { 100L },
        )

        val err = try {
            store.download(specFor(bytes = payload))
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_IO, err.status)
        assertEquals(0, requests.get())
    }

    @Test
    fun concurrentWaiterReactsToCancelAndDoesNotDoubleDownload() {
        val payload = ByteArray(8_192) { (it % 109).toByte() }
        val firstEntered = CountDownLatch(1)
        val releaseFirst = CountDownLatch(1)
        val requests = AtomicInteger(0)
        server.route("/model.aegon") { _, resp ->
            requests.incrementAndGet()
            resp.sendStream(200, contentLength = payload.size.toLong()) { out ->
                firstEntered.countDown()
                releaseFirst.await(5, TimeUnit.SECONDS)
                out.write(payload)
            }
        }

        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = payload)
        val firstErr = AtomicReference<Throwable?>()
        val waiterErr = AtomicReference<Throwable?>()
        val cancelWaiterErr = AtomicReference<Throwable?>()

        val t1 = Thread {
            try {
                store.download(spec)
            } catch (t: Throwable) {
                firstErr.set(t)
            }
        }
        val t2 = Thread {
            try {
                store.download(spec)
            } catch (t: Throwable) {
                waiterErr.set(t)
            }
        }
        val cancelControl = AegonDownloadControl()
        val t3 = Thread {
            try {
                store.download(spec, control = cancelControl)
            } catch (t: Throwable) {
                cancelWaiterErr.set(t)
            }
        }

        t1.start()
        assertTrue(firstEntered.await(5, TimeUnit.SECONDS))
        t2.start()
        t3.start()
        Thread.sleep(100)
        cancelControl.cancel()
        t3.join(2_000)
        assertTrue(cancelWaiterErr.get() is AegonCancelledException)

        releaseFirst.countDown()
        t1.join(5_000)
        t2.join(5_000)

        assertNull(firstErr.get())
        assertNull(waiterErr.get())
        assertEquals(1, requests.get())
        assertTrue(store.isDownloaded(spec))
    }

    @Test
    fun wifiOnlyWithDirOnlyConstructorThrowsIllegalArgument() {
        val store = AegonModelStore(tempDir)
        val spec = specFor(bytes = ByteArray(16))
        try {
            store.download(spec, wifiOnly = true)
            fail("Expected IllegalArgumentException")
        } catch (_: IllegalArgumentException) {
        }
    }

    @Test
    fun deleteRejectsPathTraversalIdEvenWithoutDrafter() {
        val sibling = File(tempDir.parentFile, "aegon-escape-test-drafter")
        sibling.mkdirs()
        val sentinel = File(sibling, "keep.txt")
        sentinel.writeText("do not delete")
        try {
            val store = AegonModelStore(tempDir)
            val spec = specFor(
                id = "../aegon-escape-test",
                bytes = ByteArray(16),
                drafter = null,
            )
            val err = try {
                store.delete(spec)
                fail("Expected AegonException")
                return
            } catch (e: AegonException) {
                e
            }
            assertEquals(AegonStatus.ERR_INVALID_ARG, err.status)
            assertTrue(sentinel.isFile)
        } finally {
            sibling.deleteRecursively()
        }
    }

    @Test
    fun cancelWhileWaitingForResponseHeadersReturnsPromptly() {
        val requestReceived = CountDownLatch(1)
        val releaseServer = CountDownLatch(1)
        server.route("/hang.aegon") { _, _ ->
            requestReceived.countDown()
            releaseServer.await(10, TimeUnit.SECONDS)
        }

        val store = AegonModelStore(tempDir)
        val spec = specFor(fileName = "hang.aegon", bytes = ByteArray(1_024), url = "$baseUrl/hang.aegon")
        val control = AegonDownloadControl()
        val caught = AtomicReference<Throwable?>()
        val worker = Thread {
            try {
                store.download(spec, control = control)
            } catch (t: Throwable) {
                caught.set(t)
            }
        }
        worker.start()
        assertTrue(requestReceived.await(5, TimeUnit.SECONDS))
        val cancelStartNs = System.nanoTime()
        control.cancel()
        val cancelElapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - cancelStartNs)
        assertTrue("cancel() blocked too long: ${cancelElapsedMs}ms", cancelElapsedMs < 500)
        worker.join(3_000)
        releaseServer.countDown()

        assertFalse("Worker thread stayed blocked after cancel", worker.isAlive)
        assertTrue("Expected AegonCancelledException, got ${caught.get()}", caught.get() is AegonCancelledException)
    }

    @Test
    fun batchFreeSpaceChecksAllFilesBeforeFirstRequest() {
        val requests = AtomicInteger(0)
        val modelBytes = ByteArray(4_000)
        val drafterBytes = ByteArray(4_000)
        serveBytes("/model.aegon", modelBytes, counter = requests)
        serveBytes("/drafter/model.safetensors", drafterBytes, counter = requests)
        val drafter = AegonDrafterSpec(
            kind = "dflash",
            dirName = "drafter",
            files = listOf(
                AegonDrafterFile("model.safetensors", "$baseUrl/drafter/model.safetensors", drafterBytes.size.toLong(), sha256(drafterBytes)),
            ),
        )
        val store = AegonModelStore(
            dir = tempDir,
            context = null,
            connectionFactory = { it.openConnection() as HttpURLConnection },
            freeSpaceProvider = { 5_000L },
        )

        val err = try {
            store.download(specFor(bytes = modelBytes, drafter = drafter), includeDrafter = true)
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }

        assertEquals(AegonStatus.ERR_IO, err.status)
        assertEquals(0, requests.get())
    }

    @Test
    fun resumeReceiving200DeletesPartBeforeFreeSpaceCheck() {
        val payload = ByteArray(4_000) { (it % 127).toByte() }
        val partFile = File(tempDir, "model.aegon.part")
        partFile.writeBytes(ByteArray(1_500) { 0x33 })
        serveBytes("/model.aegon", payload, honorRange = false)

        val checks = AtomicInteger(0)
        val partExistedOn200Check = AtomicReference<Boolean?>(null)
        val store = AegonModelStore(
            dir = tempDir,
            context = null,
            connectionFactory = { it.openConnection() as HttpURLConnection },
            freeSpaceProvider = {
                val n = checks.incrementAndGet()
                if (n >= 3) {
                    partExistedOn200Check.set(partFile.exists())
                }
                100_000L
            },
        )

        val result = store.download(specFor(bytes = payload))

        assertArrayEquals(payload, result.modelFile.readBytes())
        assertEquals(false, partExistedOn200Check.get())
    }

    @Test
    fun toAegonExceptionPreservesUnderlyingCause() {
        val store = AegonModelStore(
            dir = tempDir,
            context = null,
            connectionFactory = { throw IOException("boom") },
        )
        val err = try {
            store.download(specFor(bytes = ByteArray(16)))
            fail("Expected AegonException")
            return
        } catch (e: AegonException) {
            e
        }
        assertEquals(AegonStatus.ERR_IO, err.status)
        assertNotNull(err.cause)
        assertTrue(err.cause is IOException)
    }

    private class FakeHttpURLConnection(
        url: URL,
        private val status: Int,
        private val headers: Map<String, String>,
        private val body: ByteArray,
    ) : HttpURLConnection(url) {
        override fun disconnect() = Unit
        override fun usingProxy(): Boolean = false
        override fun connect() = Unit
        override fun getResponseCode(): Int = status
        override fun getHeaderField(name: String?): String? =
            headers.entries.firstOrNull { it.key.equals(name, ignoreCase = true) }?.value
        override fun getInputStream(): InputStream = ByteArrayInputStream(body)
        override fun getErrorStream(): InputStream = ByteArrayInputStream(ByteArray(0))
        override fun getOutputStream(): ByteArrayOutputStream = ByteArrayOutputStream()
    }
}
