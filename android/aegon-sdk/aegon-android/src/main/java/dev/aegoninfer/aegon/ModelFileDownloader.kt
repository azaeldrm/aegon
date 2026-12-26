package dev.aegoninfer.aegon

import java.io.ByteArrayInputStream
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.ConnectException
import java.net.HttpURLConnection
import java.net.MalformedURLException
import java.net.SocketTimeoutException
import java.net.URI
import java.net.URL
import java.net.UnknownHostException
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantLock

internal class ModelFileDownloadException(
    internal val kind: Kind,
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause) {
    internal enum class Kind {
        CANCELLED,
        INVALID,
        IO,
    }
}

internal enum class ModelFileDownloadPhase {
    DOWNLOADING,
    VERIFYING,
}

internal data class ModelFileDownloadProgress(
    internal val phase: ModelFileDownloadPhase,
    internal val fileName: String,
    internal val bytesDone: Long,
    internal val totalBytes: Long,
) {
    internal val fraction: Float
        get() = if (totalBytes <= 0L) 1f else (bytesDone.toDouble() / totalBytes.toDouble()).toFloat().coerceIn(0f, 1f)
}

internal data class ModelFileRequest(
    internal val targetDir: File,
    internal val fileName: String,
    internal val url: String,
    internal val sizeBytes: Long,
    internal val sha256: String,
)

internal class ModelFileDownloadControl {
    private val cancelled = AtomicBoolean(false)
    private val lock = Any()
    private var activeResource: Closeable? = null

    internal val isCancelled: Boolean
        get() = cancelled.get()

    internal fun cancel() {
        cancelled.set(true)
        val resource = synchronized(lock) {
            val current = activeResource
            activeResource = null
            current
        }
        if (resource != null) {
            Thread({ runCatching { resource.close() } }, "aegon-dl-cancel").apply {
                isDaemon = true
                start()
            }
        }
    }

    internal fun attach(resource: Closeable) {
        val closeNow = synchronized(lock) {
            if (cancelled.get()) {
                true
            } else {
                activeResource = resource
                false
            }
        }
        if (closeNow) {
            Thread({ runCatching { resource.close() } }, "aegon-dl-cancel").apply {
                isDaemon = true
                start()
            }
        }
    }

    internal fun detach(resource: Closeable) {
        synchronized(lock) {
            if (activeResource === resource) {
                activeResource = null
            }
        }
    }
}

internal class ModelFileDownloader(
    private val connectionFactory: (URL) -> HttpURLConnection = { it.openConnection() as HttpURLConnection },
    private val freeSpaceProvider: (File) -> Long = { dir ->
        dir.mkdirs()
        dir.usableSpace
    },
    private val headroomBytes: Long = 0L,
    private val progressIntervalNanos: Long = DEFAULT_PROGRESS_INTERVAL_NANOS,
    private val clockNanos: () -> Long = { System.nanoTime() },
    private val connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
    private val readTimeoutMs: Int = DEFAULT_READ_TIMEOUT_MS,
) {
    private sealed interface ContentRange {
        data class ByteRange(val start: Long, val end: Long, val total: Long?) : ContentRange
        data class Unsatisfied(val total: Long) : ContentRange
    }

    private class HttpReply(
        val statusCode: Int,
        val contentLength: Long?,
        val contentRange: ContentRange?,
        val body: InputStream,
        private val conn: HttpURLConnection,
    ) : Closeable {
        private val closed = AtomicBoolean(false)

        override fun close() {
            if (closed.compareAndSet(false, true)) {
                runCatching { conn.disconnect() }
                runCatching { body.close() }
            }
        }
    }

    private class PathLockEntry(
        val lock: ReentrantLock = ReentrantLock(),
        var waiters: Int = 0,
    )

    private class ProgressTracker(
        private val totalBytes: Long,
        private val progressIntervalNanos: Long,
        private val clockNanos: () -> Long,
        private val onProgress: ((ModelFileDownloadProgress) -> Unit)?,
    ) {
        private var lastEmitNs = 0L
        private var lastPhase: ModelFileDownloadPhase? = null
        private var lastFileName: String = ""
        private var maxDownloadingBytes = 0L
        private var maxVerifyingBytes = 0L

        fun emit(phase: ModelFileDownloadPhase, fileName: String, bytesDone: Long, force: Boolean = false) {
            val callback = onProgress ?: return
            val clamped = bytesDone.coerceIn(0L, totalBytes)
            val monotonic = when (phase) {
                ModelFileDownloadPhase.DOWNLOADING -> {
                    if (clamped > maxDownloadingBytes) maxDownloadingBytes = clamped
                    maxDownloadingBytes
                }
                ModelFileDownloadPhase.VERIFYING -> {
                    if (clamped > maxVerifyingBytes) maxVerifyingBytes = clamped
                    maxVerifyingBytes
                }
            }
            val nowNs = clockNanos()
            val changedContext = phase != lastPhase || fileName != lastFileName
            if (!force && !changedContext && lastEmitNs != 0L && nowNs - lastEmitNs < progressIntervalNanos) {
                return
            }
            lastPhase = phase
            lastFileName = fileName
            lastEmitNs = nowNs
            callback(
                ModelFileDownloadProgress(
                    phase = phase,
                    fileName = fileName,
                    bytesDone = monotonic,
                    totalBytes = totalBytes,
                ),
            )
        }

        fun emitComplete(fileName: String) {
            emit(ModelFileDownloadPhase.VERIFYING, fileName, totalBytes, force = true)
        }
    }

    internal fun downloadBatch(
        requests: List<ModelFileRequest>,
        control: ModelFileDownloadControl = ModelFileDownloadControl(),
        onProgress: ((ModelFileDownloadProgress) -> Unit)? = null,
    ) {
        if (requests.isEmpty()) {
            throw ModelFileDownloadException(ModelFileDownloadException.Kind.INVALID, "No files to download.")
        }
        var totalBytes = 0L
        for (req in requests) {
            validateRequest(req)
            totalBytes = try {
                Math.addExact(totalBytes, req.sizeBytes)
            } catch (e: ArithmeticException) {
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.INVALID, "Total download size overflows.", e)
            }
        }
        throwIfCancelled(control)

        var batchRemainingBytes = 0L
        for (req in requests) {
            val target = File(req.targetDir, req.fileName)
            val expectedSha = normalizeSha256(req.sha256)
            if (isFastPathVerified(target, req.sizeBytes, expectedSha)) continue
            if (target.isFile && target.length() == req.sizeBytes) continue
            val part = partFileFor(target)
            val partLen = if (part.isFile && part.length() <= req.sizeBytes) part.length() else 0L
            batchRemainingBytes = try {
                Math.addExact(batchRemainingBytes, (req.sizeBytes - partLen).coerceAtLeast(0L))
            } catch (_: ArithmeticException) {
                Long.MAX_VALUE
            }
        }
        if (batchRemainingBytes > 0L) {
            checkFreeSpace(requests.first().targetDir, batchRemainingBytes, 0L)
        }

        val tracker = ProgressTracker(totalBytes, progressIntervalNanos, clockNanos, onProgress)
        var baseBytes = 0L
        for (req in requests) {
            downloadOne(req, baseBytes, tracker, control)
            baseBytes += req.sizeBytes
        }
        tracker.emitComplete(requests.last().fileName)
    }

    internal fun isVerified(request: ModelFileRequest): Boolean {
        validateRequest(request)
        val targetFile = File(request.targetDir, request.fileName)
        return isFastPathVerified(targetFile, request.sizeBytes, normalizeSha256(request.sha256))
    }

    internal fun deleteFiles(targetDir: File, fileName: String): Boolean {
        validatePlainName(fileName, "file name")
        val target = File(targetDir, fileName)
        var deleted = false
        for (f in listOf(target, partFileFor(target), verifiedFileFor(target), verifiedTempFileFor(target))) {
            if (f.exists() && f.delete()) {
                deleted = true
            }
        }
        return deleted
    }

    private fun downloadOne(
        request: ModelFileRequest,
        baseBytes: Long,
        tracker: ProgressTracker,
        control: ModelFileDownloadControl,
    ) {
        val expectedSha = normalizeSha256(request.sha256)
        val targetFile = File(request.targetDir, request.fileName)
        val partFile = partFileFor(targetFile)
        val verifiedFile = verifiedFileFor(targetFile)
        val lockKey = canonicalKey(targetFile)

        withPathLock(lockKey, control) {
            throwIfCancelled(control)
            if (!request.targetDir.exists() && !request.targetDir.mkdirs() && !request.targetDir.isDirectory) {
                throw ModelFileDownloadException(
                    ModelFileDownloadException.Kind.IO,
                    "Could not create directory ${request.targetDir.absolutePath}.",
                )
            }

            if (isFastPathVerified(targetFile, request.sizeBytes, expectedSha)) {
                tracker.emit(ModelFileDownloadPhase.DOWNLOADING, request.fileName, baseBytes + request.sizeBytes, force = true)
                tracker.emit(ModelFileDownloadPhase.VERIFYING, request.fileName, baseBytes + request.sizeBytes, force = true)
                return@withPathLock
            }

            if (targetFile.isFile && targetFile.length() == request.sizeBytes) {
                val actualSha = hashFile(targetFile, request.fileName, baseBytes, request.sizeBytes, tracker, control)
                if (actualSha == expectedSha) {
                    writeVerifiedMarker(targetFile, expectedSha, request.sizeBytes)
                    tracker.emit(ModelFileDownloadPhase.DOWNLOADING, request.fileName, baseBytes + request.sizeBytes, force = true)
                    tracker.emit(ModelFileDownloadPhase.VERIFYING, request.fileName, baseBytes + request.sizeBytes, force = true)
                    return@withPathLock
                }
                deleteQuietly(verifiedFile)
                deleteQuietly(verifiedTempFileFor(targetFile))
                deleteQuietly(targetFile)
            } else if (targetFile.exists()) {
                deleteQuietly(verifiedFile)
                deleteQuietly(verifiedTempFileFor(targetFile))
                deleteQuietly(targetFile)
            }

            var resumeOffset = if (partFile.isFile) partFile.length() else 0L
            if (resumeOffset > request.sizeBytes) {
                deleteQuietly(partFile)
                resumeOffset = 0L
            }

            checkFreeSpace(request.targetDir, request.sizeBytes, resumeOffset)

            var hashRestartUsed = false
            var retryUsed = false

            while (true) {
                throwIfCancelled(control)
                var resumedThisAttempt = false

                if (resumeOffset == request.sizeBytes && partFile.isFile) {
                    resumedThisAttempt = true
                } else {
                    val rangeStart = if (resumeOffset > 0L) resumeOffset else null
                    val reply = openWithRedirects(request.url, rangeStart, control)
                    var shouldRetry = false
                    try {
                        when (val status = reply.statusCode) {
                            HttpURLConnection.HTTP_PARTIAL -> {
                                val cr = reply.contentRange as? ContentRange.ByteRange
                                if (rangeStart == null || cr == null || cr.start != resumeOffset) {
                                    deleteQuietly(partFile)
                                    resumeOffset = 0L
                                    if (!retryUsed) {
                                        retryUsed = true
                                        shouldRetry = true
                                    } else {
                                        throw ModelFileDownloadException(
                                            ModelFileDownloadException.Kind.IO,
                                            "Server returned an invalid Content-Range response.",
                                        )
                                    }
                                } else {
                                    val serverTotal = cr.total ?: reply.contentLength?.let { resumeOffset + it }
                                    if (serverTotal != null && serverTotal != request.sizeBytes) {
                                        throw ModelFileDownloadException(
                                            ModelFileDownloadException.Kind.IO,
                                            "Server file size ($serverTotal bytes) does not match expected size (${request.sizeBytes} bytes).",
                                        )
                                    }
                                    checkFreeSpace(request.targetDir, request.sizeBytes, resumeOffset)
                                    resumedThisAttempt = true
                                    streamToPart(
                                        input = reply.body,
                                        partFile = partFile,
                                        append = true,
                                        startOffset = resumeOffset,
                                        fileName = request.fileName,
                                        baseBytes = baseBytes,
                                        expectedSize = request.sizeBytes,
                                        tracker = tracker,
                                        control = control,
                                    )
                                }
                            }

                            HttpURLConnection.HTTP_OK -> {
                                val serverTotal = reply.contentLength
                                if (serverTotal != null && serverTotal != request.sizeBytes) {
                                    throw ModelFileDownloadException(
                                        ModelFileDownloadException.Kind.IO,
                                        "Server file size ($serverTotal bytes) does not match expected size (${request.sizeBytes} bytes).",
                                    )
                                }
                                if (resumeOffset > 0L) {
                                    deleteQuietly(partFile)
                                    resumeOffset = 0L
                                }
                                checkFreeSpace(request.targetDir, request.sizeBytes, 0L)
                                streamToPart(
                                    input = reply.body,
                                    partFile = partFile,
                                    append = false,
                                    startOffset = 0L,
                                    fileName = request.fileName,
                                    baseBytes = baseBytes,
                                    expectedSize = request.sizeBytes,
                                    tracker = tracker,
                                    control = control,
                                )
                            }

                            HTTP_RANGE_NOT_SATISFIABLE -> {
                                val unsatisfiedTotal = (reply.contentRange as? ContentRange.Unsatisfied)?.total
                                if (unsatisfiedTotal == request.sizeBytes && resumeOffset == request.sizeBytes) {
                                    resumedThisAttempt = true
                                } else if (!retryUsed) {
                                    deleteQuietly(partFile)
                                    resumeOffset = 0L
                                    retryUsed = true
                                    shouldRetry = true
                                } else {
                                    throw ModelFileDownloadException(
                                        ModelFileDownloadException.Kind.IO,
                                        "Server rejected the resume offset (HTTP 416).",
                                    )
                                }
                            }

                            else -> {
                                throw ModelFileDownloadException(
                                    ModelFileDownloadException.Kind.IO,
                                    "Server returned HTTP $status for ${request.fileName}.",
                                )
                            }
                        }
                    } catch (e: IOException) {
                        if (control.isCancelled || Thread.currentThread().isInterrupted) {
                            throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.", e)
                        }
                        throw mapIoException(e, partFile.isFile && partFile.length() > 0L)
                    } finally {
                        control.detach(reply)
                        reply.close()
                    }

                    if (shouldRetry) {
                        continue
                    }
                }

                throwIfCancelled(control)

                if (!partFile.isFile || partFile.length() != request.sizeBytes) {
                    val actual = if (partFile.isFile) partFile.length() else 0L
                    deleteQuietly(partFile)
                    throw ModelFileDownloadException(
                        ModelFileDownloadException.Kind.IO,
                        "Downloaded size ($actual bytes) does not match expected size (${request.sizeBytes} bytes).",
                    )
                }

                val actualSha = hashFile(partFile, request.fileName, baseBytes, request.sizeBytes, tracker, control)
                if (actualSha != expectedSha) {
                    deleteQuietly(partFile)
                    if (resumedThisAttempt && !hashRestartUsed) {
                        hashRestartUsed = true
                        resumeOffset = 0L
                        continue
                    }
                    throw ModelFileDownloadException(
                        ModelFileDownloadException.Kind.IO,
                        "SHA-256 verification failed for ${request.fileName} (got ${actualSha.take(12)}, expected ${expectedSha.take(12)}).",
                    )
                }

                throwIfCancelled(control)
                moveAtomically(partFile, targetFile)
                writeVerifiedMarker(targetFile, expectedSha, request.sizeBytes)
                tracker.emit(ModelFileDownloadPhase.VERIFYING, request.fileName, baseBytes + request.sizeBytes, force = true)
                return@withPathLock
            }
        }
    }

    private fun openWithRedirects(
        rawUrl: String,
        rangeStart: Long?,
        control: ModelFileDownloadControl,
    ): HttpReply {
        validateUrl(rawUrl)
        var currentUrl = parseUrl(rawUrl)
        var redirects = 0

        while (true) {
            throwIfCancelled(control)
            val conn = try {
                connectionFactory(currentUrl)
            } catch (e: IOException) {
                throw mapIoException(e, false)
            }
            val connHandle = Closeable { runCatching { conn.disconnect() } }
            control.attach(connHandle)
            if (control.isCancelled || Thread.currentThread().isInterrupted) {
                control.detach(connHandle)
                runCatching { conn.disconnect() }
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.")
            }

            try {
                conn.requestMethod = "GET"
                conn.instanceFollowRedirects = false
                conn.connectTimeout = connectTimeoutMs
                conn.readTimeout = readTimeoutMs
                conn.useCaches = false
                conn.setRequestProperty("Accept-Encoding", "identity")
                if (rangeStart != null && rangeStart > 0L) {
                    conn.setRequestProperty("Range", "bytes=$rangeStart-")
                }
            } catch (e: IllegalArgumentException) {
                control.detach(connHandle)
                runCatching { conn.disconnect() }
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.INVALID, e.message ?: "Invalid request header.", e)
            }

            val status = try {
                conn.responseCode
            } catch (e: IOException) {
                control.detach(connHandle)
                runCatching { conn.disconnect() }
                if (control.isCancelled || Thread.currentThread().isInterrupted) {
                    throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.", e)
                }
                throw mapIoException(e, rangeStart != null && rangeStart > 0L)
            }

            if (status in REDIRECT_CODES) {
                val location = conn.getHeaderField("Location")
                control.detach(connHandle)
                runCatching { conn.disconnect() }
                if (location.isNullOrBlank()) {
                    throw ModelFileDownloadException(
                        ModelFileDownloadException.Kind.IO,
                        "Redirect response (HTTP $status) is missing a Location header.",
                    )
                }
                if (redirects >= MAX_REDIRECTS) {
                    throw ModelFileDownloadException(
                        ModelFileDownloadException.Kind.IO,
                        "Too many redirects (more than $MAX_REDIRECTS).",
                    )
                }
                val nextUrl = try {
                    URL(currentUrl, location)
                } catch (e: MalformedURLException) {
                    throw ModelFileDownloadException(ModelFileDownloadException.Kind.INVALID, "Invalid redirect URL: $location", e)
                }
                val prevScheme = currentUrl.protocol.lowercase(Locale.US)
                val nextScheme = nextUrl.protocol.lowercase(Locale.US)
                if (prevScheme == "https" && nextScheme != "https") {
                    throw ModelFileDownloadException(
                        ModelFileDownloadException.Kind.INVALID,
                        "Refused insecure redirect from HTTPS to ${nextScheme.uppercase(Locale.US)}.",
                    )
                }
                validateUrl(nextUrl.toString())
                currentUrl = nextUrl
                redirects += 1
                continue
            }

            val contentLength = conn.getHeaderField("Content-Length")?.trim()?.toLongOrNull()?.takeIf { it >= 0L }
            val contentRange = parseContentRange(conn.getHeaderField("Content-Range"))
            val body = try {
                if (status in 200..299) {
                    conn.inputStream
                } else {
                    conn.errorStream ?: ByteArrayInputStream(ByteArray(0))
                }
            } catch (e: IOException) {
                control.detach(connHandle)
                runCatching { conn.disconnect() }
                if (control.isCancelled || Thread.currentThread().isInterrupted) {
                    throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.", e)
                }
                throw mapIoException(e, rangeStart != null && rangeStart > 0L)
            }

            val reply = HttpReply(status, contentLength, contentRange, body, conn)
            control.attach(reply)
            if (control.isCancelled || Thread.currentThread().isInterrupted) {
                control.detach(reply)
                reply.close()
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.")
            }
            return reply
        }
    }

    private fun streamToPart(
        input: InputStream,
        partFile: File,
        append: Boolean,
        startOffset: Long,
        fileName: String,
        baseBytes: Long,
        expectedSize: Long,
        tracker: ProgressTracker,
        control: ModelFileDownloadControl,
    ) {
        var downloaded = startOffset
        val buffer = ByteArray(STREAM_BUFFER_BYTES)
        tracker.emit(ModelFileDownloadPhase.DOWNLOADING, fileName, baseBytes + downloaded, force = true)

        try {
            FileOutputStream(partFile, append).use { out ->
                while (true) {
                    if (control.isCancelled || Thread.currentThread().isInterrupted) {
                        syncQuietly(out)
                        throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.")
                    }
                    val read = input.read(buffer)
                    if (read < 0) break
                    if (read == 0) continue

                    if (downloaded + read > expectedSize) {
                        out.flush()
                        out.close()
                        deleteQuietly(partFile)
                        throw ModelFileDownloadException(
                            ModelFileDownloadException.Kind.IO,
                            "Server sent more bytes than expected ($expectedSize bytes) for $fileName.",
                        )
                    }

                    out.write(buffer, 0, read)
                    downloaded += read
                    tracker.emit(ModelFileDownloadPhase.DOWNLOADING, fileName, baseBytes + downloaded)
                }
                out.flush()
                out.fd.sync()
            }
        } catch (e: ModelFileDownloadException) {
            throw e
        } catch (e: IOException) {
            if (control.isCancelled || Thread.currentThread().isInterrupted) {
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.", e)
            }
            throw mapIoException(e, partFile.isFile && partFile.length() > 0L)
        }

        throwIfCancelled(control)
        if (downloaded != expectedSize) {
            throw ModelFileDownloadException(
                ModelFileDownloadException.Kind.IO,
                "Connection closed early at $downloaded of $expectedSize bytes for $fileName.",
            )
        }
        tracker.emit(ModelFileDownloadPhase.DOWNLOADING, fileName, baseBytes + downloaded, force = true)
    }

    private fun hashFile(
        file: File,
        fileName: String,
        baseBytes: Long,
        totalFileSize: Long,
        tracker: ProgressTracker,
        control: ModelFileDownloadControl,
    ): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(HASH_BUFFER_BYTES)
        var hashed = 0L
        tracker.emit(ModelFileDownloadPhase.VERIFYING, fileName, baseBytes, force = true)
        try {
            file.inputStream().use { input ->
                while (true) {
                    throwIfCancelled(control)
                    val read = input.read(buffer)
                    if (read < 0) break
                    if (read == 0) continue
                    digest.update(buffer, 0, read)
                    hashed += read
                    tracker.emit(ModelFileDownloadPhase.VERIFYING, fileName, baseBytes + hashed.coerceAtMost(totalFileSize))
                }
            }
        } catch (e: ModelFileDownloadException) {
            throw e
        } catch (e: IOException) {
            if (control.isCancelled || Thread.currentThread().isInterrupted) {
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.", e)
            }
            throw ModelFileDownloadException(
                ModelFileDownloadException.Kind.IO,
                "Failed to verify $fileName: ${e.message ?: e.javaClass.simpleName}",
                e,
            )
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun isFastPathVerified(targetFile: File, expectedSize: Long, expectedSha256: String): Boolean {
        if (!targetFile.isFile || targetFile.length() != expectedSize) return false
        val marker = readVerifiedMarker(verifiedFileFor(targetFile)) ?: return false
        return marker.sha256 == expectedSha256 &&
            marker.size == expectedSize &&
            marker.mtime == targetFile.lastModified()
    }

    private data class VerifiedMarker(
        val sha256: String,
        val size: Long,
        val mtime: Long,
    )

    private fun readVerifiedMarker(file: File): VerifiedMarker? {
        if (!file.isFile) return null
        return runCatching {
            val map = mutableMapOf<String, String>()
            file.readLines(Charsets.UTF_8).forEach { line ->
                val idx = line.indexOf('=')
                if (idx > 0) {
                    map[line.substring(0, idx).trim()] = line.substring(idx + 1).trim()
                }
            }
            val sha = map["sha256"]?.lowercase(Locale.US)?.takeIf { SHA256_REGEX.matches(it) } ?: return null
            val size = map["size"]?.toLongOrNull()?.takeIf { it > 0L } ?: return null
            val mtime = map["mtime"]?.toLongOrNull() ?: return null
            VerifiedMarker(sha256 = sha, size = size, mtime = mtime)
        }.getOrNull()
    }

    private fun writeVerifiedMarker(targetFile: File, sha256: String, sizeBytes: Long) {
        val mtime = targetFile.lastModified()
        val text = "sha256=$sha256\nsize=$sizeBytes\nmtime=$mtime\n"
        val tmp = verifiedTempFileFor(targetFile)
        val marker = verifiedFileFor(targetFile)
        try {
            FileOutputStream(tmp, false).use { out ->
                out.write(text.toByteArray(Charsets.UTF_8))
                out.flush()
                out.fd.sync()
            }
            moveAtomically(tmp, marker)
        } catch (e: IOException) {
            deleteQuietly(tmp)
            throw ModelFileDownloadException(
                ModelFileDownloadException.Kind.IO,
                "Failed to write verification marker for ${targetFile.name}: ${e.message ?: e.javaClass.simpleName}",
                e,
            )
        }
    }

    private fun moveAtomically(source: File, destination: File) {
        try {
            try {
                Files.move(
                    source.toPath(),
                    destination.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING,
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(
                    source.toPath(),
                    destination.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                )
            }
        } catch (e: IOException) {
            throw ModelFileDownloadException(
                ModelFileDownloadException.Kind.IO,
                "Failed to move ${source.name} to ${destination.name}: ${e.message ?: e.javaClass.simpleName}",
                e,
            )
        }
    }

    private fun checkFreeSpace(dir: File, totalBytes: Long, alreadyDownloaded: Long) {
        val remaining = (totalBytes - alreadyDownloaded).coerceAtLeast(0L)
        val needed = try {
            Math.addExact(remaining, headroomBytes)
        } catch (_: ArithmeticException) {
            Long.MAX_VALUE
        }
        val available = freeSpaceProvider(dir)
        if (available < needed) {
            throw ModelFileDownloadException(
                ModelFileDownloadException.Kind.IO,
                "Not enough free space: need $needed bytes, $available bytes available.",
            )
        }
    }

    private fun mapIoException(error: IOException, hasPart: Boolean): ModelFileDownloadException {
        val hint = if (hasPart) " Retry to resume." else ""
        val message = when (error) {
            is SocketTimeoutException -> "Connection timed out.$hint"
            is UnknownHostException -> "Host not found.$hint"
            is ConnectException -> "Could not connect to server.$hint"
            is MalformedURLException -> return ModelFileDownloadException(
                ModelFileDownloadException.Kind.INVALID,
                "Invalid URL: ${error.message ?: "malformed"}",
                error,
            )
            else -> "Network error (${error.message ?: error.javaClass.simpleName}).$hint"
        }
        return ModelFileDownloadException(ModelFileDownloadException.Kind.IO, message, error)
    }

    private fun throwIfCancelled(control: ModelFileDownloadControl) {
        if (control.isCancelled || Thread.currentThread().isInterrupted) {
            throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.")
        }
    }

    private fun <T> withPathLock(key: String, control: ModelFileDownloadControl, block: () -> T): T {
        val entry = PATH_LOCKS.compute(key) { _, existing ->
            val current = existing ?: PathLockEntry()
            current.waiters += 1
            current
        }!!
        var acquired = false
        try {
            while (!acquired) {
                throwIfCancelled(control)
                acquired = try {
                    entry.lock.tryLock(LOCK_POLL_MS, TimeUnit.MILLISECONDS)
                } catch (e: InterruptedException) {
                    Thread.currentThread().interrupt()
                    throw ModelFileDownloadException(ModelFileDownloadException.Kind.CANCELLED, "Download cancelled.", e)
                }
            }
            return block()
        } finally {
            if (acquired) {
                entry.lock.unlock()
            }
            PATH_LOCKS.compute(key) { _, existing ->
                if (existing == null) {
                    null
                } else {
                    existing.waiters -= 1
                    if (existing.waiters <= 0) null else existing
                }
            }
        }
    }

    private fun syncQuietly(out: FileOutputStream) {
        runCatching { out.flush() }
        runCatching { out.fd.sync() }
    }

    private fun deleteQuietly(file: File) {
        if (file.exists()) {
            file.delete()
        }
    }

    internal companion object {
        internal const val PART_SUFFIX: String = ".part"
        internal const val VERIFIED_SUFFIX: String = ".verified"
        internal const val VERIFIED_TEMP_SUFFIX: String = ".verified.tmp"
        internal const val DEFAULT_CONNECT_TIMEOUT_MS: Int = 15_000
        internal const val DEFAULT_READ_TIMEOUT_MS: Int = 30_000
        internal const val DEFAULT_PROGRESS_INTERVAL_NANOS: Long = 100_000_000L

        private const val MAX_REDIRECTS: Int = 5
        private const val HTTP_RANGE_NOT_SATISFIABLE: Int = 416
        private const val STREAM_BUFFER_BYTES: Int = 64 * 1024
        private const val HASH_BUFFER_BYTES: Int = 256 * 1024
        private const val LOCK_POLL_MS: Long = 50L
        private val REDIRECT_CODES: Set<Int> = setOf(301, 302, 303, 307, 308)
        private val LOOPBACK_HOSTS: Set<String> = setOf("127.0.0.1", "localhost")
        private val SHA256_REGEX: Regex = Regex("^[0-9a-f]{64}$")
        private val BYTE_RANGE_REGEX: Regex = Regex("""^bytes\s+(\d+)-(\d+)/(\d+|\*)$""", RegexOption.IGNORE_CASE)
        private val UNSATISFIED_REGEX: Regex = Regex("""^bytes\s+\*/(\d+)$""", RegexOption.IGNORE_CASE)
        private val PATH_LOCKS: ConcurrentHashMap<String, PathLockEntry> = ConcurrentHashMap()

        internal fun partFileFor(targetFile: File): File = File(targetFile.parentFile, "${targetFile.name}$PART_SUFFIX")

        internal fun verifiedFileFor(targetFile: File): File = File(targetFile.parentFile, "${targetFile.name}$VERIFIED_SUFFIX")

        internal fun verifiedTempFileFor(targetFile: File): File = File(targetFile.parentFile, "${targetFile.name}$VERIFIED_TEMP_SUFFIX")

        internal fun validateRequest(request: ModelFileRequest) {
            validatePlainName(request.fileName, "file name")
            validateUrl(request.url)
            if (request.sizeBytes <= 0L) {
                throw ModelFileDownloadException(
                    ModelFileDownloadException.Kind.INVALID,
                    "Expected file size must be > 0, got ${request.sizeBytes}.",
                )
            }
            val sha = normalizeSha256(request.sha256)
            if (!SHA256_REGEX.matches(sha)) {
                throw ModelFileDownloadException(
                    ModelFileDownloadException.Kind.INVALID,
                    "Invalid SHA-256 hash for ${request.fileName}.",
                )
            }
        }

        internal fun validatePlainName(name: String, label: String) {
            if (
                name.isEmpty() ||
                name == "." ||
                name == ".." ||
                name.contains('/') ||
                name.contains('\\') ||
                name.any { it.code < 0x20 || it.code == 0x7F }
            ) {
                throw ModelFileDownloadException(
                    ModelFileDownloadException.Kind.INVALID,
                    "Invalid $label: '$name'.",
                )
            }
        }

        internal fun validateUrl(rawUrl: String) {
            if (rawUrl.isBlank() || rawUrl.any { it.isWhitespace() || it.code < 0x20 || it.code == 0x7F }) {
                throw ModelFileDownloadException(
                    ModelFileDownloadException.Kind.INVALID,
                    "Invalid download URL.",
                )
            }
            val beforeQuery = rawUrl.substringBefore('#').substringBefore('?')
            if (beforeQuery.contains('\\')) {
                throw ModelFileDownloadException(
                    ModelFileDownloadException.Kind.INVALID,
                    "Invalid download URL.",
                )
            }
            val uri = try {
                URI(rawUrl)
            } catch (e: Exception) {
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.INVALID, "Invalid download URL.", e)
            }
            val url = parseUrl(rawUrl)
            val uriScheme = uri.scheme?.lowercase(Locale.US)
            val urlScheme = url.protocol?.lowercase(Locale.US)
            if (uriScheme.isNullOrEmpty() || uriScheme != urlScheme) {
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.INVALID, "Invalid download URL scheme.")
            }
            if (uri.rawUserInfo != null || url.userInfo != null) {
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.INVALID, "Credentials in download URL are not allowed.")
            }
            val host = uri.host?.lowercase(Locale.US)
            val urlHost = url.host?.lowercase(Locale.US)
            if (host.isNullOrEmpty() || host != urlHost) {
                throw ModelFileDownloadException(ModelFileDownloadException.Kind.INVALID, "Invalid download URL host.")
            }
            when (uriScheme) {
                "https" -> Unit
                "http" -> {
                    if (host !in LOOPBACK_HOSTS) {
                        throw ModelFileDownloadException(
                            ModelFileDownloadException.Kind.INVALID,
                            "Only HTTPS URLs are allowed (HTTP is allowed only for localhost and 127.0.0.1).",
                        )
                    }
                }
                else -> throw ModelFileDownloadException(
                    ModelFileDownloadException.Kind.INVALID,
                    "Unsupported download URL scheme: $uriScheme.",
                )
            }
        }

        private fun parseUrl(rawUrl: String): URL = try {
            URL(rawUrl)
        } catch (e: MalformedURLException) {
            throw ModelFileDownloadException(ModelFileDownloadException.Kind.INVALID, "Invalid download URL.", e)
        }

        private fun normalizeSha256(raw: String): String = raw.trim().lowercase(Locale.US)

        private fun canonicalKey(file: File): String = try {
            file.canonicalPath
        } catch (_: IOException) {
            file.absolutePath
        }

        private fun parseContentRange(header: String?): ContentRange? {
            val trimmed = header?.trim() ?: return null
            BYTE_RANGE_REGEX.matchEntire(trimmed)?.let { match ->
                val start = match.groupValues[1].toLongOrNull() ?: return null
                val end = match.groupValues[2].toLongOrNull() ?: return null
                val totalStr = match.groupValues[3]
                val total = if (totalStr == "*") null else (totalStr.toLongOrNull() ?: return null)
                if (start < 0L || end < start) return null
                if (total != null && end >= total) return null
                return ContentRange.ByteRange(start, end, total)
            }
            UNSATISFIED_REGEX.matchEntire(trimmed)?.let { match ->
                val total = match.groupValues[1].toLongOrNull() ?: return null
                if (total < 0L) return null
                return ContentRange.Unsatisfied(total)
            }
            return null
        }
    }
}
