package dev.aegon.chat.models

import dev.aegon.chat.settings.HfAuth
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
import java.net.URL
import java.net.UnknownHostException
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

sealed interface ContentRange {
  data class ByteRange(val start: Long, val end: Long, val total: Long?) : ContentRange
  data class Unsatisfied(val total: Long) : ContentRange

  companion object {
    private val BYTE_RANGE_REGEX = Regex(
      pattern = """^bytes\s+(\d+)-(\d+)/(\d+|\*)$""",
      option = RegexOption.IGNORE_CASE,
    )
    private val UNSATISFIED_REGEX = Regex(
      pattern = """^bytes\s+\*/(\d+)$""",
      option = RegexOption.IGNORE_CASE,
    )

    fun parse(header: String?): ContentRange? {
      val trimmed = header?.trim() ?: return null
      BYTE_RANGE_REGEX.matchEntire(trimmed)?.let { match ->
        val start = match.groupValues[1].toLongOrNull() ?: return null
        val end = match.groupValues[2].toLongOrNull() ?: return null
        val totalStr = match.groupValues[3]
        val total = if (totalStr == "*") null else (totalStr.toLongOrNull() ?: return null)
        if (start < 0L || end < start) return null
        if (total != null && end >= total) return null
        return ByteRange(start, end, total)
      }
      UNSATISFIED_REGEX.matchEntire(trimmed)?.let { match ->
        val total = match.groupValues[1].toLongOrNull() ?: return null
        if (total < 0L) return null
        return Unsatisfied(total)
      }
      return null
    }
  }
}

interface HttpResponse : Closeable {
  val statusCode: Int
  val contentLength: Long?
  val contentRange: ContentRange?
  val etag: String?
  val body: InputStream
  val finalUrl: String? get() = null
}

fun interface HttpFetchClient {
  @Throws(IOException::class)
  fun open(url: String, rangeStart: Long?, ifRange: String?): HttpResponse

  /**
   * Opens a bounded inclusive HTTP Range request (`Range: bytes=[rangeStart]-[rangeEndInclusive]`).
   */
  @Throws(IOException::class)
  fun openRange(url: String, rangeStart: Long, rangeEndInclusive: Long): HttpResponse {
    throw UnsupportedOperationException("Bounded byte-range requests are not supported by this HttpFetchClient.")
  }
}

class HttpUrlConnectionFetchClient(
  private val connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
  private val readTimeoutMs: Int = DEFAULT_READ_TIMEOUT_MS,
  private val maxRedirects: Int = DEFAULT_MAX_REDIRECTS,
  private val connectionFactory: (URL) -> HttpURLConnection = { it.openConnection() as HttpURLConnection },
  private val authTokenProvider: () -> String? = { null },
) : HttpFetchClient {
  override fun open(url: String, rangeStart: Long?, ifRange: String?): HttpResponse {
    val rangeHeader = if (rangeStart != null && rangeStart > 0L) "bytes=$rangeStart-" else null
    val effectiveIfRange = if (rangeHeader != null && !ifRange.isNullOrBlank()) ifRange else null
    return openWithRange(url, rangeHeader, effectiveIfRange)
  }

  override fun openRange(url: String, rangeStart: Long, rangeEndInclusive: Long): HttpResponse {
    if (rangeStart < 0L || rangeEndInclusive < rangeStart) {
      throw IOException("Invalid byte range: $rangeStart-$rangeEndInclusive")
    }
    return openWithRange(url, "bytes=$rangeStart-$rangeEndInclusive", null)
  }

  private fun openWithRange(url: String, rangeHeader: String?, ifRange: String?): HttpResponse {
    var currentUrl = URL(url)
    var redirects = 0
    var fallbackEtag: String? = null

    while (true) {
      val token = authTokenProvider()
      val authHeader = HfAuth.authorizationHeader(currentUrl, token)
      val conn = connectionFactory(currentUrl).apply {
        requestMethod = "GET"
        instanceFollowRedirects = false
        connectTimeout = connectTimeoutMs
        readTimeout = readTimeoutMs
        useCaches = false
        setRequestProperty("Accept-Encoding", "identity")
        setRequestProperty("User-Agent", "AegonChat/0.1.0")
        if (authHeader != null) {
          setRequestProperty("Authorization", authHeader)
        }
        if (rangeHeader != null) {
          setRequestProperty("Range", rangeHeader)
          if (!ifRange.isNullOrBlank()) {
            setRequestProperty("If-Range", ifRange)
          }
        }
      }

      val status = try {
        conn.responseCode
      } catch (e: IOException) {
        conn.disconnect()
        val msg = e.message
        if (msg != null && HfAuth.redact(msg, token) != msg) {
          throw IOException(HfAuth.redact(msg, token))
        }
        throw e
      }

      if (status in REDIRECT_CODES) {
        val location = conn.getHeaderField("Location")
        val linkedEtag = conn.getHeaderField("X-Linked-ETag")?.trim()?.takeIf { it.isNotEmpty() }
        if (linkedEtag != null && fallbackEtag == null) {
          fallbackEtag = linkedEtag
        }
        conn.disconnect()
        if (location.isNullOrBlank() || redirects >= maxRedirects) {
          throw IOException("Too many redirects or missing Location header (HTTP $status).")
        }
        val nextUrl = URL(currentUrl, location)
        val prevScheme = currentUrl.protocol.lowercase(Locale.US)
        val nextScheme = nextUrl.protocol.lowercase(Locale.US)
        if (prevScheme == "https" && nextScheme != "https") {
          throw IOException("Refused insecure redirect from HTTPS to ${nextScheme.uppercase(Locale.US)}.")
        }
        currentUrl = nextUrl
        redirects += 1
        continue
      }

      val lengthHeader = conn.getHeaderField("Content-Length")?.trim()?.toLongOrNull()?.takeIf { it >= 0L }
      val rangeHeader = ContentRange.parse(conn.getHeaderField("Content-Range"))
      val responseEtag = conn.getHeaderField("ETag")?.trim()?.takeIf { it.isNotEmpty() } ?: fallbackEtag
      val stream = if (status in 200..299) {
        conn.inputStream
      } else {
        conn.errorStream ?: ByteArrayInputStream(ByteArray(0))
      }

      val resolvedFinalUrl = currentUrl.toString()
      return object : HttpResponse {
        override val statusCode: Int = status
        override val contentLength: Long? = lengthHeader
        override val contentRange: ContentRange? = rangeHeader
        override val etag: String? = responseEtag
        override val body: InputStream = stream
        override val finalUrl: String = resolvedFinalUrl
        private val closed = AtomicBoolean(false)

        override fun close() {
          if (closed.compareAndSet(false, true)) {
            runCatching { stream.close() }
            runCatching { conn.disconnect() }
          }
        }
      }
    }
  }

  companion object {
    const val DEFAULT_CONNECT_TIMEOUT_MS = 15_000
    const val DEFAULT_READ_TIMEOUT_MS = 30_000
    const val DEFAULT_MAX_REDIRECTS = 5
    private val REDIRECT_CODES = setOf(301, 302, 303, 307, 308)
  }
}

enum class DownloadPhase {
  DOWNLOADING,
  VERIFYING,
}

data class DownloadProgress(
  val phase: DownloadPhase,
  val bytesDone: Long,
  val totalBytes: Long?,
  val bytesPerSec: Long,
) {
  val fraction: Float?
    get() {
      val total = totalBytes ?: return null
      if (total <= 0L) return null
      return (bytesDone.toDouble() / total.toDouble()).toFloat().coerceIn(0f, 1f)
    }

  val percent: Int?
    get() = fraction?.let { (it * 100f).toInt().coerceIn(0, 100) }
}

enum class DownloadFailureKind {
  INVALID_URL,
  NOT_ENOUGH_SPACE,
  NETWORK_ERROR,
  HTTP_ERROR,
  SIZE_MISMATCH,
  HASH_MISMATCH,
  IO_ERROR,
}

sealed interface DownloadResult {
  data class Success(
    val modelFile: File,
    val sizeBytes: Long,
    val sha256: String?,
  ) : DownloadResult

  data class Paused(
    val bytesDownloaded: Long,
    val totalBytes: Long?,
  ) : DownloadResult

  data object Cancelled : DownloadResult

  data class Failed(
    val kind: DownloadFailureKind,
    val message: String,
    val canResume: Boolean,
  ) : DownloadResult
}

data class PendingDownload(
  val url: String,
  val fileName: String,
  val partBytes: Long,
  val expectedBytes: Long?,
  val etag: String? = null,
)

class DownloadControl {
  private val paused = AtomicBoolean(false)
  private val cancelled = AtomicBoolean(false)
  private val lock = Any()
  private var activeResource: Closeable? = null

  val isPaused: Boolean
    get() = paused.get()

  val isCancelled: Boolean
    get() = cancelled.get()

  val isStopped: Boolean
    get() = paused.get() || cancelled.get()

  fun pause() {
    paused.set(true)
    closeActiveResource()
  }

  fun cancel() {
    cancelled.set(true)
    closeActiveResource()
  }

  internal fun attach(resource: Closeable) {
    val shouldCloseImmediately = synchronized(lock) {
      if (isStopped) {
        true
      } else {
        activeResource = resource
        false
      }
    }
    if (shouldCloseImmediately) {
      runCatching { resource.close() }
    }
  }

  internal fun detach(resource: Closeable) {
    synchronized(lock) {
      if (activeResource === resource) {
        activeResource = null
      }
    }
  }

  private fun closeActiveResource() {
    val res = synchronized(lock) {
      val current = activeResource
      activeResource = null
      current
    }
    if (res != null) {
      runCatching { res.close() }
    }
  }
}

/**
 * Resumable HTTP Range downloader for `.gguf` and `.aegon` model files.
 *
 * Uses per-file `<fileName>.part` and `<fileName>.part.meta` sidecars inside [modelsDir],
 * never deletes sibling installed models, preserves Range across redirects, validates ETag/size,
 * verifies optional SHA-256, and atomically renames into place.
 */
class ModelDownloader(
  private val modelsDir: File,
  private val httpClient: HttpFetchClient = HttpUrlConnectionFetchClient(),
  private val freeSpaceProvider: () -> Long = {
    modelsDir.mkdirs()
    modelsDir.usableSpace
  },
  private val headroomBytes: Long = ByteFormat.DEFAULT_FREE_HEADROOM_BYTES,
  private val progressIntervalNanos: Long = DEFAULT_PROGRESS_INTERVAL_NANOS,
  private val clockNanos: () -> Long = { System.nanoTime() },
  private val urlValidator: (String) -> String? = { raw ->
    (ModelUrlValidator.validate(raw) as? UrlValidationResult.Invalid)?.reason
  },
) {
  internal val fetchClient: HttpFetchClient get() = httpClient

  fun partFileFor(fileName: String): File = File(modelsDir, "$fileName$PART_SUFFIX")

  fun metaFileFor(fileName: String): File = File(modelsDir, "$fileName$META_SUFFIX")

  fun readPendingDownload(fileName: String, forUrl: String? = null): PendingDownload? {
    val metaFile = metaFileFor(fileName)
    val meta = readMeta(metaFile) ?: return null
    if (forUrl != null && meta.url != forUrl.trim()) return null
    val part = partFileFor(meta.fileName)
    if (!part.exists() || !part.isFile) return null
    val partBytes = part.length()
    if (partBytes <= 0L) return null
    return PendingDownload(
      url = meta.url,
      fileName = meta.fileName,
      partBytes = partBytes,
      expectedBytes = meta.expectedBytes,
      etag = meta.etag,
    )
  }

  fun listPendingDownloads(): List<PendingDownload> {
    if (!modelsDir.exists() || !modelsDir.isDirectory) return emptyList()
    val metas = modelsDir.listFiles { f -> f.isFile && f.name.endsWith(META_SUFFIX) } ?: return emptyList()
    return metas.sortedBy { it.name }.mapNotNull { metaFile ->
      val meta = readMeta(metaFile) ?: return@mapNotNull null
      val part = partFileFor(meta.fileName)
      if (!part.exists() || !part.isFile || part.length() <= 0L) return@mapNotNull null
      PendingDownload(
        url = meta.url,
        fileName = meta.fileName,
        partBytes = part.length(),
        expectedBytes = meta.expectedBytes,
        etag = meta.etag,
      )
    }
  }

  fun clearPartialDownload(fileName: String) {
    deletePartAndMeta(partFileFor(fileName), metaFileFor(fileName))
  }

  /**
   * Combines partial downloads and completed vision files belonging to the same preset into a
   * single [PendingDownload] entry with the model's name and combined byte progress.
   *
   * Also surfaces a preset whose vision file finished while the main file has no bytes yet
   * (e.g. after a crash or network drop between files), unless a main file or pack temp file
   * already exists.
   */
  fun listCombinedPendingDownloads(
    catalog: List<ModelPreset> = ModelCatalog.presets,
  ): List<PendingDownload> {
    data class Candidate(
      val preset: ModelPreset,
      val url: String,
      val fileName: String,
      val mainBytes: Long,
    ) {
      val totalBytes: Long
        get() = mainBytes + (preset.vision?.expectedBytes ?: 0L) + (preset.drafter?.expectedBytes ?: 0L)
    }

    val candidates = catalog.flatMap { preset ->
      if (preset.artifacts.isNotEmpty()) {
        preset.artifacts.values.map { art -> Candidate(preset, art.url, art.fileName, art.sizeBytes) }
      } else {
        listOf(Candidate(preset, preset.url, preset.fileName, preset.sizeBytes))
      }
    }

    val raw = listPendingDownloads()
    val byKey = linkedMapOf<String, PendingDownload>()
    for (entry in raw) {
      val matched = candidates.firstOrNull {
        it.url == entry.url.trim() ||
          it.fileName.equals(entry.fileName, ignoreCase = true)
      } ?: candidates.firstOrNull {
        it.preset.vision?.url == entry.url.trim() ||
          it.preset.vision?.fileName?.equals(entry.fileName, ignoreCase = true) == true
      }
      if (matched != null && (matched.preset.vision != null || matched.preset.drafter != null)) {
        val preset = matched.preset
        val visionDone = preset.vision?.let { vision ->
          val visionFile = File(modelsDir, vision.fileName)
          if (visionFile.isFile && visionFile.length() == vision.expectedBytes) {
            vision.expectedBytes
          } else {
            readPendingDownload(vision.fileName)?.partBytes ?: 0L
          }
        } ?: 0L
        val drafterDone = preset.drafter?.let { DrafterStorage.stagedBytes(modelsDir, it) } ?: 0L
        val mainDone = readPendingDownload(matched.fileName)?.partBytes ?: 0L
        byKey[matched.fileName] = PendingDownload(
          url = matched.url,
          fileName = matched.fileName,
          partBytes = (visionDone + drafterDone + mainDone).coerceAtMost(matched.totalBytes),
          expectedBytes = matched.totalBytes,
          etag = entry.etag,
        )
      } else {
        byKey[entry.fileName] = entry
      }
    }

    if (modelsDir.isDirectory) {
      val existingNames = modelsDir.listFiles()?.map { it.name }.orEmpty()
      for (preset in catalog) {
        val presetFileNames = if (preset.artifacts.isNotEmpty()) {
          preset.artifacts.values.map { it.fileName }
        } else {
          listOf(preset.fileName)
        }
        if (presetFileNames.any { byKey.containsKey(it) }) continue
        if (preset.format == ModelFormat.GGUF && File(modelsDir, preset.fileName).exists()) continue
        if (presetFileNames.any { DrafterStorage.hasPendingPackTempFor(existingNames, it) }) continue

        val visionDone = preset.vision?.let { vision ->
          val visionFile = File(modelsDir, vision.fileName)
          if (visionFile.isFile && visionFile.length() == vision.expectedBytes) vision.expectedBytes else 0L
        } ?: 0L
        val drafterDone = preset.drafter?.let { DrafterStorage.stagedBytes(modelsDir, it) } ?: 0L
        if (visionDone + drafterDone <= 0L) continue

        byKey[preset.fileName] = PendingDownload(
          url = preset.url,
          fileName = preset.fileName,
          partBytes = (visionDone + drafterDone).coerceAtMost(preset.totalDownloadBytes),
          expectedBytes = preset.totalDownloadBytes,
        )
      }
    }
    return byKey.values.toList()
  }

  /**
   * Deletes partial files, any companion vision file/parts, and any unshared staged drafter
   * associated with [fileName]. Never deletes a completed main model file, and never deletes
   * drafter staging while a completed `.gguf` or another preset still needs it.
   */
  fun clearCompanionDownload(
    fileName: String,
    catalog: List<ModelPreset> = ModelCatalog.presets,
  ) {
    clearPartialDownload(fileName)
    val preset = ModelCatalog.byAnyFileName(fileName, catalog) ?: return
    if (preset.vision?.fileName?.equals(fileName, ignoreCase = true) == true) {
      clearPartialDownload(preset.fileName)
    }
    preset.vision?.let { vision ->
      clearPartialDownload(vision.fileName)
      File(modelsDir, vision.fileName).delete()
    }
    preset.drafter?.let { drafter ->
      val isExistingGgufWaitingToPack = ModelUrlValidator.formatForFileName(fileName) == ModelFormat.GGUF &&
        File(modelsDir, fileName).exists()
      if (!isExistingGgufWaitingToPack) {
        DrafterStorage.deleteStagingIfUnshared(
          modelsDir = modelsDir,
          drafterId = drafter.id,
          excludingFileName = fileName,
          catalog = catalog,
        )
      }
    }
  }

  fun download(
    spec: DownloadSpec,
    control: DownloadControl = DownloadControl(),
    onProgress: (DownloadProgress) -> Unit = {},
  ): DownloadResult {
    val validationError = urlValidator(spec.url)
    if (validationError != null) {
      return DownloadResult.Failed(
        kind = DownloadFailureKind.INVALID_URL,
        message = validationError,
        canResume = false,
      )
    }

    modelsDir.mkdirs()
    val partFile = partFileFor(spec.fileName)
    val metaFile = metaFileFor(spec.fileName)

    var existingMeta = readMeta(metaFile)
    if (existingMeta != null && existingMeta.url != spec.url) {
      deletePartAndMeta(partFile, metaFile)
      existingMeta = null
    }

    var resumeOffset = if (existingMeta != null && partFile.exists() && partFile.isFile) {
      partFile.length()
    } else {
      deletePartAndMeta(partFile, metaFile)
      existingMeta = null
      0L
    }

    var knownTotalBytes = spec.expectedBytes ?: existingMeta?.expectedBytes
    if (knownTotalBytes != null && resumeOffset > knownTotalBytes) {
      deletePartAndMeta(partFile, metaFile)
      resumeOffset = 0L
      existingMeta = null
    }

    if (knownTotalBytes != null) {
      val spaceFailure = checkFreeSpace(
        totalBytes = knownTotalBytes,
        alreadyDownloaded = resumeOffset,
      )
      if (spaceFailure != null) return spaceFailure
    }

    var finalExpectedTotal: Long? = null

    for (attempt in 0..1) {
      if (control.isCancelled) {
        deletePartAndMeta(partFile, metaFile)
        return DownloadResult.Cancelled
      }
      if (control.isPaused) {
        return DownloadResult.Paused(resumeOffset, knownTotalBytes)
      }

      val requestRangeStart = if (resumeOffset > 0L) resumeOffset else null
      val storedEtag = existingMeta?.etag
      val response = try {
        httpClient.open(
          url = spec.url,
          rangeStart = requestRangeStart,
          ifRange = if (requestRangeStart != null) storedEtag else null,
        )
      } catch (e: IOException) {
        return handleIoException(e, control, partFile, metaFile, resumeOffset, knownTotalBytes)
      }

      control.attach(response)
      var shouldRestart = false
      try {
        when (val status = response.statusCode) {
          HttpURLConnection.HTTP_PARTIAL -> {
            val cr = response.contentRange as? ContentRange.ByteRange
            val etagMismatch = !storedEtag.isNullOrBlank() &&
              !response.etag.isNullOrBlank() &&
              storedEtag != response.etag
            if (requestRangeStart == null || cr == null || cr.start != resumeOffset || etagMismatch) {
              if (attempt == 0) {
                deletePartAndMeta(partFile, metaFile)
                resumeOffset = 0L
                existingMeta = null
                shouldRestart = true
              } else {
                return DownloadResult.Failed(
                  kind = DownloadFailureKind.HTTP_ERROR,
                  message = if (etagMismatch) {
                    "Remote file changed while resuming (ETag mismatch)."
                  } else {
                    "Server returned an invalid partial response (Content-Range mismatch)."
                  },
                  canResume = false,
                )
              }
            } else {
              val serverTotal = cr.total ?: response.contentLength?.let { resumeOffset + it }
              if (spec.expectedBytes != null && serverTotal != null && serverTotal != spec.expectedBytes) {
                return DownloadResult.Failed(
                  kind = DownloadFailureKind.SIZE_MISMATCH,
                  message = "Server file size (${ByteFormat.formatBytes(serverTotal)}) does not match expected size (${ByteFormat.formatBytes(spec.expectedBytes)}).",
                  canResume = false,
                )
              }
              val expectedTotal = spec.expectedBytes ?: serverTotal
              knownTotalBytes = expectedTotal
              if (expectedTotal != null) {
                val spaceFailure = checkFreeSpace(expectedTotal, resumeOffset)
                if (spaceFailure != null) return spaceFailure
              }
              val effectiveEtag = response.etag ?: storedEtag
              writeMeta(metaFile, DownloadMeta(spec.url, spec.fileName, expectedTotal, effectiveEtag))
              val streamOutcome = streamToFile(
                input = response.body,
                partFile = partFile,
                metaFile = metaFile,
                append = true,
                startOffset = resumeOffset,
                expectedTotal = expectedTotal,
                control = control,
                onProgress = onProgress,
              )
              when (streamOutcome) {
                is StreamOutcome.Finished -> {
                  finalExpectedTotal = expectedTotal ?: streamOutcome.totalBytesWritten
                }
                is StreamOutcome.Done -> return streamOutcome.result
              }
            }
          }

          HttpURLConnection.HTTP_OK -> {
            val serverTotal = response.contentLength
            if (spec.expectedBytes != null && serverTotal != null && serverTotal != spec.expectedBytes) {
              return DownloadResult.Failed(
                kind = DownloadFailureKind.SIZE_MISMATCH,
                message = "Server file size (${ByteFormat.formatBytes(serverTotal)}) does not match expected size (${ByteFormat.formatBytes(spec.expectedBytes)}).",
                canResume = false,
              )
            }
            val expectedTotal = spec.expectedBytes ?: serverTotal
            knownTotalBytes = expectedTotal
            if (resumeOffset > 0L) {
              resumeOffset = 0L
            }
            if (expectedTotal != null) {
              val spaceFailure = checkFreeSpace(expectedTotal, 0L)
              if (spaceFailure != null) return spaceFailure
            }
            writeMeta(metaFile, DownloadMeta(spec.url, spec.fileName, expectedTotal, response.etag))
            val streamOutcome = streamToFile(
              input = response.body,
              partFile = partFile,
              metaFile = metaFile,
              append = false,
              startOffset = 0L,
              expectedTotal = expectedTotal,
              control = control,
              onProgress = onProgress,
            )
            when (streamOutcome) {
              is StreamOutcome.Finished -> {
                finalExpectedTotal = expectedTotal ?: streamOutcome.totalBytesWritten
              }
              is StreamOutcome.Done -> return streamOutcome.result
            }
          }

          HTTP_RANGE_NOT_SATISFIABLE -> {
            val unsatisfiedTotal = (response.contentRange as? ContentRange.Unsatisfied)?.total
            val expectedTotal = spec.expectedBytes ?: unsatisfiedTotal ?: existingMeta?.expectedBytes
            if (expectedTotal != null && expectedTotal > 0L && resumeOffset == expectedTotal) {
              finalExpectedTotal = expectedTotal
            } else if (attempt == 0) {
              deletePartAndMeta(partFile, metaFile)
              resumeOffset = 0L
              existingMeta = null
              knownTotalBytes = spec.expectedBytes
              shouldRestart = true
            } else {
              return DownloadResult.Failed(
                kind = DownloadFailureKind.HTTP_ERROR,
                message = "Server rejected the download offset (HTTP 416).",
                canResume = false,
              )
            }
          }

          else -> {
            val hasPart = partFile.exists() && partFile.length() > 0L
            val respondedFromHf = response.finalUrl?.let { HfAuth.isHuggingFaceHost(it) }
              ?: HfAuth.isHuggingFaceHost(spec.url)
            val message = if (
              (status == HttpURLConnection.HTTP_UNAUTHORIZED || status == HttpURLConnection.HTTP_FORBIDDEN) &&
              respondedFromHf
            ) {
              HfAuth.AUTH_ERROR_MESSAGE
            } else {
              "Server returned HTTP $status."
            }
            return DownloadResult.Failed(
              kind = DownloadFailureKind.HTTP_ERROR,
              message = message,
              canResume = hasPart,
            )
          }
        }
      } catch (e: IOException) {
        return handleIoException(
          error = e,
          control = control,
          partFile = partFile,
          metaFile = metaFile,
          fallbackOffset = partFile.takeIf { it.exists() }?.length() ?: resumeOffset,
          knownTotalBytes = knownTotalBytes,
        )
      } finally {
        control.detach(response)
        response.close()
      }

      if (!shouldRestart) break
    }

    val expectedFinalSize = finalExpectedTotal
      ?: return DownloadResult.Failed(
        kind = DownloadFailureKind.IO_ERROR,
        message = "Download could not determine final size.",
        canResume = partFile.exists() && partFile.length() > 0L,
      )

    return verifyAndFinalize(
      spec = spec,
      partFile = partFile,
      metaFile = metaFile,
      expectedFinalSize = expectedFinalSize,
      control = control,
      onProgress = onProgress,
    )
  }

  private sealed interface StreamOutcome {
    data class Finished(val totalBytesWritten: Long) : StreamOutcome
    data class Done(val result: DownloadResult) : StreamOutcome
  }

  private fun streamToFile(
    input: InputStream,
    partFile: File,
    metaFile: File,
    append: Boolean,
    startOffset: Long,
    expectedTotal: Long?,
    control: DownloadControl,
    onProgress: (DownloadProgress) -> Unit,
  ): StreamOutcome {
    var downloaded = startOffset
    val buf = ByteArray(STREAM_BUFFER_BYTES)
    var smoothedBytesPerSec = 0.0
    var lastEmitNs = clockNanos()
    var lastSpeedSampleNs = lastEmitNs
    var bytesSinceSpeedSample = 0L

    onProgress(
      DownloadProgress(
        phase = DownloadPhase.DOWNLOADING,
        bytesDone = downloaded,
        totalBytes = expectedTotal,
        bytesPerSec = 0L,
      ),
    )

    FileOutputStream(partFile, append).use { out ->
      while (true) {
        if (control.isCancelled) {
          out.flush()
          deletePartAndMeta(partFile, metaFile)
          return StreamOutcome.Done(DownloadResult.Cancelled)
        }
        if (control.isPaused) {
          out.flush()
          runCatching { out.fd.sync() }
          return StreamOutcome.Done(DownloadResult.Paused(downloaded, expectedTotal))
        }

        val read = input.read(buf)
        if (read < 0) break
        if (read == 0) continue

        if (expectedTotal != null && downloaded + read > expectedTotal) {
          out.flush()
          deletePartAndMeta(partFile, metaFile)
          return StreamOutcome.Done(
            DownloadResult.Failed(
              kind = DownloadFailureKind.SIZE_MISMATCH,
              message = "Server sent more data than the expected ${ByteFormat.formatBytes(expectedTotal)}.",
              canResume = false,
            ),
          )
        }

        out.write(buf, 0, read)
        downloaded += read
        bytesSinceSpeedSample += read

        val nowNs = clockNanos()
        val speedDeltaNs = nowNs - lastSpeedSampleNs
        if (speedDeltaNs >= SPEED_SAMPLE_WINDOW_NANOS) {
          val instant = bytesSinceSpeedSample.toDouble() / (speedDeltaNs / 1e9)
          smoothedBytesPerSec = if (smoothedBytesPerSec <= 0.0) {
            instant
          } else {
            SPEED_EMA_ALPHA * instant + (1.0 - SPEED_EMA_ALPHA) * smoothedBytesPerSec
          }
          lastSpeedSampleNs = nowNs
          bytesSinceSpeedSample = 0L
        }

        if (nowNs - lastEmitNs >= progressIntervalNanos) {
          onProgress(
            DownloadProgress(
              phase = DownloadPhase.DOWNLOADING,
              bytesDone = downloaded,
              totalBytes = expectedTotal,
              bytesPerSec = smoothedBytesPerSec.toLong(),
            ),
          )
          lastEmitNs = nowNs
        }
      }
      out.flush()
      runCatching { out.fd.sync() }
    }

    if (control.isCancelled) {
      deletePartAndMeta(partFile, metaFile)
      return StreamOutcome.Done(DownloadResult.Cancelled)
    }
    if (control.isPaused) {
      return StreamOutcome.Done(DownloadResult.Paused(downloaded, expectedTotal))
    }

    if (expectedTotal != null && downloaded != expectedTotal) {
      return StreamOutcome.Done(
        DownloadResult.Failed(
          kind = DownloadFailureKind.NETWORK_ERROR,
          message = "Connection closed early at ${ByteFormat.formatProgressMb(downloaded, expectedTotal)}. Retry to resume.",
          canResume = downloaded > 0L,
        ),
      )
    }
    if (downloaded <= 0L) {
      deletePartAndMeta(partFile, metaFile)
      return StreamOutcome.Done(
        DownloadResult.Failed(
          kind = DownloadFailureKind.NETWORK_ERROR,
          message = "Server returned an empty file.",
          canResume = false,
        ),
      )
    }

    onProgress(
      DownloadProgress(
        phase = DownloadPhase.DOWNLOADING,
        bytesDone = downloaded,
        totalBytes = expectedTotal ?: downloaded,
        bytesPerSec = smoothedBytesPerSec.toLong(),
      ),
    )
    return StreamOutcome.Finished(downloaded)
  }

  private fun verifyAndFinalize(
    spec: DownloadSpec,
    partFile: File,
    metaFile: File,
    expectedFinalSize: Long,
    control: DownloadControl,
    onProgress: (DownloadProgress) -> Unit,
  ): DownloadResult {
    if (!partFile.exists() || !partFile.isFile) {
      deletePartAndMeta(partFile, metaFile)
      return DownloadResult.Failed(
        kind = DownloadFailureKind.IO_ERROR,
        message = "Downloaded file is missing before verification.",
        canResume = false,
      )
    }

    val actualSize = partFile.length()
    if (actualSize != expectedFinalSize) {
      deletePartAndMeta(partFile, metaFile)
      return DownloadResult.Failed(
        kind = DownloadFailureKind.SIZE_MISMATCH,
        message = "Downloaded size (${ByteFormat.formatBytes(actualSize)}) did not match expected size (${ByteFormat.formatBytes(expectedFinalSize)}).",
        canResume = false,
      )
    }

    var actualSha256: String? = null
    if (spec.expectedSha256 != null) {
      val hashResult = hashFileWithProgress(partFile, actualSize, control, onProgress)
      when (hashResult) {
        is HashOutcome.Computed -> actualSha256 = hashResult.sha256Hex
        is HashOutcome.Paused -> return DownloadResult.Paused(actualSize, actualSize)
        is HashOutcome.Cancelled -> {
          deletePartAndMeta(partFile, metaFile)
          return DownloadResult.Cancelled
        }
        is HashOutcome.Failed -> {
          return DownloadResult.Failed(
            kind = DownloadFailureKind.IO_ERROR,
            message = "Verification failed: ${hashResult.message}",
            canResume = true,
          )
        }
      }

      val expectedNormalized = spec.expectedSha256.trim().lowercase(Locale.US)
      if (actualSha256 != expectedNormalized) {
        deletePartAndMeta(partFile, metaFile)
        return DownloadResult.Failed(
          kind = DownloadFailureKind.HASH_MISMATCH,
          message = "SHA-256 verification failed (got ${actualSha256.take(12)}…, expected ${expectedNormalized.take(12)}…). Removed the corrupted file — retry to download again.",
          canResume = false,
        )
      }
    } else {
      onProgress(
        DownloadProgress(
          phase = DownloadPhase.VERIFYING,
          bytesDone = actualSize,
          totalBytes = actualSize,
          bytesPerSec = 0L,
        ),
      )
    }

    if (control.isCancelled) {
      deletePartAndMeta(partFile, metaFile)
      return DownloadResult.Cancelled
    }
    if (control.isPaused) {
      return DownloadResult.Paused(actualSize, actualSize)
    }

    val targetFile = File(modelsDir, spec.fileName)
    if (targetFile.exists()) targetFile.delete()
    if (!partFile.renameTo(targetFile)) {
      return DownloadResult.Failed(
        kind = DownloadFailureKind.IO_ERROR,
        message = "Couldn't finalize the downloaded model file.",
        canResume = true,
      )
    }
    metaFile.delete()

    onProgress(
      DownloadProgress(
        phase = DownloadPhase.VERIFYING,
        bytesDone = actualSize,
        totalBytes = actualSize,
        bytesPerSec = 0L,
      ),
    )
    return DownloadResult.Success(
      modelFile = targetFile,
      sizeBytes = targetFile.length(),
      sha256 = actualSha256,
    )
  }

  private sealed interface HashOutcome {
    data class Computed(val sha256Hex: String) : HashOutcome
    data object Paused : HashOutcome
    data object Cancelled : HashOutcome
    data class Failed(val message: String) : HashOutcome
  }

  private fun hashFileWithProgress(
    file: File,
    totalBytes: Long,
    control: DownloadControl,
    onProgress: (DownloadProgress) -> Unit,
  ): HashOutcome {
    return try {
      val md = MessageDigest.getInstance("SHA-256")
      val buf = ByteArray(HASH_BUFFER_BYTES)
      var hashed = 0L
      val startNs = clockNanos()
      var lastEmitNs = 0L

      onProgress(
        DownloadProgress(
          phase = DownloadPhase.VERIFYING,
          bytesDone = 0L,
          totalBytes = totalBytes,
          bytesPerSec = 0L,
        ),
      )

      file.inputStream().use { input ->
        while (true) {
          if (control.isCancelled) return HashOutcome.Cancelled
          if (control.isPaused) return HashOutcome.Paused
          val r = input.read(buf)
          if (r < 0) break
          if (r > 0) {
            md.update(buf, 0, r)
            hashed += r
            val nowNs = clockNanos()
            if (nowNs - lastEmitNs >= progressIntervalNanos) {
              val elapsedSec = ((nowNs - startNs) / 1e9).coerceAtLeast(0.001)
              onProgress(
                DownloadProgress(
                  phase = DownloadPhase.VERIFYING,
                  bytesDone = hashed,
                  totalBytes = totalBytes,
                  bytesPerSec = (hashed / elapsedSec).toLong(),
                ),
              )
              lastEmitNs = nowNs
            }
          }
        }
      }

      val hex = md.digest().joinToString("") { "%02x".format(it) }
      HashOutcome.Computed(hex)
    } catch (e: IOException) {
      HashOutcome.Failed(e.message ?: e.javaClass.simpleName)
    }
  }

  private fun checkFreeSpace(
    totalBytes: Long,
    alreadyDownloaded: Long,
  ): DownloadResult.Failed? {
    val remaining = (totalBytes - alreadyDownloaded).coerceAtLeast(0L)
    val needed = remaining + headroomBytes
    val free = freeSpaceProvider()
    if (free < needed) {
      return DownloadResult.Failed(
        kind = DownloadFailureKind.NOT_ENOUGH_SPACE,
        message = "Not enough free space. Need ${ByteFormat.formatBytes(needed)} free " +
          "(${ByteFormat.formatBytes(remaining)} remaining + ${ByteFormat.formatBytes(headroomBytes)} headroom), " +
          "only ${ByteFormat.formatBytes(free)} available.",
        canResume = alreadyDownloaded > 0L,
      )
    }
    return null
  }

  private fun handleIoException(
    error: IOException,
    control: DownloadControl,
    partFile: File,
    metaFile: File,
    fallbackOffset: Long,
    knownTotalBytes: Long?,
  ): DownloadResult {
    if (control.isCancelled) {
      deletePartAndMeta(partFile, metaFile)
      return DownloadResult.Cancelled
    }
    if (control.isPaused) {
      val currentLen = partFile.takeIf { it.exists() }?.length() ?: fallbackOffset
      return DownloadResult.Paused(currentLen, knownTotalBytes)
    }
    val hasPart = partFile.exists() && partFile.length() > 0L
    val resumeHint = if (hasPart) " Retry to resume." else " Retry to try again."
    val message = when (error) {
      is SocketTimeoutException -> "Connection timed out.$resumeHint"
      is UnknownHostException -> "Couldn't reach the server (host not found).$resumeHint"
      is ConnectException -> "Couldn't connect to the server.$resumeHint"
      is MalformedURLException -> "Invalid model URL."
      else -> {
        val rawMsg = HfAuth.redact(error.message.orEmpty())
        if (rawMsg.contains("CLEARTEXT", ignoreCase = true) || rawMsg.contains("insecure redirect", ignoreCase = true)) {
          "Plain HTTP is blocked. Use an https:// URL."
        } else {
          "Download interrupted (${rawMsg.ifBlank { error.javaClass.simpleName }}).$resumeHint"
        }
      }
    }
    return DownloadResult.Failed(
      kind = if (error is MalformedURLException) DownloadFailureKind.INVALID_URL else DownloadFailureKind.NETWORK_ERROR,
      message = message,
      canResume = hasPart,
    )
  }

  private fun deletePartAndMeta(partFile: File, metaFile: File) {
    partFile.delete()
    metaFile.delete()
    File(metaFile.parentFile, "${metaFile.name}.tmp").delete()
  }

  private data class DownloadMeta(
    val url: String,
    val fileName: String,
    val expectedBytes: Long?,
    val etag: String?,
  )

  private fun readMeta(file: File): DownloadMeta? {
    if (!file.exists() || !file.isFile) return null
    return runCatching {
      val map = mutableMapOf<String, String>()
      file.readLines().forEach { line ->
        val idx = line.indexOf('=')
        if (idx > 0) {
          map[line.substring(0, idx).trim()] = line.substring(idx + 1).trim()
        }
      }
      val url = map["url"]?.takeIf { it.isNotEmpty() } ?: return null
      val fileName = map["filename"]?.takeIf { it.isNotEmpty() } ?: return null
      val expected = map["expectedBytes"]?.toLongOrNull()?.takeIf { it > 0L }
      val etag = map["etag"]?.takeIf { it.isNotEmpty() }
      DownloadMeta(url = url, fileName = fileName, expectedBytes = expected, etag = etag)
    }.getOrNull()
  }

  private fun writeMeta(file: File, meta: DownloadMeta) {
    val text = buildString {
      append("url=").append(meta.url).append('\n')
      append("filename=").append(meta.fileName).append('\n')
      if (meta.expectedBytes != null && meta.expectedBytes > 0L) {
        append("expectedBytes=").append(meta.expectedBytes).append('\n')
      }
      if (!meta.etag.isNullOrBlank()) {
        append("etag=").append(meta.etag).append('\n')
      }
    }
    val tmp = File(file.parentFile, "${file.name}.tmp")
    tmp.writeText(text)
    if (!tmp.renameTo(file)) {
      file.writeText(text)
      tmp.delete()
    }
  }

  companion object {
    const val PART_SUFFIX = ".part"
    const val META_SUFFIX = ".part.meta"
    private const val HTTP_RANGE_NOT_SATISFIABLE = 416
    private const val STREAM_BUFFER_BYTES = 256 * 1024
    private const val HASH_BUFFER_BYTES = 1 shl 20
    private const val DEFAULT_PROGRESS_INTERVAL_NANOS = 500_000_000L
    private const val SPEED_SAMPLE_WINDOW_NANOS = 250_000_000L
    private const val SPEED_EMA_ALPHA = 0.3
  }
}
