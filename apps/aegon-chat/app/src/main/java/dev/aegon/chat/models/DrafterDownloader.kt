package dev.aegon.chat.models

import dev.aegon.chat.settings.HfAuth
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.ConnectException
import java.net.HttpURLConnection
import java.net.MalformedURLException
import java.net.SocketTimeoutException
import java.net.URL
import java.net.UnknownHostException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.Locale

sealed interface DrafterDownloadResult {
  data class Success(
    val stageDir: File,
    val bytesTotal: Long,
  ) : DrafterDownloadResult

  data class Paused(
    val bytesDownloaded: Long,
    val totalBytes: Long,
  ) : DrafterDownloadResult

  data object Cancelled : DrafterDownloadResult

  data class Failed(
    val kind: DownloadFailureKind,
    val message: String,
  ) : DrafterDownloadResult
}

fun interface DrafterDownloadRunner {
  fun download(
    spec: DrafterSpec,
    control: DownloadControl,
    onProgress: (DownloadProgress) -> Unit,
  ): DrafterDownloadResult
}

/**
 * Downloads a companion draft model into `<modelsDir>/.drafters/.staging-<id>/`.
 *
 * - For Gemma Assistant (`config.json` + `model.safetensors`), delegates directly to [ModelDownloader]
 *   mechanics (`.part` + atomic rename, resume, pause, cancel, SHA-256).
 * - For Qwen MTP (`config.json` + `mtp.safetensors`), fetches `model.safetensors.index.json`,
 *   Range-reads only the shard headers for shards holding `mtp.*` tensors, validates header bounds
 *   and tensor lengths, streams only the `mtp.*` byte ranges directly to disk with exact byte-level
 *   resume, verifies SHA-256, and atomically finalizes `mtp.safetensors`.
 */
class DrafterDownloader(
  private val modelsDir: File,
  private val httpClient: HttpFetchClient = HttpUrlConnectionFetchClient(),
  private val freeSpaceProvider: () -> Long = {
    modelsDir.mkdirs()
    modelsDir.usableSpace
  },
  private val headroomBytes: Long = ByteFormat.DEFAULT_FREE_HEADROOM_BYTES,
  private val progressIntervalNanos: Long = DEFAULT_PROGRESS_INTERVAL_NANOS,
  private val clockNanos: () -> Long = { System.nanoTime() },
  private val urlValidator: (String) -> String? = DrafterUrlValidator::validate,
  private val cleanupStaging: (File) -> Unit = { DrafterStorage.deleteRecursively(it) },
) : DrafterDownloadRunner {

  override fun download(
    spec: DrafterSpec,
    control: DownloadControl,
    onProgress: (DownloadProgress) -> Unit,
  ): DrafterDownloadResult {
    urlValidator(spec.repoBaseUrl)?.let {
      return DrafterDownloadResult.Failed(DownloadFailureKind.INVALID_URL, it)
    }
    urlValidator(spec.configUrl)?.let {
      return DrafterDownloadResult.Failed(DownloadFailureKind.INVALID_URL, it)
    }
    urlValidator(spec.weightsUrl)?.let {
      return DrafterDownloadResult.Failed(DownloadFailureKind.INVALID_URL, it)
    }

    val stageDir = DrafterStorage.stagingDir(modelsDir, spec.id)
    if (DrafterStorage.isCompleteStagingDir(stageDir, spec)) {
      onProgress(
        DownloadProgress(
          phase = DownloadPhase.DOWNLOADING,
          bytesDone = spec.expectedBytes,
          totalBytes = spec.expectedBytes,
          bytesPerSec = 0L,
        ),
      )
      return DrafterDownloadResult.Success(stageDir, spec.expectedBytes)
    }

    if (control.isCancelled) {
      cleanupStaging(stageDir)
      return DrafterDownloadResult.Cancelled
    }
    if (control.isPaused) {
      return DrafterDownloadResult.Paused(
        bytesDownloaded = DrafterStorage.stagedBytes(modelsDir, spec),
        totalBytes = spec.expectedBytes,
      )
    }

    stageDir.mkdirs()

    val innerDownloader = ModelDownloader(
      modelsDir = stageDir,
      httpClient = httpClient,
      freeSpaceProvider = freeSpaceProvider,
      headroomBytes = headroomBytes,
      progressIntervalNanos = progressIntervalNanos,
      clockNanos = clockNanos,
      urlValidator = urlValidator,
    )

    // 1) Fetch and verify config.json
    val configResult = ensureFileWithModelDownloader(
      innerDownloader = innerDownloader,
      stageDir = stageDir,
      fileName = DrafterStorage.CONFIG_FILE_NAME,
      url = spec.configUrl,
      expectedBytes = spec.configExpectedBytes,
      expectedSha256 = spec.configExpectedSha256,
      progressBaseBytes = 0L,
      totalDrafterBytes = spec.expectedBytes,
      control = control,
      onProgress = onProgress,
    )
    if (configResult != null) return configResult

    // 2) Fetch and verify weights file
    val weightsResult = if (spec.isDirectWeightsFile) {
      ensureFileWithModelDownloader(
        innerDownloader = innerDownloader,
        stageDir = stageDir,
        fileName = spec.weightsFileName,
        url = spec.weightsUrl,
        expectedBytes = spec.weightsExpectedBytes,
        expectedSha256 = spec.weightsExpectedSha256,
        progressBaseBytes = spec.configExpectedBytes,
        totalDrafterBytes = spec.expectedBytes,
        control = control,
        onProgress = onProgress,
      )
    } else {
      downloadQwenMtpWeights(
        spec = spec,
        stageDir = stageDir,
        control = control,
        onProgress = onProgress,
      )
    }
    if (weightsResult != null) return weightsResult

    if (control.isCancelled) {
      cleanupStaging(stageDir)
      return DrafterDownloadResult.Cancelled
    }
    if (control.isPaused) {
      return DrafterDownloadResult.Paused(spec.expectedBytes, spec.expectedBytes)
    }

    return try {
      DrafterStorage.writeCompleteMarker(stageDir)
      if (!DrafterStorage.isCompleteStagingDir(stageDir, spec)) {
        DrafterDownloadResult.Failed(
          kind = DownloadFailureKind.IO_ERROR,
          message = "Drafter staging directory failed completeness check.",
        )
      } else {
        DrafterDownloadResult.Success(stageDir, spec.expectedBytes)
      }
    } catch (e: IOException) {
      DrafterDownloadResult.Failed(
        kind = DownloadFailureKind.IO_ERROR,
        message = "Failed to finalize drafter directory: ${e.message ?: e.javaClass.simpleName}",
      )
    }
  }

  /**
   * Returns `null` on success, or a terminal [DrafterDownloadResult] on pause/cancel/failure.
   */
  private fun ensureFileWithModelDownloader(
    innerDownloader: ModelDownloader,
    stageDir: File,
    fileName: String,
    url: String,
    expectedBytes: Long,
    expectedSha256: String,
    progressBaseBytes: Long,
    totalDrafterBytes: Long,
    control: DownloadControl,
    onProgress: (DownloadProgress) -> Unit,
  ): DrafterDownloadResult? {
    val targetFile = File(stageDir, fileName)
    if (targetFile.isFile && targetFile.length() == expectedBytes) {
      val hashOutcome = hashFile(targetFile, control)
      when (hashOutcome) {
        is HashCheck.Computed -> {
          if (hashOutcome.hex == expectedSha256.trim().lowercase(Locale.US)) {
            onProgress(
              DownloadProgress(
                phase = DownloadPhase.DOWNLOADING,
                bytesDone = progressBaseBytes + expectedBytes,
                totalBytes = totalDrafterBytes,
                bytesPerSec = 0L,
              ),
            )
            return null
          }
          targetFile.delete()
        }
        HashCheck.Paused -> return DrafterDownloadResult.Paused(progressBaseBytes + expectedBytes, totalDrafterBytes)
        HashCheck.Cancelled -> {
          cleanupStaging(stageDir)
          return DrafterDownloadResult.Cancelled
        }
        is HashCheck.Failed -> targetFile.delete()
      }
    } else if (targetFile.exists()) {
      targetFile.delete()
    }

    val fileSpec = DownloadSpec(
      url = url,
      fileName = fileName,
      expectedBytes = expectedBytes,
      expectedSha256 = expectedSha256,
    )
    val res = innerDownloader.download(fileSpec, control) { dp ->
      val mappedDone = when (dp.phase) {
        DownloadPhase.DOWNLOADING -> (progressBaseBytes + dp.bytesDone).coerceAtMost(totalDrafterBytes)
        DownloadPhase.VERIFYING -> (progressBaseBytes + expectedBytes).coerceAtMost(totalDrafterBytes)
      }
      onProgress(
        DownloadProgress(
          phase = dp.phase,
          bytesDone = mappedDone,
          totalBytes = totalDrafterBytes,
          bytesPerSec = dp.bytesPerSec,
        ),
      )
    }
    return when (res) {
      is DownloadResult.Success -> null
      is DownloadResult.Paused -> DrafterDownloadResult.Paused(
        bytesDownloaded = (progressBaseBytes + res.bytesDownloaded).coerceAtMost(totalDrafterBytes),
        totalBytes = totalDrafterBytes,
      )
      DownloadResult.Cancelled -> {
        cleanupStaging(stageDir)
        DrafterDownloadResult.Cancelled
      }
      is DownloadResult.Failed -> DrafterDownloadResult.Failed(res.kind, res.message)
    }
  }

  private data class MtpTensorPlan(
    val name: String,
    val dtype: String,
    val shape: List<Long>,
    val shardUrl: String,
    val srcStart: Long,
    val length: Long,
    val dstDataOffset: Long,
  )

  private fun downloadQwenMtpWeights(
    spec: DrafterSpec,
    stageDir: File,
    control: DownloadControl,
    onProgress: (DownloadProgress) -> Unit,
  ): DrafterDownloadResult? {
    val targetFile = File(stageDir, DrafterStorage.QWEN_WEIGHTS_FILE_NAME)
    if (targetFile.isFile && targetFile.length() == spec.weightsExpectedBytes) {
      when (val h = hashFile(targetFile, control)) {
        is HashCheck.Computed -> {
          if (h.hex == spec.weightsExpectedSha256.trim().lowercase(Locale.US)) {
            onProgress(
              DownloadProgress(
                phase = DownloadPhase.DOWNLOADING,
                bytesDone = spec.expectedBytes,
                totalBytes = spec.expectedBytes,
                bytesPerSec = 0L,
              ),
            )
            return null
          }
          targetFile.delete()
        }
        HashCheck.Paused -> return DrafterDownloadResult.Paused(spec.expectedBytes, spec.expectedBytes)
        HashCheck.Cancelled -> {
          cleanupStaging(stageDir)
          return DrafterDownloadResult.Cancelled
        }
        is HashCheck.Failed -> targetFile.delete()
      }
    } else if (targetFile.exists()) {
      targetFile.delete()
    }

    // Step A: Fetch and parse model.safetensors.index.json
    val indexBytes = when (val r = fetchSmallFile(spec.weightsUrl, MAX_INDEX_BYTES, control)) {
      is SmallFetchResult.Ok -> r.bytes
      SmallFetchResult.Paused -> return DrafterDownloadResult.Paused(
        DrafterStorage.stagedBytes(modelsDir, spec),
        spec.expectedBytes,
      )
      SmallFetchResult.Cancelled -> {
        cleanupStaging(stageDir)
        return DrafterDownloadResult.Cancelled
      }
      is SmallFetchResult.Failed -> return DrafterDownloadResult.Failed(r.kind, r.message)
    }

    if (spec.indexExpectedBytes != null && indexBytes.size.toLong() != spec.indexExpectedBytes) {
      return DrafterDownloadResult.Failed(
        DownloadFailureKind.SIZE_MISMATCH,
        "Index size (${indexBytes.size}) did not match expected ${spec.indexExpectedBytes}.",
      )
    }
    if (spec.indexExpectedSha256 != null) {
      val actualIndexSha = sha256Hex(indexBytes)
      if (actualIndexSha != spec.indexExpectedSha256.trim().lowercase(Locale.US)) {
        return DrafterDownloadResult.Failed(
          DownloadFailureKind.HASH_MISMATCH,
          "Index SHA-256 verification failed.",
        )
      }
    }

    val shardToExpectedKeys = parseIndexMtpShards(indexBytes)
      ?: return DrafterDownloadResult.Failed(
        DownloadFailureKind.IO_ERROR,
        "Malformed safetensors index JSON or no mtp.* tensors found.",
      )

    // Step B: Range-read each shard's 8-byte header length and JSON header
    val rawPlans = mutableListOf<MtpTensorPlan>()
    var runningDstOffset = 0L
    val baseTrimmed = spec.repoBaseUrl.trimEnd('/')

    for ((shardName, expectedKeys) in shardToExpectedKeys) {
      if (control.isCancelled) {
        cleanupStaging(stageDir)
        return DrafterDownloadResult.Cancelled
      }
      if (control.isPaused) {
        return DrafterDownloadResult.Paused(DrafterStorage.stagedBytes(modelsDir, spec), spec.expectedBytes)
      }

      val shardUrl = "$baseTrimmed/$shardName"
      urlValidator(shardUrl)?.let {
        return DrafterDownloadResult.Failed(DownloadFailureKind.INVALID_URL, it)
      }

      val lenRange = when (val r = fetchExactRangeBytes(shardUrl, 0L, 7L, control)) {
        is RangeBytesResult.Ok -> r
        RangeBytesResult.Paused -> return DrafterDownloadResult.Paused(
          DrafterStorage.stagedBytes(modelsDir, spec),
          spec.expectedBytes,
        )
        RangeBytesResult.Cancelled -> {
          cleanupStaging(stageDir)
          return DrafterDownloadResult.Cancelled
        }
        is RangeBytesResult.Failed -> return DrafterDownloadResult.Failed(r.kind, r.message)
      }

      val headerLen = ByteBuffer.wrap(lenRange.bytes).order(ByteOrder.LITTLE_ENDIAN).long
      if (headerLen <= 0L || headerLen > MAX_SAFETENSORS_HEADER_BYTES) {
        return DrafterDownloadResult.Failed(
          DownloadFailureKind.IO_ERROR,
          "Invalid safetensors header length ($headerLen) in $shardName.",
        )
      }
      val knownTotalAfterLen = lenRange.totalBytes
      if (knownTotalAfterLen != null && (knownTotalAfterLen < 8L || headerLen > knownTotalAfterLen - 8L)) {
        return DrafterDownloadResult.Failed(
          DownloadFailureKind.IO_ERROR,
          "Safetensors header length ($headerLen) exceeds shard size ($knownTotalAfterLen) in $shardName.",
        )
      }

      val headerRange = when (val r = fetchExactRangeBytes(shardUrl, 8L, 7L + headerLen, control)) {
        is RangeBytesResult.Ok -> r
        RangeBytesResult.Paused -> return DrafterDownloadResult.Paused(
          DrafterStorage.stagedBytes(modelsDir, spec),
          spec.expectedBytes,
        )
        RangeBytesResult.Cancelled -> {
          cleanupStaging(stageDir)
          return DrafterDownloadResult.Cancelled
        }
        is RangeBytesResult.Failed -> return DrafterDownloadResult.Failed(r.kind, r.message)
      }

      val shardTotalBytes = headerRange.totalBytes ?: knownTotalAfterLen
      if (knownTotalAfterLen != null && headerRange.totalBytes != null && knownTotalAfterLen != headerRange.totalBytes) {
        return DrafterDownloadResult.Failed(
          DownloadFailureKind.SIZE_MISMATCH,
          "Inconsistent shard total size while reading $shardName.",
        )
      }

      val parsedShardTensors = parseAndValidateShardHeader(
        headerBytes = headerRange.bytes,
        headerLen = headerLen,
        shardUrl = shardUrl,
        shardTotalBytes = shardTotalBytes,
        expectedMtpKeys = expectedKeys,
        startDstOffset = runningDstOffset,
      ) ?: return DrafterDownloadResult.Failed(
        DownloadFailureKind.IO_ERROR,
        "Malformed safetensors header or out-of-bounds tensor offsets in $shardName.",
      )

      rawPlans.addAll(parsedShardTensors.tensors)
      runningDstOffset = parsedShardTensors.nextDstOffset
    }

    if (rawPlans.isEmpty()) {
      return DrafterDownloadResult.Failed(
        DownloadFailureKind.IO_ERROR,
        "No mtp.* tensors found in shard headers.",
      )
    }

    // Step C: Build deterministic output header matching Python json.dumps(", ", ": ") + 8-byte space padding
    val headerJsonBytes = buildOutputSafetensorsHeader(rawPlans)
    val headerPrefix = ByteArray(8 + headerJsonBytes.size)
    ByteBuffer.wrap(headerPrefix, 0, 8).order(ByteOrder.LITTLE_ENDIAN).putLong(headerJsonBytes.size.toLong())
    System.arraycopy(headerJsonBytes, 0, headerPrefix, 8, headerJsonBytes.size)

    val headerSectionLen = headerPrefix.size.toLong()
    val totalOutputBytes = try {
      Math.addExact(headerSectionLen, runningDstOffset)
    } catch (_: ArithmeticException) {
      return DrafterDownloadResult.Failed(DownloadFailureKind.SIZE_MISMATCH, "Assembled mtp.safetensors size overflow.")
    }

    if (spec.weightsExpectedBytes > 0L && totalOutputBytes != spec.weightsExpectedBytes) {
      return DrafterDownloadResult.Failed(
        DownloadFailureKind.SIZE_MISMATCH,
        "Assembled mtp.safetensors size ($totalOutputBytes) does not match expected (${spec.weightsExpectedBytes}).",
      )
    }

    // Step D: Prepare or resume mtp.safetensors.part
    val partFile = File(stageDir, "${DrafterStorage.QWEN_WEIGHTS_FILE_NAME}${ModelDownloader.PART_SUFFIX}")
    val metaFile = File(stageDir, "${DrafterStorage.QWEN_WEIGHTS_FILE_NAME}${ModelDownloader.META_SUFFIX}")
    val headerSha = sha256Hex(headerPrefix)

    var currentLen = resolveResumeOffset(partFile, metaFile, spec.weightsUrl, headerSha, totalOutputBytes, headerPrefix)
    val remainingToWrite = (totalOutputBytes - currentLen).coerceAtLeast(0L)
    val freeBytes = freeSpaceProvider()
    if (freeBytes < remainingToWrite + headroomBytes) {
      return DrafterDownloadResult.Failed(
        DownloadFailureKind.NOT_ENOUGH_SPACE,
        "Not enough free space for drafter (need ${ByteFormat.formatBytes(remainingToWrite + headroomBytes)}, ${ByteFormat.formatBytes(freeBytes)} available).",
      )
    }

    if (currentLen == 0L) {
      deletePartAndMeta(partFile, metaFile)
      try {
        FileOutputStream(partFile, false).use { out ->
          out.write(headerPrefix)
          out.flush()
          runCatching { out.fd.sync() }
        }
        writeQwenMeta(metaFile, spec.weightsUrl, headerSha, totalOutputBytes)
        currentLen = headerSectionLen
      } catch (e: IOException) {
        deletePartAndMeta(partFile, metaFile)
        return DrafterDownloadResult.Failed(
          DownloadFailureKind.IO_ERROR,
          "Failed writing mtp.safetensors header: ${e.message ?: e.javaClass.simpleName}",
        )
      }
    }

    // Step E: Stream each unfinished mtp.* tensor range sequentially to partFile
    val buf = ByteArray(STREAM_BUFFER_BYTES)
    var smoothedBytesPerSec = 0.0
    var lastEmitNs = clockNanos()
    var lastSpeedSampleNs = lastEmitNs
    var bytesSinceSpeedSample = 0L

    onProgress(
      DownloadProgress(
        phase = DownloadPhase.DOWNLOADING,
        bytesDone = (spec.configExpectedBytes + currentLen).coerceAtMost(spec.expectedBytes),
        totalBytes = spec.expectedBytes,
        bytesPerSec = 0L,
      ),
    )

    for (tensor in rawPlans) {
      val tensorOutStart = headerSectionLen + tensor.dstDataOffset
      val tensorOutEnd = tensorOutStart + tensor.length
      if (currentLen >= tensorOutEnd) continue
      if (currentLen < tensorOutStart) {
        deletePartAndMeta(partFile, metaFile)
        return DrafterDownloadResult.Failed(
          DownloadFailureKind.IO_ERROR,
          "Internal resume offset mismatch at ${tensor.name}.",
        )
      }

      val alreadyInTensor = currentLen - tensorOutStart
      val remainingInTensor = tensor.length - alreadyInTensor
      if (remainingInTensor == 0L) continue

      if (control.isCancelled) {
        cleanupStaging(stageDir)
        return DrafterDownloadResult.Cancelled
      }
      if (control.isPaused) {
        return DrafterDownloadResult.Paused(
          (spec.configExpectedBytes + currentLen).coerceAtMost(spec.expectedBytes),
          spec.expectedBytes,
        )
      }

      val reqStart = tensor.srcStart + alreadyInTensor
      val reqEnd = tensor.srcStart + tensor.length - 1L
      val response = try {
        httpClient.openRange(tensor.shardUrl, reqStart, reqEnd)
      } catch (e: IOException) {
        return handleQwenIoException(e, control, stageDir, spec, currentLen)
      }

      control.attach(response)
      try {
        val status = response.statusCode
        if (status != HttpURLConnection.HTTP_PARTIAL) {
          return DrafterDownloadResult.Failed(
            DownloadFailureKind.HTTP_ERROR,
            "Expected HTTP 206 Partial Content for ${tensor.name}, got HTTP $status.",
          )
        }
        val cr = response.contentRange as? ContentRange.ByteRange
        if (cr == null || cr.start != reqStart || cr.end != reqEnd) {
          return DrafterDownloadResult.Failed(
            DownloadFailureKind.HTTP_ERROR,
            "Invalid Content-Range for ${tensor.name} (expected $reqStart-$reqEnd, got ${response.contentRange}).",
          )
        }

        var writtenThisTensor = 0L
        FileOutputStream(partFile, true).use { out ->
          while (true) {
            if (control.isCancelled) {
              out.flush()
              cleanupStaging(stageDir)
              return DrafterDownloadResult.Cancelled
            }
            if (control.isPaused) {
              out.flush()
              runCatching { out.fd.sync() }
              return DrafterDownloadResult.Paused(
                (spec.configExpectedBytes + currentLen).coerceAtMost(spec.expectedBytes),
                spec.expectedBytes,
              )
            }

            val read = response.body.read(buf)
            if (read < 0) break
            if (read == 0) continue

            if (writtenThisTensor + read > remainingInTensor) {
              out.flush()
              deletePartAndMeta(partFile, metaFile)
              return DrafterDownloadResult.Failed(
                DownloadFailureKind.SIZE_MISMATCH,
                "Server sent more bytes than requested for ${tensor.name}.",
              )
            }

            out.write(buf, 0, read)
            writtenThisTensor += read
            currentLen += read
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
                  bytesDone = (spec.configExpectedBytes + currentLen).coerceAtMost(spec.expectedBytes),
                  totalBytes = spec.expectedBytes,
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
          cleanupStaging(stageDir)
          return DrafterDownloadResult.Cancelled
        }
        if (control.isPaused) {
          return DrafterDownloadResult.Paused(
            (spec.configExpectedBytes + currentLen).coerceAtMost(spec.expectedBytes),
            spec.expectedBytes,
          )
        }
        if (writtenThisTensor != remainingInTensor) {
          return DrafterDownloadResult.Failed(
            DownloadFailureKind.NETWORK_ERROR,
            "Connection closed early while streaming ${tensor.name} ($writtenThisTensor/$remainingInTensor bytes).",
          )
        }
      } catch (e: IOException) {
        val diskLen = partFile.takeIf { it.isFile }?.length() ?: currentLen
        return handleQwenIoException(e, control, stageDir, spec, diskLen)
      } finally {
        control.detach(response)
        response.close()
      }
    }

    // Step F: Final size + SHA-256 verification and atomic rename
    if (!partFile.isFile || partFile.length() != totalOutputBytes) {
      deletePartAndMeta(partFile, metaFile)
      return DrafterDownloadResult.Failed(
        DownloadFailureKind.SIZE_MISMATCH,
        "Assembled mtp.safetensors length mismatch.",
      )
    }

    onProgress(
      DownloadProgress(
        phase = DownloadPhase.VERIFYING,
        bytesDone = spec.expectedBytes,
        totalBytes = spec.expectedBytes,
        bytesPerSec = 0L,
      ),
    )

    when (val h = hashFile(partFile, control)) {
      is HashCheck.Computed -> {
        val expectedNormalized = spec.weightsExpectedSha256.trim().lowercase(Locale.US)
        if (h.hex != expectedNormalized) {
          deletePartAndMeta(partFile, metaFile)
          return DrafterDownloadResult.Failed(
            DownloadFailureKind.HASH_MISMATCH,
            "SHA-256 mismatch on assembled mtp.safetensors (got ${h.hex.take(12)}…, expected ${expectedNormalized.take(12)}…).",
          )
        }
      }
      HashCheck.Paused -> return DrafterDownloadResult.Paused(spec.expectedBytes, spec.expectedBytes)
      HashCheck.Cancelled -> {
        cleanupStaging(stageDir)
        return DrafterDownloadResult.Cancelled
      }
      is HashCheck.Failed -> return DrafterDownloadResult.Failed(DownloadFailureKind.IO_ERROR, h.message)
    }

    if (control.isCancelled) {
      cleanupStaging(stageDir)
      return DrafterDownloadResult.Cancelled
    }
    if (control.isPaused) {
      return DrafterDownloadResult.Paused(spec.expectedBytes, spec.expectedBytes)
    }

    if (targetFile.exists()) targetFile.delete()
    if (!partFile.renameTo(targetFile)) {
      return DrafterDownloadResult.Failed(
        DownloadFailureKind.IO_ERROR,
        "Could not rename assembled mtp.safetensors into place.",
      )
    }
    metaFile.delete()
    return null
  }

  private sealed interface SmallFetchResult {
    data class Ok(val bytes: ByteArray) : SmallFetchResult
    data object Paused : SmallFetchResult
    data object Cancelled : SmallFetchResult
    data class Failed(val kind: DownloadFailureKind, val message: String) : SmallFetchResult
  }

  private fun fetchSmallFile(
    url: String,
    maxBytes: Int,
    control: DownloadControl,
  ): SmallFetchResult {
    if (control.isCancelled) return SmallFetchResult.Cancelled
    if (control.isPaused) return SmallFetchResult.Paused

    val response = try {
      httpClient.open(url, null, null)
    } catch (e: IOException) {
      return mapSmallIoException(e, control)
    }
    control.attach(response)
    try {
      if (response.statusCode != HttpURLConnection.HTTP_OK) {
        val respondedFromHf = response.finalUrl?.let { HfAuth.isHuggingFaceHost(it) }
          ?: HfAuth.isHuggingFaceHost(url)
        val msg = if (
          (response.statusCode == HttpURLConnection.HTTP_UNAUTHORIZED ||
            response.statusCode == HttpURLConnection.HTTP_FORBIDDEN) &&
          respondedFromHf
        ) {
          HfAuth.AUTH_ERROR_MESSAGE
        } else {
          "Server returned HTTP ${response.statusCode} for $url."
        }
        return SmallFetchResult.Failed(DownloadFailureKind.HTTP_ERROR, msg)
      }
      val declaredLen = response.contentLength
      if (declaredLen != null && declaredLen > maxBytes.toLong()) {
        return SmallFetchResult.Failed(DownloadFailureKind.SIZE_MISMATCH, "Response too large ($declaredLen bytes).")
      }
      val out = ByteArrayOutputStream()
      val buf = ByteArray(16 * 1024)
      while (true) {
        if (control.isCancelled) return SmallFetchResult.Cancelled
        if (control.isPaused) return SmallFetchResult.Paused
        val n = response.body.read(buf)
        if (n < 0) break
        if (n == 0) continue
        if (out.size() + n > maxBytes) {
          return SmallFetchResult.Failed(DownloadFailureKind.SIZE_MISMATCH, "Response exceeded $maxBytes byte limit.")
        }
        out.write(buf, 0, n)
      }
      if (control.isCancelled) return SmallFetchResult.Cancelled
      if (control.isPaused) return SmallFetchResult.Paused
      val bytes = out.toByteArray()
      if (declaredLen != null && bytes.size.toLong() != declaredLen) {
        return SmallFetchResult.Failed(DownloadFailureKind.NETWORK_ERROR, "Truncated response ($url).")
      }
      return SmallFetchResult.Ok(bytes)
    } catch (e: IOException) {
      return mapSmallIoException(e, control)
    } finally {
      control.detach(response)
      response.close()
    }
  }

  private sealed interface RangeBytesResult {
    data class Ok(val bytes: ByteArray, val totalBytes: Long?) : RangeBytesResult
    data object Paused : RangeBytesResult
    data object Cancelled : RangeBytesResult
    data class Failed(val kind: DownloadFailureKind, val message: String) : RangeBytesResult
  }

  private fun fetchExactRangeBytes(
    url: String,
    start: Long,
    endInclusive: Long,
    control: DownloadControl,
  ): RangeBytesResult {
    if (control.isCancelled) return RangeBytesResult.Cancelled
    if (control.isPaused) return RangeBytesResult.Paused

    val expectedLenLong = endInclusive - start + 1L
    if (expectedLenLong <= 0L || expectedLenLong > MAX_SAFETENSORS_HEADER_BYTES) {
      return RangeBytesResult.Failed(DownloadFailureKind.IO_ERROR, "Requested range size out of bounds: $expectedLenLong.")
    }
    val expectedLen = expectedLenLong.toInt()

    val response = try {
      httpClient.openRange(url, start, endInclusive)
    } catch (e: IOException) {
      return mapRangeIoException(e, control)
    }
    control.attach(response)
    try {
      // Never read a 200 response for a Range request: it would download a multi-GB shard.
      if (response.statusCode != HttpURLConnection.HTTP_PARTIAL) {
        val respondedFromHf = response.finalUrl?.let { HfAuth.isHuggingFaceHost(it) }
          ?: HfAuth.isHuggingFaceHost(url)
        val msg = if (
          (response.statusCode == HttpURLConnection.HTTP_UNAUTHORIZED ||
            response.statusCode == HttpURLConnection.HTTP_FORBIDDEN) &&
          respondedFromHf
        ) {
          HfAuth.AUTH_ERROR_MESSAGE
        } else {
          "Expected HTTP 206 Partial Content for range $start-$endInclusive, got HTTP ${response.statusCode}."
        }
        return RangeBytesResult.Failed(
          DownloadFailureKind.HTTP_ERROR,
          msg,
        )
      }
      val cr = response.contentRange as? ContentRange.ByteRange
      if (cr == null || cr.start != start || cr.end != endInclusive) {
        return RangeBytesResult.Failed(
          DownloadFailureKind.HTTP_ERROR,
          "Content-Range mismatch (expected $start-$endInclusive, got ${response.contentRange}).",
        )
      }

      val result = ByteArray(expectedLen)
      var offset = 0
      val scratch = ByteArray(16 * 1024)
      while (true) {
        if (control.isCancelled) return RangeBytesResult.Cancelled
        if (control.isPaused) return RangeBytesResult.Paused
        val remaining = expectedLen - offset
        if (remaining > 0) {
          val n = response.body.read(result, offset, remaining)
          if (n < 0) break
          if (n > 0) offset += n
        } else {
          // Ensure server did not send extra bytes past the requested range.
          val extra = response.body.read(scratch, 0, 1)
          if (extra < 0) break
          if (extra > 0) {
            return RangeBytesResult.Failed(
              DownloadFailureKind.SIZE_MISMATCH,
              "Server sent more bytes than requested for range $start-$endInclusive.",
            )
          }
        }
      }
      if (control.isCancelled) return RangeBytesResult.Cancelled
      if (control.isPaused) return RangeBytesResult.Paused
      if (offset != expectedLen) {
        return RangeBytesResult.Failed(
          DownloadFailureKind.NETWORK_ERROR,
          "Range response truncated at $offset/$expectedLen bytes.",
        )
      }
      return RangeBytesResult.Ok(result, cr.total)
    } catch (e: IOException) {
      return mapRangeIoException(e, control)
    } finally {
      control.detach(response)
      response.close()
    }
  }

  /**
   * Parses `model.safetensors.index.json` and returns a sorted map of `shardFileName -> sortedSetOf(mtpKeys)`.
   */
  private fun parseIndexMtpShards(indexBytes: ByteArray): Map<String, Set<String>>? {
    val root = runCatching {
      MiniJson.parse(String(indexBytes, StandardCharsets.UTF_8))
    }.getOrNull() as? MiniJsonValue.Obj ?: return null

    val weightMap = root.entries["weight_map"] as? MiniJsonValue.Obj ?: return null
    val byShard = sortedMapOf<String, MutableSet<String>>()
    for ((tensorName, shardVal) in weightMap.entries) {
      if (!tensorName.startsWith(MTP_PREFIX)) continue
      val shardName = (shardVal as? MiniJsonValue.Str)?.value ?: return null
      if (!DrafterUrlValidator.isSafeShardFileName(shardName)) return null
      byShard.getOrPut(shardName) { linkedSetOf() }.add(tensorName)
    }
    return byShard.takeIf { it.isNotEmpty() }
  }

  private data class ParsedShardResult(
    val tensors: List<MtpTensorPlan>,
    val nextDstOffset: Long,
  )

  private fun parseAndValidateShardHeader(
    headerBytes: ByteArray,
    headerLen: Long,
    shardUrl: String,
    shardTotalBytes: Long?,
    expectedMtpKeys: Set<String>,
    startDstOffset: Long,
  ): ParsedShardResult? {
    val root = runCatching {
      MiniJson.parse(String(headerBytes, StandardCharsets.UTF_8))
    }.getOrNull() as? MiniJsonValue.Obj ?: return null

    val dataSectionStart = try {
      Math.addExact(8L, headerLen)
    } catch (_: ArithmeticException) {
      return null
    }

    val mtpKeys = root.entries.keys.filter { it.startsWith(MTP_PREFIX) }.sorted()
    if (!mtpKeys.containsAll(expectedMtpKeys)) return null

    val plans = ArrayList<MtpTensorPlan>(mtpKeys.size)
    var dstOffset = startDstOffset

    for (name in mtpKeys) {
      val entry = root.entries[name] as? MiniJsonValue.Obj ?: return null
      val dtype = (entry.entries["dtype"] as? MiniJsonValue.Str)?.value ?: return null
      val dtypeBytes = SAFETENSORS_DTYPE_BYTES[dtype] ?: return null

      val shapeArr = entry.entries["shape"] as? MiniJsonValue.Arr ?: return null
      val shape = ArrayList<Long>(shapeArr.items.size)
      var numel = 1L
      for (dimVal in shapeArr.items) {
        val dim = (dimVal as? MiniJsonValue.Num)?.toExactLongOrNull() ?: return null
        if (dim < 0L) return null
        shape.add(dim)
        numel = try {
          Math.multiplyExact(numel, dim)
        } catch (_: ArithmeticException) {
          return null
        }
      }
      val expectedByteLen = try {
        Math.multiplyExact(numel, dtypeBytes)
      } catch (_: ArithmeticException) {
        return null
      }

      val offsetsArr = entry.entries["data_offsets"] as? MiniJsonValue.Arr ?: return null
      if (offsetsArr.items.size != 2) return null
      val relStart = (offsetsArr.items[0] as? MiniJsonValue.Num)?.toExactLongOrNull() ?: return null
      val relEnd = (offsetsArr.items[1] as? MiniJsonValue.Num)?.toExactLongOrNull() ?: return null
      if (relStart < 0L || relEnd < relStart) return null
      val byteLen = relEnd - relStart
      if (byteLen != expectedByteLen) return null

      val absStart = try {
        Math.addExact(dataSectionStart, relStart)
      } catch (_: ArithmeticException) {
        return null
      }
      val absEnd = try {
        Math.addExact(dataSectionStart, relEnd)
      } catch (_: ArithmeticException) {
        return null
      }
      if (shardTotalBytes != null && absEnd > shardTotalBytes) return null

      plans.add(
        MtpTensorPlan(
          name = name,
          dtype = dtype,
          shape = shape,
          shardUrl = shardUrl,
          srcStart = absStart,
          length = byteLen,
          dstDataOffset = dstOffset,
        ),
      )
      dstOffset = try {
        Math.addExact(dstOffset, byteLen)
      } catch (_: ArithmeticException) {
        return null
      }
    }

    return ParsedShardResult(plans, dstOffset)
  }

  /**
   * Serializes the assembled safetensors JSON header using deterministic `, ` and `: ` separators
   * and trailing ASCII space padding to an 8-byte boundary (matching Python's `json.dumps` in the
   * reference fetcher so outputs are byte-for-byte identical).
   */
  private fun buildOutputSafetensorsHeader(plans: List<MtpTensorPlan>): ByteArray {
    val sb = StringBuilder()
    sb.append('{')
    plans.forEachIndexed { idx, t ->
      if (idx > 0) sb.append(", ")
      sb.append(MiniJson.quoteString(t.name))
      sb.append(": {\"dtype\": ")
      sb.append(MiniJson.quoteString(t.dtype))
      sb.append(", \"shape\": [")
      t.shape.forEachIndexed { i, d ->
        if (i > 0) sb.append(", ")
        sb.append(d)
      }
      sb.append("], \"data_offsets\": [")
      sb.append(t.dstDataOffset)
      sb.append(", ")
      sb.append(t.dstDataOffset + t.length)
      sb.append("]}")
    }
    sb.append('}')

    val raw = sb.toString().toByteArray(StandardCharsets.UTF_8)
    val pad = (8 - (raw.size % 8)) % 8
    if (pad == 0) return raw
    val padded = ByteArray(raw.size + pad)
    System.arraycopy(raw, 0, padded, 0, raw.size)
    for (i in raw.size until padded.size) {
      padded[i] = ' '.code.toByte()
    }
    return padded
  }

  private fun resolveResumeOffset(
    partFile: File,
    metaFile: File,
    url: String,
    headerSha: String,
    expectedBytes: Long,
    headerPrefix: ByteArray,
  ): Long {
    if (!partFile.isFile || !metaFile.isFile) return 0L
    val meta = readQwenMeta(metaFile) ?: return 0L
    if (meta.url != url || meta.headerSha != headerSha || meta.expectedBytes != expectedBytes) {
      return 0L
    }
    val len = partFile.length()
    if (len < headerPrefix.size.toLong() || len > expectedBytes) return 0L
    val existingHeader = ByteArray(headerPrefix.size)
    val ok = runCatching {
      partFile.inputStream().use { input ->
        var readTotal = 0
        while (readTotal < existingHeader.size) {
          val n = input.read(existingHeader, readTotal, existingHeader.size - readTotal)
          if (n < 0) return@use false
          readTotal += n
        }
        true
      }
    }.getOrDefault(false)
    if (!ok || !existingHeader.contentEquals(headerPrefix)) return 0L
    return len
  }

  private data class QwenMeta(
    val url: String,
    val headerSha: String,
    val expectedBytes: Long,
  )

  private fun readQwenMeta(file: File): QwenMeta? = runCatching {
    val map = mutableMapOf<String, String>()
    file.readLines().forEach { line ->
      val idx = line.indexOf('=')
      if (idx > 0) map[line.substring(0, idx).trim()] = line.substring(idx + 1).trim()
    }
    val url = map["url"]?.takeIf { it.isNotEmpty() } ?: return null
    val headerSha = map["headerSha"]?.takeIf { it.isNotEmpty() } ?: return null
    val expected = map["expectedBytes"]?.toLongOrNull()?.takeIf { it > 0L } ?: return null
    QwenMeta(url, headerSha, expected)
  }.getOrNull()

  private fun writeQwenMeta(file: File, url: String, headerSha: String, expectedBytes: Long) {
    val text = "url=$url\nheaderSha=$headerSha\nexpectedBytes=$expectedBytes\n"
    val tmp = File(file.parentFile, "${file.name}.tmp")
    tmp.writeText(text)
    if (!tmp.renameTo(file)) {
      file.writeText(text)
      tmp.delete()
    }
  }

  private fun deletePartAndMeta(partFile: File, metaFile: File) {
    partFile.delete()
    metaFile.delete()
    File(metaFile.parentFile, "${metaFile.name}.tmp").delete()
  }

  private sealed interface HashCheck {
    data class Computed(val hex: String) : HashCheck
    data object Paused : HashCheck
    data object Cancelled : HashCheck
    data class Failed(val message: String) : HashCheck
  }

  private fun hashFile(file: File, control: DownloadControl): HashCheck {
    return try {
      val md = MessageDigest.getInstance("SHA-256")
      val buf = ByteArray(HASH_BUFFER_BYTES)
      file.inputStream().use { input ->
        while (true) {
          if (control.isCancelled) return HashCheck.Cancelled
          if (control.isPaused) return HashCheck.Paused
          val r = input.read(buf)
          if (r < 0) break
          if (r > 0) md.update(buf, 0, r)
        }
      }
      HashCheck.Computed(md.digest().joinToString("") { "%02x".format(it) })
    } catch (e: IOException) {
      HashCheck.Failed(e.message ?: e.javaClass.simpleName)
    }
  }

  private fun sha256Hex(bytes: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

  private fun mapSmallIoException(e: IOException, control: DownloadControl): SmallFetchResult = when {
    control.isCancelled -> SmallFetchResult.Cancelled
    control.isPaused -> SmallFetchResult.Paused
    else -> SmallFetchResult.Failed(classifyIoKind(e), HfAuth.redact(e.message ?: e.javaClass.simpleName))
  }

  private fun mapRangeIoException(e: IOException, control: DownloadControl): RangeBytesResult = when {
    control.isCancelled -> RangeBytesResult.Cancelled
    control.isPaused -> RangeBytesResult.Paused
    else -> RangeBytesResult.Failed(classifyIoKind(e), HfAuth.redact(e.message ?: e.javaClass.simpleName))
  }

  private fun handleQwenIoException(
    e: IOException,
    control: DownloadControl,
    stageDir: File,
    spec: DrafterSpec,
    currentLen: Long,
  ): DrafterDownloadResult = when {
    control.isCancelled -> {
      cleanupStaging(stageDir)
      DrafterDownloadResult.Cancelled
    }
    control.isPaused -> DrafterDownloadResult.Paused(
      (spec.configExpectedBytes + currentLen).coerceAtMost(spec.expectedBytes),
      spec.expectedBytes,
    )
    else -> DrafterDownloadResult.Failed(classifyIoKind(e), HfAuth.redact(e.message ?: e.javaClass.simpleName))
  }

  private fun classifyIoKind(e: IOException): DownloadFailureKind = when (e) {
    is MalformedURLException -> DownloadFailureKind.INVALID_URL
    is SocketTimeoutException, is UnknownHostException, is ConnectException -> DownloadFailureKind.NETWORK_ERROR
    else -> DownloadFailureKind.NETWORK_ERROR
  }

  companion object {
    private const val MTP_PREFIX = "mtp."
    private const val MAX_INDEX_BYTES = 16 * 1024 * 1024
    private const val MAX_SAFETENSORS_HEADER_BYTES = 64L * 1024L * 1024L
    private const val STREAM_BUFFER_BYTES = 256 * 1024
    private const val HASH_BUFFER_BYTES = 1 shl 20
    private const val DEFAULT_PROGRESS_INTERVAL_NANOS = 500_000_000L
    private const val SPEED_SAMPLE_WINDOW_NANOS = 250_000_000L
    private const val SPEED_EMA_ALPHA = 0.3

    private val SAFETENSORS_DTYPE_BYTES = mapOf(
      "BOOL" to 1L,
      "U8" to 1L,
      "I8" to 1L,
      "F8_E5M2" to 1L,
      "F8_E4M3" to 1L,
      "I16" to 2L,
      "U16" to 2L,
      "F16" to 2L,
      "BF16" to 2L,
      "I32" to 4L,
      "U32" to 4L,
      "F32" to 4L,
      "I64" to 8L,
      "U64" to 8L,
      "F64" to 8L,
    )
  }
}
