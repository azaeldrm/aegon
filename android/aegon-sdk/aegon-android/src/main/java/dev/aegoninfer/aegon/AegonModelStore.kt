package dev.aegoninfer.aegon

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/** Phase of a model download or verification step. */
public enum class AegonDownloadPhase {
    /** Streaming file bytes over the network. */
    DOWNLOADING,

    /** Computing SHA-256 over the downloaded bytes. */
    VERIFYING,
}

/** Combined download progress across a model and any companion drafter files. */
public data class AegonDownloadProgress(
    /** Current transfer phase. */
    public val phase: AegonDownloadPhase,
    /** File currently being downloaded or verified. */
    public val fileName: String,
    /** Combined bytes processed so far in [phase]. */
    public val bytesDone: Long,
    /** Combined total bytes expected across all requested files. */
    public val totalBytes: Long,
) {
    /** Completion fraction in `0f..1f`. */
    public val fraction: Float
        get() = if (totalBytes <= 0L) 1f else (bytesDone.toDouble() / totalBytes.toDouble()).toFloat().coerceIn(0f, 1f)
}

/** Paths produced by [AegonModelStore.download]. */
public data class AegonDownloadedModel(
    /** Verified `.aegon` model file. */
    public val modelFile: File,
    /** Verified drafter folder, or `null` when absent or not requested. */
    public val drafterDir: File?,
)

/** Cooperative cancellation token for [AegonModelStore.download]. */
public class AegonDownloadControl {
    internal val core: ModelFileDownloadControl = ModelFileDownloadControl()

    /** Returns `true` after [cancel] has been called. */
    public val isCancelled: Boolean
        get() = core.isCancelled

    /** Cancels the download and closes any live network connection, preserving `.part` files for resume. */
    public fun cancel() {
        core.cancel()
    }
}

/** Listener notified with throttled progress updates during [AegonModelStore.download]. */
public fun interface AegonDownloadProgressCallback {
    /** Receives the latest combined progress snapshot. */
    public fun onProgress(progress: AegonDownloadProgress)
}

/**
 * Stores, verifies, and removes downloaded `.aegon` models and companion drafter directories.
 * Pass a [Context] to enable `wifiOnly` downloads (`android.permission.ACCESS_NETWORK_STATE` required).
 */
public class AegonModelStore internal constructor(
    /** Directory holding downloaded model files and `<id>-drafter/` folders. */
    public val dir: File,
    private val context: Context?,
    private val connectionFactory: ((URL) -> HttpURLConnection)? = null,
    private val freeSpaceProvider: ((File) -> Long)? = null,
    private val progressIntervalNanos: Long = ModelFileDownloader.DEFAULT_PROGRESS_INTERVAL_NANOS,
    private val clockNanos: () -> Long = System::nanoTime,
) {
    /** Creates a store rooted at [dir]. Calling [download] with `wifiOnly = true` throws [IllegalArgumentException]. */
    public constructor(dir: File) : this(
        dir = dir,
        context = null,
        connectionFactory = null,
    )

    /** Creates a store under `<filesDir>/aegon-models` using [context] for optional Wi-Fi checks. */
    public constructor(context: Context) : this(
        dir = File((context.applicationContext ?: context).filesDir, DEFAULT_DIR_NAME),
        context = context.applicationContext ?: context,
        connectionFactory = null,
    )

    /** Creates a store rooted at [dir] using [context] for optional Wi-Fi checks. */
    public constructor(context: Context, dir: File) : this(
        dir = dir,
        context = context.applicationContext ?: context,
        connectionFactory = null,
    )

    internal constructor(dir: File, context: Context?) : this(
        dir = dir,
        context = context?.let { it.applicationContext ?: it },
        connectionFactory = null,
    )

    /**
     * Downloads and SHA-256-verifies [spec] (blocking; call off the main thread).
     * When `wifiOnly` is `true`, requires `android.permission.ACCESS_NETWORK_STATE` and a Wi-Fi or Ethernet connection.
     * @throws AegonException on cancellation, invalid request, permission error, or I/O failure.
     */
    @JvmOverloads
    public fun download(
        spec: AegonModelSpec,
        includeDrafter: Boolean = true,
        wifiOnly: Boolean = false,
        control: AegonDownloadControl = AegonDownloadControl(),
        onProgress: AegonDownloadProgressCallback? = null,
    ): AegonDownloadedModel {
        val factory = resolveConnectionFactory(wifiOnly)
        val requests = buildRequests(spec, includeDrafter)
        val downloader = newDownloader(factory)
        try {
            downloader.downloadBatch(
                requests = requests,
                control = control.core,
                onProgress = onProgress?.let { callback ->
                    { p ->
                        val phase = when (p.phase) {
                            ModelFileDownloadPhase.DOWNLOADING -> AegonDownloadPhase.DOWNLOADING
                            ModelFileDownloadPhase.VERIFYING -> AegonDownloadPhase.VERIFYING
                        }
                        callback.onProgress(
                            AegonDownloadProgress(
                                phase = phase,
                                fileName = p.fileName,
                                bytesDone = p.bytesDone,
                                totalBytes = p.totalBytes,
                            ),
                        )
                    }
                },
            )
        } catch (e: ModelFileDownloadException) {
            throw e.toAegonException()
        }
        val modelFile = File(dir, spec.fileName)
        val drafter = spec.drafter?.takeIf { includeDrafter && it.files.isNotEmpty() }
        val drafterDir = drafter?.let { drafterDirFor(spec.id) }
        return AegonDownloadedModel(modelFile = modelFile, drafterDir = drafterDir)
    }

    /**
     * Returns `true` if [spec] (and its drafter when [includeDrafter] is `true`) is present with a valid verification marker.
     * @throws AegonException with [ErrorKind.INVALID_USE] if file names or URLs in [spec] are invalid.
     */
    @JvmOverloads
    public fun isDownloaded(spec: AegonModelSpec, includeDrafter: Boolean = true): Boolean {
        val requests = buildRequests(spec, includeDrafter)
        val downloader = newDownloader(connectionFactory ?: defaultConnectionFactory())
        return try {
            requests.all { downloader.isVerified(it) }
        } catch (e: ModelFileDownloadException) {
            throw e.toAegonException()
        }
    }

    /**
     * Deletes the model file, its drafter directory, verification markers, and any `.part` files for [spec].
     * Returns `true` if any file or directory was removed.
     */
    public fun delete(spec: AegonModelSpec): Boolean {
        try {
            ModelFileDownloader.validatePlainName(spec.fileName, "file name")
            ModelFileDownloader.validatePlainName(drafterDirName(spec.id), "drafter directory name")
        } catch (e: ModelFileDownloadException) {
            throw e.toAegonException()
        }
        val downloader = newDownloader(connectionFactory ?: defaultConnectionFactory())
        var deleted = try {
            downloader.deleteFiles(dir, spec.fileName)
        } catch (e: ModelFileDownloadException) {
            throw e.toAegonException()
        }
        val drafterDir = drafterDirFor(spec.id)
        if (drafterDir.exists() && drafterDir.deleteRecursively()) {
            deleted = true
        }
        return deleted
    }

    private fun buildRequests(spec: AegonModelSpec, includeDrafter: Boolean): List<ModelFileRequest> {
        val requests = mutableListOf<ModelFileRequest>()
        requests += ModelFileRequest(
            targetDir = dir,
            fileName = spec.fileName,
            url = spec.url,
            sizeBytes = spec.sizeBytes,
            sha256 = spec.sha256,
        )
        val drafter = spec.drafter
        if (includeDrafter && drafter != null && drafter.files.isNotEmpty()) {
            val dName = drafterDirName(spec.id)
            try {
                ModelFileDownloader.validatePlainName(dName, "drafter directory name")
            } catch (e: ModelFileDownloadException) {
                throw e.toAegonException()
            }
            val drafterDir = File(dir, dName)
            for (file in drafter.files) {
                requests += ModelFileRequest(
                    targetDir = drafterDir,
                    fileName = file.name,
                    url = file.url,
                    sizeBytes = file.sizeBytes,
                    sha256 = file.sha256,
                )
            }
        }
        return requests
    }

    private fun resolveConnectionFactory(wifiOnly: Boolean): (URL) -> HttpURLConnection {
        if (!wifiOnly) {
            return connectionFactory ?: defaultConnectionFactory()
        }
        val ctx = context
            ?: throw IllegalArgumentException("wifiOnly requires an AegonModelStore constructed with a Context.")
        val cm = try {
            ctx.getSystemService(ConnectivityManager::class.java)
        } catch (e: SecurityException) {
            throw AegonException(
                ErrorKind.PERMISSION,
                false,
                "wifiOnly requires android.permission.ACCESS_NETWORK_STATE permission.",
                e,
            )
        } ?: throw AegonException(ErrorKind.INTERNAL, false, "ConnectivityManager is unavailable.")
        val network = try {
            cm.activeNetwork
        } catch (e: SecurityException) {
            throw AegonException(
                ErrorKind.PERMISSION,
                false,
                "wifiOnly requires android.permission.ACCESS_NETWORK_STATE permission.",
                e,
            )
        } ?: throw AegonException(ErrorKind.INTERNAL, false, "No active Wi-Fi or Ethernet connection.")
        val capabilities = try {
            cm.getNetworkCapabilities(network)
        } catch (e: SecurityException) {
            throw AegonException(
                ErrorKind.PERMISSION,
                false,
                "wifiOnly requires android.permission.ACCESS_NETWORK_STATE permission.",
                e,
            )
        }
        val isWifiOrEthernet = capabilities != null &&
            capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
            (
                capabilities.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ||
                    capabilities.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)
                )
        if (!isWifiOrEthernet) {
            throw AegonException(ErrorKind.INTERNAL, false, "wifiOnly is set, but the active network is not Wi-Fi or Ethernet.")
        }
        return connectionFactory ?: { url -> network.openConnection(url) as HttpURLConnection }
    }

    private fun newDownloader(connectionFactory: (URL) -> HttpURLConnection): ModelFileDownloader =
        ModelFileDownloader(
            connectionFactory = connectionFactory,
            freeSpaceProvider = freeSpaceProvider ?: { d ->
                d.mkdirs()
                d.usableSpace
            },
            progressIntervalNanos = progressIntervalNanos,
            clockNanos = clockNanos,
        )

    private fun drafterDirFor(specId: String): File = File(dir, drafterDirName(specId))

    private fun drafterDirName(specId: String): String = "$specId-drafter"

    private fun defaultConnectionFactory(): (URL) -> HttpURLConnection = { it.openConnection() as HttpURLConnection }

    private fun ModelFileDownloadException.toAegonException(): AegonException =
        when (kind) {
            ModelFileDownloadException.Kind.CANCELLED -> AegonException(ErrorKind.CANCELLED, false, message ?: "Download cancelled.", cause)
            ModelFileDownloadException.Kind.INVALID -> AegonException(ErrorKind.INVALID_USE, false, message ?: "Invalid download request.", cause)
            ModelFileDownloadException.Kind.IO -> AegonException(ErrorKind.INTERNAL, false, message ?: "Download failed.", cause)
        }

    private companion object {
        private const val DEFAULT_DIR_NAME: String = "aegon-models"
    }
}
