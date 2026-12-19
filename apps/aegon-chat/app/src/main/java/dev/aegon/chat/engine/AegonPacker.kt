package dev.aegon.chat.engine

import dev.aegon.chat.models.ModelFormat
import dev.aegon.chat.models.ModelLabelParser
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * On-device `.aegon` packing quantization profile.
 * Maps 1:1 to `aegon_pack_profile_t` in `include/aegon.h`.
 */
enum class PackProfile(
    val nativeCode: Int,
    val tag: String,
    val displayLabel: String,
    val description: String,
    val estimatedSpaceRatio: Double,
) {
    Q3_M(
        nativeCode = AegonNative.PACK_PROFILE_Q3_M,
        tag = "q3_m",
        displayLabel = "q3_m",
        description = "Recommended",
        estimatedSpaceRatio = 0.85,
    ),
    Q4(
        nativeCode = AegonNative.PACK_PROFILE_Q4,
        tag = "q4",
        displayLabel = "q4",
        description = "Highest accuracy",
        estimatedSpaceRatio = 1.05,
    ),
    Q3_S(
        nativeCode = AegonNative.PACK_PROFILE_Q3_S,
        tag = "q3_s",
        displayLabel = "q3_s",
        description = "Compact",
        estimatedSpaceRatio = 0.72,
    );

    companion object {
        val DEFAULT: PackProfile = Q3_M

        fun fromNativeCode(code: Int): PackProfile? =
            entries.firstOrNull { it.nativeCode == code }

        fun fromTag(tag: String?): PackProfile? =
            entries.firstOrNull { it.tag.equals(tag?.trim(), ignoreCase = true) }
    }
}

/**
 * Profile a downloaded or imported model is optimized to. [KEEP_RAW] is kept for the pipeline only;
 * the app never offers it and stored values of it read back as the default profile.
 */
enum class DownloadPackChoice(
    val profile: PackProfile?,
    val displayLabel: String,
    val shortLabel: String,
    val description: String,
) {
    Q3_M(
        profile = PackProfile.Q3_M,
        displayLabel = "q3_m · Recommended",
        shortLabel = "q3_m",
        description = "Recommended",
    ),
    Q4(
        profile = PackProfile.Q4,
        displayLabel = "q4 · Highest accuracy",
        shortLabel = "q4",
        description = "Highest accuracy",
    ),
    Q3_S(
        profile = PackProfile.Q3_S,
        displayLabel = "q3_s · Compact",
        shortLabel = "q3_s",
        description = "Compact",
    ),
    KEEP_RAW(
        profile = null,
        displayLabel = "Not optimized",
        shortLabel = "raw",
        description = "Internal only: the app always optimizes",
    );

    companion object {
        val DEFAULT: DownloadPackChoice = Q3_M

        fun fromStored(value: String?): DownloadPackChoice =
            entries.firstOrNull { it.name.equals(value?.trim(), ignoreCase = true) } ?: DEFAULT

        fun of(profile: PackProfile): DownloadPackChoice =
            entries.first { it.profile == profile }
    }
}

data class PackProgress(
    val fraction: Float,
    val stage: String,
) {
    val percent: Int
        get() = (fraction.coerceIn(0f, 1f) * 100f).toInt().coerceIn(0, 100)
}

class PackControl {
    private val cancelled = AtomicBoolean(false)

    val isCancelled: Boolean
        get() = cancelled.get()

    fun cancel() {
        cancelled.set(true)
    }
}

sealed interface PackResult {
    data class Success(
        val outputFile: File,
        val sizeBytes: Long,
    ) : PackResult

    data object Cancelled : PackResult

    data class Failed(
        val message: String,
        val statusCode: Int? = null,
    ) : PackResult
}

/**
 * Pure naming and free-space estimation helpers for `.gguf` -> `.aegon` packing.
 */
object PackNaming {
    private val TRAILING_QUANT_REGEX = Regex(
        pattern = """[-_.](?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_K(?:_(?:XXS|XS|S|M|L|XL))?|Q[2-8]_G\d+|Q[2-8]_[01]|MXFP4|BF16|F16|F32|FP16|FP32)$""",
        option = RegexOption.IGNORE_CASE,
    )

    /**
     * Derives a clean `.aegon` filename from a source `.gguf` filename and [profile].
     * Strips trailing GGUF quant suffixes (e.g. `-Q4_K_M`) so [ModelLabelParser] reads
     * the new `.aegon` profile tag (`q3_m`, `q4`, `q3_s`) cleanly.
     */
    fun packedOutputFileName(sourceGgufName: String, profile: PackProfile): String {
        val trimmed = sourceGgufName.trim()
        val shard = ModelLabelParser.parseShardInfo(trimmed)
        val stem = when {
            shard != null -> shard.baseName
            trimmed.lowercase(Locale.US).endsWith(ModelFormat.GGUF.extension) ->
                trimmed.dropLast(ModelFormat.GGUF.extension.length)
            trimmed.lowercase(Locale.US).endsWith(ModelFormat.AEGON.extension) ->
                trimmed.dropLast(ModelFormat.AEGON.extension.length)
            else -> trimmed
        }
        val stripped = TRAILING_QUANT_REGEX.replace(stem, "").trimEnd('-', '_', '.')
        val base = stripped.ifBlank { stem.ifBlank { "model" } }
        return "$base-${profile.tag}${ModelFormat.AEGON.extension}"
    }

    /**
     * Conservative estimate of output `.aegon` bytes for pre-flight free-space checks.
     */
    fun estimatePackedBytes(sourceGgufBytes: Long, profile: PackProfile): Long {
        if (sourceGgufBytes <= 0L) return 0L
        return (sourceGgufBytes.toDouble() * profile.estimatedSpaceRatio).toLong().coerceAtLeast(1L)
    }

    /**
     * Computes total free space needed when downloading a `.gguf` and then packing it to `.aegon`:
     * remaining download bytes + estimated packed `.aegon` bytes + safety headroom.
     */
    fun requiredFreeBytesForDownloadAndPack(
        ggufTotalBytes: Long,
        alreadyDownloadedBytes: Long,
        profile: PackProfile?,
        headroomBytes: Long,
        visionTotalBytes: Long = 0L,
        drafterTotalBytes: Long = 0L,
    ): Long {
        val visionBytes = visionTotalBytes.coerceAtLeast(0L)
        val drafterBytes = drafterTotalBytes.coerceAtLeast(0L)
        val remainingDownload = (ggufTotalBytes + visionBytes + drafterBytes - alreadyDownloadedBytes).coerceAtLeast(0L)
        val packOutput = if (profile != null) estimatePackedBytes(ggufTotalBytes, profile) + visionBytes else 0L
        return remainingDownload + packOutput + headroomBytes
    }
}

/**
 * Abstraction for on-device `.gguf` -> `.aegon` packing so pipeline tests can run on the JVM.
 */
interface ModelPacker {
    suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl = PackControl(),
        visionFile: File? = null,
        onProgress: (PackProgress) -> Unit = {},
    ): PackResult
}

/**
 * Runs `aegon_pack_file` on a dedicated single-thread background executor separate from
 * [AegonEngine]'s inference thread so packing never blocks or competes with chat handles.
 */
class AegonPacker : ModelPacker, Closeable {
    companion object {
        private const val PACKER_STACK_SIZE_BYTES = 8L * 1024L * 1024L
    }

    private val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(null, runnable, "aegon-packer", PACKER_STACK_SIZE_BYTES).apply {
            isDaemon = true
        }
    }
    private val dispatcher = executor.asCoroutineDispatcher()
    private val closed = AtomicBoolean(false)

    override suspend fun pack(
        inputFile: File,
        outputFile: File,
        profile: PackProfile,
        control: PackControl,
        visionFile: File?,
        onProgress: (PackProgress) -> Unit,
    ): PackResult {
        if (closed.get()) {
            return PackResult.Failed("The optimizer was closed")
        }
        if (control.isCancelled) {
            return PackResult.Cancelled
        }

        return withContext(dispatcher) {
            if (closed.get()) {
                return@withContext PackResult.Failed("The optimizer was closed")
            }
            if (control.isCancelled) {
                return@withContext PackResult.Cancelled
            }
            if (!inputFile.isFile) {
                return@withContext PackResult.Failed("Source model not found: ${inputFile.name}")
            }
            if (visionFile != null && !visionFile.isFile) {
                return@withContext PackResult.Failed("Image support file not found.")
            }
            outputFile.parentFile?.mkdirs()
            val tmpFile = File(outputFile.parentFile, "${outputFile.name}.tmp")

            try {
                val listener = PackProgressListener { fraction, stage ->
                    if (control.isCancelled) {
                        true
                    } else {
                        onProgress(
                            PackProgress(
                                fraction = fraction.coerceIn(0f, 1f),
                                stage = stage,
                            ),
                        )
                        control.isCancelled
                    }
                }

                val completed = AegonNative.packFile(
                    input = inputFile.absolutePath,
                    output = outputFile.absolutePath,
                    profile = profile,
                    listener = listener,
                    visionInput = visionFile?.absolutePath,
                )

                if (!completed || control.isCancelled) {
                    tmpFile.delete()
                    if (outputFile.exists() && !completed) {
                        outputFile.delete()
                    }
                    PackResult.Cancelled
                } else if (!outputFile.isFile || outputFile.length() <= 0L) {
                    PackResult.Failed("The optimized model was not written.")
                } else {
                    PackResult.Success(
                        outputFile = outputFile,
                        sizeBytes = outputFile.length(),
                    )
                }
            } catch (e: AegonNativeException) {
                tmpFile.delete()
                if (e.statusCode == AegonNative.STATUS_ERR_CANCELLED || control.isCancelled) {
                    PackResult.Cancelled
                } else {
                    PackResult.Failed(
                        message = e.message?.takeIf { it.isNotBlank() } ?: "Optimizing failed (code ${e.statusCode}).",
                        statusCode = e.statusCode,
                    )
                }
            } catch (t: Throwable) {
                tmpFile.delete()
                if (control.isCancelled) {
                    PackResult.Cancelled
                } else {
                    PackResult.Failed(
                        message = t.message?.takeIf { it.isNotBlank() } ?: t.javaClass.simpleName,
                    )
                }
            }
        }
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            executor.shutdown()
        }
    }
}
