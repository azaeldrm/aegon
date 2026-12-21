package dev.aegoninfer.aegon

import java.io.File

/**
 * Stream-packs a `.gguf` file (or HuggingFace safetensors directory) into an optimized `.aegon` v1
 * archive, optionally embedding a vision encoder GGUF (`mmproj`).
 *
 * Wraps `aegon_pack_file` and `aegon_pack_file_with_vision` in `include/aegon.h`.
 * Output is written atomically via `<outputPath>.tmp` and renamed on completion.
 */
public object AegonPacker {
    /**
     * Packs [inputPath] into [outputPath] using quantization [profile].
     *
     * This call is synchronous and CPU/I/O intensive; run it on a background thread.
     *
     * @param inputPath Source `.gguf` file path or HuggingFace safetensors model directory.
     * @param outputPath Destination `.aegon` file path.
     * @param profile Quantization profile ([AegonPackProfile.Q4], [AegonPackProfile.Q3_M], or [AegonPackProfile.Q3_S]).
     * @param visionGgufPath Optional path to a vision encoder `.gguf` (`mmproj`) to embed, or `null` for text-only.
     * @param onProgress Optional progress callback; return `true` from the callback to cancel packing.
     * @throws IllegalArgumentException if [inputPath] or [outputPath] is blank.
     * @throws AegonCancelledException if cancelled via [onProgress] (partial output is deleted).
     * @throws AegonException on I/O, format, or packing errors.
     */
    @JvmStatic
    @JvmOverloads
    public fun packFile(
        inputPath: String,
        outputPath: String,
        profile: AegonPackProfile = AegonPackProfile.Q3_M,
        visionGgufPath: String? = null,
        onProgress: AegonPackProgressCallback? = null,
    ) {
        packFileInternal(
            native = JniAegonNativeBridge,
            inputPath = inputPath,
            outputPath = outputPath,
            profile = profile,
            visionGgufPath = visionGgufPath,
            onProgress = onProgress,
        )
    }

    /**
     * Convenience overload of [packFile] accepting [File] paths.
     */
    @JvmStatic
    @JvmOverloads
    public fun packFile(
        inputFile: File,
        outputFile: File,
        profile: AegonPackProfile = AegonPackProfile.Q3_M,
        visionGgufFile: File? = null,
        onProgress: AegonPackProgressCallback? = null,
    ) {
        packFile(
            inputPath = inputFile.absolutePath,
            outputPath = outputFile.absolutePath,
            profile = profile,
            visionGgufPath = visionGgufFile?.absolutePath,
            onProgress = onProgress,
        )
    }

    internal fun packFileInternal(
        native: AegonNativeBridge,
        inputPath: String,
        outputPath: String,
        profile: AegonPackProfile,
        visionGgufPath: String?,
        onProgress: AegonPackProgressCallback?,
    ) {
        require(inputPath.isNotBlank()) { "inputPath must not be blank" }
        require(outputPath.isNotBlank()) { "outputPath must not be blank" }
        val normalizedVision = visionGgufPath?.takeIf { it.isNotBlank() }
        if (normalizedVision == null) {
            native.packFile(
                inputPath = inputPath,
                outputPath = outputPath,
                profile = profile.nativeCode,
                callback = onProgress,
            )
        } else {
            native.packFileWithVision(
                inputPath = inputPath,
                visionPath = normalizedVision,
                outputPath = outputPath,
                profile = profile.nativeCode,
                callback = onProgress,
            )
        }
    }
}
