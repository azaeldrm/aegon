package dev.aegoninfer.aegon

import java.io.File

/** Packs a `.gguf` file or safetensors directory into an `.aegon` archive atomically. */
public object AegonPacker {
    /**
     * Synchronously packs [inputPath] into [outputPath] (run off the main thread).
     * @param visionGgufPath Optional vision encoder `.gguf` to embed, or `null` for text-only.
     * @throws AegonException with [ErrorKind.CANCELLED] if cancelled via [onProgress], or on other errors.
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

    /** Convenience overload of [packFile] accepting [File] paths. */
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
