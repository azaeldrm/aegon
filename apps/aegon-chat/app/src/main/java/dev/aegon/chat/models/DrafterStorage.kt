package dev.aegon.chat.models

import java.io.File
import java.io.IOException
import java.net.URI
import java.util.Locale

/**
 * Validates drafter download URLs separately from [ModelUrlValidator] (which stays restricted to
 * user-supplied `.gguf`/`.aegon` links): HTTPS only, host `huggingface.co`, no path traversal.
 */
object DrafterUrlValidator {
  private const val ALLOWED_HOST = "huggingface.co"

  fun validate(rawUrl: String): String? = validateInternal(rawUrl, allowHttp = false)

  internal fun validateInternal(rawUrl: String, allowHttp: Boolean): String? {
    val trimmed = rawUrl.trim()
    if (trimmed.isEmpty()) return "Drafter URL is empty."
    if (trimmed.any { it.isWhitespace() }) return "Drafter URL must not contain spaces."

    val uri = runCatching { URI(trimmed) }.getOrNull() ?: return "Drafter URL is malformed."
    val scheme = uri.scheme?.lowercase(Locale.US)
    if (scheme != "https" && !(allowHttp && scheme == "http")) {
      return "Drafter URL must use https://."
    }

    val host = uri.host?.lowercase(Locale.US)
    if (host.isNullOrBlank()) return "Drafter URL has no host."
    if (!allowHttp && host != ALLOWED_HOST) {
      return "Drafter URL host must be $ALLOWED_HOST."
    }
    if (allowHttp && host != ALLOWED_HOST && host != "127.0.0.1" && host != "localhost") {
      return "Drafter URL host must be $ALLOWED_HOST."
    }

    val path = uri.rawPath.orEmpty()
    if (path.isBlank() || path == "/") return "Drafter URL has no file path."
    val segments = path.split('/')
    if (segments.any { it == ".." || it.contains('\\') }) {
      return "Drafter URL contains invalid path segments."
    }
    return null
  }

  /**
   * Validates a relative safetensors shard filename parsed from `model.safetensors.index.json`.
   */
  fun isSafeShardFileName(name: String): Boolean {
    if (name.isEmpty() || name == "." || name == "..") return false
    if (name.contains('/') || name.contains('\\') || name.contains('?') || name.contains('#')) {
      return false
    }
    if (name.any { it.code < 0x20 || it.code == 0x7F }) return false
    return name.lowercase(Locale.US).endsWith(".safetensors")
  }
}

/**
 * On-disk layout and lifecycle helpers for `<modelsDir>/.drafters/`.
 *
 * - Installed drafter for `<modelsDir>/<stem>.aegon`: `<modelsDir>/.drafters/<stem>/`
 * - Staging directory while downloading or waiting to pack: `<modelsDir>/.drafters/.staging-<drafterId>/`
 * - A directory is only considered complete when [COMPLETE_MARKER] exists alongside non-empty
 *   `config.json` and weights (`model.safetensors` or `mtp.safetensors`) with no leftover `.part`,
 *   `.tmp`, or `.meta` files.
 */
object DrafterStorage {
  const val DRAFTERS_DIR_NAME = ".drafters"
  const val STAGING_PREFIX = ".staging-"
  const val PROMOTING_PREFIX = ".promoting-"
  const val COMPLETE_MARKER = ".complete"
  const val CONFIG_FILE_NAME = "config.json"
  const val GEMMA_WEIGHTS_FILE_NAME = "model.safetensors"
  const val QWEN_WEIGHTS_FILE_NAME = "mtp.safetensors"

  fun draftersRoot(modelsDir: File): File = File(modelsDir, DRAFTERS_DIR_NAME)

  fun stemForAegonFile(aegonFile: File): String? {
    val name = aegonFile.name
    if (!name.lowercase(Locale.US).endsWith(ModelFormat.AEGON.extension)) return null
    val stem = name.dropLast(ModelFormat.AEGON.extension.length)
    return stem.takeIf { it.isNotEmpty() }
  }

  fun drafterDirForModel(modelFile: File): File? {
    val parent = modelFile.parentFile ?: return null
    val stem = stemForAegonFile(modelFile) ?: return null
    return File(draftersRoot(parent), stem)
  }

  fun stagingDir(modelsDir: File, drafterId: String): File =
    File(draftersRoot(modelsDir), "$STAGING_PREFIX$drafterId")

  /**
   * Returns `true` iff [dir] is a complete drafter directory ready for the engine.
   * Half-written directories (missing marker, missing config/weights, zero-byte files, or
   * leftover `.part`/`.tmp`/`.meta` files) always return `false`.
   */
  fun isCompleteDir(dir: File): Boolean {
    if (!dir.isDirectory) return false
    if (!File(dir, COMPLETE_MARKER).isFile) return false
    val config = File(dir, CONFIG_FILE_NAME)
    if (!config.isFile || config.length() <= 0L) return false

    val gemma = File(dir, GEMMA_WEIGHTS_FILE_NAME)
    val qwen = File(dir, QWEN_WEIGHTS_FILE_NAME)
    val hasGemma = gemma.isFile && gemma.length() > 0L
    val hasQwen = qwen.isFile && qwen.length() > 0L
    if (!hasGemma && !hasQwen) return false

    val entries = dir.listFiles() ?: return false
    if (entries.any { isIncompleteArtifactName(it.name) }) return false
    return true
  }

  /**
   * Returns `true` iff [stageDir] is a finished staging directory matching [spec]'s exact sizes.
   */
  fun isCompleteStagingDir(stageDir: File, spec: DrafterSpec): Boolean {
    if (!isCompleteDir(stageDir)) return false
    val config = File(stageDir, CONFIG_FILE_NAME)
    val weights = File(stageDir, spec.weightsFileName)
    if (!config.isFile || config.length() != spec.configExpectedBytes) return false
    if (!weights.isFile || weights.length() != spec.weightsExpectedBytes) return false
    return true
  }

  /**
   * Resolves the complete drafter directory for [modelFile] (only for `.aegon` models), or `null`
   * if absent or incomplete.
   */
  fun resolveCompleteDrafterDir(modelFile: File): File? {
    val dir = drafterDirForModel(modelFile) ?: return null
    return dir.takeIf { isCompleteDir(it) }
  }

  /**
   * Atomically writes [COMPLETE_MARKER] into [dir] once all drafter files are verified in place.
   */
  @Throws(IOException::class)
  fun writeCompleteMarker(dir: File) {
    val tmp = File(dir, "$COMPLETE_MARKER.tmp")
    val marker = File(dir, COMPLETE_MARKER)
    tmp.writeText("ok\n")
    if (!tmp.renameTo(marker)) {
      marker.writeText("ok\n")
      tmp.delete()
    }
  }

  /**
   * Counts already-downloaded bytes in staging for [spec] (finished files + `.part` files),
   * capped at [DrafterSpec.expectedBytes].
   */
  fun stagedBytes(modelsDir: File, spec: DrafterSpec): Long {
    val dir = stagingDir(modelsDir, spec.id)
    if (!dir.isDirectory) return 0L
    if (isCompleteStagingDir(dir, spec)) return spec.expectedBytes

    val configFile = File(dir, CONFIG_FILE_NAME)
    val configPart = File(dir, "$CONFIG_FILE_NAME${ModelDownloader.PART_SUFFIX}")
    val configDone = when {
      configFile.isFile && configFile.length() == spec.configExpectedBytes -> spec.configExpectedBytes
      configPart.isFile -> configPart.length().coerceIn(0L, spec.configExpectedBytes)
      else -> 0L
    }

    val weightsFile = File(dir, spec.weightsFileName)
    val weightsPart = File(dir, "${spec.weightsFileName}${ModelDownloader.PART_SUFFIX}")
    val weightsDone = when {
      weightsFile.isFile && weightsFile.length() == spec.weightsExpectedBytes -> spec.weightsExpectedBytes
      weightsPart.isFile -> weightsPart.length().coerceIn(0L, spec.weightsExpectedBytes)
      else -> 0L
    }
    return (configDone + weightsDone).coerceAtMost(spec.expectedBytes)
  }

  /**
   * Returns `true` if any preset in [catalog] sharing [drafterId] (other than [excludingFileName])
   * still has files or active/pending artifacts in [modelsDir] that need this staging directory.
   */
  fun isStagingNeededByOtherModel(
    modelsDir: File,
    drafterId: String,
    excludingFileName: String? = null,
    catalog: List<ModelPreset> = ModelCatalog.presets,
  ): Boolean {
    if (!modelsDir.isDirectory) return false
    val existingNames = modelsDir.listFiles()?.map { it.name }.orEmpty()
    val sharingPresets = catalog.filter { it.drafter?.id == drafterId }
    for (preset in sharingPresets) {
      val fileNames = if (preset.artifacts.isNotEmpty()) {
        preset.artifacts.values.map { it.fileName }
      } else {
        listOf(preset.fileName)
      }
      for (name in fileNames) {
        if (excludingFileName != null && name.equals(excludingFileName, ignoreCase = true)) {
          continue
        }
        val isGguf = ModelUrlValidator.formatForFileName(name) == ModelFormat.GGUF
        if (isGguf && File(modelsDir, name).exists()) return true
        if (File(modelsDir, "$name${ModelDownloader.PART_SUFFIX}").exists()) return true
        if (File(modelsDir, "$name${ModelDownloader.META_SUFFIX}").exists()) return true
        if (isGguf && hasPendingPackTempFor(existingNames, name)) return true
      }
      val vision = preset.vision
      if (vision != null && (excludingFileName == null || !preset.fileName.equals(excludingFileName, ignoreCase = true))) {
        if (File(modelsDir, vision.fileName).exists()) return true
        if (File(modelsDir, "${vision.fileName}${ModelDownloader.PART_SUFFIX}").exists()) return true
        if (File(modelsDir, "${vision.fileName}${ModelDownloader.META_SUFFIX}").exists()) return true
      }
    }
    return false
  }

  /**
   * Deletes staging for [drafterId] if no other model (other than [excludingFileName]) still needs it.
   */
  fun deleteStagingIfUnshared(
    modelsDir: File,
    drafterId: String,
    excludingFileName: String? = null,
    catalog: List<ModelPreset> = ModelCatalog.presets,
  ): Boolean {
    if (isStagingNeededByOtherModel(modelsDir, drafterId, excludingFileName, catalog)) {
      return false
    }
    val dir = stagingDir(modelsDir, drafterId)
    return if (dir.exists()) deleteRecursively(dir) else true
  }

  /**
   * Promotes a completed staging directory for [spec] into `<modelsDir>/.drafters/<stem>/` for
   * [targetAegonFile]. Uses an atomic rename when unshared, or copies into a hidden temp directory
   * before atomic rename when another model still needs the staging directory (or if rename fails).
   */
  fun promoteStagingToModel(
    modelsDir: File,
    spec: DrafterSpec,
    targetAegonFile: File,
    sourceGgufFileName: String,
    catalog: List<ModelPreset> = ModelCatalog.presets,
  ): Boolean {
    val stageDir = stagingDir(modelsDir, spec.id)
    if (!isCompleteStagingDir(stageDir, spec)) return false
    val targetDir = drafterDirForModel(targetAegonFile) ?: return false
    val root = draftersRoot(modelsDir)
    root.mkdirs()

    if (targetDir.exists()) {
      deleteRecursively(targetDir)
    }

    val keepStaging = isStagingNeededByOtherModel(
      modelsDir = modelsDir,
      drafterId = spec.id,
      excludingFileName = sourceGgufFileName,
      catalog = catalog,
    )
    if (!keepStaging && stageDir.renameTo(targetDir)) {
      return true
    }

    val tmpDir = File(root, "$PROMOTING_PREFIX${targetDir.name}-${System.nanoTime()}")
    return try {
      if (!copyCompleteDir(stageDir, tmpDir, spec)) {
        deleteRecursively(tmpDir)
        return false
      }
      if (!tmpDir.renameTo(targetDir)) {
        deleteRecursively(tmpDir)
        return false
      }
      if (!keepStaging) {
        deleteRecursively(stageDir)
      }
      true
    } catch (_: IOException) {
      deleteRecursively(tmpDir)
      false
    }
  }

  fun deleteDrafterForModel(modelFile: File): Boolean {
    val dir = drafterDirForModel(modelFile) ?: return true
    return if (dir.exists()) deleteRecursively(dir) else true
  }

  /**
   * Moves an installed model's drafter directory when an `.aegon` file is renamed in place
   * (for example, replacing an older `.aegon` after re-downloading with image support).
   */
  fun moveDrafterForRenamedModel(fromModelFile: File, toModelFile: File) {
    val fromDir = drafterDirForModel(fromModelFile) ?: return
    val toDir = drafterDirForModel(toModelFile) ?: return
    if (fromDir.absolutePath == toDir.absolutePath) return

    if (toDir.exists()) {
      deleteRecursively(toDir)
    }
    if (!fromDir.exists()) return
    if (fromDir.renameTo(toDir)) return

    // Fallback copy if directory rename fails.
    val parent = toDir.parentFile ?: return
    val tmpDir = File(parent, "$PROMOTING_PREFIX${toDir.name}-${System.nanoTime()}")
    try {
      copyDirectory(fromDir, tmpDir)
      if (tmpDir.renameTo(toDir)) {
        deleteRecursively(fromDir)
      } else {
        deleteRecursively(tmpDir)
      }
    } catch (_: IOException) {
      deleteRecursively(tmpDir)
    }
  }

  fun deleteRecursively(file: File): Boolean {
    if (!file.exists()) return true
    if (file.isDirectory) {
      file.listFiles()?.forEach { child -> deleteRecursively(child) }
    }
    return file.delete()
  }

  private fun copyCompleteDir(srcDir: File, dstDir: File, spec: DrafterSpec): Boolean {
    if (!dstDir.mkdirs()) return false
    copyFile(File(srcDir, CONFIG_FILE_NAME), File(dstDir, CONFIG_FILE_NAME))
    copyFile(File(srcDir, spec.weightsFileName), File(dstDir, spec.weightsFileName))
    writeCompleteMarker(dstDir)
    return isCompleteStagingDir(dstDir, spec)
  }

  private fun copyDirectory(srcDir: File, dstDir: File) {
    if (!dstDir.mkdirs()) throw IOException("Could not create ${dstDir.absolutePath}")
    val files = srcDir.listFiles().orEmpty()
    // Write files first and COMPLETE_MARKER last so dstDir is never half-written with a marker.
    for (f in files) {
      if (f.isFile && f.name != COMPLETE_MARKER) {
        copyFile(f, File(dstDir, f.name))
      }
    }
    val marker = File(srcDir, COMPLETE_MARKER)
    if (marker.isFile) {
      copyFile(marker, File(dstDir, COMPLETE_MARKER))
    }
  }

  private fun copyFile(src: File, dst: File) {
    src.inputStream().use { input ->
      dst.outputStream().use { output ->
        val buf = ByteArray(256 * 1024)
        while (true) {
          val n = input.read(buf)
          if (n < 0) break
          if (n > 0) output.write(buf, 0, n)
        }
        output.flush()
        runCatching { output.fd.sync() }
      }
    }
  }

  private fun isIncompleteArtifactName(name: String): Boolean {
    val lower = name.lowercase(Locale.US)
    return lower.endsWith(ModelDownloader.PART_SUFFIX) ||
      lower.endsWith(".tmp") ||
      lower.endsWith(".meta")
  }

  internal fun hasPendingPackTempFor(fileNames: List<String>, mainFileName: String): Boolean {
    val prefixes = dev.aegon.chat.engine.PackProfile.entries.map { profile ->
      dev.aegon.chat.engine.PackNaming.packedOutputFileName(mainFileName, profile)
        .removeSuffix(ModelFormat.AEGON.extension)
        .lowercase(Locale.US)
    }
    return fileNames.any { name ->
      val lower = name.lowercase(Locale.US)
      lower.endsWith(".aegon.tmp") && prefixes.any { prefix -> lower.startsWith(prefix) }
    }
  }
}
