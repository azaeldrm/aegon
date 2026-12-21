package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import java.io.File
import java.io.IOException
import java.util.Locale

interface ActiveModelPreference {
  fun getActiveModelId(): String?
  fun setActiveModelId(modelId: String?)
}

class InMemoryActiveModelPreference(
  private var activeId: String? = null,
) : ActiveModelPreference {
  override fun getActiveModelId(): String? = activeId
  override fun setActiveModelId(modelId: String?) {
    activeId = modelId
  }
}

data class InstalledModel(
  val id: String,
  val file: File,
  val allFiles: List<File>,
  val format: ModelFormat,
  val sizeBytes: Long,
  val familyLabel: String,
  val quantTag: String?,
  val templateFamily: ChatTemplateFamily,
  val shardCount: Int = 1,
  val completeShards: Boolean = true,
  val presetId: String? = null,
  val hasVision: Boolean = false,
  val vulkanOnly: Boolean = false,
) {
  val fileName: String get() = file.name

  val displayName: String
    get() = if (!quantTag.isNullOrBlank()) "$familyLabel · $quantTag" else familyLabel
}

data class ExternalAdoptionResult(
  val adoptedFiles: List<File>,
  val skippedFiles: List<File>,
)

sealed interface ModelManagerState {
  val installed: List<InstalledModel>
  val activeModel: InstalledModel?

  data class Idle(
    override val installed: List<InstalledModel> = emptyList(),
    override val activeModel: InstalledModel? = null,
  ) : ModelManagerState

  data class Downloading(
    val spec: DownloadSpec,
    val progress: DownloadProgress,
    override val installed: List<InstalledModel> = emptyList(),
    override val activeModel: InstalledModel? = null,
  ) : ModelManagerState

  data class Paused(
    val spec: DownloadSpec,
    val bytesDownloaded: Long,
    val totalBytes: Long?,
    override val installed: List<InstalledModel> = emptyList(),
    override val activeModel: InstalledModel? = null,
  ) : ModelManagerState

  data class Failed(
    val message: String,
    val kind: DownloadFailureKind? = null,
    val canResume: Boolean = false,
    val failedSpec: DownloadSpec? = null,
    override val installed: List<InstalledModel> = emptyList(),
    override val activeModel: InstalledModel? = null,
  ) : ModelManagerState
}

/**
 * Pure file-system model manager supporting arbitrary `.gguf` (including multi-shard split GGUFs)
 * and `.aegon` models in [modelsDir], plus developer adoption from [externalDevDir].
 */
class ModelStore(
  val modelsDir: File,
  val externalDevDir: File? = null,
  private val activePreference: ActiveModelPreference = InMemoryActiveModelPreference(),
  private val catalog: List<ModelPreset> = ModelCatalog.presets,
) {
  fun listInstalled(): List<InstalledModel> {
    if (!modelsDir.exists() || !modelsDir.isDirectory) return emptyList()
    val candidates = modelsDir.listFiles()
      ?.filter { it.isFile && isSupportedModelFile(it.name) }
      ?.sortedBy { it.name.lowercase(Locale.US) }
      .orEmpty()

    return groupInstalledModels(candidates)
  }

  /**
   * Scans [externalDevDir] (and `<externalDevDir>/models`) for any `.gguf` or `.aegon` files
   * (ignoring `.part`, `.tmp`, `.meta`), moving them into [modelsDir] so `adb push`ed models
   * appear immediately.
   */
  fun adoptExternalModels(): ExternalAdoptionResult {
    val ext = externalDevDir ?: return ExternalAdoptionResult(emptyList(), emptyList())
    if (!ext.exists() || !ext.isDirectory) {
      return ExternalAdoptionResult(emptyList(), emptyList())
    }
    modelsDir.mkdirs()

    val scanDirs = listOfNotNull(
      ext,
      File(ext, "models").takeIf { it.exists() && it.isDirectory },
    )

    val externalFiles = scanDirs
      .flatMap { dir -> dir.listFiles()?.toList().orEmpty() }
      .filter { it.isFile && isSupportedModelFile(it.name) }
      .distinctBy { it.canonicalPath }
      .sortedBy { it.name.lowercase(Locale.US) }

    if (externalFiles.isEmpty()) {
      return ExternalAdoptionResult(emptyList(), emptyList())
    }

    val adopted = mutableListOf<File>()
    val skipped = mutableListOf<File>()

    // Separate split GGUF shard groups from standalone files so shards move under one consistent baseName.
    val shardGroups = linkedMapOf<Pair<String, Int>, MutableList<Pair<File, ShardInfo>>>()
    val standalone = mutableListOf<File>()

    for (file in externalFiles) {
      val shard = ModelLabelParser.parseShardInfo(file.name)
      if (shard != null) {
        val key = shard.baseName.lowercase(Locale.US) to shard.shardCount
        shardGroups.getOrPut(key) { mutableListOf() }.add(file to shard)
      } else {
        standalone.add(file)
      }
    }

    for (file in standalone) {
      val target = uniqueTargetFile(file.name)
      if (moveFile(file, target)) {
        // Never leave an orphaned drafter attached to a freshly adopted model of the same name.
        DrafterStorage.deleteDrafterForModel(target)
        adopted += target
      } else {
        skipped += file
      }
    }

    for ((_, entries) in shardGroups) {
      val firstShard = entries.first().second
      val targetBase = uniqueShardBaseName(firstShard.baseName, firstShard.shardCount)
      for ((file, shard) in entries.sortedBy { it.second.shardIndex }) {
        val width = if (shard.shardCount >= 10_000 || file.name.contains(Regex("""-\d{5}-of-\d{5}\.gguf$""", RegexOption.IGNORE_CASE))) 5 else 4
        val shardName = String.format(
          Locale.US,
          "%s-%0${width}d-of-%0${width}d.gguf",
          targetBase,
          shard.shardIndex,
          shard.shardCount,
        )
        val target = File(modelsDir, shardName)
        if (moveFile(file, target)) {
          adopted += target
        } else {
          skipped += file
        }
      }
    }

    return ExternalAdoptionResult(adoptedFiles = adopted, skippedFiles = skipped)
  }

  /**
   * Convenience: adopts any externally pushed models, then returns the updated installed list.
   */
  fun scanAndList(): List<InstalledModel> {
    adoptExternalModels()
    return listInstalled()
  }

  fun activeModel(installed: List<InstalledModel> = listInstalled()): InstalledModel? {
    if (installed.isEmpty()) return null
    val storedId = activePreference.getActiveModelId()
    if (storedId != null) {
      installed.firstOrNull { it.id == storedId }?.let { return it }
    }
    return installed.first()
  }

  fun setActiveModel(modelId: String): Boolean {
    val installed = listInstalled()
    val match = installed.firstOrNull { it.id == modelId } ?: return false
    activePreference.setActiveModelId(match.id)
    return true
  }

  fun deleteModel(modelId: String): Boolean {
    val installed = listInstalled()
    val target = installed.firstOrNull { it.id == modelId } ?: return false
    var allDeleted = true
    for (file in target.allFiles) {
      if (file.exists() && !file.delete()) {
        allDeleted = false
      }
      File(modelsDir, "${file.name}${ModelDownloader.PART_SUFFIX}").delete()
      File(modelsDir, "${file.name}${ModelDownloader.META_SUFFIX}").delete()
    }
    if (target.format == ModelFormat.AEGON) {
      DrafterStorage.deleteDrafterForModel(target.file)
    } else if (target.format == ModelFormat.GGUF) {
      val preset = ModelCatalog.byFileName(target.file.name, catalog)
      val visionFileName = preset?.vision?.fileName
        ?: ModelCatalog.legacyCompanionVisionFileName(target.file.name)
      if (visionFileName != null) {
        File(modelsDir, visionFileName).delete()
        File(modelsDir, "$visionFileName${ModelDownloader.PART_SUFFIX}").delete()
        File(modelsDir, "$visionFileName${ModelDownloader.META_SUFFIX}").delete()
      }
      preset?.drafter?.let { drafter ->
        DrafterStorage.deleteStagingIfUnshared(
          modelsDir = modelsDir,
          drafterId = drafter.id,
          excludingFileName = target.file.name,
          catalog = catalog,
        )
      }
    }

    if (activePreference.getActiveModelId() == modelId) {
      val remaining = listInstalled()
      activePreference.setActiveModelId(remaining.firstOrNull()?.id)
    }
    return allDeleted
  }

  /**
   * Computes a collision-free target file inside [modelsDir] for importing a model with [desiredFileName].
   * Inserts `-2`, `-3`, ... before the extension if a file with the same name already exists.
   */
  fun uniqueTargetFile(desiredFileName: String): File {
    modelsDir.mkdirs()
    val sanitized = sanitizeFileName(desiredFileName)
    val initial = File(modelsDir, sanitized)
    if (!initial.exists()) return initial

    val format = ModelUrlValidator.formatForFileName(sanitized)
    val ext = format?.extension ?: sanitized.substringAfterLast('.', "").let { if (it.isEmpty()) "" else ".$it" }
    val stem = if (ext.isNotEmpty() && sanitized.length > ext.length) {
      sanitized.dropLast(ext.length)
    } else {
      sanitized
    }

    var suffix = 2
    while (true) {
      val candidate = File(modelsDir, "$stem-$suffix$ext")
      if (!candidate.exists()) return candidate
      suffix++
    }
  }

  fun idleState(): ModelManagerState.Idle {
    val installed = listInstalled()
    return ModelManagerState.Idle(
      installed = installed,
      activeModel = activeModel(installed),
    )
  }

  private fun uniqueShardBaseName(baseName: String, shardCount: Int): String {
    val existingNames = modelsDir.listFiles()
      ?.filter { it.isFile && it.name.lowercase(Locale.US).endsWith(ModelFormat.GGUF.extension) }
      ?.map { it.name.lowercase(Locale.US) }
      ?.toSet()
      .orEmpty()

    fun hasConflict(candidateBase: String): Boolean {
      val lowerBase = candidateBase.lowercase(Locale.US)
      return existingNames.any { name ->
        val shard = ModelLabelParser.parseShardInfo(name)
        shard != null && shard.baseName.lowercase(Locale.US) == lowerBase && shard.shardCount == shardCount
      }
    }

    if (!hasConflict(baseName)) return baseName
    var suffix = 2
    while (true) {
      val candidate = "$baseName-$suffix"
      if (!hasConflict(candidate)) return candidate
      suffix++
    }
  }

  private fun groupInstalledModels(files: List<File>): List<InstalledModel> {
    val result = mutableListOf<InstalledModel>()
    val shardGroups = linkedMapOf<Pair<String, Int>, MutableList<Pair<File, ShardInfo>>>()

    for (file in files) {
      val shard = ModelLabelParser.parseShardInfo(file.name)
      if (shard != null) {
        val key = shard.baseName.lowercase(Locale.US) to shard.shardCount
        shardGroups.getOrPut(key) { mutableListOf() }.add(file to shard)
      } else {
        val label = ModelLabelParser.parse(file.name)
        val preset = ModelCatalog.byFileName(file.name, catalog)
        val vision = label.format == ModelFormat.AEGON && AegonHeaderReader.hasVision(file)
        val vulkanOnly = ModelCatalog.isVulkanOnly(file.name, catalog)
        result += InstalledModel(
          id = file.name,
          file = file,
          allFiles = listOf(file),
          format = label.format,
          sizeBytes = file.length(),
          familyLabel = label.familyLabel,
          quantTag = label.quantTag,
          templateFamily = label.templateFamily,
          shardCount = 1,
          completeShards = true,
          presetId = preset?.id,
          hasVision = vision,
          vulkanOnly = vulkanOnly,
        )
      }
    }

    for ((_, entries) in shardGroups) {
      val ordered = entries.sortedBy { it.second.shardIndex }
      val primaryEntry = ordered.first()
      val primaryFile = primaryEntry.first
      val shardInfo = primaryEntry.second
      val allFiles = ordered.map { it.first }
      val totalSize = allFiles.sumOf { it.length() }
      val expectedIndices = (1..shardInfo.shardCount).toList()
      val actualIndices = ordered.map { it.second.shardIndex }
      val complete = actualIndices == expectedIndices
      val label = ModelLabelParser.parse(primaryFile.name)

      result += InstalledModel(
        id = primaryFile.name,
        file = primaryFile,
        allFiles = allFiles,
        format = ModelFormat.GGUF,
        sizeBytes = totalSize,
        familyLabel = label.familyLabel,
        quantTag = label.quantTag,
        templateFamily = label.templateFamily,
        shardCount = shardInfo.shardCount,
        completeShards = complete,
        presetId = null,
      )
    }

    return result.sortedBy { it.id.lowercase(Locale.US) }
  }

  private fun moveFile(source: File, target: File): Boolean {
    if (source.canonicalPath == target.canonicalPath) return true
    if (source.renameTo(target)) return true
    // Cross-filesystem fallback: copy to .tmp then atomic rename and delete source.
    val tmp = File(target.parentFile, "${target.name}.importing.tmp")
    return try {
      source.inputStream().use { input ->
        tmp.outputStream().use { output ->
          val buf = ByteArray(1 shl 20)
          while (true) {
            val n = input.read(buf)
            if (n < 0) break
            if (n > 0) output.write(buf, 0, n)
          }
          output.fd.sync()
        }
      }
      if (!tmp.renameTo(target)) {
        tmp.delete()
        return false
      }
      source.delete()
      true
    } catch (_: IOException) {
      tmp.delete()
      false
    }
  }

  companion object {
    fun isVisionSidecarFile(fileName: String): Boolean {
      val lower = fileName.lowercase(Locale.US)
      return lower.endsWith(ModelFormat.GGUF.extension) && lower.contains("mmproj")
    }

    fun isSupportedModelFile(fileName: String): Boolean {
      if (fileName.startsWith('.')) return false
      val lower = fileName.lowercase(Locale.US)
      if (lower.endsWith(ModelDownloader.PART_SUFFIX) || lower.endsWith(".tmp") || lower.endsWith(".meta")) {
        return false
      }
      if (isVisionSidecarFile(fileName)) return false
      return lower.endsWith(ModelFormat.GGUF.extension) || lower.endsWith(ModelFormat.AEGON.extension)
    }

    fun sanitizeFileName(rawName: String): String {
      val base = rawName
        .substringAfterLast('/')
        .substringAfterLast('\\')
        .trim()
        .filter { it.code >= 0x20 && it.code != 0x7F }
      return if (base.isEmpty() || base == "." || base == "..") "model.gguf" else base
    }
  }
}
