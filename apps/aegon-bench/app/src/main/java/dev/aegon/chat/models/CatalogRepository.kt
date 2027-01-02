package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.PackProfile
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

enum class CatalogSyncErrorKind {
  OFFLINE,
  UNAVAILABLE,
}

data class CatalogState(
  val presets: List<ModelPreset> = ModelCatalog.presets,
  val isSyncing: Boolean = false,
  val hasSyncedSuccessfully: Boolean = false,
  val lastSyncedMs: Long? = null,
  val newRepoIds: Set<String> = emptySet(),
  val lastErrorKind: CatalogSyncErrorKind? = null,
)

class CatalogRepository(
  private val cacheFile: File,
  private val client: HuggingFaceCatalogClient = HuggingFaceCatalogClient(),
  private val builtInPresets: List<ModelPreset> = ModelCatalog.presets,
  private val clock: () -> Long = System::currentTimeMillis,
  private val staleThresholdMs: Long = DEFAULT_STALE_MS,
  private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
  private val syncing = AtomicBoolean(false)
  private val _state = MutableStateFlow(CatalogState(presets = builtInPresets))
  val state: StateFlow<CatalogState> = _state.asStateFlow()

  private data class CatalogSnapshot(
    val syncedAtMs: Long,
    val models: List<ModelPreset>,
  )

  fun loadCache(): Boolean {
    val snapshot = readSnapshot() ?: return false
    val enriched = snapshot.models.map { cached ->
      val builtIn = if (cached.repo.isNotBlank()) {
        ModelCatalog.byRepo(cached.repo, builtInPresets)
      } else {
        null
      }
      builtIn?.copy(
        tier = cached.tier,
        formerFileNames = (builtIn.formerFileNames + cached.formerFileNames).distinct(),
      ) ?: cached
    }
    var applied = false
    _state.update { current ->
      if (current.hasSyncedSuccessfully) {
        applied = false
        current
      } else {
        applied = true
        current.copy(
          presets = enriched,
          hasSyncedSuccessfully = true,
          lastSyncedMs = snapshot.syncedAtMs,
          newRepoIds = emptySet(),
          lastErrorKind = null,
        )
      }
    }
    return applied
  }

  suspend fun refresh(force: Boolean = false, nowMs: Long = clock()): Boolean {
    val before = _state.value
    val lastSynced = before.lastSyncedMs
    if (!force && lastSynced != null) {
      val ageMs = nowMs - lastSynced
      if (ageMs in 0L until staleThresholdMs) {
        return false
      }
    }

    if (!syncing.compareAndSet(false, true)) {
      return false
    }

    val previousCatalog = _state.value.presets
    _state.update { it.copy(isSyncing = true) }
    return try {
      val result = withContext(ioDispatcher) {
        client.fetchLiveCatalog(builtIn = builtInPresets, previousCatalog = previousCatalog)
      }
      when (result) {
        is CatalogFetchResult.Success -> {
          val previousRepos = _state.value.presets
            .map { it.repo.trim().lowercase(Locale.US) }
            .filter { it.isNotEmpty() }
            .toSet()
          val newRepos = result.models
            .map { it.repo.trim().lowercase(Locale.US) }
            .filter { it.isNotEmpty() && it !in previousRepos }
            .toSet()

          withContext(ioDispatcher) {
            runCatching {
              writeSnapshot(CatalogSnapshot(syncedAtMs = nowMs, models = result.models))
            }
          }

          _state.update {
            it.copy(
              presets = result.models,
              isSyncing = false,
              hasSyncedSuccessfully = true,
              lastSyncedMs = nowMs,
              newRepoIds = newRepos,
              lastErrorKind = null,
            )
          }
          true
        }

        is CatalogFetchResult.Failure -> {
          val errorKind = when (result.kind) {
            CatalogFetchErrorKind.OFFLINE -> CatalogSyncErrorKind.OFFLINE
            CatalogFetchErrorKind.UNAVAILABLE -> CatalogSyncErrorKind.UNAVAILABLE
          }
          _state.update {
            it.copy(
              isSyncing = false,
              lastErrorKind = errorKind,
            )
          }
          false
        }
      }
    } catch (e: CancellationException) {
      throw e
    } catch (_: Throwable) {
      _state.update {
        it.copy(lastErrorKind = CatalogSyncErrorKind.UNAVAILABLE)
      }
      false
    } finally {
      _state.update { it.copy(isSyncing = false) }
      syncing.set(false)
    }
  }

  private fun readSnapshot(): CatalogSnapshot? {
    if (!cacheFile.isFile) return null
    return try {
      val text = cacheFile.readText(Charsets.UTF_8)
      val root = MiniJson.parse(text) as? MiniJsonValue.Obj ?: return null
      val schema = root.longOrNull("schema") ?: return null
      if (schema != SCHEMA_VERSION.toLong()) return null
      val syncedAtMs = root.longOrNull("syncedAtMs")?.takeIf { it >= 0L } ?: return null
      val modelsArr = root.entries["models"] as? MiniJsonValue.Arr ?: return null
      val models = ArrayList<ModelPreset>(modelsArr.items.size)
      for (entry in modelsArr.items) {
        val obj = entry as? MiniJsonValue.Obj ?: return null
        val preset = decodePreset(obj) ?: return null
        models.add(preset)
      }
      if (models.isEmpty()) return null
      CatalogSnapshot(syncedAtMs = syncedAtMs, models = models)
    } catch (_: IOException) {
      null
    } catch (_: MiniJsonException) {
      null
    } catch (_: IllegalArgumentException) {
      null
    }
  }

  private fun writeSnapshot(snapshot: CatalogSnapshot) {
    val parent = cacheFile.parentFile ?: throw IOException("Cache file has no parent directory.")
    if (!parent.exists() && !parent.mkdirs()) {
      throw IOException("Failed to create cache directory: $parent")
    }
    val tmpFile = File(parent, "${cacheFile.name}.tmp")
    val payload = encodeSnapshot(snapshot).toByteArray(Charsets.UTF_8)
    try {
      FileOutputStream(tmpFile).use { fos ->
        fos.write(payload)
        fos.flush()
        fos.fd.sync()
      }
      moveAtomically(tmpFile, cacheFile)
    } catch (e: IOException) {
      tmpFile.delete()
      throw e
    }
  }

  private fun moveAtomically(source: File, target: File) {
    try {
      Files.move(
        source.toPath(),
        target.toPath(),
        StandardCopyOption.REPLACE_EXISTING,
        StandardCopyOption.ATOMIC_MOVE,
      )
    } catch (_: AtomicMoveNotSupportedException) {
      Files.move(
        source.toPath(),
        target.toPath(),
        StandardCopyOption.REPLACE_EXISTING,
      )
    }
  }

  private fun encodeSnapshot(snapshot: CatalogSnapshot): String = buildString {
    append("{\"schema\":")
    append(SCHEMA_VERSION)
    append(",\"syncedAtMs\":")
    append(snapshot.syncedAtMs)
    append(",\"models\":[")
    snapshot.models.forEachIndexed { index, preset ->
      if (index > 0) append(',')
      appendPreset(preset)
    }
    append("]}")
  }

  private fun StringBuilder.appendPreset(preset: ModelPreset) {
    append('{')
    appendField("id", preset.id)
    append(',')
    appendField("displayName", preset.displayName)
    append(',')
    appendField("family", preset.family.name.lowercase(Locale.US))
    append(',')
    appendField("quant", preset.quant)
    append(',')
    appendField("fileName", preset.fileName)
    append(',')
    appendField("url", preset.url)
    append(',')
    appendNumberField("sizeBytes", preset.sizeBytes)
    append(',')
    appendNullableStringField("sha256", preset.sha256)
    append(',')
    appendBooleanField("hasEmbeddedVision", preset.hasEmbeddedVision)
    append(',')
    appendBooleanField("vulkanOnly", preset.vulkanOnly)
    append(',')
    appendNullableNumberField("minFreeRamBytes", preset.minFreeRamBytes)
    append(',')
    appendNumberField("kvBytesPerToken", preset.kvBytesPerToken)
    append(',')
    appendField("tier", preset.tier.code)
    append(',')
    appendNumberField("minRamGb", preset.minRamGb.toLong())
    append(',')
    appendBooleanField("isMoE", preset.isMoE)
    append(',')
    appendBooleanField("supportsLoops", preset.supportsLoops)
    append(',')
    appendField("repo", preset.repo)
    append(',')
    appendNullableNumberField("activeRamBytes", preset.activeRamBytes)
    append(',')
    appendBooleanField("isSupportedFamily", preset.isSupportedFamily)
    append(",\"formerFileNames\":[")
    preset.formerFileNames.forEachIndexed { index, name ->
      if (index > 0) append(',')
      append(MiniJson.quoteString(name))
    }
    append("],\"drafter\":")
    val drafter = preset.drafter
    if (drafter == null) {
      append("null")
    } else {
      appendDrafter(drafter)
    }
    append('}')
  }

  private fun StringBuilder.appendDrafter(drafter: DrafterSpec) {
    append('{')
    appendField("id", drafter.id)
    append(',')
    appendField("kind", drafterKindFromFormat(drafter.format))
    append(',')
    appendField("repoBaseUrl", drafter.repoBaseUrl)
    append(',')
    appendField("configUrl", drafter.configUrl)
    append(',')
    appendNumberField("configExpectedBytes", drafter.configExpectedBytes)
    append(',')
    appendField("configExpectedSha256", drafter.configExpectedSha256)
    append(',')
    appendField("weightsUrl", drafter.weightsUrl)
    append(',')
    appendNumberField("weightsExpectedBytes", drafter.weightsExpectedBytes)
    append(',')
    appendField("weightsExpectedSha256", drafter.weightsExpectedSha256)
    append(',')
    appendNullableNumberField("indexExpectedBytes", drafter.indexExpectedBytes)
    append(',')
    appendNullableStringField("indexExpectedSha256", drafter.indexExpectedSha256)
    append(',')
    appendNullableNumberField("runtimeBytes", drafter.runtimeBytes)
    append('}')
  }

  private fun decodePreset(obj: MiniJsonValue.Obj): ModelPreset? {
    val id = obj.stringOrNull("id")?.takeIf(String::isNotBlank) ?: return null
    val displayName = obj.stringOrNull("displayName")?.takeIf(String::isNotBlank) ?: return null
    val isSupportedFamily = obj.booleanOrNull("isSupportedFamily") ?: true
    val rawFamily = obj.stringOrNull("family")?.trim() ?: return null
    val family = templateFamilyFromName(rawFamily)
      ?: if (!isSupportedFamily && rawFamily.equals("chatml", ignoreCase = true)) {
        ChatTemplateFamily.CHATML
      } else {
        return null
      }
    val quant = obj.stringOrNull("quant")?.takeIf(String::isNotBlank) ?: "q4"
    val fileName = obj.stringOrNull("fileName")?.takeIf(String::isNotBlank) ?: return null
    val url = obj.stringOrNull("url")?.takeIf(String::isNotBlank) ?: return null
    if (DownloadSource.validateRequestUrl(url) != null) return null
    val sizeBytes = obj.longOrNull("sizeBytes")?.takeIf { it > 0L } ?: return null
    val sha256 = obj.stringOrNull("sha256")
    val hasEmbeddedVision = obj.booleanOrNull("hasEmbeddedVision") ?: false
    val vulkanOnly = obj.booleanOrNull("vulkanOnly") ?: false
    val minFreeRamBytes = obj.longOrNull("minFreeRamBytes")?.takeIf { it > 0L }
    val kvBytesPerToken = obj.longOrNull("kvBytesPerToken")?.takeIf { it > 0L }
      ?: DeviceFit.DEFAULT_KV_BYTES_PER_TOKEN
    val tier = ModelTier.fromCode(obj.stringOrNull("tier")) ?: return null
    val minRamGb = obj.longOrNull("minRamGb")?.takeIf { it > 0L && it <= Int.MAX_VALUE }?.toInt()
      ?: HuggingFaceCatalogClient.defaultMinRamGb(tier)
    val isMoE = obj.booleanOrNull("isMoE") ?: false
    val supportsLoops = obj.booleanOrNull("supportsLoops") ?: false
    val repo = obj.stringOrNull("repo")?.takeIf(String::isNotBlank) ?: return null
    val activeRamBytes = obj.longOrNull("activeRamBytes")?.takeIf { it > 0L }
    val formerFileNames = (obj.entries["formerFileNames"] as? MiniJsonValue.Arr)
      ?.items
      ?.mapNotNull { (it as? MiniJsonValue.Str)?.value?.trim() }
      ?.filter(HuggingFaceCatalogClient::isSafePlainModelFileName)
      ?.distinct()
      .orEmpty()
    val drafter = (obj.entries["drafter"] as? MiniJsonValue.Obj)?.let(::decodeDrafter)

    val artifacts = if (sha256 != null) {
      val profile = PackProfile.fromTag(quant) ?: PackProfile.DEFAULT
      mapOf(
        profile to PrebuiltArtifact(
          profile = profile,
          fileName = fileName,
          url = url,
          sizeBytes = sizeBytes,
          sha256 = sha256,
        ),
      )
    } else {
      emptyMap()
    }

    return ModelPreset(
      id = id,
      displayName = displayName,
      family = family,
      quant = quant,
      fileName = fileName,
      url = url,
      sizeBytes = sizeBytes,
      sha256 = sha256,
      format = ModelFormat.AEGON,
      hasEmbeddedVision = hasEmbeddedVision,
      drafter = drafter,
      artifacts = artifacts,
      vulkanOnly = vulkanOnly,
      minFreeRamBytes = minFreeRamBytes,
      kvBytesPerToken = kvBytesPerToken,
      tier = tier,
      minRamGb = minRamGb,
      isMoE = isMoE,
      supportsLoops = supportsLoops,
      repo = repo,
      activeRamBytes = activeRamBytes,
      isSupportedFamily = isSupportedFamily,
      formerFileNames = formerFileNames,
    )
  }

  private fun decodeDrafter(obj: MiniJsonValue.Obj): DrafterSpec? {
    val id = obj.stringOrNull("id")?.takeIf(String::isNotBlank) ?: return null
    val kind = obj.stringOrNull("kind") ?: return null
    val format = drafterFormatFromKind(kind) ?: return null
    val repoBaseUrl = obj.stringOrNull("repoBaseUrl")?.takeIf(String::isNotBlank) ?: return null
    val configUrl = obj.stringOrNull("configUrl")?.takeIf(String::isNotBlank) ?: return null
    val configExpectedBytes = obj.longOrNull("configExpectedBytes")?.takeIf { it > 0L } ?: return null
    val configExpectedSha256 = obj.stringOrNull("configExpectedSha256")?.takeIf(String::isNotBlank) ?: return null
    val weightsUrl = obj.stringOrNull("weightsUrl")?.takeIf(String::isNotBlank) ?: return null
    val weightsExpectedBytes = obj.longOrNull("weightsExpectedBytes")?.takeIf { it > 0L } ?: return null
    val weightsExpectedSha256 = obj.stringOrNull("weightsExpectedSha256")?.takeIf(String::isNotBlank) ?: return null
    if (DownloadSource.validateRequestUrl(repoBaseUrl) != null) return null
    if (DownloadSource.validateRequestUrl(configUrl) != null) return null
    if (DownloadSource.validateRequestUrl(weightsUrl) != null) return null
    if (DrafterUrlValidator.validate(repoBaseUrl) != null) return null
    if (DrafterUrlValidator.validate(configUrl) != null) return null
    if (DrafterUrlValidator.validate(weightsUrl) != null) return null

    return DrafterSpec(
      id = id,
      format = format,
      repoBaseUrl = repoBaseUrl,
      configUrl = configUrl,
      configExpectedBytes = configExpectedBytes,
      configExpectedSha256 = configExpectedSha256,
      weightsUrl = weightsUrl,
      weightsExpectedBytes = weightsExpectedBytes,
      weightsExpectedSha256 = weightsExpectedSha256,
      indexExpectedBytes = obj.longOrNull("indexExpectedBytes")?.takeIf { it > 0L },
      indexExpectedSha256 = obj.stringOrNull("indexExpectedSha256"),
      runtimeBytes = obj.longOrNull("runtimeBytes")?.takeIf { it > 0L },
    )
  }

  private fun drafterKindFromFormat(format: DrafterFormat): String = when (format) {
    DrafterFormat.GEMMA_ASSISTANT -> "gemma_assistant"
    DrafterFormat.QWEN_MTP -> "qwen_mtp"
    DrafterFormat.LFM3_DSPARK -> "lfm3_dspark"
    DrafterFormat.DFLASH -> "dflash"
  }

  private fun StringBuilder.appendField(key: String, value: String) {
    append(MiniJson.quoteString(key))
    append(':')
    append(MiniJson.quoteString(value))
  }

  private fun StringBuilder.appendNullableStringField(key: String, value: String?) {
    append(MiniJson.quoteString(key))
    append(':')
    if (value == null) append("null") else append(MiniJson.quoteString(value))
  }

  private fun StringBuilder.appendNumberField(key: String, value: Long) {
    append(MiniJson.quoteString(key))
    append(':')
    append(value)
  }

  private fun StringBuilder.appendNullableNumberField(key: String, value: Long?) {
    append(MiniJson.quoteString(key))
    append(':')
    if (value == null) append("null") else append(value)
  }

  private fun StringBuilder.appendBooleanField(key: String, value: Boolean) {
    append(MiniJson.quoteString(key))
    append(':')
    append(if (value) "true" else "false")
  }

  companion object {
    const val SCHEMA_VERSION = 1
    const val CACHE_FILE_NAME = "hf_catalog_cache.json"
    const val DEFAULT_STALE_MS: Long = 15L * 60L * 1000L
  }
}

private fun MiniJsonValue.Obj.stringOrNull(key: String): String? =
  (entries[key] as? MiniJsonValue.Str)?.value

private fun MiniJsonValue.Obj.booleanOrNull(key: String): Boolean? =
  (entries[key] as? MiniJsonValue.Bool)?.value

private fun MiniJsonValue.Obj.longOrNull(key: String): Long? =
  (entries[key] as? MiniJsonValue.Num)?.toExactLongOrNull()
