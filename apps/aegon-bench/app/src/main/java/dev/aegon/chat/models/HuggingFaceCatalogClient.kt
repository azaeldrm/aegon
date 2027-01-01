package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.PackProfile
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.ConnectException
import java.net.HttpURLConnection
import java.net.NoRouteToHostException
import java.net.SocketException
import java.net.SocketTimeoutException
import java.net.URI
import java.net.URL
import java.net.UnknownHostException
import java.util.Locale

enum class CatalogFetchErrorKind {
  OFFLINE,
  UNAVAILABLE,
}

data class CatalogHttpResponse(
  val statusCode: Int,
  val body: String,
  val location: String? = null,
)

interface CatalogHttpClient {
  fun getText(url: String): CatalogHttpResponse
}

sealed interface CatalogFetchResult {
  data class Success(val models: List<ModelPreset>) : CatalogFetchResult
  data class Failure(val kind: CatalogFetchErrorKind, val message: String) : CatalogFetchResult
}

private class ResponseTooLargeException(message: String) : IOException(message)

class HttpUrlConnectionCatalogClient(
  private val connectTimeoutMs: Int = CONNECT_TIMEOUT_MS,
  private val readTimeoutMs: Int = READ_TIMEOUT_MS,
  private val maxResponseBytes: Int = HuggingFaceCatalogClient.MAX_RESPONSE_BYTES,
) : CatalogHttpClient {

  override fun getText(url: String): CatalogHttpResponse {
    val connection = (URL(url).openConnection() as HttpURLConnection).apply {
      requestMethod = "GET"
      connectTimeout = connectTimeoutMs
      readTimeout = readTimeoutMs
      instanceFollowRedirects = false
      useCaches = false
      setRequestProperty("Accept", "application/json")
    }
    try {
      val code = connection.responseCode
      if (code in REDIRECT_CODES) {
        return CatalogHttpResponse(
          statusCode = code,
          body = "",
          location = connection.getHeaderField("Location"),
        )
      }
      val stream = if (code in 200..299) connection.inputStream else connection.errorStream
      val body = if (stream != null) {
        stream.use { readUtf8Capped(it, maxResponseBytes) }
      } else {
        ""
      }
      return CatalogHttpResponse(
        statusCode = code,
        body = body,
        location = null,
      )
    } finally {
      connection.disconnect()
    }
  }

  private fun readUtf8Capped(stream: InputStream, maxBytes: Int): String {
    val out = ByteArrayOutputStream()
    val buffer = ByteArray(8192)
    var total = 0
    while (true) {
      val read = stream.read(buffer)
      if (read < 0) break
      total += read
      if (total > maxBytes) {
        throw ResponseTooLargeException("Response exceeded $maxBytes bytes.")
      }
      out.write(buffer, 0, read)
    }
    return out.toString(Charsets.UTF_8.name())
  }

  companion object {
    const val CONNECT_TIMEOUT_MS = 10_000
    const val READ_TIMEOUT_MS = 15_000
    private val REDIRECT_CODES = setOf(301, 302, 303, 307, 308)
  }
}

class HuggingFaceCatalogClient(
  private val httpClient: CatalogHttpClient = HttpUrlConnectionCatalogClient(),
  private val maxResponseBytes: Int = MAX_RESPONSE_BYTES,
) {

  fun fetchLiveCatalog(
    builtIn: List<ModelPreset> = ModelCatalog.presets,
    previousCatalog: List<ModelPreset> = emptyList(),
  ): CatalogFetchResult {
    val collectionsJson = when (val result = fetchJsonText(COLLECTIONS_URL)) {
      is FetchResult.Ok -> result.body
      is FetchResult.Err -> return CatalogFetchResult.Failure(result.kind, result.message)
    }

    val tierSlugs = try {
      parseTierCollectionSlugs(collectionsJson)
    } catch (e: MiniJsonException) {
      return CatalogFetchResult.Failure(
        CatalogFetchErrorKind.UNAVAILABLE,
        "Invalid collections response: ${e.message}",
      )
    } catch (e: IllegalArgumentException) {
      return CatalogFetchResult.Failure(
        CatalogFetchErrorKind.UNAVAILABLE,
        "Invalid collections response: ${e.message}",
      )
    }

    if (tierSlugs.isEmpty()) {
      return CatalogFetchResult.Failure(
        CatalogFetchErrorKind.UNAVAILABLE,
        "No Aegon tier collections found.",
      )
    }

    val seenRepos = HashSet<String>()
    val models = ArrayList<ModelPreset>()
    var sawOffline = false
    var sawUnavailable = false
    var lastError = "Unable to fetch Hugging Face collections."

    for (tier in ModelTier.entries) {
      val slugs = tierSlugs[tier].orEmpty()
      for (slug in slugs) {
        val collectionUrl = "https://${DownloadSource.ALLOWED_HOST}/api/collections/$slug"
        val collectionJson = when (val result = fetchJsonText(collectionUrl)) {
          is FetchResult.Ok -> result.body
          is FetchResult.Err -> {
            if (tier == ModelTier.XS && result.statusCode == 404) {
              continue
            }
            if (result.kind == CatalogFetchErrorKind.OFFLINE) sawOffline = true else sawUnavailable = true
            lastError = result.message
            continue
          }
        }
        val repos = try {
          parseCollectionRepos(collectionJson)
        } catch (_: MiniJsonException) {
          sawUnavailable = true
          lastError = "Invalid collection payload for $slug."
          continue
        } catch (_: IllegalArgumentException) {
          sawUnavailable = true
          lastError = "Invalid collection payload for $slug."
          continue
        }

        for (repo in repos) {
          val repoKey = repo.lowercase(Locale.US)
          if (!seenRepos.add(repoKey)) continue

          val existing = ModelCatalog.byRepo(repo, builtIn)
          if (existing != null) {
            models.add(existing.copy(tier = tier))
          } else {
            val remote = fetchRemotePreset(repo, tier, previousCatalog)
            if (remote != null) {
              models.add(remote)
            }
          }
        }
      }
    }

    if (sawOffline || sawUnavailable) {
      val kind = if (sawOffline) CatalogFetchErrorKind.OFFLINE else CatalogFetchErrorKind.UNAVAILABLE
      return CatalogFetchResult.Failure(kind, lastError)
    }

    if (models.isEmpty()) {
      return CatalogFetchResult.Failure(
        CatalogFetchErrorKind.UNAVAILABLE,
        "No valid models found in Hugging Face collections.",
      )
    }

    return CatalogFetchResult.Success(models)
  }

  private fun fetchRemotePreset(
    repo: String,
    tier: ModelTier,
    previousCatalog: List<ModelPreset>,
  ): ModelPreset? {
    val manifestUrl = "https://${DownloadSource.ALLOWED_HOST}/$repo/resolve/main/manifest.json"
    val body = when (val result = fetchJsonText(manifestUrl)) {
      is FetchResult.Ok -> result.body
      is FetchResult.Err -> {
        return if (result.isTransient) {
          ModelCatalog.byRepo(repo, previousCatalog)?.copy(tier = tier)
        } else {
          null
        }
      }
    }
    return try {
      parseManifestPreset(repo = repo, tier = tier, json = body)
    } catch (_: MiniJsonException) {
      null
    } catch (_: IllegalArgumentException) {
      null
    }
  }

  private sealed interface FetchResult {
    data class Ok(val body: String) : FetchResult
    data class Err(
      val kind: CatalogFetchErrorKind,
      val message: String,
      val isTransient: Boolean = false,
      val statusCode: Int? = null,
    ) : FetchResult
  }

  private fun fetchJsonText(initialUrl: String): FetchResult {
    if (!isAllowedInitialUrl(initialUrl)) {
      return FetchResult.Err(
        CatalogFetchErrorKind.UNAVAILABLE,
        "Blocked disallowed catalog URL.",
      )
    }

    var currentUrl = initialUrl
    for (hop in 0..MAX_REDIRECTS) {
      val response = try {
        httpClient.getText(currentUrl)
      } catch (e: ResponseTooLargeException) {
        return FetchResult.Err(
          CatalogFetchErrorKind.UNAVAILABLE,
          e.message ?: "Catalog response exceeded size limit.",
        )
      } catch (e: SocketTimeoutException) {
        return FetchResult.Err(
          CatalogFetchErrorKind.UNAVAILABLE,
          e.message ?: "Catalog request timed out.",
          isTransient = true,
        )
      } catch (e: IOException) {
        val kind = if (isOfflineError(e)) CatalogFetchErrorKind.OFFLINE else CatalogFetchErrorKind.UNAVAILABLE
        return FetchResult.Err(
          kind,
          e.message ?: "Catalog network error.",
          isTransient = true,
        )
      }

      if (response.statusCode in REDIRECT_STATUS_CODES) {
        if (hop == MAX_REDIRECTS) {
          return FetchResult.Err(
            CatalogFetchErrorKind.UNAVAILABLE,
            "Too many redirects fetching catalog.",
          )
        }
        val location = response.location?.trim().orEmpty()
        if (location.isEmpty()) {
          return FetchResult.Err(
            CatalogFetchErrorKind.UNAVAILABLE,
            "Redirect missing Location header.",
          )
        }
        val nextUrl = try {
          URL(URL(currentUrl), location)
        } catch (_: IOException) {
          return FetchResult.Err(
            CatalogFetchErrorKind.UNAVAILABLE,
            "Invalid redirect URL.",
          )
        }
        if (DownloadSource.validateRedirectUrl(nextUrl) != null) {
          return FetchResult.Err(
            CatalogFetchErrorKind.UNAVAILABLE,
            DownloadSource.DISALLOWED_REDIRECT_MESSAGE,
          )
        }
        currentUrl = nextUrl.toString()
        continue
      }

      if (response.statusCode !in 200..299) {
        return FetchResult.Err(
          CatalogFetchErrorKind.UNAVAILABLE,
          "HTTP ${response.statusCode} from Hugging Face.",
          isTransient = response.statusCode in 500..599 || response.statusCode == 429,
          statusCode = response.statusCode,
        )
      }

      if (response.body.length > maxResponseBytes || response.body.toByteArray(Charsets.UTF_8).size > maxResponseBytes) {
        return FetchResult.Err(
          CatalogFetchErrorKind.UNAVAILABLE,
          "Response exceeded $maxResponseBytes bytes.",
        )
      }

      return FetchResult.Ok(response.body)
    }

    return FetchResult.Err(
      CatalogFetchErrorKind.UNAVAILABLE,
      "Too many redirects fetching catalog.",
    )
  }

  private fun parseTierCollectionSlugs(json: String): Map<ModelTier, List<String>> {
    val root = MiniJson.parse(json) as? MiniJsonValue.Arr
      ?: throw IllegalArgumentException("Expected JSON array of collections.")

    val result = linkedMapOf<ModelTier, MutableList<String>>()
    val seenSlugs = HashSet<String>()

    for (entry in root.items) {
      val obj = entry as? MiniJsonValue.Obj ?: continue
      val slug = obj.stringOrNull("slug")?.trim() ?: continue
      if (!isAllowedCollectionSlug(slug)) continue
      val title = obj.stringOrNull("title")?.trim().orEmpty()
      val tier = matchTier(slug, title) ?: continue
      if (seenSlugs.add(slug.lowercase(Locale.US))) {
        result.getOrPut(tier) { ArrayList() }.add(slug)
      }
    }
    return result
  }

  private fun parseCollectionRepos(json: String): List<String> {
    val root = MiniJson.parse(json) as? MiniJsonValue.Obj
      ?: throw IllegalArgumentException("Expected JSON object for collection.")
    val rawItems = root.entries["items"]
    val items = when (rawItems) {
      null, MiniJsonValue.Null -> return emptyList()
      is MiniJsonValue.Arr -> rawItems
      else -> throw IllegalArgumentException("Collection items must be an array.")
    }

    data class PositionedRepo(val repo: String, val position: Long?, val index: Int)

    val collected = ArrayList<PositionedRepo>()
    items.items.forEachIndexed { index, rawItem ->
      val obj = rawItem as? MiniJsonValue.Obj ?: return@forEachIndexed
      val type = obj.stringOrNull("type")?.trim() ?: return@forEachIndexed
      if (type != "model") return@forEachIndexed
      val id = obj.stringOrNull("id")?.trim() ?: return@forEachIndexed
      if (!isAllowedRepoId(id)) return@forEachIndexed
      val pos = obj.longOrNull("position")
      collected.add(PositionedRepo(id, pos, index))
    }

    collected.sortWith(
      compareBy<PositionedRepo>(
        { it.position == null },
        { it.position ?: Long.MAX_VALUE },
        { it.index },
      ),
    )

    val seen = HashSet<String>()
    val result = ArrayList<String>(collected.size)
    for (entry in collected) {
      if (seen.add(entry.repo.lowercase(Locale.US))) {
        result.add(entry.repo)
      }
    }
    return result
  }

  internal fun parseManifestPreset(
    repo: String,
    tier: ModelTier,
    json: String,
  ): ModelPreset? {
    if (!isAllowedRepoId(repo)) return null
    val root = MiniJson.parse(json) as? MiniJsonValue.Obj ?: return null
    val filesArr = root.entries["files"] as? MiniJsonValue.Arr ?: return null

    val files = ArrayList<ManifestFile>()
    for (raw in filesArr.items) {
      val obj = raw as? MiniJsonValue.Obj ?: continue
      val path = obj.stringOrNull("path")?.trim() ?: continue
      val kind = obj.stringOrNull("kind")?.trim()
      val profile = obj.stringOrNull("profile")?.trim()
      val bytes = obj.longOrNull("bytes") ?: continue
      val sha256 = obj.stringOrNull("sha256")?.trim() ?: continue
      files.add(ManifestFile(path = path, kind = kind, profile = profile, bytes = bytes, sha256 = sha256))
    }

    val primary = files.firstOrNull { it.kind.equals("model", ignoreCase = true) }
      ?: files.firstOrNull { it.path.lowercase(Locale.US).endsWith(ModelFormat.AEGON.extension) }
      ?: return null

    val fileName = primary.path
    if (!isSafePlainModelFileName(fileName)) return null
    if (primary.bytes <= 0L) return null
    if (!SHA256_REGEX.matches(primary.sha256)) return null

    val url = "https://${DownloadSource.ALLOWED_HOST}/$repo/resolve/main/$fileName"
    if (DownloadSource.validateRequestUrl(url) != null) return null
    if (ModelUrlValidator.validate(url) !is UrlValidationResult.Valid) return null

    val quant = primary.profile?.lowercase(Locale.US)?.takeIf { it.isNotEmpty() } ?: "q4"
    val hasEmbeddedVision = root.booleanOrNull("vision") ?: false

    val upstreamRepo = (root.entries["upstream"] as? MiniJsonValue.Obj)?.stringOrNull("repo")
    val explicitFamily = root.stringOrNull("family")?.trim()?.takeIf { it.isNotEmpty() }
    val detectedFamily = if (explicitFamily != null) {
      templateFamilyFromName(explicitFamily)
    } else {
      detectKnownFamily(fileName, repo, upstreamRepo)
    }
    val isSupportedFamily = detectedFamily != null
    val family = detectedFamily ?: ChatTemplateFamily.CHATML

    val supportsLoops = root.booleanOrNull("supports_loops") ?: (family == ChatTemplateFamily.DORY2)

    val backends = (root.entries["backends"] as? MiniJsonValue.Arr)
      ?.items
      ?.mapNotNull { (it as? MiniJsonValue.Str)?.value?.trim()?.takeIf(String::isNotEmpty) }
      .orEmpty()
    val vulkanOnly = backends.isNotEmpty() &&
      backends.none { it.equals("hexagon", ignoreCase = true) } &&
      backends.any { it.equals("vulkan", ignoreCase = true) }

    val id = derivePresetId(repo)
    val displayName = deriveDisplayName(repo)
    val drafter = parseManifestDrafter(root.entries["drafter"], files, repo, id)

    val manifestIsMoE = root.booleanOrNull("is_moe") ?: false
    val isMoE = manifestIsMoE || looksLikeMoE(repo) || looksLikeMoE(fileName)

    val minRamGb = root.longOrNull("min_ram_gb")?.takeIf { it > 0L && it <= Int.MAX_VALUE }?.toInt()
      ?: defaultMinRamGb(tier)
    val activeRamBytes = root.longOrNull("active_ram_bytes")?.takeIf { it > 0L }
    val formerFileNames = (root.entries["former_file_names"] as? MiniJsonValue.Arr)
      ?.items
      ?.mapNotNull { (it as? MiniJsonValue.Str)?.value?.trim() }
      ?.filter(::isSafePlainModelFileName)
      ?.distinct()
      .orEmpty()

    val profile = PackProfile.fromTag(quant) ?: PackProfile.DEFAULT
    val artifact = PrebuiltArtifact(
      profile = profile,
      fileName = fileName,
      url = url,
      sizeBytes = primary.bytes,
      sha256 = primary.sha256,
    )

    return ModelPreset(
      id = id,
      displayName = displayName,
      family = family,
      quant = quant,
      fileName = fileName,
      url = url,
      sizeBytes = primary.bytes,
      sha256 = primary.sha256,
      format = ModelFormat.AEGON,
      hasEmbeddedVision = hasEmbeddedVision,
      drafter = drafter,
      artifacts = mapOf(profile to artifact),
      vulkanOnly = vulkanOnly,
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

  private fun parseManifestDrafter(
    rawDrafter: MiniJsonValue?,
    files: List<ManifestFile>,
    repo: String,
    presetId: String,
  ): DrafterSpec? {
    val obj = rawDrafter as? MiniJsonValue.Obj ?: return null
    val kind = obj.stringOrNull("kind")?.trim() ?: return null
    val format = drafterFormatFromKind(kind) ?: return null
    val configRel = obj.stringOrNull("config")?.trim() ?: return null
    val weightsRel = obj.stringOrNull("weights")?.trim() ?: return null
    if (!isSafeRelativePath(configRel) || !isSafeRelativePath(weightsRel)) return null

    val configFile = files.firstOrNull { it.path == configRel } ?: return null
    val weightsFile = files.firstOrNull { it.path == weightsRel } ?: return null
    if (configFile.bytes <= 0L || weightsFile.bytes <= 0L) return null
    if (!SHA256_REGEX.matches(configFile.sha256) || !SHA256_REGEX.matches(weightsFile.sha256)) return null

    val configUrl = "https://${DownloadSource.ALLOWED_HOST}/$repo/resolve/main/$configRel"
    val weightsUrl = "https://${DownloadSource.ALLOWED_HOST}/$repo/resolve/main/$weightsRel"
    val repoBaseUrl = configUrl.substringBeforeLast('/')

    if (DownloadSource.validateRequestUrl(repoBaseUrl) != null) return null
    if (DownloadSource.validateRequestUrl(configUrl) != null) return null
    if (DownloadSource.validateRequestUrl(weightsUrl) != null) return null
    if (DrafterUrlValidator.validate(repoBaseUrl) != null) return null
    if (DrafterUrlValidator.validate(configUrl) != null) return null
    if (DrafterUrlValidator.validate(weightsUrl) != null) return null

    return DrafterSpec(
      id = "$presetId-${kind.lowercase(Locale.US)}",
      format = format,
      repoBaseUrl = repoBaseUrl,
      configUrl = configUrl,
      configExpectedBytes = configFile.bytes,
      configExpectedSha256 = configFile.sha256,
      weightsUrl = weightsUrl,
      weightsExpectedBytes = weightsFile.bytes,
      weightsExpectedSha256 = weightsFile.sha256,
    )
  }

  private data class ManifestFile(
    val path: String,
    val kind: String?,
    val profile: String?,
    val bytes: Long,
    val sha256: String,
  )

  companion object {
    const val MAX_RESPONSE_BYTES = 2 * 1024 * 1024
    const val MAX_REDIRECTS = 5
    const val COLLECTIONS_URL = "https://${DownloadSource.ALLOWED_HOST}/api/collections?owner=${DownloadSource.ALLOWED_ORG}"

    private val REDIRECT_STATUS_CODES = setOf(301, 302, 303, 307, 308)
    private val SHA256_REGEX = Regex("^[0-9a-f]{64}$")
    private val SAFE_REPO_REGEX = Regex("""^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$""")
    private val TITLE_TIER_REGEX = Regex("""^aegon\s+(xs|[sml])(?:$|[\s\p{Punct}])""", RegexOption.IGNORE_CASE)
    private val MOE_ACTIVE_REGEX = Regex("""-a\d+(?:\.\d+)?b(?![a-z0-9])""", RegexOption.IGNORE_CASE)
    private val MOE_WORD_REGEX = Regex("""(?:^|[^a-z0-9])moe(?:[^a-z0-9]|$)""", RegexOption.IGNORE_CASE)
    private val REPO_AEGON_SUFFIX_REGEX = Regex("""-aegon$""", RegexOption.IGNORE_CASE)
    private val REPO_TIER_SUFFIX_REGEX = Regex("""-(XS|S|M|L)$""", RegexOption.IGNORE_CASE)
    private val FAMILY_GEMMA4_REGEX = Regex("""(?<![a-z0-9])gemma[-_ .]?4(?![a-z0-9])""")
    private val FAMILY_QWEN4_REGEX = Regex("""(?<![a-z0-9])qwen[-_ .]?4(?![a-z0-9])""")
    private val FAMILY_QWEN35_REGEX = Regex("""(?<![a-z0-9])qwen[-_ .]?3[._]5(?![a-z0-9])""")
    private val FAMILY_LFM3_REGEX = Regex("""(?<![a-z0-9])lfm[-_ .]?3(?![a-z0-9])""")
    private val FAMILY_MINICPM5_REGEX = Regex("""(?<![a-z0-9])minicpm[-_ .]?5(?![a-z0-9])""")
    private val FAMILY_GRANITE4_REGEX = Regex("""(?<![a-z0-9])granite[-_ .]?4[._]2(?![a-z0-9])""")
    private val FAMILY_DORY2_REGEX = Regex("""(?<![a-z0-9])dory[-_ .]?2(?![a-z0-9])""")

    fun isAllowedInitialUrl(rawUrl: String): Boolean {
      if (rawUrl.isEmpty()) return false
      if (rawUrl.any { it.isWhitespace() || it.code < 0x20 || it.code == 0x7F }) return false
      val beforeQuery = rawUrl.substringBefore('#').substringBefore('?')
      if (beforeQuery.contains('\\')) return false

      val uri = runCatching { URI(rawUrl) }.getOrNull() ?: return false
      val url = runCatching { URL(rawUrl) }.getOrNull() ?: return false

      if (uri.scheme?.lowercase(Locale.US) != "https" || url.protocol?.lowercase(Locale.US) != "https") {
        return false
      }
      if (uri.rawUserInfo != null || url.userInfo != null) return false
      if (uri.port != -1 || url.port != -1) return false

      val host = DownloadSource.ALLOWED_HOST
      if (
        uri.rawAuthority?.lowercase(Locale.US) != host ||
        url.authority?.lowercase(Locale.US) != host ||
        uri.host?.lowercase(Locale.US) != host ||
        url.host?.lowercase(Locale.US) != host
      ) {
        return false
      }

      if (uri.rawFragment != null) return false
      val rawPath = uri.rawPath ?: return false
      if (!rawPath.startsWith("/") || rawPath.contains("//")) return false
      if (uri.normalize().rawPath != rawPath) return false

      val query = uri.rawQuery
      if (rawPath == "/api/collections") {
        return query == "owner=${DownloadSource.ALLOWED_ORG}"
      }
      if (query != null) return false

      val segments = rawPath.removePrefix("/").split('/')
      if (
        segments.size == 4 &&
        segments[0] == "api" &&
        segments[1] == "collections" &&
        segments[2] == DownloadSource.ALLOWED_ORG
      ) {
        return segments.all(::isSafePathSegment)
      }

      if (
        segments.size == 5 &&
        segments[0] == DownloadSource.ALLOWED_ORG &&
        segments[2] == DownloadSource.RESOLVE_SEGMENT &&
        segments[3] == "main" &&
        segments[4] == "manifest.json"
      ) {
        return DownloadSource.validateRequestUrl(rawUrl) == null && isSafePathSegment(segments[1])
      }

      return false
    }

    internal fun isAllowedCollectionSlug(slug: String): Boolean {
      if (slug.contains('?') || slug.contains('#') || slug.contains('\\')) return false
      val parts = slug.split('/')
      if (parts.size != 2) return false
      if (parts[0] != DownloadSource.ALLOWED_ORG) return false
      return isSafePathSegment(parts[1])
    }

    internal fun isAllowedRepoId(repo: String): Boolean {
      if (!repo.startsWith("${DownloadSource.ALLOWED_ORG}/")) return false
      if (!SAFE_REPO_REGEX.matches(repo)) return false
      val parts = repo.split('/')
      return parts.size == 2 && isSafePathSegment(parts[1])
    }

    internal fun matchTier(slug: String, title: String): ModelTier? {
      val lowerSlug = slug.lowercase(Locale.US)
      val orgPrefix = "${DownloadSource.ALLOWED_ORG.lowercase(Locale.US)}/"
      when {
        lowerSlug.startsWith("${orgPrefix}aegon-xs-") -> return ModelTier.XS
        lowerSlug.startsWith("${orgPrefix}aegon-s-") -> return ModelTier.S
        lowerSlug.startsWith("${orgPrefix}aegon-m-") -> return ModelTier.M
        lowerSlug.startsWith("${orgPrefix}aegon-l-") -> return ModelTier.L
      }
      val titleMatch = TITLE_TIER_REGEX.find(title.trim()) ?: return null
      return ModelTier.fromCode(titleMatch.groupValues[1])
    }

    internal fun detectKnownFamily(vararg candidates: String?): ChatTemplateFamily? {
      for (candidate in candidates) {
        val lower = candidate?.trim()?.lowercase(Locale.US).orEmpty()
        if (lower.isEmpty()) continue
        when {
          FAMILY_GEMMA4_REGEX.containsMatchIn(lower) -> return ChatTemplateFamily.GEMMA4
          FAMILY_QWEN4_REGEX.containsMatchIn(lower) -> return ChatTemplateFamily.QWEN4
          FAMILY_QWEN35_REGEX.containsMatchIn(lower) -> return ChatTemplateFamily.QWEN35
          FAMILY_LFM3_REGEX.containsMatchIn(lower) -> return ChatTemplateFamily.LFM3
          FAMILY_MINICPM5_REGEX.containsMatchIn(lower) -> return ChatTemplateFamily.MINICPM5
          FAMILY_GRANITE4_REGEX.containsMatchIn(lower) -> return ChatTemplateFamily.GRANITE4
          FAMILY_DORY2_REGEX.containsMatchIn(lower) -> return ChatTemplateFamily.DORY2
        }
      }
      return null
    }

    internal fun deriveDisplayName(repo: String): String {
      val slug = repo.substringAfter('/')
      val withoutAegon = slug.replace(REPO_AEGON_SUFFIX_REGEX, "")
      val withoutTier = withoutAegon.replace(REPO_TIER_SUFFIX_REGEX, "")
      return withoutTier.ifBlank { slug }
    }

    internal fun derivePresetId(repo: String): String {
      val slug = repo.substringAfter('/')
      val withoutAegon = slug.replace(REPO_AEGON_SUFFIX_REGEX, "")
      return withoutAegon.lowercase(Locale.US).ifBlank { slug.lowercase(Locale.US) }
    }

    internal fun defaultMinRamGb(tier: ModelTier): Int = when (tier) {
      ModelTier.XS -> 6
      ModelTier.S -> 8
      ModelTier.M -> 12
      ModelTier.L -> 16
    }

    private fun looksLikeMoE(text: String): Boolean =
      MOE_ACTIVE_REGEX.containsMatchIn(text) || MOE_WORD_REGEX.containsMatchIn(text)

    internal fun isSafePlainModelFileName(name: String): Boolean {
      if (name.isEmpty() || name == "." || name == "..") return false
      if (name.contains('/') || name.contains('\\') || name.contains('?') || name.contains('#')) return false
      if (name.any { it.code < 0x20 || it.code == 0x7F }) return false
      return name.lowercase(Locale.US).endsWith(ModelFormat.AEGON.extension)
    }

    private fun isSafeRelativePath(path: String): Boolean {
      if (path.isEmpty() || path.startsWith("/") || path.endsWith("/")) return false
      if (path.contains('\\') || path.contains('?') || path.contains('#') || path.contains("//")) return false
      if (path.any { it.code < 0x20 || it.code == 0x7F }) return false
      val segments = path.split('/')
      return segments.all(::isSafePathSegment)
    }

    internal fun isSafePathSegment(rawSegment: String): Boolean {
      if (rawSegment.isEmpty() || rawSegment == "." || rawSegment == "..") return false
      if (rawSegment.contains('\\') || rawSegment.contains('/')) return false
      val decoded = decodePercentStrict(rawSegment) ?: return false
      if (decoded.isEmpty() || decoded == "." || decoded == "..") return false
      if (decoded.contains('/') || decoded.contains('\\')) return false
      if (decoded.any { it.code < 0x20 || it.code == 0x7F }) return false
      return true
    }

    private fun decodePercentStrict(segment: String): String? {
      if (!segment.contains('%')) return segment
      val bytes = ByteArrayOutputStream(segment.length)
      var i = 0
      while (i < segment.length) {
        val ch = segment[i]
        if (ch == '%') {
          if (i + 2 >= segment.length) return null
          val hi = hexDigit(segment[i + 1]) ?: return null
          val lo = hexDigit(segment[i + 2]) ?: return null
          bytes.write((hi shl 4) or lo)
          i += 3
        } else {
          bytes.write(ch.toString().toByteArray(Charsets.UTF_8))
          i += 1
        }
      }
      return bytes.toString(Charsets.UTF_8.name())
    }

    private fun hexDigit(c: Char): Int? = when (c) {
      in '0'..'9' -> c - '0'
      in 'a'..'f' -> c - 'a' + 10
      in 'A'..'F' -> c - 'A' + 10
      else -> null
    }

    private fun isOfflineError(error: IOException): Boolean = when (error) {
      is UnknownHostException,
      is ConnectException,
      is NoRouteToHostException,
      -> true
      is SocketException -> {
        val msg = error.message.orEmpty().lowercase(Locale.US)
        msg.contains("unreachable") ||
          msg.contains("network is down") ||
          msg.contains("enetunreach") ||
          msg.contains("ehostunreach") ||
          msg.contains("enetdown")
      }
      else -> false
    }
  }
}

private fun MiniJsonValue.Obj.stringOrNull(key: String): String? =
  (entries[key] as? MiniJsonValue.Str)?.value

private fun MiniJsonValue.Obj.booleanOrNull(key: String): Boolean? =
  (entries[key] as? MiniJsonValue.Bool)?.value

private fun MiniJsonValue.Obj.longOrNull(key: String): Long? =
  (entries[key] as? MiniJsonValue.Num)?.toExactLongOrNull()
