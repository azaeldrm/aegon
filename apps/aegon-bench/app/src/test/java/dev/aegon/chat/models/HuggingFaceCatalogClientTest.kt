package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.ConnectException
import java.net.NoRouteToHostException
import java.net.SocketException
import java.net.SocketTimeoutException
import java.net.UnknownHostException

class HuggingFaceCatalogClientTest {

  private class FakeCatalogHttpClient(
    private val handler: (String) -> CatalogHttpResponse,
  ) : CatalogHttpClient {
    val requestedUrls = ArrayList<String>()

    override fun getText(url: String): CatalogHttpResponse {
      requestedUrls.add(url)
      return handler(url)
    }
  }

  private fun sha(ch: Char): String = ch.toString().repeat(64)

  private fun collectionsPayload(
    xsSlug: String? = null,
    sSlug: String = S_SLUG,
    mSlug: String = M_SLUG,
    lSlug: String = L_SLUG,
    extra: String = "",
  ): String = buildString {
    append('[')
    if (xsSlug != null) {
      append("""{"slug":"$xsSlug","title":"Aegon XS — 6 GB Phones","items":[{"type":"model","id":"AegonInfer/LFM3-1.7B-XS-aegon"}]},""")
    }
    append("""{"slug":"$sSlug","title":"Aegon S — 8 GB Phones","items":[{"type":"model","id":"AegonInfer/Granite-4.2-3B-S-aegon"}]},""")
    append("""{"slug":"$mSlug","title":"Aegon M — 12 GB Phones","items":[{"type":"model","id":"AegonInfer/Gemma-4-E2B-M-aegon"}]},""")
    append("""{"slug":"$lSlug","title":"Aegon L — 16 GB+ Flagships","items":[{"type":"model","id":"AegonInfer/Gemma-4-E4B-L-aegon"}]}""")
    if (extra.isNotEmpty()) {
      append(',')
      append(extra)
    }
    append(']')
  }

  private fun collectionItemsPayload(
    slug: String,
    repos: List<String>,
    reversePositions: Boolean = false,
  ): String {
    val items = repos.mapIndexed { index, repo ->
      val position = if (reversePositions) repos.size - index else index
      """{"type":"model","id":"$repo","position":$position}"""
    }.joinToString(",")
    return """{"slug":"$slug","items":[$items]}"""
  }

  private fun defaultTierRoutes(includeXs: Boolean = true): MutableMap<String, CatalogHttpResponse> = buildMap {
    put(
      HuggingFaceCatalogClient.COLLECTIONS_URL,
      CatalogHttpResponse(200, collectionsPayload(xsSlug = if (includeXs) XS_SLUG else null)),
    )
    if (includeXs) {
      put(
        "https://huggingface.co/api/collections/$XS_SLUG",
        CatalogHttpResponse(200, collectionItemsPayload(XS_SLUG, XS_REPOS)),
      )
    }
    put(
      "https://huggingface.co/api/collections/$S_SLUG",
      CatalogHttpResponse(200, collectionItemsPayload(S_SLUG, S_REPOS)),
    )
    put(
      "https://huggingface.co/api/collections/$M_SLUG",
      CatalogHttpResponse(200, collectionItemsPayload(M_SLUG, M_REPOS)),
    )
    put(
      "https://huggingface.co/api/collections/$L_SLUG",
      CatalogHttpResponse(200, collectionItemsPayload(L_SLUG, L_REPOS)),
    )
  }.toMutableMap()

  private fun newModelManifest(
    fileName: String,
    profile: String = "q4",
    bytes: Long = 3_100_000_000L,
    vision: Boolean = false,
    backends: List<String> = listOf("hexagon", "vulkan"),
    familyField: String? = null,
    tierField: String? = null,
    supportsLoops: Boolean? = null,
    isMoe: Boolean? = null,
    minRamGb: Int? = null,
    activeRamBytes: Long? = null,
    upstreamRepo: String? = null,
    drafterKind: String? = null,
    drafterConfigPath: String = "drafter/config.json",
    drafterWeightsPath: String = "drafter/model.safetensors",
  ): String = buildString {
    append('{')
    if (familyField != null) append(""""family":"$familyField",""")
    if (tierField != null) append(""""tier":"$tierField",""")
    append(""""vision":$vision,""")
    if (supportsLoops != null) append(""""supports_loops":$supportsLoops,""")
    if (isMoe != null) append(""""is_moe":$isMoe,""")
    if (minRamGb != null) append(""""min_ram_gb":$minRamGb,""")
    if (activeRamBytes != null) append(""""active_ram_bytes":$activeRamBytes,""")
    if (upstreamRepo != null) append(""""upstream":{"repo":"$upstreamRepo"},""")
    append(""""backends":[${backends.joinToString(",") { "\"$it\"" }}],""")
    if (drafterKind != null) {
      append(""""drafter":{"kind":"$drafterKind","config":"$drafterConfigPath","weights":"$drafterWeightsPath"},""")
    }
    append(""""files":[""")
    append("""{"path":"$fileName","kind":"model","profile":"$profile","bytes":$bytes,"sha256":"${sha('a')}"}""")
    if (drafterKind != null) {
      append(""",{"path":"$drafterConfigPath","kind":"drafter_config","bytes":1024,"sha256":"${sha('b')}"}""")
      append(""",{"path":"$drafterWeightsPath","kind":"drafter_weights","bytes":2048000,"sha256":"${sha('c')}"}""")
    }
    append("]}")
  }

  @Test
  fun fetchesFullCollectionsBeyondFourItemTruncation() {
    val routes = defaultTierRoutes()
    val http = FakeCatalogHttpClient { url ->
      routes[url] ?: CatalogHttpResponse(404, "missing")
    }
    val client = HuggingFaceCatalogClient(http)

    val result = client.fetchLiveCatalog(builtIn = ModelCatalog.presets)
    assertTrue(result is CatalogFetchResult.Success)
    val models = (result as CatalogFetchResult.Success).models

    assertEquals(19, models.size)
    assertEquals(6, models.count { it.tier == ModelTier.XS })
    assertEquals(3, models.count { it.tier == ModelTier.S })
    assertEquals(6, models.count { it.tier == ModelTier.M })
    assertEquals(4, models.count { it.tier == ModelTier.L })
    assertTrue(http.requestedUrls.contains("https://huggingface.co/api/collections/$XS_SLUG"))
    assertTrue(http.requestedUrls.contains("https://huggingface.co/api/collections/$S_SLUG"))
    assertTrue(http.requestedUrls.contains("https://huggingface.co/api/collections/$M_SLUG"))
    assertTrue(http.requestedUrls.contains("https://huggingface.co/api/collections/$L_SLUG"))
    assertEquals(5, http.requestedUrls.size)
  }

  @Test
  fun ignoresUnrelatedCollectionsAndNonModelItemsAndBadRepos() {
    val badSlug = "AegonInfer/aegon-s-evil/../traversal"
    val unrelatedSlug = "AegonInfer/experiments-2026"
    val collections = collectionsPayload(
      extra = """{"slug":"$unrelatedSlug","title":"Experiments"},{"slug":"$badSlug","title":"Aegon S Bad"},{"slug":"OtherOrg/aegon-s-other","title":"Aegon S Other"}""",
    )
    val sBody = """{"slug":"$S_SLUG","items":[
      {"type":"dataset","id":"AegonInfer/SomeDataset","position":0},
      {"type":"model","id":"OtherOrg/Gemma-4-E2B-S-aegon","position":1},
      {"type":"model","id":"AegonInfer/../escape","position":2},
      {"type":"model","id":"AegonInfer/Granite-4.2-3B-S-aegon","position":3},
      {"type":"model","id":"AegonInfer/Granite-4.2-3B-S-aegon","position":4}
    ]}"""
    val http = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collections)
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(200, sBody)
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(200, collectionItemsPayload(M_SLUG, emptyList()))
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(200, collectionItemsPayload(L_SLUG, emptyList()))
        else -> error("Unexpected URL: $url")
      }
    }

    val result = HuggingFaceCatalogClient(http).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(listOf("AegonInfer/Granite-4.2-3B-S-aegon"), result.models.map { it.repo })
    assertFalse(http.requestedUrls.any { it.contains("experiments") })
    assertFalse(http.requestedUrls.any { it.contains("traversal") })
    assertFalse(http.requestedUrls.any { it.contains("OtherOrg") })
  }

  @Test
  fun addsBrandNewModelsWithAndWithoutManifestTierDrafterLoopsGpuOnlyAndMoe() {
    val newWithoutTier = "AegonInfer/Gemma-4-E9B-M-aegon"
    val newWithTierIgnored = "AegonInfer/Qwen4-99B-A5B-L-aegon"
    val newLoopsGpu = "AegonInfer/Nemotron-Dory2.0-8B-M-aegon"
    val http = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(S_SLUG, listOf("AegonInfer/Granite-4.2-3B-S-aegon")),
        )
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(M_SLUG, listOf(newWithoutTier, newLoopsGpu)),
        )
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(L_SLUG, listOf(newWithTierIgnored)),
        )
        "https://huggingface.co/$newWithoutTier/resolve/main/manifest.json" -> CatalogHttpResponse(
          200,
          newModelManifest(
            fileName = "Gemma-4-E9B-M.aegon",
            profile = "q4",
            bytes = 5_100_000_000L,
            vision = true,
            backends = listOf("hexagon", "vulkan"),
            tierField = null,
            drafterKind = "gemma_assistant",
          ),
        )
        "https://huggingface.co/$newLoopsGpu/resolve/main/manifest.json" -> CatalogHttpResponse(
          200,
          newModelManifest(
            fileName = "Nemotron-Dory2.0-8B-M.aegon",
            profile = "fitq",
            bytes = 4_200_000_000L,
            backends = listOf("vulkan"),
            supportsLoops = true,
          ),
        )
        "https://huggingface.co/$newWithTierIgnored/resolve/main/manifest.json" -> CatalogHttpResponse(
          200,
          newModelManifest(
            fileName = "Qwen4-99B-A5B-L.aegon",
            profile = "fitq",
            bytes = 25_000_000_000L,
            backends = listOf("hexagon", "vulkan"),
            tierField = "S",
            activeRamBytes = 7_500_000_000L,
          ),
        )
        else -> error("Unexpected URL: $url")
      }
    }

    val result = HuggingFaceCatalogClient(http).fetchLiveCatalog() as CatalogFetchResult.Success
    val byRepo = result.models.associateBy { it.repo }
    assertEquals(4, result.models.size)

    val gemma = byRepo.getValue(newWithoutTier)
    assertEquals(ModelTier.M, gemma.tier)
    assertEquals("gemma-4-e9b-m", gemma.id)
    assertEquals("Gemma-4-E9B", gemma.displayName)
    assertEquals(ChatTemplateFamily.GEMMA4, gemma.family)
    assertTrue(gemma.isSupportedFamily)
    assertTrue(gemma.hasEmbeddedVision)
    assertFalse(gemma.vulkanOnly)
    assertNotNull(gemma.drafter)
    assertEquals(DrafterFormat.GEMMA_ASSISTANT, gemma.drafter!!.format)
    assertEquals("https://huggingface.co/$newWithoutTier/resolve/main/drafter/config.json", gemma.drafter.configUrl)
    assertEquals("https://huggingface.co/$newWithoutTier/resolve/main/drafter/model.safetensors", gemma.drafter.weightsUrl)

    val dory = byRepo.getValue(newLoopsGpu)
    assertEquals(ModelTier.M, dory.tier)
    assertEquals(ChatTemplateFamily.DORY2, dory.family)
    assertTrue(dory.vulkanOnly)
    assertTrue(dory.supportsLoops)
    assertEquals("fitq", dory.quant)
    assertNull(dory.drafter)

    val qwenMoe = byRepo.getValue(newWithTierIgnored)
    assertEquals(ModelTier.L, qwenMoe.tier)
    assertEquals(ChatTemplateFamily.QWEN4, qwenMoe.family)
    assertTrue(qwenMoe.isMoE)
    assertEquals(7_500_000_000L, qwenMoe.activeRamBytes)
    assertEquals(16, qwenMoe.minRamGb)
  }

  @Test
  fun reflectsTierMovesAndRemovalsFromLiveCollections() {
    val movedRepo = ModelCatalog.LFM3_1_7B.repo
    val keptRepo = ModelCatalog.GRANITE_42_8B.repo
    val http = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(S_SLUG, emptyList()),
        )
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(M_SLUG, listOf(movedRepo)),
        )
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(L_SLUG, listOf(keptRepo)),
        )
        else -> error("Unexpected URL: $url")
      }
    }

    val result = HuggingFaceCatalogClient(http).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(2, result.models.size)

    val moved = result.models.first { it.repo == movedRepo }
    assertEquals(ModelTier.M, moved.tier)
    assertEquals(ModelCatalog.LFM3_1_7B.displayName, moved.displayName)
    assertEquals(ModelCatalog.LFM3_1_7B.kvBytesPerToken, moved.kvBytesPerToken)
    assertEquals(ModelCatalog.LFM3_1_7B.drafter, moved.drafter)
    assertNull(result.models.firstOrNull { it.repo == ModelCatalog.MINICPM5_2B.repo })
  }

  @Test
  fun marksUnknownFamilyAsUnsupported() {
    val unknownRepo = "AegonInfer/Llama-3.2-3B-S-aegon"
    val http = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(S_SLUG, listOf(unknownRepo)),
        )
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(M_SLUG, emptyList()),
        )
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(L_SLUG, emptyList()),
        )
        "https://huggingface.co/$unknownRepo/resolve/main/manifest.json" -> CatalogHttpResponse(
          200,
          newModelManifest(
            fileName = "Llama-3.2-3B-S.aegon",
            upstreamRepo = "meta-llama/Llama-3.2-3B-Instruct",
          ),
        )
        else -> error("Unexpected URL: $url")
      }
    }

    val result = HuggingFaceCatalogClient(http).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(1, result.models.size)
    val model = result.models.single()
    assertFalse(model.isSupportedFamily)
    assertEquals(ChatTemplateFamily.CHATML, model.family)
  }

  @Test
  fun skipsBrokenManifestWithoutFailingRestOfCatalog() {
    val brokenRepo = "AegonInfer/Broken-3B-S-aegon"
    val badDrafterRepo = "AegonInfer/Gemma-4-E9B-S-aegon"
    val http = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(S_SLUG, listOf(brokenRepo, badDrafterRepo, ModelCatalog.LFM3_1_7B.repo)),
        )
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(M_SLUG, emptyList()),
        )
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(L_SLUG, emptyList()),
        )
        "https://huggingface.co/$brokenRepo/resolve/main/manifest.json" -> CatalogHttpResponse(200, "{not valid json")
        "https://huggingface.co/$badDrafterRepo/resolve/main/manifest.json" -> CatalogHttpResponse(
          200,
          newModelManifest(
            fileName = "Gemma-4-E9B-S.aegon",
            drafterKind = "future_unknown_drafter",
          ),
        )
        else -> error("Unexpected URL: $url")
      }
    }

    val result = HuggingFaceCatalogClient(http).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(2, result.models.size)
    val gemma = result.models.first { it.repo == badDrafterRepo }
    assertNull(gemma.drafter)
  }

  @Test
  fun handlesOfflineTimeoutHttpErrorMalformedJsonAndOversizedPayload() {
    val offlineClient = HuggingFaceCatalogClient(
      FakeCatalogHttpClient { throw UnknownHostException("huggingface.co") },
    )
    assertEquals(
      CatalogFetchErrorKind.OFFLINE,
      (offlineClient.fetchLiveCatalog() as CatalogFetchResult.Failure).kind,
    )

    val connectClient = HuggingFaceCatalogClient(
      FakeCatalogHttpClient { throw ConnectException("refused") },
    )
    assertEquals(
      CatalogFetchErrorKind.OFFLINE,
      (connectClient.fetchLiveCatalog() as CatalogFetchResult.Failure).kind,
    )

    val noRouteClient = HuggingFaceCatalogClient(
      FakeCatalogHttpClient { throw NoRouteToHostException("no route") },
    )
    assertEquals(
      CatalogFetchErrorKind.OFFLINE,
      (noRouteClient.fetchLiveCatalog() as CatalogFetchResult.Failure).kind,
    )

    val socketOfflineClient = HuggingFaceCatalogClient(
      FakeCatalogHttpClient { throw SocketException("Network is unreachable") },
    )
    assertEquals(
      CatalogFetchErrorKind.OFFLINE,
      (socketOfflineClient.fetchLiveCatalog() as CatalogFetchResult.Failure).kind,
    )

    val timeoutClient = HuggingFaceCatalogClient(
      FakeCatalogHttpClient { throw SocketTimeoutException("timed out") },
    )
    assertEquals(
      CatalogFetchErrorKind.UNAVAILABLE,
      (timeoutClient.fetchLiveCatalog() as CatalogFetchResult.Failure).kind,
    )

    val http500Client = HuggingFaceCatalogClient(
      FakeCatalogHttpClient { CatalogHttpResponse(500, "internal error") },
    )
    assertEquals(
      CatalogFetchErrorKind.UNAVAILABLE,
      (http500Client.fetchLiveCatalog() as CatalogFetchResult.Failure).kind,
    )

    val malformedClient = HuggingFaceCatalogClient(
      FakeCatalogHttpClient { CatalogHttpResponse(200, "not-json") },
    )
    assertEquals(
      CatalogFetchErrorKind.UNAVAILABLE,
      (malformedClient.fetchLiveCatalog() as CatalogFetchResult.Failure).kind,
    )

    val oversizedBody = "a".repeat(HuggingFaceCatalogClient.MAX_RESPONSE_BYTES + 1)
    val oversizedClient = HuggingFaceCatalogClient(
      FakeCatalogHttpClient { CatalogHttpResponse(200, oversizedBody) },
    )
    assertEquals(
      CatalogFetchErrorKind.UNAVAILABLE,
      (oversizedClient.fetchLiveCatalog() as CatalogFetchResult.Failure).kind,
    )
  }

  @Test
  fun rejectsDisallowedUrlsAndBlockedRedirects() {
    assertTrue(HuggingFaceCatalogClient.isAllowedInitialUrl(HuggingFaceCatalogClient.COLLECTIONS_URL))
    assertTrue(HuggingFaceCatalogClient.isAllowedInitialUrl("https://huggingface.co/api/collections/$S_SLUG"))
    assertTrue(HuggingFaceCatalogClient.isAllowedInitialUrl("https://huggingface.co/AegonInfer/Foo-7B-S-aegon/resolve/main/manifest.json"))

    assertFalse(HuggingFaceCatalogClient.isAllowedInitialUrl("http://huggingface.co/api/collections?owner=AegonInfer"))
    assertFalse(HuggingFaceCatalogClient.isAllowedInitialUrl("https://evil.example.com/api/collections?owner=AegonInfer"))
    assertFalse(HuggingFaceCatalogClient.isAllowedInitialUrl("https://user:pass@huggingface.co/api/collections?owner=AegonInfer"))
    assertFalse(HuggingFaceCatalogClient.isAllowedInitialUrl("https://huggingface.co:443/api/collections?owner=AegonInfer"))
    assertFalse(HuggingFaceCatalogClient.isAllowedInitialUrl("https://huggingface.co/api/collections?owner=OtherOrg"))
    assertFalse(HuggingFaceCatalogClient.isAllowedInitialUrl("https://huggingface.co/api/collections/AegonInfer/../secret"))
    assertFalse(HuggingFaceCatalogClient.isAllowedInitialUrl("https://huggingface.co/AegonInfer/Foo/resolve/main/weights.bin"))
    assertFalse(HuggingFaceCatalogClient.isAllowedInitialUrl("https://huggingface.co/OtherOrg/Foo/resolve/main/manifest.json"))

    val evilRedirectHttp = FakeCatalogHttpClient { url ->
      if (url == HuggingFaceCatalogClient.COLLECTIONS_URL) {
        CatalogHttpResponse(302, "", location = "https://evil.example.com/collections")
      } else {
        error("Should never follow blocked redirect: $url")
      }
    }
    val evilResult = HuggingFaceCatalogClient(evilRedirectHttp).fetchLiveCatalog() as CatalogFetchResult.Failure
    assertEquals(CatalogFetchErrorKind.UNAVAILABLE, evilResult.kind)
    assertEquals(1, evilRedirectHttp.requestedUrls.size)

    val httpDowngradeRedirect = FakeCatalogHttpClient { url ->
      if (url == HuggingFaceCatalogClient.COLLECTIONS_URL) {
        CatalogHttpResponse(301, "", location = "http://huggingface.co/api/collections?owner=AegonInfer")
      } else {
        error("Should never follow HTTP downgrade redirect: $url")
      }
    }
    val downgradeResult = HuggingFaceCatalogClient(httpDowngradeRedirect).fetchLiveCatalog() as CatalogFetchResult.Failure
    assertEquals(CatalogFetchErrorKind.UNAVAILABLE, downgradeResult.kind)
    assertEquals(1, httpDowngradeRedirect.requestedUrls.size)

    val validRedirectHttp = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(
          302,
          "",
          location = "https://huggingface.co/api/collections?owner=AegonInfer&redirected=1",
        )
        "https://huggingface.co/api/collections?owner=AegonInfer&redirected=1" -> CatalogHttpResponse(
          200,
          collectionsPayload(),
        )
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(S_SLUG, listOf(ModelCatalog.LFM3_1_7B.repo)),
        )
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(M_SLUG, emptyList()),
        )
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(L_SLUG, emptyList()),
        )
        else -> error("Unexpected URL: $url")
      }
    }
    val validResult = HuggingFaceCatalogClient(validRedirectHttp).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(1, validResult.models.size)
  }

  @Test
  fun failsInsteadOfWipingCatalogWhenAllCollectionsFailOrEmpty() {
    val httpAllFail = FakeCatalogHttpClient { url ->
      if (url == HuggingFaceCatalogClient.COLLECTIONS_URL) {
        CatalogHttpResponse(200, collectionsPayload())
      } else {
        throw UnknownHostException("offline")
      }
    }
    val offlineResult = HuggingFaceCatalogClient(httpAllFail).fetchLiveCatalog() as CatalogFetchResult.Failure
    assertEquals(CatalogFetchErrorKind.OFFLINE, offlineResult.kind)

    val httpAllEmpty = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(200, collectionItemsPayload(S_SLUG, emptyList()))
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(200, collectionItemsPayload(M_SLUG, emptyList()))
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(200, collectionItemsPayload(L_SLUG, emptyList()))
        else -> error("Unexpected URL: $url")
      }
    }
    val emptyResult = HuggingFaceCatalogClient(httpAllEmpty).fetchLiveCatalog() as CatalogFetchResult.Failure
    assertEquals(CatalogFetchErrorKind.UNAVAILABLE, emptyResult.kind)
  }

  @Test
  fun failsWholeRefreshOnPartialCollectionFailure() {
    val http = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(200, collectionItemsPayload(S_SLUG, S_REPOS))
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(503, "service unavailable")
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(200, collectionItemsPayload(L_SLUG, L_REPOS))
        else -> error("Unexpected URL: $url")
      }
    }
    val result = HuggingFaceCatalogClient(http).fetchLiveCatalog() as CatalogFetchResult.Failure
    assertEquals(CatalogFetchErrorKind.UNAVAILABLE, result.kind)
  }

  @Test
  fun retainsPreviouslyCachedRemotePresetOnTransientManifestFailure() {
    val remoteRepo = "AegonInfer/Gemma-4-E9B-M-aegon"
    val previousPreset = ModelPreset(
      id = "gemma-4-e9b-m",
      displayName = "Gemma-4-E9B",
      family = ChatTemplateFamily.GEMMA4,
      quant = "q4",
      fileName = "Gemma-4-E9B-M.aegon",
      url = "https://huggingface.co/$remoteRepo/resolve/main/Gemma-4-E9B-M.aegon",
      sizeBytes = 5_100_000_000L,
      sha256 = sha('a'),
      tier = ModelTier.M,
      minRamGb = 12,
      repo = remoteRepo,
    )
    val http = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(S_SLUG, listOf(ModelCatalog.LFM3_1_7B.repo)),
        )
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(200, collectionItemsPayload(M_SLUG, emptyList()))
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(L_SLUG, listOf(remoteRepo)),
        )
        "https://huggingface.co/$remoteRepo/resolve/main/manifest.json" -> CatalogHttpResponse(503, "temporary error")
        else -> error("Unexpected URL: $url")
      }
    }
    val result = HuggingFaceCatalogClient(http).fetchLiveCatalog(
      builtIn = ModelCatalog.presets,
      previousCatalog = listOf(previousPreset),
    ) as CatalogFetchResult.Success
    val retained = result.models.first { it.repo == remoteRepo }
    assertEquals(ModelTier.L, retained.tier)
    assertEquals(previousPreset.fileName, retained.fileName)
  }

  @Test
  fun treatsCollectionObjectWithOmittedItemsAsEmptyTier() {
    val http = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(S_SLUG, listOf(ModelCatalog.LFM3_1_7B.repo)),
        )
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(200, """{"slug":"$M_SLUG"}""")
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(200, """{"slug":"$L_SLUG","items":null}""")
        else -> error("Unexpected URL: $url")
      }
    }
    val result = HuggingFaceCatalogClient(http).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(listOf(ModelCatalog.LFM3_1_7B.repo), result.models.map { it.repo })
  }

  @Test
  fun rejectsUnsupportedFamilyVersionsAndUnknownExplicitManifestFamily() {
    val qwen25 = "AegonInfer/Qwen2.5-7B-M-aegon"
    val gemma3 = "AegonInfer/Gemma-3-4B-S-aegon"
    val explicitUnknown = "AegonInfer/Qwen4-8B-M-aegon"
    val http = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(S_SLUG, listOf(gemma3)),
        )
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(M_SLUG, listOf(qwen25, explicitUnknown)),
        )
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(200, collectionItemsPayload(L_SLUG, emptyList()))
        "https://huggingface.co/$qwen25/resolve/main/manifest.json" -> CatalogHttpResponse(
          200,
          newModelManifest(fileName = "Qwen2.5-7B-M.aegon"),
        )
        "https://huggingface.co/$gemma3/resolve/main/manifest.json" -> CatalogHttpResponse(
          200,
          newModelManifest(fileName = "Gemma-3-4B-S.aegon"),
        )
        "https://huggingface.co/$explicitUnknown/resolve/main/manifest.json" -> CatalogHttpResponse(
          200,
          newModelManifest(fileName = "Qwen4-8B-M.aegon", familyField = "qwen2"),
        )
        else -> error("Unexpected URL: $url")
      }
    }

    val result = HuggingFaceCatalogClient(http).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(3, result.models.size)
    for (model in result.models) {
      assertFalse("Expected unsupported family for ${model.repo}", model.isSupportedFamily)
      assertEquals(ChatTemplateFamily.CHATML, model.family)
    }
  }

  @Test
  fun matchesXsBySlugAndTitleWithoutConfusingS() {
    assertEquals(ModelTier.XS, HuggingFaceCatalogClient.matchTier("AegonInfer/aegon-xs-6gb-phones-0001", "Other"))
    assertEquals(ModelTier.XS, HuggingFaceCatalogClient.matchTier("AegonInfer/custom-0001", "Aegon XS — 6 GB Phones"))
    assertEquals(ModelTier.XS, HuggingFaceCatalogClient.matchTier("AegonInfer/custom-0001", "Aegon XS"))
    assertEquals(ModelTier.S, HuggingFaceCatalogClient.matchTier("AegonInfer/aegon-s-8gb-phones-0002", "Other"))
    assertEquals(ModelTier.S, HuggingFaceCatalogClient.matchTier("AegonInfer/custom-0002", "Aegon S — 8 GB Phones"))
    assertEquals(ModelTier.M, HuggingFaceCatalogClient.matchTier("AegonInfer/aegon-m-12gb-phones-0003", "Other"))
    assertEquals(ModelTier.L, HuggingFaceCatalogClient.matchTier("AegonInfer/aegon-l-16gb-phones-0004", "Other"))
    assertNull(HuggingFaceCatalogClient.matchTier("AegonInfer/aegon-xsmall-0005", "Aegon XSmall"))
  }

  @Test
  fun fetchesFourTierCollectionsWithXsBeforeSMLAndHandlesMissingXs() {
    val xsSlug = "AegonInfer/aegon-xs-6gb-phones-0000"
    val xsRepo = "AegonInfer/Gemma-4-E1B-XS-aegon"
    val fourCollections = """[
      {"slug":"$L_SLUG","title":"Aegon L — 16 GB+ Flagships"},
      {"slug":"$M_SLUG","title":"Aegon M — 12 GB Phones"},
      {"slug":"$S_SLUG","title":"Aegon S — 8 GB Phones"},
      {"slug":"$xsSlug","title":"Aegon XS — 6 GB Phones"}
    ]"""
    val httpFour = FakeCatalogHttpClient { url ->
      when (url) {
        HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, fourCollections)
        "https://huggingface.co/api/collections/$xsSlug" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(xsSlug, listOf(xsRepo)),
        )
        "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(S_SLUG, listOf(ModelCatalog.GRANITE_42_3B.repo)),
        )
        "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(M_SLUG, listOf(ModelCatalog.GEMMA_4_E2B.repo)),
        )
        "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(
          200,
          collectionItemsPayload(L_SLUG, listOf(ModelCatalog.GRANITE_42_8B.repo)),
        )
        "https://huggingface.co/$xsRepo/resolve/main/manifest.json" -> CatalogHttpResponse(
          200,
          newModelManifest(fileName = "Gemma-4-E1B-XS.aegon", profile = "fitq", bytes = 1_500_000_000L),
        )
        else -> error("Unexpected URL: $url")
      }
    }

    val resultFour = HuggingFaceCatalogClient(httpFour).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(
      listOf(ModelTier.XS, ModelTier.S, ModelTier.M, ModelTier.L),
      resultFour.models.map { it.tier },
    )
    assertEquals("Gemma-4-E1B", resultFour.models.first().displayName)
    assertEquals(6, resultFour.models.first().minRamGb)

    val httpNoXs = FakeCatalogHttpClient { url ->
      defaultTierRoutes(includeXs = false)[url] ?: CatalogHttpResponse(404, "missing")
    }
    val resultNoXs = HuggingFaceCatalogClient(httpNoXs).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(13, resultNoXs.models.size)
    assertEquals(0, resultNoXs.models.count { it.tier == ModelTier.XS })
    assertEquals(3, resultNoXs.models.count { it.tier == ModelTier.S })
    assertEquals(6, resultNoXs.models.count { it.tier == ModelTier.M })
    assertEquals(4, resultNoXs.models.count { it.tier == ModelTier.L })

    val routesWith404Xs = defaultTierRoutes(includeXs = false).toMutableMap()
    routesWith404Xs[HuggingFaceCatalogClient.COLLECTIONS_URL] = CatalogHttpResponse(
      200,
      """[
        {"slug":"$xsSlug","title":"Aegon XS — 6 GB Phones"},
        {"slug":"$S_SLUG","title":"Aegon S — 8 GB Phones"},
        {"slug":"$M_SLUG","title":"Aegon M — 12 GB Phones"},
        {"slug":"$L_SLUG","title":"Aegon L — 16 GB+ Flagships"}
      ]""",
    )
    val httpXs404 = FakeCatalogHttpClient { url ->
      routesWith404Xs[url] ?: CatalogHttpResponse(404, "missing")
    }
    val resultXs404 = HuggingFaceCatalogClient(httpXs404).fetchLiveCatalog() as CatalogFetchResult.Success
    assertEquals(13, resultXs404.models.size)
    assertEquals(0, resultXs404.models.count { it.tier == ModelTier.XS })
  }

  @Test
  fun defaultMinRamGbAndDeriveDisplayNameHandleAllFourTiers() {
    assertEquals(6, HuggingFaceCatalogClient.defaultMinRamGb(ModelTier.XS))
    assertEquals(8, HuggingFaceCatalogClient.defaultMinRamGb(ModelTier.S))
    assertEquals(12, HuggingFaceCatalogClient.defaultMinRamGb(ModelTier.M))
    assertEquals(16, HuggingFaceCatalogClient.defaultMinRamGb(ModelTier.L))
    assertEquals("Gemma-4-E2B", HuggingFaceCatalogClient.deriveDisplayName("AegonInfer/Gemma-4-E2B-XS-aegon"))
    assertEquals("Qwen3.5-4B", HuggingFaceCatalogClient.deriveDisplayName("AegonInfer/Qwen3.5-4B-xs-aegon"))
    assertEquals("Granite-4.2-3B", HuggingFaceCatalogClient.deriveDisplayName("AegonInfer/Granite-4.2-3B-S-aegon"))
  }

  @Test
  fun parseManifestPresetParsesSafeFormerFileNamesAndFiltersUnsafeEntries() {
    val repo = "AegonInfer/Qwen3.5-4B-XS-aegon"
    val manifest = """{
      "vision":false,
      "backends":["hexagon","vulkan"],
      "former_file_names":[
        " Qwen3.5-4B-S.aegon ",
        "Qwen3.5-4B-S.aegon",
        "../evil.aegon",
        "sub/path.aegon",
        "not-a-model.gguf",
        "Qwen3.5-4B-old.aegon",
        123,
        null
      ],
      "files":[
        {"path":"Qwen3.5-4B-XS.aegon","kind":"model","profile":"fitq","bytes":2170000000,"sha256":"${sha('d')}"}
      ]
    }"""
    val parsed = HuggingFaceCatalogClient().parseManifestPreset(repo, ModelTier.XS, manifest)
    assertNotNull(parsed)
    assertEquals(listOf("Qwen3.5-4B-S.aegon", "Qwen3.5-4B-old.aegon"), parsed!!.formerFileNames)
  }

  companion object {
    private const val XS_SLUG = "AegonInfer/aegon-xs-6-gb-phones-0000"
    private const val S_SLUG = "AegonInfer/aegon-s-8-gb-phones-0001"
    private const val M_SLUG = "AegonInfer/aegon-m-12-gb-phones-0002"
    private const val L_SLUG = "AegonInfer/aegon-l-flagship-0003"

    private val XS_REPOS = listOf(
      "AegonInfer/LFM3-1.7B-XS-aegon",
      "AegonInfer/MiniCPM5-2B-XS-aegon",
      "AegonInfer/Nemotron-Dory2.0-4B-XS-aegon",
      "AegonInfer/Qwen3.5-2B-XS-aegon",
      "AegonInfer/Qwen3.5-4B-XS-aegon",
      "AegonInfer/Gemma-4-E2B-XS-aegon",
    )
    private val S_REPOS = listOf(
      "AegonInfer/Granite-4.2-3B-S-aegon",
      "AegonInfer/Gemma-4-E4B-S-aegon",
      "AegonInfer/MiniCPM5-15B-A2.5B-S-aegon",
    )
    private val M_REPOS = listOf(
      "AegonInfer/Nemotron-Dory2.0-4B-M-aegon",
      "AegonInfer/Gemma-4-E2B-M-aegon",
      "AegonInfer/Granite-4.2-8B-M-aegon",
      "AegonInfer/Qwen3.5-4B-M-aegon",
      "AegonInfer/MiniCPM5-15B-A2.5B-M-aegon",
      "AegonInfer/Qwen4-35B-A3B-M-aegon",
    )
    private val L_REPOS = listOf(
      "AegonInfer/Gemma-4-E4B-L-aegon",
      "AegonInfer/Granite-4.2-8B-L-aegon",
      "AegonInfer/MiniCPM5-15B-A2.5B-L-aegon",
      "AegonInfer/Qwen4-35B-A3B-L-aegon",
    )
  }
}
