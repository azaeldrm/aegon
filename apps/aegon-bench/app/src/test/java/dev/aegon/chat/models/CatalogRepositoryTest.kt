package dev.aegon.chat.models

import dev.aegon.chat.chat.ChatTemplateFamily
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.net.UnknownHostException

class CatalogRepositoryTest {

  @get:Rule
  val tempFolder = TemporaryFolder()

  private fun sha(ch: Char): String = ch.toString().repeat(64)

  private fun collectionsPayload(): String =
    """[
      {"slug":"$S_SLUG","title":"Aegon S","items":[]},
      {"slug":"$M_SLUG","title":"Aegon M","items":[]},
      {"slug":"$L_SLUG","title":"Aegon L","items":[]}
    ]"""

  private fun collectionItems(slug: String, repos: List<String>): String {
    val items = repos.mapIndexed { idx, repo ->
      """{"type":"model","id":"$repo","position":$idx}"""
    }.joinToString(",")
    return """{"slug":"$slug","items":[$items]}"""
  }

  private fun remoteClient(
    sRepos: List<String>,
    mRepos: List<String> = emptyList(),
    lRepos: List<String> = emptyList(),
    manifests: Map<String, String> = emptyMap(),
    callCounter: (() -> Unit)? = null,
  ): HuggingFaceCatalogClient = HuggingFaceCatalogClient(
    object : CatalogHttpClient {
      override fun getText(url: String): CatalogHttpResponse {
        callCounter?.invoke()
        return when {
          url == HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
          url == "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(200, collectionItems(S_SLUG, sRepos))
          url == "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(200, collectionItems(M_SLUG, mRepos))
          url == "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(200, collectionItems(L_SLUG, lRepos))
          else -> {
            val body = manifests[url] ?: return CatalogHttpResponse(404, "not found")
            CatalogHttpResponse(200, body)
          }
        }
      }
    },
  )

  private fun cacheFile(): File = File(tempFolder.root, CatalogRepository.CACHE_FILE_NAME)

  @Test
  fun startsImmediatelyWithBuiltInPresetsWhenNoCacheExists() {
    val repo = CatalogRepository(
      cacheFile = cacheFile(),
      ioDispatcher = Dispatchers.Unconfined,
    )
    assertFalse(repo.loadCache())
    val state = repo.state.value
    assertEquals(16, state.presets.size)
    assertFalse(state.isSyncing)
    assertFalse(state.hasSyncedSuccessfully)
    assertNull(state.lastSyncedMs)
    assertTrue(state.newRepoIds.isEmpty())
    assertNull(state.lastErrorKind)
  }

  @Test
  fun atomicCacheRoundTripPreservesDrafterMoeVisionLoopsUnsupportedAndTierMove() = runTest {
    val movedBuiltIn = ModelCatalog.LFM3_1_7B.repo
    val newGemma = "AegonInfer/Gemma-4-E9B-M-aegon"
    val newUnknown = "AegonInfer/Mystery-7B-L-aegon"
    val manifests = mapOf(
      "https://huggingface.co/$newGemma/resolve/main/manifest.json" to """{
        "vision":true,
        "supports_loops":true,
        "is_moe":true,
        "active_ram_bytes":4500000000,
        "backends":["vulkan"],
        "drafter":{"kind":"gemma_assistant","config":"drafter/config.json","weights":"drafter/model.safetensors"},
        "files":[
          {"path":"Gemma-4-E9B-M.aegon","kind":"model","profile":"q4","bytes":5000000000,"sha256":"${sha('1')}"},
          {"path":"drafter/config.json","kind":"drafter_config","bytes":1000,"sha256":"${sha('2')}"},
          {"path":"drafter/model.safetensors","kind":"drafter_weights","bytes":2000000,"sha256":"${sha('3')}"}
        ]
      }""",
      "https://huggingface.co/$newUnknown/resolve/main/manifest.json" to """{
        "backends":["hexagon","vulkan"],
        "files":[
          {"path":"Mystery-7B-L.aegon","kind":"model","profile":"fitq","bytes":4000000000,"sha256":"${sha('4')}"}
        ]
      }""",
    )

    val file = cacheFile()
    val repo = CatalogRepository(
      cacheFile = file,
      client = remoteClient(
        sRepos = emptyList(),
        mRepos = listOf(movedBuiltIn, newGemma),
        lRepos = listOf(newUnknown),
        manifests = manifests,
      ),
      clock = { 100_000L },
      ioDispatcher = Dispatchers.Unconfined,
    )

    assertTrue(repo.refresh(force = true))
    assertTrue(file.isFile)
    assertFalse(File(file.parentFile, "${file.name}.tmp").exists())
    assertEquals(
      setOf(newGemma.lowercase(), newUnknown.lowercase()),
      repo.state.value.newRepoIds,
    )

    val reloaded = CatalogRepository(
      cacheFile = file,
      ioDispatcher = Dispatchers.Unconfined,
    )
    assertTrue(reloaded.loadCache())
    val state = reloaded.state.value
    assertTrue(state.hasSyncedSuccessfully)
    assertEquals(100_000L, state.lastSyncedMs)
    assertTrue(state.newRepoIds.isEmpty())
    assertEquals(3, state.presets.size)

    val moved = state.presets.first { it.repo == movedBuiltIn }
    assertEquals(ModelTier.M, moved.tier)
    assertEquals(ModelCatalog.LFM3_1_7B.displayName, moved.displayName)
    assertEquals(ModelCatalog.LFM3_1_7B.kvBytesPerToken, moved.kvBytesPerToken)

    val gemma = state.presets.first { it.repo == newGemma }
    assertEquals(ModelTier.M, gemma.tier)
    assertTrue(gemma.hasEmbeddedVision)
    assertTrue(gemma.supportsLoops)
    assertTrue(gemma.isMoE)
    assertTrue(gemma.vulkanOnly)
    assertEquals(4_500_000_000L, gemma.activeRamBytes)
    assertNotNull(gemma.drafter)
    assertEquals(DrafterFormat.GEMMA_ASSISTANT, gemma.drafter!!.format)

    val mystery = state.presets.first { it.repo == newUnknown }
    assertFalse(mystery.isSupportedFamily)
    assertEquals(ChatTemplateFamily.CHATML, mystery.family)
    assertEquals(ModelTier.L, mystery.tier)
  }

  @Test
  fun corruptCacheDegradesGracefullyToBuiltInPresets() {
    val file = cacheFile()
    file.writeText("""{"schema":999,"models":"bad"}""", Charsets.UTF_8)

    val repo = CatalogRepository(
      cacheFile = file,
      ioDispatcher = Dispatchers.Unconfined,
    )
    assertFalse(repo.loadCache())
    assertEquals(16, repo.state.value.presets.size)
    assertFalse(repo.state.value.hasSyncedSuccessfully)
    assertNull(repo.state.value.lastSyncedMs)
  }

  @Test
  fun offlineRefreshPreservesListAndSetsOfflineError() = runTest {
    val offlineClient = HuggingFaceCatalogClient(
      object : CatalogHttpClient {
        override fun getText(url: String): CatalogHttpResponse {
          throw UnknownHostException("huggingface.co")
        }
      },
    )
    val repo = CatalogRepository(
      cacheFile = cacheFile(),
      client = offlineClient,
      clock = { 50_000L },
      ioDispatcher = Dispatchers.Unconfined,
    )

    assertFalse(repo.refresh(force = true))
    val state = repo.state.value
    assertEquals(16, state.presets.size)
    assertFalse(state.isSyncing)
    assertFalse(state.hasSyncedSuccessfully)
    assertNull(state.lastSyncedMs)
    assertEquals(CatalogSyncErrorKind.OFFLINE, state.lastErrorKind)
  }

  @Test
  fun respectsStaleThresholdAndForceRefreshAndClearsNewRepoIdsWhenUnchanged() = runTest {
    var calls = 0
    var now = 1_000_000L
    val newRepo = "AegonInfer/Gemma-4-E9B-S-aegon"
    val manifests = mapOf(
      "https://huggingface.co/$newRepo/resolve/main/manifest.json" to """{
        "files":[
          {"path":"Gemma-4-E9B-S.aegon","kind":"model","profile":"q4","bytes":3000000000,"sha256":"${sha('a')}"}
        ]
      }""",
    )
    val repo = CatalogRepository(
      cacheFile = cacheFile(),
      client = remoteClient(
        sRepos = listOf(ModelCatalog.LFM3_1_7B.repo, newRepo),
        manifests = manifests,
        callCounter = { calls++ },
      ),
      clock = { now },
      staleThresholdMs = 15L * 60L * 1000L,
      ioDispatcher = Dispatchers.Unconfined,
    )

    assertTrue(repo.refresh(force = false))
    assertEquals(setOf(newRepo.lowercase()), repo.state.value.newRepoIds)
    val afterFirstCalls = calls
    assertTrue(afterFirstCalls > 0)

    now += 5L * 60L * 1000L
    assertFalse(repo.refresh(force = false))
    assertEquals(afterFirstCalls, calls)

    assertTrue(repo.refresh(force = true))
    assertTrue(calls > afterFirstCalls)
    assertTrue(repo.state.value.newRepoIds.isEmpty())
    assertEquals(now, repo.state.value.lastSyncedMs)

    val afterForcedCalls = calls
    now += 15L * 60L * 1000L
    assertTrue(repo.refresh(force = false))
    assertTrue(calls > afterForcedCalls)
  }

  @Test
  fun unexpectedExceptionResetsIsSyncingAndAllowsSubsequentRefresh() = runTest {
    var shouldThrow = true
    val client = HuggingFaceCatalogClient(
      object : CatalogHttpClient {
        override fun getText(url: String): CatalogHttpResponse {
          if (shouldThrow) throw IllegalStateException("boom")
          return when (url) {
            HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
            "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
              200,
              collectionItems(S_SLUG, listOf(ModelCatalog.LFM3_1_7B.repo)),
            )
            "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(200, collectionItems(M_SLUG, emptyList()))
            "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(200, collectionItems(L_SLUG, emptyList()))
            else -> CatalogHttpResponse(404, "not found")
          }
        }
      },
    )
    val repo = CatalogRepository(
      cacheFile = cacheFile(),
      client = client,
      clock = { 10_000L },
      ioDispatcher = Dispatchers.Unconfined,
    )

    assertFalse(repo.refresh(force = true))
    assertFalse(repo.state.value.isSyncing)
    assertEquals(CatalogSyncErrorKind.UNAVAILABLE, repo.state.value.lastErrorKind)

    shouldThrow = false
    assertTrue(repo.refresh(force = true))
    assertFalse(repo.state.value.isSyncing)
    assertNull(repo.state.value.lastErrorKind)
    assertEquals(listOf(ModelCatalog.LFM3_1_7B.repo), repo.state.value.presets.map { it.repo })
  }

  @Test
  fun loadCachePreservesInFlightSyncAndDoesNotClobberNewerSync() = runTest {
    val file = cacheFile()
    val seedRepo = CatalogRepository(
      cacheFile = file,
      client = remoteClient(sRepos = listOf(ModelCatalog.MINICPM5_2B.repo)),
      clock = { 100_000L },
      ioDispatcher = Dispatchers.Unconfined,
    )
    assertTrue(seedRepo.refresh(force = true))

    val started = CompletableDeferred<Unit>()
    val release = CompletableDeferred<Unit>()
    val repo = CatalogRepository(
      cacheFile = file,
      client = HuggingFaceCatalogClient(
        object : CatalogHttpClient {
          override fun getText(url: String): CatalogHttpResponse {
            started.complete(Unit)
            kotlinx.coroutines.runBlocking { release.await() }
            return when (url) {
              HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(200, collectionsPayload())
              "https://huggingface.co/api/collections/$S_SLUG" -> CatalogHttpResponse(
                200,
                collectionItems(S_SLUG, listOf(ModelCatalog.LFM3_1_7B.repo)),
              )
              "https://huggingface.co/api/collections/$M_SLUG" -> CatalogHttpResponse(200, collectionItems(M_SLUG, emptyList()))
              "https://huggingface.co/api/collections/$L_SLUG" -> CatalogHttpResponse(200, collectionItems(L_SLUG, emptyList()))
              else -> CatalogHttpResponse(404, "not found")
            }
          }
        },
      ),
      clock = { 200_000L },
      ioDispatcher = Dispatchers.IO,
    )

    val refreshJob = async { repo.refresh(force = true) }
    started.await()
    assertTrue(repo.state.value.isSyncing)

    assertTrue(repo.loadCache())
    assertTrue(repo.state.value.isSyncing)
    assertEquals(100_000L, repo.state.value.lastSyncedMs)
    assertEquals(listOf(ModelCatalog.MINICPM5_2B.repo), repo.state.value.presets.map { it.repo })

    release.complete(Unit)
    assertTrue(refreshJob.await())
    assertFalse(repo.state.value.isSyncing)
    assertEquals(200_000L, repo.state.value.lastSyncedMs)
    assertEquals(listOf(ModelCatalog.LFM3_1_7B.repo), repo.state.value.presets.map { it.repo })

    assertFalse(repo.loadCache())
    assertEquals(200_000L, repo.state.value.lastSyncedMs)
    assertEquals(listOf(ModelCatalog.LFM3_1_7B.repo), repo.state.value.presets.map { it.repo })
  }

  @Test
  fun cacheRoundTripPreservesXsTierAndFormerFileNames() = runTest {
    val xsSlug = "AegonInfer/aegon-xs-6gb-0000"
    val xsRepo = "AegonInfer/Qwen3.5-4B-XS-aegon"
    val manifest = """{
      "backends":["hexagon","vulkan"],
      "former_file_names":["Qwen3.5-4B-S.aegon","../bad.aegon","Qwen3.5-4B-old.aegon"],
      "files":[
        {"path":"Qwen3.5-4B-XS.aegon","kind":"model","profile":"fitq","bytes":2170000000,"sha256":"${sha('e')}"}
      ]
    }"""
    val client = HuggingFaceCatalogClient(
      object : CatalogHttpClient {
        override fun getText(url: String): CatalogHttpResponse = when (url) {
          HuggingFaceCatalogClient.COLLECTIONS_URL -> CatalogHttpResponse(
            200,
            """[{"slug":"$xsSlug","title":"Aegon XS — 6 GB Phones"}]""",
          )
          "https://huggingface.co/api/collections/$xsSlug" -> CatalogHttpResponse(
            200,
            collectionItems(xsSlug, listOf(xsRepo)),
          )
          "https://huggingface.co/$xsRepo/resolve/main/manifest.json" -> CatalogHttpResponse(200, manifest)
          else -> CatalogHttpResponse(404, "not found")
        }
      },
    )

    val file = cacheFile()
    val repo = CatalogRepository(
      cacheFile = file,
      client = client,
      clock = { 300_000L },
      ioDispatcher = Dispatchers.Unconfined,
    )
    assertTrue(repo.refresh(force = true))

    val reloaded = CatalogRepository(
      cacheFile = file,
      ioDispatcher = Dispatchers.Unconfined,
    )
    assertTrue(reloaded.loadCache())
    val xs = reloaded.state.value.presets.single()
    assertEquals(ModelTier.XS, xs.tier)
    assertEquals(listOf("Qwen3.5-4B-S.aegon", "Qwen3.5-4B-old.aegon"), xs.formerFileNames)
  }

  @Test
  fun loadCacheMergesFormerFileNamesForBuiltInRepoAndHandlesLegacyOrUnsafeCacheEntries() {
    val file = cacheFile()
    val gemma = ModelCatalog.GEMMA_4_E2B
    file.writeText(
      """{
        "schema":1,
        "syncedAtMs":400000,
        "models":[
          {
            "id":"${gemma.id}",
            "displayName":"${gemma.displayName}",
            "family":"gemma4",
            "quant":"${gemma.quant}",
            "fileName":"${gemma.fileName}",
            "url":"${gemma.url}",
            "sizeBytes":${gemma.sizeBytes},
            "sha256":"${gemma.sha256}",
            "hasEmbeddedVision":true,
            "vulkanOnly":false,
            "minFreeRamBytes":null,
            "kvBytesPerToken":${gemma.kvBytesPerToken},
            "tier":"M",
            "minRamGb":${gemma.minRamGb},
            "isMoE":false,
            "supportsLoops":false,
            "repo":"${gemma.repo}",
            "activeRamBytes":null,
            "isSupportedFamily":true,
            "formerFileNames":["Gemma-4-E2B-S.aegon","../evil.aegon","bad?.aegon","not-a-model.txt","Gemma-4-E2B-S.aegon"],
            "drafter":null
          }
        ]
      }""",
    )
    val repoWithFormer = CatalogRepository(
      cacheFile = file,
      builtInPresets = listOf(gemma),
      ioDispatcher = Dispatchers.Unconfined,
    )
    assertTrue(repoWithFormer.loadCache())
    assertEquals(listOf("Gemma-4-E2B-S.aegon"), repoWithFormer.state.value.presets.single().formerFileNames)

    file.writeText(
      """{
        "schema":1,
        "syncedAtMs":500000,
        "models":[
          {
            "id":"${gemma.id}",
            "displayName":"${gemma.displayName}",
            "family":"gemma4",
            "quant":"${gemma.quant}",
            "fileName":"${gemma.fileName}",
            "url":"${gemma.url}",
            "sizeBytes":${gemma.sizeBytes},
            "sha256":"${gemma.sha256}",
            "hasEmbeddedVision":true,
            "vulkanOnly":false,
            "minFreeRamBytes":null,
            "kvBytesPerToken":${gemma.kvBytesPerToken},
            "tier":"M",
            "minRamGb":${gemma.minRamGb},
            "isMoE":false,
            "supportsLoops":false,
            "repo":"${gemma.repo}",
            "activeRamBytes":null,
            "isSupportedFamily":true,
            "drafter":null
          }
        ]
      }""",
    )
    val repoLegacy = CatalogRepository(
      cacheFile = file,
      builtInPresets = listOf(gemma),
      ioDispatcher = Dispatchers.Unconfined,
    )
    assertTrue(repoLegacy.loadCache())
    assertEquals(emptyList<String>(), repoLegacy.state.value.presets.single().formerFileNames)
  }

  companion object {
    private const val S_SLUG = "AegonInfer/aegon-s-6-8-gb-0001"
    private const val M_SLUG = "AegonInfer/aegon-m-12-gb-0002"
    private const val L_SLUG = "AegonInfer/aegon-l-flagship-0003"
  }
}
