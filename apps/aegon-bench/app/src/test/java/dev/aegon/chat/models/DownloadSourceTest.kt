package dev.aegon.chat.models

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger

class DownloadSourceTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  @Test
  fun acceptsValidAegonInferResolveUrls() {
    val allowed = listOf(
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json",
      "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/mtp.safetensors",
      "https://huggingface.co/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter",
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon?download=true#top",
      "HTTPS://HuggingFace.Co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
    )
    for (url in allowed) {
      assertNull("Expected allowed: $url", DownloadSource.validateRequestUrl(url))
    }

    // Every catalog preset artifact and drafter URL must pass.
    for (preset in ModelCatalog.presets) {
      for (art in preset.artifacts.values) {
        assertNull("Catalog artifact rejected: ${art.url}", DownloadSource.validateRequestUrl(art.url))
      }
      preset.drafter?.let { d ->
        assertNull("Catalog drafter repoBaseUrl rejected: ${d.repoBaseUrl}", DownloadSource.validateRequestUrl(d.repoBaseUrl))
        assertNull("Catalog drafter configUrl rejected: ${d.configUrl}", DownloadSource.validateRequestUrl(d.configUrl))
        assertNull("Catalog drafter weightsUrl rejected: ${d.weightsUrl}", DownloadSource.validateRequestUrl(d.weightsUrl))
      }
    }
  }

  @Test
  fun rejectsDisallowedHostsSchemesOrgsPortsUserinfoAndTraversalTricks() {
    val rejected = listOf(
      // Non-HTTPS schemes
      "http://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "ftp://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "file:///AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      // Other orgs and wrong case for AegonInfer
      "https://huggingface.co/other-org/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/model.aegon",
      "https://huggingface.co/aegoninfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co/AEGONINFER/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      // Lookalike, spoofed, and subdomain hosts
      "https://huggingface.co.evil.com/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://evil-huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://evil.com/huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://cdn-lfs.huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://us.aws.cdn.hf.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co./AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      // Userinfo
      "https://x@huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://user:pass@huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co@evil.com/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      // Explicit ports
      "https://huggingface.co:443/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co:8443/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      // Path traversal and malformed paths
      "https://huggingface.co/AegonInfer/../other/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/../../other/model.aegon",
      "https://huggingface.co/AegonInfer/%2e%2e/other/repo/resolve/main/model.aegon",
      "https://huggingface.co/AegonInfer/./LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co/AegonInfer//LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/foo%2fbar.aegon",
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/foo\\bar.aegon",
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/blob/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/raw/main/LFM3-1.7B-q4.aegon",
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/",
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve",
      // Empty / whitespace / malformed
      "",
      "   ",
      "not a url",
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/has space.aegon",
    )
    for (url in rejected) {
      val err = DownloadSource.validateRequestUrl(url)
      assertNotNull("Expected rejected: $url", err)
      assertEquals(DownloadSource.DISALLOWED_SOURCE_MESSAGE, err)
    }
  }

  @Test
  fun redirectPolicyAllowsOnlyHttpsHuggingFaceOwnedHosts() {
    val allowedRedirects = listOf(
      "https://huggingface.co/api/resolve-cache/models/AegonInfer/Qwen3.5-2B-aegon/abc/drafter%2Fconfig.json?etag=%22123%22",
      "https://us.aws.cdn.hf.co/xet-bridge-us/6b2907/99d4d3?Expires=1797885168&Signature=abc",
      "https://cas-bridge.xethub.hf.co/xet-bridge-us/signed?sig=xyz",
      "https://cdn-lfs.huggingface.co/repos/abc/blob",
      "https://cdn-lfs-us-1.huggingface.co/repos/abc/blob",
      "https://cdn-lfs-us-1.hf.co/repos/abc/blob",
    )
    for (url in allowedRedirects) {
      assertNull("Expected redirect allowed: $url", DownloadSource.validateRedirectUrl(URL(url)))
    }

    val blockedRedirects = listOf(
      "http://us.aws.cdn.hf.co/xet-bridge-us/blob",
      "http://huggingface.co/api/resolve-cache/blob",
      "https://evil.com/model.aegon",
      "https://huggingface.co.evil.com/blob",
      "https://hf.co.evil.com/blob",
      "https://evil-hf.co/blob",
      "https://hf.co/blob",
      "https://x@us.aws.cdn.hf.co/blob",
      "https://us.aws.cdn.hf.co:443/blob",
      "https://us.aws.cdn.hf.co:8443/blob",
      "https://huggingface.co./blob",
    )
    for (url in blockedRedirects) {
      val err = DownloadSource.validateRedirectUrl(URL(url))
      assertNotNull("Expected redirect blocked: $url", err)
      assertEquals(DownloadSource.DISALLOWED_REDIRECT_MESSAGE, err)
    }
  }

  private class RecordingHttpURLConnection(
    url: URL,
    private val code: Int,
    private val responseHeaders: Map<String, String> = emptyMap(),
    private val payload: ByteArray = ByteArray(0),
    private val onRequest: (URL, Map<String, String>) -> Unit,
  ) : HttpURLConnection(url) {
    private val sentHeaders = linkedMapOf<String, String>()
    private var recorded = false

    override fun setRequestProperty(key: String?, value: String?) {
      if (key != null && value != null) sentHeaders[key] = value
      super.setRequestProperty(key, value)
    }

    private fun recordOnce() {
      if (!recorded) {
        recorded = true
        onRequest(url, sentHeaders.toMap())
      }
    }

    override fun getResponseCode(): Int {
      recordOnce()
      return code
    }

    override fun getHeaderField(name: String?): String? {
      if (name == null) return null
      return responseHeaders.entries.firstOrNull { it.key.equals(name, ignoreCase = true) }?.value
    }

    override fun getInputStream(): InputStream = ByteArrayInputStream(payload)
    override fun getErrorStream(): InputStream = ByteArrayInputStream(payload)
    override fun disconnect() {}
    override fun usingProxy(): Boolean = false
    override fun connect() {}
  }

  @Test
  fun downloaderFollowsHfCdnRedirectsAndNeverSendsAuthorizationHeader() {
    val modelsDir = tempFolder.newFolder("hf_redirects_no_auth")
    val body = "public-aegon-model-bytes".toByteArray()
    val bodySha = sha256Hex(body)
    val requests = CopyOnWriteArrayList<Pair<String, Map<String, String>>>()

    val client = HttpUrlConnectionFetchClient(
      connectionFactory = { requestedUrl ->
        when (requestedUrl.host) {
          "huggingface.co" -> {
            if (requestedUrl.path.startsWith("/AegonInfer/")) {
              RecordingHttpURLConnection(
                url = requestedUrl,
                code = 307,
                responseHeaders = mapOf(
                  "Location" to "/api/resolve-cache/models/AegonInfer/LFM3-1.7B-aegon/abc/LFM3-1.7B-q4.aegon",
                ),
                onRequest = { u, h -> requests += u.toString() to h },
              )
            } else {
              RecordingHttpURLConnection(
                url = requestedUrl,
                code = 302,
                responseHeaders = mapOf(
                  "Location" to "https://us.aws.cdn.hf.co/xet-bridge-us/6b2907/blob?Expires=1797885168",
                ),
                onRequest = { u, h -> requests += u.toString() to h },
              )
            }
          }
          "us.aws.cdn.hf.co" -> RecordingHttpURLConnection(
            url = requestedUrl,
            code = 200,
            responseHeaders = mapOf("Content-Length" to body.size.toString()),
            payload = body,
            onRequest = { u, h -> requests += u.toString() to h },
          )
          else -> error("Unexpected host: ${requestedUrl.host}")
        }
      },
    )

    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = client,
      freeSpaceProvider = { 10_000_000_000L },
    )
    val spec = DownloadSpec(
      url = "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      fileName = "LFM3-1.7B-q4.aegon",
      expectedBytes = body.size.toLong(),
      expectedSha256 = bodySha,
    )
    val result = downloader.download(spec)
    assertTrue("Expected Success, got $result", result is DownloadResult.Success)
    assertEquals(3, requests.size)
    for ((hopUrl, headers) in requests) {
      val hasAuth = headers.keys.any { it.equals("Authorization", ignoreCase = true) }
      assertFalse("Downloader must never send Authorization header (hop $hopUrl)", hasAuth)
    }
  }

  @Test
  fun downloaderBlocksDisallowedRequestAndNonHfRedirectBeforeNetworkIo() {
    val modelsDir = tempFolder.newFolder("blocked_sources")
    val connectionsOpened = AtomicInteger(0)
    val client = HttpUrlConnectionFetchClient(
      connectionFactory = { requestedUrl ->
        connectionsOpened.incrementAndGet()
        when (requestedUrl.host) {
          "huggingface.co" -> RecordingHttpURLConnection(
            url = requestedUrl,
            code = 302,
            responseHeaders = mapOf("Location" to "https://evil.example.com/payload.aegon"),
            onRequest = { _, _ -> },
          )
          else -> error("Must never open connection to disallowed host: ${requestedUrl.host}")
        }
      },
    )
    val downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = client,
      freeSpaceProvider = { 10_000_000_000L },
    )

    // 1) Disallowed initial URL -> 0 network connections opened.
    val badInitial = downloader.download(
      DownloadSpec(
        url = "https://huggingface.co/other-org/repo/resolve/main/model.aegon",
        fileName = "model.aegon",
      ),
    )
    assertTrue(badInitial is DownloadResult.Failed)
    assertEquals(DownloadFailureKind.INVALID_URL, (badInitial as DownloadResult.Failed).kind)
    assertEquals(DownloadSource.DISALLOWED_SOURCE_MESSAGE, badInitial.message)
    assertEquals(0, connectionsOpened.get())

    // 2) Redirect from huggingface.co/AegonInfer to non-HF host -> only hop 1 opened, evil host never contacted.
    val badRedirect = downloader.download(
      DownloadSpec(
        url = "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
        fileName = "LFM3-1.7B-q4.aegon",
      ),
    )
    assertTrue("Expected Failed, got $badRedirect", badRedirect is DownloadResult.Failed)
    val failed = badRedirect as DownloadResult.Failed
    assertEquals(DownloadFailureKind.INVALID_URL, failed.kind)
    assertEquals(DownloadSource.DISALLOWED_REDIRECT_MESSAGE, failed.message)
    assertFalse(failed.canResume)
    assertEquals(1, connectionsOpened.get())
  }

  @Test
  fun drafterDownloaderRejectsNonAegonInferUrlBeforeNetworkIo() {
    val modelsDir = tempFolder.newFolder("blocked_drafter")
    val connectionsOpened = AtomicInteger(0)
    val client = HttpUrlConnectionFetchClient(
      connectionFactory = { requestedUrl ->
        connectionsOpened.incrementAndGet()
        error("Must never open connection for disallowed drafter URL: $requestedUrl")
      },
    )
    val downloader = DrafterDownloader(
      modelsDir = modelsDir,
      httpClient = client,
      freeSpaceProvider = { 10_000_000_000L },
    )
    val spec = DrafterSpec(
      id = "other-org-drafter",
      format = DrafterFormat.GEMMA_ASSISTANT,
      repoBaseUrl = "https://huggingface.co/google/gemma-4-E2B-it/resolve/main",
      configUrl = "https://huggingface.co/google/gemma-4-E2B-it/resolve/main/config.json",
      configExpectedBytes = 100L,
      configExpectedSha256 = "a".repeat(64),
      weightsUrl = "https://huggingface.co/google/gemma-4-E2B-it/resolve/main/model.safetensors",
      weightsExpectedBytes = 1000L,
      weightsExpectedSha256 = "b".repeat(64),
    )
    val result = downloader.download(spec, DownloadControl()) {}
    assertTrue(result is DrafterDownloadResult.Failed)
    val failed = result as DrafterDownloadResult.Failed
    assertEquals(DownloadFailureKind.INVALID_URL, failed.kind)
    assertEquals(DownloadSource.DISALLOWED_SOURCE_MESSAGE, failed.message)
    assertEquals(0, connectionsOpened.get())
  }

  private fun sha256Hex(bytes: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
}
