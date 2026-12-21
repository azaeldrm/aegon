package dev.aegon.chat.settings

import dev.aegon.chat.models.DownloadFailureKind
import dev.aegon.chat.models.DownloadResult
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.HttpUrlConnectionFetchClient
import dev.aegon.chat.models.ModelDownloader
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList

class HfTokenTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  private val secretToken = "hf_SuperSecretTestToken987654321"

  @Test
  fun hostScopingAllowsOnlyExactHttpsHuggingFaceCo() {
    val allowed = listOf(
      "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "HTTPS://HUGGINGFACE.CO/AegonInfer/Qwen3.5-2B-aegon/resolve/main/drafter/config.json",
      "https://HuggingFace.Co:443/private/repo/resolve/main/model.aegon",
    )
    for (url in allowed) {
      assertTrue("Expected token allowed for $url", HfAuth.shouldSendToken(url))
      assertEquals("Bearer $secretToken", HfAuth.authorizationHeader(URL(url), secretToken))
    }

    val denied = listOf(
      "http://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
      "https://cdn-lfs.huggingface.co/repos/abc/blob",
      "https://cdn-lfs-us-1.hf.co/repos/abc/blob",
      "https://cas-bridge.xethub.hf.co/xet-bridge-us/signed",
      "https://huggingface.co.evil.com/AegonInfer/model.aegon",
      "https://evil-huggingface.co/AegonInfer/model.aegon",
      "https://sub.huggingface.co/AegonInfer/model.aegon",
      "https://huggingface.co@evil.com/model.aegon",
      "https://user:pass@huggingface.co/AegonInfer/model.aegon",
      "https://huggingface.co:8443/AegonInfer/model.aegon",
      "https://huggingface.co./AegonInfer/model.aegon",
      "https://example.com/model.aegon",
      "",
      "   ",
      "not a url",
    )
    for (url in denied) {
      assertFalse("Expected token denied for $url", HfAuth.shouldSendToken(url))
      runCatching { URL(url) }.getOrNull()?.let { parsed ->
        assertNull("Header must be null for $url", HfAuth.authorizationHeader(parsed, secretToken))
      }
    }

    // Blank or null token must never emit an Authorization header.
    val validUrl = URL("https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon")
    assertNull(HfAuth.authorizationHeader(validUrl, null))
    assertNull(HfAuth.authorizationHeader(validUrl, ""))
    assertNull(HfAuth.authorizationHeader(validUrl, "   "))
  }

  private class RecordingHttpURLConnection(
    url: URL,
    private val code: Int,
    private val responseHeaders: Map<String, String> = emptyMap(),
    private val payload: ByteArray = ByteArray(0),
    private val throwOnResponse: IOException? = null,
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
      if (throwOnResponse != null) throw throwOnResponse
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
  fun redirectToCdnOrSubdomainDropsAuthorizationHeaderWhileSameHostRedirectKeepsIt() {
    val body = "prebuilt-aegon-payload".toByteArray()
    val hops = CopyOnWriteArrayList<Pair<String, String?>>()

    val client = HttpUrlConnectionFetchClient(
      authTokenProvider = { secretToken },
      connectionFactory = { requestedUrl ->
        when (requestedUrl.host) {
          "huggingface.co" -> {
            if (requestedUrl.path.startsWith("/AegonInfer/hop1")) {
              // Redirect to another path on huggingface.co -> should keep header on hop 2
              RecordingHttpURLConnection(
                url = requestedUrl,
                code = 307,
                responseHeaders = mapOf("Location" to "https://huggingface.co/AegonInfer/hop2"),
                onRequest = { u, h -> hops += u.toString() to h["Authorization"] },
              )
            } else {
              // Redirect from huggingface.co to CDN / xet bridge -> must DROP header!
              RecordingHttpURLConnection(
                url = requestedUrl,
                code = 302,
                responseHeaders = mapOf("Location" to "https://cas-bridge.xethub.hf.co/signed-blob?sig=xyz"),
                onRequest = { u, h -> hops += u.toString() to h["Authorization"] },
              )
            }
          }
          "cas-bridge.xethub.hf.co" -> RecordingHttpURLConnection(
            url = requestedUrl,
            code = 200,
            responseHeaders = mapOf("Content-Length" to body.size.toString()),
            payload = body,
            onRequest = { u, h -> hops += u.toString() to h["Authorization"] },
          )
          else -> error("Unexpected host: ${requestedUrl.host}")
        }
      },
    )

    client.open("https://huggingface.co/AegonInfer/hop1", null, null).use { resp ->
      assertEquals(200, resp.statusCode)
      assertEquals("https://cas-bridge.xethub.hf.co/signed-blob?sig=xyz", resp.finalUrl)
      assertEquals(body.decodeToString(), resp.body.readBytes().decodeToString())
    }

    assertEquals(3, hops.size)
    assertEquals("Bearer $secretToken", hops[0].second)
    assertEquals("Bearer $secretToken", hops[1].second)
    assertNull("Authorization header MUST be dropped on redirect to xet/CDN host", hops[2].second)

    // Also test redirect to a subdomain of huggingface.co (cdn-lfs.huggingface.co) -> MUST drop header!
    hops.clear()
    val subdomainClient = HttpUrlConnectionFetchClient(
      authTokenProvider = { secretToken },
      connectionFactory = { requestedUrl ->
        when (requestedUrl.host) {
          "huggingface.co" -> RecordingHttpURLConnection(
            url = requestedUrl,
            code = 302,
            responseHeaders = mapOf("Location" to "https://cdn-lfs.huggingface.co/blobs/123"),
            onRequest = { u, h -> hops += u.toString() to h["Authorization"] },
          )
          "cdn-lfs.huggingface.co" -> RecordingHttpURLConnection(
            url = requestedUrl,
            code = 200,
            responseHeaders = mapOf("Content-Length" to body.size.toString()),
            payload = body,
            onRequest = { u, h -> hops += u.toString() to h["Authorization"] },
          )
          else -> error("Unexpected host: ${requestedUrl.host}")
        }
      },
    )
    subdomainClient.open("https://huggingface.co/AegonInfer/model.aegon", null, null).use { resp ->
      assertEquals(200, resp.statusCode)
    }
    assertEquals(2, hops.size)
    assertEquals("Bearer $secretToken", hops[0].second)
    assertNull("Authorization header MUST be dropped on redirect to subdomain", hops[1].second)
  }

  @Test
  fun unauthorizedOrForbiddenFromHuggingFaceShowsPlainSettingsMessage() {
    val modelsDir = tempFolder.newFolder("auth_errors")
    for (status in listOf(401, 403)) {
      val client = HttpUrlConnectionFetchClient(
        authTokenProvider = { null },
        connectionFactory = { requestedUrl ->
          RecordingHttpURLConnection(
            url = requestedUrl,
            code = status,
            onRequest = { _, _ -> },
          )
        },
      )
      val downloader = ModelDownloader(
        modelsDir = modelsDir,
        httpClient = client,
        freeSpaceProvider = { 10_000_000_000L },
      )
      val res = downloader.download(
        DownloadSpec(
          url = "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
          fileName = "LFM3-1.7B-q4.aegon",
        ),
      )
      assertTrue("Expected Failed for HTTP $status", res is DownloadResult.Failed)
      val failed = res as DownloadResult.Failed
      assertEquals(DownloadFailureKind.HTTP_ERROR, failed.kind)
      assertEquals(HfAuth.AUTH_ERROR_MESSAGE, failed.message)
    }

    // Non-HF 403 keeps generic HTTP error message.
    val otherClient = HttpUrlConnectionFetchClient(
      connectionFactory = { requestedUrl ->
        RecordingHttpURLConnection(url = requestedUrl, code = 403, onRequest = { _, _ -> })
      },
    )
    val otherRes = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = otherClient,
      freeSpaceProvider = { 10_000_000_000L },
    ).download(
      DownloadSpec(
        url = "https://example.com/private.aegon",
        fileName = "private.aegon",
      ),
    )
    assertTrue(otherRes is DownloadResult.Failed)
    assertEquals("Server returned HTTP 403.", (otherRes as DownloadResult.Failed).message)
  }

  @Test
  fun tokenStoreAndRedactionNeverLeakToken() {
    val storage = InMemoryHfTokenStorage()
    val store = HfTokenStore(storage)
    assertFalse(store.hasToken.value)
    assertNull(store.getToken())

    store.setToken("  $secretToken  ")
    assertTrue(store.hasToken.value)
    assertEquals(secretToken, store.getToken())

    assertFalse(storage.toString().contains(secretToken))
    assertFalse(store.toString().contains(secretToken))

    val dirty = "Request failed with Authorization: Bearer $secretToken and token $secretToken"
    val clean = HfAuth.redact(dirty, secretToken)
    assertFalse(clean.contains(secretToken))
    assertFalse(clean.contains("hf_"))
    assertTrue(clean.contains(HfAuth.REDACTED))

    // Also scrubs unknown hf_ tokens without passing explicit token argument.
    val cleanGeneric = HfAuth.redact("Error using Bearer hf_AnotherToken99999")
    assertFalse(cleanGeneric.contains("AnotherToken"))
    assertFalse(cleanGeneric.contains("hf_"))

    // IOException containing token gets redacted by ModelDownloader / HttpUrlConnectionFetchClient.
    val modelsDir = tempFolder.newFolder("redact_io")
    val leakyClient = HttpUrlConnectionFetchClient(
      authTokenProvider = { secretToken },
      connectionFactory = { requestedUrl ->
        RecordingHttpURLConnection(
          url = requestedUrl,
          code = 500,
          throwOnResponse = IOException("Handshake failed with Bearer $secretToken"),
          onRequest = { _, _ -> },
        )
      },
    )
    val res = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = leakyClient,
      freeSpaceProvider = { 10_000_000_000L },
    ).download(
      DownloadSpec(
        url = "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
        fileName = "LFM3-1.7B-q4.aegon",
      ),
    )
    assertTrue(res is DownloadResult.Failed)
    val msg = (res as DownloadResult.Failed).message
    assertFalse("Error message must never contain token: $msg", msg.contains(secretToken))
    assertFalse("Error message must never contain hf_ token prefix: $msg", msg.contains("hf_"))

    store.clear()
    assertFalse(store.hasToken.value)
    assertNull(store.getToken())
    assertNotNull(sha256Hex("ok".toByteArray()))
  }

  @Test
  fun invalidTokenCharactersAreRejectedAndNeverCrashDownloader() {
    val invalidTokens = listOf(
      "hf_abc\ndef",
      "hf_abc\r\nX-Injected: 1",
      "hf_abc def",
      "hf_abc\tdef",
      "hf_abc\u0000def",
      "hf_abc\u007fdef",
      "hf_abc\u00e9def",
    )
    val storage = InMemoryHfTokenStorage(secretToken)
    val store = HfTokenStore(storage)
    val hfUrl = URL("https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon")

    for (bad in invalidTokens) {
      assertEquals(HfAuth.INVALID_TOKEN_MESSAGE, HfAuth.validateToken(bad))
      assertNull("normalizeToken must reject '$bad'", HfAuth.normalizeToken(bad))
      assertNull("authorizationHeader must reject '$bad'", HfAuth.authorizationHeader(hfUrl, bad))
      try {
        store.setToken(bad)
        org.junit.Assert.fail("Expected IllegalArgumentException for malformed token")
      } catch (e: IllegalArgumentException) {
        assertEquals(HfAuth.INVALID_TOKEN_MESSAGE, e.message)
      }
      // Existing valid token must remain intact after rejected update.
      assertEquals(secretToken, store.getToken())
    }

    // Downloader must not crash if connection.setRequestProperty throws IllegalArgumentException
    // (for example on a bad header value); it must turn into a failed DownloadResult with redaction.
    val modelsDir = tempFolder.newFolder("bad_header")
    val headerRejectingClient = HttpUrlConnectionFetchClient(
      authTokenProvider = { secretToken },
      connectionFactory = { requestedUrl ->
        object : HttpURLConnection(requestedUrl) {
          override fun setRequestProperty(key: String?, value: String?) {
            if (key == "Authorization") {
              throw IllegalArgumentException("Unexpected char in header value: $value")
            }
          }

          override fun getResponseCode(): Int = 200
          override fun disconnect() {}
          override fun usingProxy(): Boolean = false
          override fun connect() {}
        }
      },
    )
    val res = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = headerRejectingClient,
      freeSpaceProvider = { 10_000_000_000L },
    ).download(
      DownloadSpec(
        url = "https://huggingface.co/AegonInfer/LFM3-1.7B-aegon/resolve/main/LFM3-1.7B-q4.aegon",
        fileName = "LFM3-1.7B-q4.aegon",
      ),
    )
    assertTrue("Expected DownloadResult.Failed, got $res", res is DownloadResult.Failed)
    val failed = res as DownloadResult.Failed
    assertFalse("Failure message must redact token: ${failed.message}", failed.message.contains(secretToken))
  }

  private fun sha256Hex(bytes: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
}
