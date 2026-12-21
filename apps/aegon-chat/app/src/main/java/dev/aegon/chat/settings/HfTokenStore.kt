package dev.aegon.chat.settings

import android.content.Context
import android.content.SharedPreferences
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.net.URI
import java.net.URL
import java.util.Locale

/**
 * Security policy and redaction helpers for optional Hugging Face access tokens.
 *
 * Rules:
 * - Sent as `Authorization: Bearer <token>` ONLY to `https://huggingface.co` (exact host match,
 *   case-insensitive, default HTTPS port, no userinfo).
 * - Never sent over HTTP, to subdomains (e.g. `cdn-lfs.huggingface.co`), to lookalike hosts
 *   (e.g. `huggingface.co.evil.com`), or across redirects to non-`huggingface.co` hosts.
 * - Never logged or placed into exception messages, notifications, or benchmark exports.
 */
object HfAuth {
  const val HF_HOST = "huggingface.co"
  const val AUTH_ERROR_MESSAGE =
    "This model is private or gated — add a Hugging Face token in Settings"
  const val INVALID_TOKEN_MESSAGE =
    "Invalid token. Use printable ASCII characters with no spaces or line breaks."
  const val REDACTED = "[REDACTED]"

  private val BEARER_REGEX = Regex("""Bearer\s+\S+""", RegexOption.IGNORE_CASE)
  private val HF_TOKEN_REGEX = Regex("""\bhf_[A-Za-z0-9]{6,}\b""")

  fun shouldSendToken(url: URL): Boolean {
    val scheme = url.protocol?.lowercase(Locale.US) ?: return false
    if (scheme != "https") return false
    if (!url.userInfo.isNullOrEmpty()) return false
    val port = url.port
    if (port != -1 && port != 443) return false
    val host = url.host?.lowercase(Locale.US) ?: return false
    return host == HF_HOST
  }

  fun shouldSendToken(rawUrl: String): Boolean {
    val trimmed = rawUrl.trim()
    if (trimmed.isEmpty() || trimmed.any { it.isWhitespace() }) return false
    val uri = runCatching { URI(trimmed) }.getOrNull() ?: return false
    if (!uri.rawUserInfo.isNullOrEmpty()) return false
    val parsedUrl = runCatching { URL(trimmed) }.getOrNull() ?: return false
    return shouldSendToken(parsedUrl)
  }

  fun authorizationHeader(url: URL, token: String?): String? {
    val clean = normalizeToken(token) ?: return null
    if (!shouldSendToken(url)) return null
    return "Bearer $clean"
  }

  fun isHuggingFaceHost(url: URL): Boolean =
    url.host?.lowercase(Locale.US) == HF_HOST

  fun isHuggingFaceHost(rawUrl: String): Boolean {
    val trimmed = rawUrl.trim()
    if (trimmed.isEmpty()) return false
    val uri = runCatching { URI(trimmed) }.getOrNull() ?: return false
    return uri.host?.lowercase(Locale.US) == HF_HOST
  }

  /** Returns a user-visible validation error for a non-blank malformed token, or `null` if valid or blank. */
  fun validateToken(rawToken: String?): String? {
    val trimmed = rawToken?.trim() ?: return null
    if (trimmed.isEmpty()) return null
    if (trimmed.any { it.code <= 0x20 || it.code >= 0x7F }) {
      return INVALID_TOKEN_MESSAGE
    }
    return null
  }

  fun normalizeToken(rawToken: String?): String? {
    val trimmed = rawToken?.trim()?.takeIf { it.isNotEmpty() } ?: return null
    if (trimmed.any { it.code <= 0x20 || it.code >= 0x7F }) return null
    return trimmed
  }

  /** Replaces any literal [token], `Bearer ...`, or `hf_...` substring with [REDACTED]. */
  fun redact(text: String, token: String? = null): String {
    var out = text
    val trimmed = token?.trim()?.takeIf { it.isNotEmpty() }
    if (trimmed != null) {
      out = out.replace(trimmed, REDACTED)
    }
    out = BEARER_REGEX.replace(out, "Bearer $REDACTED")
    out = HF_TOKEN_REGEX.replace(out, REDACTED)
    return out
  }
}

/** Backing store for the optional Hugging Face access token. */
interface HfTokenStorage {
  fun getToken(): String?
  fun setToken(token: String?)
}

class InMemoryHfTokenStorage(initial: String? = null) : HfTokenStorage {
  @Volatile private var value: String? = HfAuth.normalizeToken(initial)

  override fun getToken(): String? = value

  override fun setToken(token: String?) {
    value = HfAuth.normalizeToken(token)
  }

  override fun toString(): String = "InMemoryHfTokenStorage(hasToken=${value != null})"
}

class SharedPrefsHfTokenStorage(
  private val prefs: SharedPreferences,
) : HfTokenStorage {
  constructor(context: Context) : this(
    (context.applicationContext ?: context).getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE),
  )

  override fun getToken(): String? = HfAuth.normalizeToken(prefs.getString(KEY_HF_TOKEN, null))

  override fun setToken(token: String?) {
    val clean = HfAuth.normalizeToken(token)
    val editor = prefs.edit()
    if (clean == null) {
      editor.remove(KEY_HF_TOKEN)
    } else {
      editor.putString(KEY_HF_TOKEN, clean)
    }
    editor.apply()
  }

  override fun toString(): String = "SharedPrefsHfTokenStorage(hasToken=${getToken() != null})"

  companion object {
    const val PREFS_NAME = "aegon_hf_auth"
    const val KEY_HF_TOKEN = "hf_access_token"
  }
}

/**
 * Manages the optional Hugging Face access token in private app storage without exposing
 * the raw token in [toString] or [AppSettings].
 */
class HfTokenStore(
  private val storage: HfTokenStorage,
) {
  constructor(context: Context) : this(SharedPrefsHfTokenStorage(context))

  private val _hasToken = MutableStateFlow(storage.getToken() != null)
  val hasToken: StateFlow<Boolean> = _hasToken.asStateFlow()

  fun getToken(): String? = storage.getToken()

  fun setToken(rawToken: String?) {
    val validationError = HfAuth.validateToken(rawToken)
    if (validationError != null) {
      throw IllegalArgumentException(validationError)
    }
    val clean = HfAuth.normalizeToken(rawToken)
    storage.setToken(clean)
    _hasToken.value = clean != null
  }

  fun clear() {
    setToken(null)
  }

  override fun toString(): String = "HfTokenStore(hasToken=${_hasToken.value})"
}
