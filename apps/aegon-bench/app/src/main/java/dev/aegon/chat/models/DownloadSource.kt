package dev.aegon.chat.models

import java.io.ByteArrayOutputStream
import java.io.IOException
import java.net.URI
import java.net.URL
import java.util.Locale

/** Thrown by HTTP fetch clients when a request or redirect violates [DownloadSource] policy. */
class DisallowedDownloadSourceException(message: String) : IOException(message)

/**
 * Single source-of-truth policy for remote model and drafter downloads.
 *
 * - Requested URLs (user input, catalog presets, drafter specs) MUST be:
 *   `https://huggingface.co/AegonInfer/<repo>/resolve/<rev>/...`
 *   (scheme `https`, exact host `huggingface.co`, no userinfo, no port, first path segment
 *   exactly `AegonInfer` (case-sensitive), third path segment `resolve`, no `.` or `..` or
 *   encoded path-traversal tricks).
 * - Redirect targets followed from an allowed request URL MUST stay on `https://`, with no
 *   userinfo and no explicit port, on a Hugging Face-owned host (`huggingface.co`,
 *   `*.huggingface.co`, or `*.hf.co`).
 */
object DownloadSource {
  const val ALLOWED_HOST = "huggingface.co"
  const val ALLOWED_ORG = "AegonInfer"
  const val RESOLVE_SEGMENT = "resolve"
  const val DISALLOWED_SOURCE_MESSAGE =
    "Only models from https://huggingface.co/AegonInfer can be downloaded."
  const val DISALLOWED_REDIRECT_MESSAGE =
    "Download redirect blocked: only Hugging Face hosts over HTTPS are allowed."

  /**
   * Validates a requested remote download URL before any network I/O.
   * Returns `null` if allowed, or a user-visible error message if rejected.
   */
  fun validateRequestUrl(rawUrl: String): String? {
    val trimmed = rawUrl.trim()
    if (trimmed.isEmpty()) return DISALLOWED_SOURCE_MESSAGE
    if (trimmed.any { it.isWhitespace() || it.code < 0x20 || it.code == 0x7F }) {
      return DISALLOWED_SOURCE_MESSAGE
    }
    val beforeQuery = trimmed.substringBefore('#').substringBefore('?')
    if (beforeQuery.contains('\\')) return DISALLOWED_SOURCE_MESSAGE

    val uri = runCatching { URI(trimmed) }.getOrNull() ?: return DISALLOWED_SOURCE_MESSAGE
    val url = runCatching { URL(trimmed) }.getOrNull() ?: return DISALLOWED_SOURCE_MESSAGE

    val uriScheme = uri.scheme?.lowercase(Locale.US)
    val urlScheme = url.protocol?.lowercase(Locale.US)
    if (uriScheme != "https" || urlScheme != "https") return DISALLOWED_SOURCE_MESSAGE

    if (uri.rawUserInfo != null || url.userInfo != null) return DISALLOWED_SOURCE_MESSAGE
    if (uri.port != -1 || url.port != -1) return DISALLOWED_SOURCE_MESSAGE

    val rawAuthority = uri.rawAuthority?.lowercase(Locale.US) ?: return DISALLOWED_SOURCE_MESSAGE
    val uriHost = uri.host?.lowercase(Locale.US) ?: return DISALLOWED_SOURCE_MESSAGE
    val urlHost = url.host?.lowercase(Locale.US) ?: return DISALLOWED_SOURCE_MESSAGE
    val urlAuthority = url.authority?.lowercase(Locale.US) ?: return DISALLOWED_SOURCE_MESSAGE
    if (
      rawAuthority != ALLOWED_HOST ||
      urlAuthority != ALLOWED_HOST ||
      uriHost != ALLOWED_HOST ||
      urlHost != ALLOWED_HOST
    ) {
      return DISALLOWED_SOURCE_MESSAGE
    }

    val rawPath = uri.rawPath ?: return DISALLOWED_SOURCE_MESSAGE
    if (!rawPath.startsWith("/") || rawPath.contains("//")) return DISALLOWED_SOURCE_MESSAGE
    if (uri.normalize().rawPath != rawPath) return DISALLOWED_SOURCE_MESSAGE

    val segments = rawPath.removePrefix("/").split('/')
    // Minimum: /AegonInfer/<repo>/resolve/<rev> (repoBaseUrl or file under /resolve/<rev>/<file>)
    if (segments.size < 4) return DISALLOWED_SOURCE_MESSAGE
    if (segments[0] != ALLOWED_ORG) return DISALLOWED_SOURCE_MESSAGE
    if (segments[2] != RESOLVE_SEGMENT) return DISALLOWED_SOURCE_MESSAGE

    for (seg in segments) {
      if (!isSafePathSegment(seg)) return DISALLOWED_SOURCE_MESSAGE
    }
    return null
  }

  /**
   * Validates an HTTP redirect target URL before following it.
   * Returns `null` if allowed, or a user-visible error message if rejected.
   */
  fun validateRedirectUrl(targetUrl: URL): String? {
    val raw = targetUrl.toString()
    if (raw.isEmpty() || raw.any { it.isWhitespace() || it.code < 0x20 || it.code == 0x7F }) {
      return DISALLOWED_REDIRECT_MESSAGE
    }
    val beforeQuery = raw.substringBefore('#').substringBefore('?')
    if (beforeQuery.contains('\\')) return DISALLOWED_REDIRECT_MESSAGE

    // Parse scheme + authority + path with URI as well so URI and URL parsers cannot disagree
    // on host/userinfo/port, while remaining resilient to signed CDN query strings.
    val baseUri = runCatching { URI(beforeQuery) }.getOrNull() ?: return DISALLOWED_REDIRECT_MESSAGE

    val uriScheme = baseUri.scheme?.lowercase(Locale.US)
    val urlScheme = targetUrl.protocol?.lowercase(Locale.US)
    if (uriScheme != "https" || urlScheme != "https") return DISALLOWED_REDIRECT_MESSAGE

    if (baseUri.rawUserInfo != null || targetUrl.userInfo != null) {
      return DISALLOWED_REDIRECT_MESSAGE
    }
    if (baseUri.port != -1 || targetUrl.port != -1) return DISALLOWED_REDIRECT_MESSAGE

    val rawAuthority = baseUri.rawAuthority?.lowercase(Locale.US) ?: return DISALLOWED_REDIRECT_MESSAGE
    val urlAuthority = targetUrl.authority?.lowercase(Locale.US) ?: return DISALLOWED_REDIRECT_MESSAGE
    val uriHost = baseUri.host?.lowercase(Locale.US) ?: return DISALLOWED_REDIRECT_MESSAGE
    val urlHost = targetUrl.host?.lowercase(Locale.US) ?: return DISALLOWED_REDIRECT_MESSAGE
    if (rawAuthority != uriHost || urlAuthority != urlHost || uriHost != urlHost) {
      return DISALLOWED_REDIRECT_MESSAGE
    }

    if (!isAllowedRedirectHost(uriHost)) return DISALLOWED_REDIRECT_MESSAGE
    return null
  }

  /**
   * Returns `true` iff [host] (case-insensitive) is a Hugging Face-owned host allowed as a
   * download redirect target: `huggingface.co`, `*.huggingface.co`, or `*.hf.co`.
   */
  fun isAllowedRedirectHost(host: String): Boolean {
    val lower = host.trim().lowercase(Locale.US)
    if (lower.isEmpty() || lower.startsWith('.') || lower.endsWith('.') || lower.contains("..")) {
      return false
    }
    val labels = lower.split('.')
    if (labels.any { !isValidDnsLabel(it) }) return false
    if (lower == ALLOWED_HOST) return true
    if (lower.endsWith(".$ALLOWED_HOST") && lower.length > ALLOWED_HOST.length + 1) return true
    if (lower.endsWith(".hf.co") && lower.length > ".hf.co".length) return true
    return false
  }

  private fun isValidDnsLabel(label: String): Boolean {
    if (label.isEmpty() || label.length > 63) return false
    if (label.first() == '-' || label.last() == '-') return false
    return label.all { it in 'a'..'z' || it in '0'..'9' || it == '-' }
  }

  private fun isSafePathSegment(rawSegment: String): Boolean {
    if (rawSegment.isEmpty() || rawSegment == "." || rawSegment == "..") return false
    if (rawSegment.contains('\\')) return false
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
        val encoded = ch.toString().toByteArray(Charsets.UTF_8)
        bytes.write(encoded)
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
}
