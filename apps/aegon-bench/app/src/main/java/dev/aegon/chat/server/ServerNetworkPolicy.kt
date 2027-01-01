package dev.aegon.chat.server

import dev.aegon.chat.settings.LocalServerAccess
import java.net.InetAddress

internal object ServerNetworkPolicy {
  private const val MAX_DNS_NAME_LENGTH = 253
  private const val MAX_DNS_LABEL_LENGTH = 63
  private const val TAILSCALE_DNS_SUFFIX = ".ts.net"

  fun unwrapIpv4Mapped(bytes: ByteArray): ByteArray {
    if (bytes.size != 16) return bytes
    for (i in 0 until 10) {
      if (bytes[i] != 0.toByte()) return bytes
    }
    if (bytes[10] != 0xFF.toByte() || bytes[11] != 0xFF.toByte()) return bytes
    return bytes.copyOfRange(12, 16)
  }

  fun isLoopbackRaw(bytes: ByteArray): Boolean {
    val raw = unwrapIpv4Mapped(bytes)
    return when (raw.size) {
      4 -> (raw[0].toInt() and 0xFF) == 127
      16 -> {
        for (i in 0 until 15) {
          if (raw[i] != 0.toByte()) return false
        }
        raw[15] == 1.toByte()
      }
      else -> false
    }
  }

  fun isStrictIpv4LoopbackRaw(bytes: ByteArray): Boolean {
    val raw = unwrapIpv4Mapped(bytes)
    return raw.size == 4 &&
      (raw[0].toInt() and 0xFF) == 127 &&
      raw[1] == 0.toByte() &&
      raw[2] == 0.toByte() &&
      raw[3] == 1.toByte()
  }

  fun isTailscaleRaw(bytes: ByteArray): Boolean {
    val raw = unwrapIpv4Mapped(bytes)
    return when (raw.size) {
      4 -> {
        val b0 = raw[0].toInt() and 0xFF
        val b1 = raw[1].toInt() and 0xFF
        b0 == 100 && (b1 and 0xC0) == 64
      }
      16 -> {
        (raw[0].toInt() and 0xFF) == 0xFD &&
          (raw[1].toInt() and 0xFF) == 0x7A &&
          (raw[2].toInt() and 0xFF) == 0x11 &&
          (raw[3].toInt() and 0xFF) == 0x5C &&
          (raw[4].toInt() and 0xFF) == 0xA1 &&
          (raw[5].toInt() and 0xFF) == 0xE0
      }
      else -> false
    }
  }

  fun isLanRaw(bytes: ByteArray): Boolean {
    val raw = unwrapIpv4Mapped(bytes)
    return when (raw.size) {
      4 -> {
        val b0 = raw[0].toInt() and 0xFF
        val b1 = raw[1].toInt() and 0xFF
        b0 == 10 ||
          (b0 == 172 && (b1 and 0xF0) == 16) ||
          (b0 == 192 && b1 == 168)
      }
      16 -> {
        val b0 = raw[0].toInt() and 0xFF
        val b1 = raw[1].toInt() and 0xFF
        (b0 and 0xFE) == 0xFC ||
          (b0 == 0xFE && (b1 and 0xC0) == 0x80)
      }
      else -> false
    }
  }

  fun isRawAddressAllowed(bytes: ByteArray, access: LocalServerAccess): Boolean = when (access) {
    LocalServerAccess.LOOPBACK -> isLoopbackRaw(bytes)
    LocalServerAccess.TAILSCALE -> isLoopbackRaw(bytes) || isTailscaleRaw(bytes)
    LocalServerAccess.LAN -> isLoopbackRaw(bytes) || isTailscaleRaw(bytes) || isLanRaw(bytes)
  }

  fun isPeerAllowed(address: InetAddress, access: LocalServerAccess): Boolean =
    isRawAddressAllowed(address.address, access)

  fun isLoopbackPeer(address: InetAddress?): Boolean =
    address != null && isLoopbackRaw(address.address)

  fun parseIpv4Literal(host: String): ByteArray? {
    if (host.isEmpty() || host.length > 15) return null
    val parts = host.split('.')
    if (parts.size != 4) return null
    val out = ByteArray(4)
    for (i in 0 until 4) {
      val part = parts[i]
      if (part.isEmpty() || part.length > 3) return null
      if (part.length > 1 && part[0] == '0') return null
      var value = 0
      for (ch in part) {
        if (ch !in '0'..'9') return null
        value = value * 10 + (ch - '0')
      }
      if (value > 255) return null
      out[i] = value.toByte()
    }
    return out
  }

  fun parseIpv6Literal(host: String): ByteArray? {
    if (host.isEmpty() || host.length > 45) return null
    for (ch in host) {
      val ok = (ch in '0'..'9') || (ch in 'a'..'f') || (ch in 'A'..'F') || ch == ':' || ch == '.'
      if (!ok) return null
    }

    val doubleColon = host.indexOf("::")
    val groups = if (doubleColon >= 0) {
      if (host.indexOf("::", doubleColon + 2) >= 0) return null
      val leftStr = host.substring(0, doubleColon)
      val rightStr = host.substring(doubleColon + 2)
      val left = if (leftStr.isEmpty()) {
        emptyList()
      } else {
        parseIpv6Groups(leftStr, allowIpv4Tail = false) ?: return null
      }
      val right = if (rightStr.isEmpty()) {
        emptyList()
      } else {
        parseIpv6Groups(rightStr, allowIpv4Tail = true) ?: return null
      }
      val missing = 8 - left.size - right.size
      if (missing < 1) return null
      val combined = ArrayList<Int>(8)
      combined.addAll(left)
      repeat(missing) { combined.add(0) }
      combined.addAll(right)
      combined
    } else {
      val parsed = parseIpv6Groups(host, allowIpv4Tail = true) ?: return null
      if (parsed.size != 8) return null
      parsed
    }

    val bytes = ByteArray(16)
    for (i in 0 until 8) {
      val group = groups[i]
      bytes[i * 2] = ((group ushr 8) and 0xFF).toByte()
      bytes[i * 2 + 1] = (group and 0xFF).toByte()
    }
    return bytes
  }

  fun isTailscaleMagicDnsHost(host: String): Boolean {
    if (host.isEmpty() || host.length > MAX_DNS_NAME_LENGTH) return false
    val lower = host.lowercase()
    if (!lower.endsWith(TAILSCALE_DNS_SUFFIX)) return false
    if (lower.length <= TAILSCALE_DNS_SUFFIX.length) return false
    val labels = lower.split('.')
    if (labels.size < 3) return false
    for (label in labels) {
      if (label.isEmpty() || label.length > MAX_DNS_LABEL_LENGTH) return false
      if (!isAsciiAlnum(label.first()) || !isAsciiAlnum(label.last())) return false
      for (ch in label) {
        if (!isAsciiAlnum(ch) && ch != '-') return false
      }
    }
    return true
  }

  private fun parseIpv6Groups(part: String, allowIpv4Tail: Boolean): List<Int>? {
    val segments = part.split(':')
    val groups = ArrayList<Int>(8)
    for (i in segments.indices) {
      val segment = segments[i]
      if (segment.isEmpty()) return null
      if (segment.contains('.')) {
        if (!allowIpv4Tail || i != segments.lastIndex) return null
        val v4 = parseIpv4Literal(segment) ?: return null
        val b0 = v4[0].toInt() and 0xFF
        val b1 = v4[1].toInt() and 0xFF
        val b2 = v4[2].toInt() and 0xFF
        val b3 = v4[3].toInt() and 0xFF
        groups.add((b0 shl 8) or b1)
        groups.add((b2 shl 8) or b3)
      } else {
        if (segment.length > 4) return null
        var value = 0
        for (ch in segment) {
          val digit = hexValue(ch)
          if (digit < 0) return null
          value = (value shl 4) or digit
        }
        groups.add(value)
      }
    }
    return groups
  }

  private fun hexValue(ch: Char): Int = when (ch) {
    in '0'..'9' -> ch - '0'
    in 'a'..'f' -> ch - 'a' + 10
    in 'A'..'F' -> ch - 'A' + 10
    else -> -1
  }

  private fun isAsciiAlnum(ch: Char): Boolean =
    (ch in '0'..'9') || (ch in 'a'..'z')
}
