package dev.aegon.chat.server

import dev.aegon.chat.settings.LocalServerAccess
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.InetAddress

class ServerNetworkPolicyTest {
  private fun ip4(a: Int, b: Int, c: Int, d: Int): ByteArray =
    byteArrayOf(a.toByte(), b.toByte(), c.toByte(), d.toByte())

  private fun v4Mapped(a: Int, b: Int, c: Int, d: Int): ByteArray = byteArrayOf(
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0xFF.toByte(), 0xFF.toByte(),
    a.toByte(), b.toByte(), c.toByte(), d.toByte(),
  )

  private fun ip6(literal: String): ByteArray =
    assertNotNull("Expected valid IPv6 literal: $literal", ServerNetworkPolicy.parseIpv6Literal(literal))
      .let { ServerNetworkPolicy.parseIpv6Literal(literal)!! }

  @Test
  fun unwrapsOnlyIpv4MappedIpv6Addresses() {
    assertArrayEquals(ip4(127, 0, 0, 1), ServerNetworkPolicy.unwrapIpv4Mapped(v4Mapped(127, 0, 0, 1)))
    assertArrayEquals(ip4(100, 64, 1, 2), ServerNetworkPolicy.unwrapIpv4Mapped(v4Mapped(100, 64, 1, 2)))
    assertArrayEquals(ip4(192, 168, 1, 10), ServerNetworkPolicy.unwrapIpv4Mapped(ip4(192, 168, 1, 10)))
    val loopbackV6 = ip6("::1")
    assertArrayEquals(loopbackV6, ServerNetworkPolicy.unwrapIpv4Mapped(loopbackV6))
    val v4Compat = ip6("::127.0.0.1")
    assertEquals(16, ServerNetworkPolicy.unwrapIpv4Mapped(v4Compat).size)
  }

  @Test
  fun loopbackCidrAndBoundaries() {
    assertTrue(ServerNetworkPolicy.isLoopbackRaw(ip4(127, 0, 0, 0)))
    assertTrue(ServerNetworkPolicy.isLoopbackRaw(ip4(127, 0, 0, 1)))
    assertTrue(ServerNetworkPolicy.isLoopbackRaw(ip4(127, 255, 255, 255)))
    assertTrue(ServerNetworkPolicy.isLoopbackRaw(ip6("::1")))
    assertTrue(ServerNetworkPolicy.isLoopbackRaw(v4Mapped(127, 0, 0, 1)))
    assertTrue(ServerNetworkPolicy.isLoopbackRaw(ip6("::ffff:127.0.0.1")))
    assertTrue(ServerNetworkPolicy.isLoopbackRaw(ip6("::ffff:127.0.0.2")))

    assertFalse(ServerNetworkPolicy.isLoopbackRaw(ip4(126, 255, 255, 255)))
    assertFalse(ServerNetworkPolicy.isLoopbackRaw(ip4(128, 0, 0, 0)))
    assertFalse(ServerNetworkPolicy.isLoopbackRaw(ip4(0, 0, 0, 0)))
    assertFalse(ServerNetworkPolicy.isLoopbackRaw(ip6("::")))
    assertFalse(ServerNetworkPolicy.isLoopbackRaw(ip6("::2")))
    assertFalse(ServerNetworkPolicy.isLoopbackRaw(ip4(100, 64, 0, 1)))

    assertTrue(ServerNetworkPolicy.isStrictIpv4LoopbackRaw(ip4(127, 0, 0, 1)))
    assertTrue(ServerNetworkPolicy.isStrictIpv4LoopbackRaw(v4Mapped(127, 0, 0, 1)))
    assertFalse(ServerNetworkPolicy.isStrictIpv4LoopbackRaw(ip4(127, 0, 0, 2)))
    assertFalse(ServerNetworkPolicy.isStrictIpv4LoopbackRaw(ip6("::1")))
  }

  @Test
  fun tailscaleCidrAndBoundaries() {
    assertTrue(ServerNetworkPolicy.isTailscaleRaw(ip4(100, 64, 0, 0)))
    assertTrue(ServerNetworkPolicy.isTailscaleRaw(ip4(100, 100, 100, 100)))
    assertTrue(ServerNetworkPolicy.isTailscaleRaw(ip4(100, 127, 255, 255)))
    assertTrue(ServerNetworkPolicy.isTailscaleRaw(v4Mapped(100, 64, 1, 2)))
    assertTrue(ServerNetworkPolicy.isTailscaleRaw(ip6("::ffff:100.64.1.2")))
    assertTrue(ServerNetworkPolicy.isTailscaleRaw(ip6("fd7a:115c:a1e0::1")))
    assertTrue(ServerNetworkPolicy.isTailscaleRaw(ip6("fd7a:115c:a1e0:ffff:ffff:ffff:ffff:ffff")))

    assertFalse(ServerNetworkPolicy.isTailscaleRaw(ip4(100, 63, 255, 255)))
    assertFalse(ServerNetworkPolicy.isTailscaleRaw(ip4(100, 128, 0, 0)))
    assertFalse(ServerNetworkPolicy.isTailscaleRaw(ip6("fd7a:115c:a1e1::1")))
    assertFalse(ServerNetworkPolicy.isTailscaleRaw(ip4(192, 168, 1, 1)))
    assertFalse(ServerNetworkPolicy.isTailscaleRaw(ip4(8, 8, 8, 8)))
  }

  @Test
  fun lanCidrAndBoundaries() {
    assertTrue(ServerNetworkPolicy.isLanRaw(ip4(10, 0, 0, 0)))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip4(10, 255, 255, 255)))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip4(172, 16, 0, 0)))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip4(172, 31, 255, 255)))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip4(192, 168, 0, 0)))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip4(192, 168, 255, 255)))
    assertTrue(ServerNetworkPolicy.isLanRaw(v4Mapped(192, 168, 1, 10)))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip6("::ffff:192.168.1.10")))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip6("fc00::1")))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip6("fd00::1")))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip6("fe80::1")))
    assertTrue(ServerNetworkPolicy.isLanRaw(ip6("febf::1")))

    assertFalse(ServerNetworkPolicy.isLanRaw(ip4(172, 15, 255, 255)))
    assertFalse(ServerNetworkPolicy.isLanRaw(ip4(172, 32, 0, 0)))
    assertFalse(ServerNetworkPolicy.isLanRaw(ip4(192, 167, 255, 255)))
    assertFalse(ServerNetworkPolicy.isLanRaw(ip4(192, 169, 0, 0)))
    assertFalse(ServerNetworkPolicy.isLanRaw(ip6("fec0::1")))
    assertFalse(ServerNetworkPolicy.isLanRaw(ip4(8, 8, 8, 8)))
    assertFalse(ServerNetworkPolicy.isLanRaw(ip4(1, 1, 1, 1)))
    assertFalse(ServerNetworkPolicy.isLanRaw(ip6("2001:4860:4860::8888")))
    assertFalse(ServerNetworkPolicy.isLanRaw(ip6("::ffff:8.8.8.8")))
  }

  @Test
  fun accessModesEnforceHierarchyAcrossAllAddressClasses() {
    val loopback = listOf(ip4(127, 0, 0, 1), ip6("::1"), v4Mapped(127, 0, 0, 1))
    val tailscale = listOf(ip4(100, 64, 0, 1), ip6("fd7a:115c:a1e0::1"), v4Mapped(100, 100, 100, 100))
    val lan = listOf(ip4(10, 0, 0, 5), ip4(172, 16, 0, 2), ip4(192, 168, 1, 50), ip6("fd12::1"), ip6("fe80::1"), v4Mapped(192, 168, 1, 10))
    val publicWan = listOf(ip4(8, 8, 8, 8), ip4(1, 1, 1, 1), ip4(0, 0, 0, 0), ip6("::"), ip6("2001:4860:4860::8888"), v4Mapped(8, 8, 8, 8))

    for (addr in loopback) {
      assertTrue(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.LOOPBACK))
      assertTrue(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.TAILSCALE))
      assertTrue(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.LAN))
      assertTrue(ServerNetworkPolicy.isPeerAllowed(InetAddress.getByAddress(addr), LocalServerAccess.LOOPBACK))
      assertTrue(ServerNetworkPolicy.isLoopbackPeer(InetAddress.getByAddress(addr)))
    }
    for (addr in tailscale) {
      assertFalse(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.LOOPBACK))
      assertTrue(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.TAILSCALE))
      assertTrue(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.LAN))
      assertFalse(ServerNetworkPolicy.isLoopbackPeer(InetAddress.getByAddress(addr)))
    }
    for (addr in lan) {
      assertFalse(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.LOOPBACK))
      assertFalse(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.TAILSCALE))
      assertTrue(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.LAN))
    }
    for (addr in publicWan) {
      assertFalse(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.LOOPBACK))
      assertFalse(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.TAILSCALE))
      assertFalse(ServerNetworkPolicy.isRawAddressAllowed(addr, LocalServerAccess.LAN))
    }
    assertFalse(ServerNetworkPolicy.isLoopbackPeer(null))
  }

  @Test
  fun literalParsersValidateStrictIpv4AndIpv6Forms() {
    assertArrayEquals(ip4(0, 0, 0, 0), ServerNetworkPolicy.parseIpv4Literal("0.0.0.0"))
    assertArrayEquals(ip4(100, 64, 1, 2), ServerNetworkPolicy.parseIpv4Literal("100.64.1.2"))
    assertArrayEquals(ip4(255, 255, 255, 255), ServerNetworkPolicy.parseIpv4Literal("255.255.255.255"))

    val badV4 = listOf(
      "",
      "1.2.3",
      "1.2.3.4.5",
      "01.2.3.4",
      "1.02.3.4",
      "256.0.0.1",
      "-1.0.0.1",
      "1.2.3.a",
      " 1.2.3.4",
      "1.2.3.4 ",
      "localhost",
    )
    for (s in badV4) {
      assertNull("Expected null for invalid IPv4: $s", ServerNetworkPolicy.parseIpv4Literal(s))
    }

    assertArrayEquals(ByteArray(16), ServerNetworkPolicy.parseIpv6Literal("::"))
    assertArrayEquals(ip4(127, 0, 0, 1), ServerNetworkPolicy.unwrapIpv4Mapped(ServerNetworkPolicy.parseIpv6Literal("::ffff:127.0.0.1")!!))
    assertArrayEquals(ip4(100, 64, 1, 2), ServerNetworkPolicy.unwrapIpv4Mapped(ServerNetworkPolicy.parseIpv6Literal("::FFFF:100.64.1.2")!!))
    assertEquals(16, ServerNetworkPolicy.parseIpv6Literal("2001:0db8:0000:0000:0000:ff00:0042:8329")!!.size)
    assertEquals(16, ServerNetworkPolicy.parseIpv6Literal("fd7a:115c:a1e0::1")!!.size)
    assertEquals(16, ServerNetworkPolicy.parseIpv6Literal("fe80::")!!.size)
    assertEquals(16, ServerNetworkPolicy.parseIpv6Literal("::127.0.0.1")!!.size)

    val badV6 = listOf(
      "",
      ":",
      ":::",
      "1::2::3",
      "1:2:3:4:5:6:7",
      "1:2:3:4:5:6:7:8:9",
      "1:2:3:4:5:6:7::8",
      "12345::1",
      "gggg::1",
      "[::1]",
      "fe80::1%wlan0",
      ":1:2:3:4:5:6:7",
      "1:2:3:4:5:6:7:",
      "::ffff:999.0.0.1",
      "::192.168.1.1:1",
      " ::1",
    )
    for (s in badV6) {
      assertNull("Expected null for invalid IPv6: $s", ServerNetworkPolicy.parseIpv6Literal(s))
    }
  }

  @Test
  fun magicDnsValidationAllowsValidTailscaleHostsAndRejectsSpoofs() {
    assertTrue(ServerNetworkPolicy.isTailscaleMagicDnsHost("s24-ultra.tail12345.ts.net"))
    assertTrue(ServerNetworkPolicy.isTailscaleMagicDnsHost("Phone.TS.NET"))
    assertTrue(ServerNetworkPolicy.isTailscaleMagicDnsHost("a.ts.net"))
    assertTrue(ServerNetworkPolicy.isTailscaleMagicDnsHost("a1-b2.c3.ts.net"))

    val bad = listOf(
      "",
      "ts.net",
      ".ts.net",
      "evil.com",
      "evil.ts.net.attacker.com",
      "phone.ts.net:8080",
      "phone.ts.net/path",
      "-bad.ts.net",
      "bad-.ts.net",
      "bad..ts.net",
      "bad_name.ts.net",
      "phone.ts.net ",
      "${"a".repeat(64)}.ts.net",
      "${"a".repeat(250)}.ts.net",
    )
    for (host in bad) {
      assertFalse("Expected rejection for host: $host", ServerNetworkPolicy.isTailscaleMagicDnsHost(host))
    }
  }
}
