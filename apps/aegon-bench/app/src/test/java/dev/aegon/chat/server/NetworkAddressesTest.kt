package dev.aegon.chat.server

import dev.aegon.chat.settings.LocalServerAccess
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.Inet6Address
import java.net.InetAddress

class NetworkAddressesTest {
  private fun ip4(a: Int, b: Int, c: Int, d: Int): InetAddress =
    InetAddress.getByAddress(byteArrayOf(a.toByte(), b.toByte(), c.toByte(), d.toByte()))

  private fun ip6(bytes: ByteArray, scopeName: String? = null): InetAddress =
    if (scopeName != null) {
      Inet6Address.getByAddress(null, bytes, 1)
    } else {
      InetAddress.getByAddress(bytes)
    }

  private fun tsV6Bytes(suffix: Int): ByteArray = byteArrayOf(
    0xFD.toByte(), 0x7A, 0x11, 0x5C, 0xA1.toByte(), 0xE0.toByte(),
    0, 0, 0, 0, 0, 0, 0, 0, 0, suffix.toByte(),
  )

  @Test
  fun emptyAndDownAndLoopbackInterfacesReturnEmptyResult() {
    assertEquals(DiscoveredAddresses(), NetworkAddresses.discover(emptyList()))

    val entries = listOf(
      NetworkInterfaceEntry("lo", isUp = true, isLoopback = true, addresses = listOf(ip4(127, 0, 0, 1))),
      NetworkInterfaceEntry("wlan0", isUp = false, isLoopback = false, addresses = listOf(ip4(192, 168, 1, 5))),
      NetworkInterfaceEntry("tun0", isUp = false, isLoopback = false, addresses = listOf(ip4(100, 64, 1, 2))),
    )
    assertEquals(DiscoveredAddresses(), NetworkAddresses.discover(entries))
  }

  @Test
  fun rejectsCarrierCgnatAndCellularRfc1918WhenNotVpn() {
    val entries = listOf(
      NetworkInterfaceEntry("rmnet_data0", isUp = true, isLoopback = false, addresses = listOf(ip4(100, 64, 5, 6), ip4(10, 20, 30, 40))),
      NetworkInterfaceEntry("ccmni0", isUp = true, isLoopback = false, addresses = listOf(ip4(100, 100, 1, 2), ip4(192, 168, 99, 1))),
      NetworkInterfaceEntry("wlan0", isUp = true, isLoopback = false, addresses = listOf(ip4(100, 88, 7, 8))),
    )
    val discovered = NetworkAddresses.discover(entries)
    assertNull(discovered.tailscaleIpv4)
    assertNull(discovered.tailscaleIpv6)
    assertNull(discovered.lanIpv4)
    assertTrue(discovered.reachable.isEmpty())
  }

  @Test
  fun acceptsTailscaleOnTunTailscaleUtunOrVpnFlagAndStripsIpv6Zone() {
    val entries = listOf(
      NetworkInterfaceEntry(
        name = "wlan0",
        isUp = true,
        isLoopback = false,
        addresses = listOf(ip4(100, 120, 0, 1), ip6(tsV6Bytes(9))),
      ),
      NetworkInterfaceEntry(
        name = "tun0",
        isUp = true,
        isLoopback = false,
        addresses = listOf(ip4(100, 88, 1, 2), ip6(tsV6Bytes(2), scopeName = "tun0")),
      ),
      NetworkInterfaceEntry(
        name = "wg_custom",
        isUp = true,
        isLoopback = false,
        isVpn = true,
        addresses = listOf(ip4(100, 99, 3, 4)),
      ),
    )

    val discovered = NetworkAddresses.discover(entries)
    assertEquals("100.88.1.2", discovered.tailscaleIpv4)
    assertEquals("fd7a:115c:a1e0:0:0:0:0:2", discovered.tailscaleIpv6)
    assertNull(discovered.lanIpv4)
    assertEquals(
      listOf(
        ReachableAddress(AddressKind.TAILSCALE, "100.88.1.2"),
        ReachableAddress(AddressKind.TAILSCALE, "100.99.3.4"),
      ),
      discovered.reachable,
    )

    val v6Only = NetworkAddresses.discover(
      listOf(
        NetworkInterfaceEntry("utun3", isUp = true, isLoopback = false, addresses = listOf(ip6(tsV6Bytes(7), scopeName = "utun3"))),
      ),
    )
    assertEquals(
      listOf(ReachableAddress(AddressKind.TAILSCALE, "[fd7a:115c:a1e0:0:0:0:0:7]")),
      v6Only.reachable,
    )
  }

  @Test
  fun returnsAllRankedLanAddressesExcludesCellularAndOrdersTailscaleFirst() {
    val entries = listOf(
      NetworkInterfaceEntry("rmnet_data0", isUp = true, isLoopback = false, addresses = listOf(ip4(192, 168, 99, 1))),
      NetworkInterfaceEntry("v4-rmnet_data1", isUp = true, isLoopback = false, addresses = listOf(ip4(10, 99, 0, 1))),
      NetworkInterfaceEntry("clat4", isUp = true, isLoopback = false, addresses = listOf(ip4(192, 0, 0, 4))),
      NetworkInterfaceEntry("usb0", isUp = true, isLoopback = false, addresses = listOf(ip4(192, 168, 42, 1))),
      NetworkInterfaceEntry("eth0", isUp = true, isLoopback = false, addresses = listOf(ip4(192, 168, 10, 5))),
      NetworkInterfaceEntry("wlan0", isUp = true, isLoopback = false, addresses = listOf(ip4(172, 16, 0, 5), ip4(10, 0, 0, 8), ip4(192, 168, 1, 20))),
      NetworkInterfaceEntry("tailscale0", isUp = true, isLoopback = false, addresses = listOf(ip4(100, 64, 1, 9))),
    )
    val discovered = NetworkAddresses.discover(entries)
    assertEquals("192.168.1.20", discovered.lanIpv4)
    assertEquals(
      listOf(
        ReachableAddress(AddressKind.TAILSCALE, "100.64.1.9"),
        ReachableAddress(AddressKind.LAN, "192.168.1.20"),
        ReachableAddress(AddressKind.LAN, "10.0.0.8"),
        ReachableAddress(AddressKind.LAN, "172.16.0.5"),
        ReachableAddress(AddressKind.LAN, "192.168.10.5"),
        ReachableAddress(AddressKind.LAN, "192.168.42.1"),
      ),
      discovered.reachable,
    )

    assertNull(NetworkAddresses.primaryHostFor(LocalServerAccess.LOOPBACK, discovered.reachable))
    assertEquals("100.64.1.9", NetworkAddresses.primaryHostFor(LocalServerAccess.TAILSCALE, discovered.reachable))
    assertEquals("100.64.1.9", NetworkAddresses.primaryHostFor(LocalServerAccess.LAN, discovered.reachable))

    val lanOnly = discovered.reachable.filter { it.kind == AddressKind.LAN }
    assertNull(NetworkAddresses.primaryHostFor(LocalServerAccess.TAILSCALE, lanOnly))
    assertEquals("192.168.1.20", NetworkAddresses.primaryHostFor(LocalServerAccess.LAN, lanOnly))
  }

  @Test
  fun unwrapsIpv4MappedAddressesDuringDiscovery() {
    val mappedTs = byteArrayOf(
      0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0xFF.toByte(), 0xFF.toByte(),
      100, 64, 5, 6,
    )
    val mappedLan = byteArrayOf(
      0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0xFF.toByte(), 0xFF.toByte(),
      192.toByte(), 168.toByte(), 0, 42,
    )
    val discovered = NetworkAddresses.discover(
      listOf(
        NetworkInterfaceEntry("tailscale0", isUp = true, isLoopback = false, addresses = listOf(ip6(mappedTs))),
        NetworkInterfaceEntry("wlan0", isUp = true, isLoopback = false, addresses = listOf(ip6(mappedLan))),
      ),
    )
    assertEquals("100.64.5.6", discovered.tailscaleIpv4)
    assertEquals("192.168.0.42", discovered.lanIpv4)
  }

  @Test
  fun acceptedSocketCheckBlocksCarrierCgnatAndCellularLanWhileAllowingVpn() {
    val ifLookup: (InetAddress) -> String? = { addr ->
      when (addr.hostAddress.orEmpty()) {
        "100.64.1.1" -> "rmnet_data0"
        "100.64.2.2" -> "tun0"
        "100.64.3.3" -> "wg_vpn"
        "10.10.10.2" -> "rmnet_data0"
        "192.168.1.20" -> "wlan0"
        else -> null
      }
    }

    assertTrue(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(127, 0, 0, 1),
        localAddr = ip4(127, 0, 0, 1),
        access = LocalServerAccess.LOOPBACK,
        interfaceNameLookup = ifLookup,
      ),
    )
    assertFalse(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(100, 64, 9, 9),
        localAddr = ip4(100, 64, 1, 1),
        access = LocalServerAccess.TAILSCALE,
        interfaceNameLookup = ifLookup,
      ),
    )
    assertFalse(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(100, 64, 9, 9),
        localAddr = ip4(100, 64, 1, 1),
        access = LocalServerAccess.LAN,
        interfaceNameLookup = ifLookup,
      ),
    )
    assertTrue(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(100, 64, 9, 9),
        localAddr = ip4(100, 64, 2, 2),
        access = LocalServerAccess.TAILSCALE,
        interfaceNameLookup = ifLookup,
      ),
    )
    assertTrue(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(100, 64, 9, 9),
        localAddr = ip4(100, 64, 3, 3),
        access = LocalServerAccess.TAILSCALE,
        vpnAddresses = setOf("100.64.3.3"),
        interfaceNameLookup = ifLookup,
      ),
    )
    assertFalse(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(10, 10, 10, 99),
        localAddr = ip4(10, 10, 10, 2),
        access = LocalServerAccess.LAN,
        interfaceNameLookup = ifLookup,
      ),
    )
    assertTrue(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(192, 168, 1, 55),
        localAddr = ip4(192, 168, 1, 20),
        access = LocalServerAccess.LAN,
        interfaceNameLookup = ifLookup,
      ),
    )
    assertFalse(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(192, 168, 1, 55),
        localAddr = ip4(192, 168, 1, 20),
        access = LocalServerAccess.TAILSCALE,
        interfaceNameLookup = ifLookup,
      ),
    )
    assertFalse(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(192, 168, 1, 55),
        localAddr = null,
        access = LocalServerAccess.LAN,
        interfaceNameLookup = ifLookup,
      ),
    )
    assertFalse(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(192, 168, 1, 55),
        localAddr = ip4(192, 168, 1, 99),
        access = LocalServerAccess.LAN,
        interfaceNameLookup = ifLookup,
      ),
    )
    assertFalse(
      NetworkAddresses.isAcceptedSocketAllowed(
        remoteAddr = ip4(192, 168, 1, 55),
        localAddr = ip4(8, 8, 8, 8),
        access = LocalServerAccess.LAN,
        interfaceNameLookup = { "wlan0" },
      ),
    )
  }
}
