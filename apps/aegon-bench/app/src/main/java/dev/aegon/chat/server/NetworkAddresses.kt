package dev.aegon.chat.server

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import dev.aegon.chat.settings.LocalServerAccess
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.net.InetAddress
import java.net.NetworkInterface
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

internal enum class AddressKind { TAILSCALE, LAN }

internal data class ReachableAddress(
  val kind: AddressKind,
  val host: String,
)

internal data class NetworkInterfaceEntry(
  val name: String,
  val isUp: Boolean,
  val isLoopback: Boolean,
  val addresses: List<InetAddress>,
  val isVpn: Boolean = false,
)

internal data class DiscoveredAddresses(
  val tailscaleIpv4: String? = null,
  val tailscaleIpv6: String? = null,
  val lanIpv4: String? = null,
  val reachable: List<ReachableAddress> = emptyList(),
)

internal object NetworkAddresses {
  private data class RankedAddress(
    val primaryRank: Int,
    val secondaryRank: Int,
    val interfaceName: String,
    val address: String,
  ) : Comparable<RankedAddress> {
    override fun compareTo(other: RankedAddress): Int {
      if (primaryRank != other.primaryRank) return primaryRank.compareTo(other.primaryRank)
      if (secondaryRank != other.secondaryRank) return secondaryRank.compareTo(other.secondaryRank)
      val byName = interfaceName.compareTo(other.interfaceName)
      if (byName != 0) return byName
      return address.compareTo(other.address)
    }
  }

  fun isTailscaleInterfaceName(name: String): Boolean {
    val lower = name.lowercase()
    return lower.startsWith("tailscale") || lower.startsWith("tun") || lower.startsWith("utun")
  }

  fun isCellularInterfaceName(name: String): Boolean {
    val lower = name.lowercase()
    return lower.startsWith("rmnet") ||
      lower.startsWith("ccmni") ||
      lower.startsWith("pdp") ||
      lower.startsWith("wwan") ||
      lower.startsWith("v4-rmnet") ||
      lower.startsWith("clat")
  }

  fun primaryHostFor(access: LocalServerAccess, addresses: List<ReachableAddress>): String? = when (access) {
    LocalServerAccess.LOOPBACK -> null
    LocalServerAccess.TAILSCALE -> addresses.firstOrNull { it.kind == AddressKind.TAILSCALE }?.host
    LocalServerAccess.LAN -> addresses.sortedBy { it.kind }.firstOrNull()?.host
  }

  fun lookupInterfaceName(addr: InetAddress): String? = runCatching {
    NetworkInterface.getByInetAddress(addr)?.name
  }.getOrNull()

  fun isLocalTailscaleVpnAddress(
    localAddr: InetAddress?,
    vpnAddresses: Set<String> = emptySet(),
    interfaceNameLookup: (InetAddress) -> String? = ::lookupInterfaceName,
  ): Boolean {
    if (localAddr == null) return false
    val raw = ServerNetworkPolicy.unwrapIpv4Mapped(localAddr.address)
    if (!ServerNetworkPolicy.isTailscaleRaw(raw)) return false
    val formatted = formatAddress(raw) ?: return false
    if (formatted in vpnAddresses) return true
    val unwrappedAddr = runCatching { InetAddress.getByAddress(raw) }.getOrNull() ?: return false
    return interfaceNameLookup(unwrappedAddr)?.let(::isTailscaleInterfaceName) == true
  }

  fun isLocalNonCellularLanAddress(
    localAddr: InetAddress?,
    interfaceNameLookup: (InetAddress) -> String? = ::lookupInterfaceName,
  ): Boolean {
    if (localAddr == null) return false
    val raw = ServerNetworkPolicy.unwrapIpv4Mapped(localAddr.address)
    if (!ServerNetworkPolicy.isLanRaw(raw)) return false
    val unwrappedAddr = runCatching { InetAddress.getByAddress(raw) }.getOrNull() ?: return false
    val ifaceName = interfaceNameLookup(localAddr) ?: interfaceNameLookup(unwrappedAddr)
    if (ifaceName.isNullOrBlank()) return false
    return !isCellularInterfaceName(ifaceName)
  }

  fun isAcceptedSocketAllowed(
    remoteAddr: InetAddress?,
    localAddr: InetAddress?,
    access: LocalServerAccess,
    vpnAddresses: Set<String> = emptySet(),
    interfaceNameLookup: (InetAddress) -> String? = ::lookupInterfaceName,
  ): Boolean {
    if (remoteAddr == null) return false
    if (ServerNetworkPolicy.isLoopbackPeer(remoteAddr)) return true
    return when (access) {
      LocalServerAccess.LOOPBACK -> false
      LocalServerAccess.TAILSCALE ->
        ServerNetworkPolicy.isTailscaleRaw(remoteAddr.address) &&
          isLocalTailscaleVpnAddress(localAddr, vpnAddresses, interfaceNameLookup)
      LocalServerAccess.LAN -> {
        if (ServerNetworkPolicy.isTailscaleRaw(remoteAddr.address)) {
          isLocalTailscaleVpnAddress(localAddr, vpnAddresses, interfaceNameLookup)
        } else if (ServerNetworkPolicy.isLanRaw(remoteAddr.address)) {
          isLocalNonCellularLanAddress(localAddr, interfaceNameLookup)
        } else {
          false
        }
      }
    }
  }

  fun discover(interfaces: List<NetworkInterfaceEntry>): DiscoveredAddresses {
    val tailscaleV4 = ArrayList<RankedAddress>()
    val tailscaleV6 = ArrayList<RankedAddress>()
    val lanV4 = ArrayList<RankedAddress>()

    for (iface in interfaces) {
      if (!iface.isUp || iface.isLoopback) continue
      val lowerName = iface.name.lowercase()
      val isTailscaleIf = iface.isVpn || isTailscaleInterfaceName(lowerName)
      val isCellularIf = isCellularInterfaceName(lowerName)
      val tsRank = tailscaleInterfaceRank(lowerName)
      val lanRank = lanInterfaceRank(lowerName)

      for (addr in iface.addresses) {
        val raw = ServerNetworkPolicy.unwrapIpv4Mapped(addr.address)
        when (raw.size) {
          4 -> {
            val formatted = formatIpv4(raw)
            if (isTailscaleIf && ServerNetworkPolicy.isTailscaleRaw(raw)) {
              tailscaleV4.add(RankedAddress(tsRank, 0, lowerName, formatted))
            } else if (!isCellularIf && ServerNetworkPolicy.isLanRaw(raw)) {
              lanV4.add(RankedAddress(lanRank, lanIpv4PrefixRank(raw), lowerName, formatted))
            }
          }
          16 -> {
            if (isTailscaleIf && ServerNetworkPolicy.isTailscaleRaw(raw)) {
              val formatted = formatAddress(raw)
              if (!formatted.isNullOrBlank()) {
                tailscaleV6.add(RankedAddress(tsRank, 0, lowerName, formatted))
              }
            }
          }
        }
      }
    }

    val sortedTsV4 = tailscaleV4.sorted().map { it.address }.distinct()
    val sortedTsV6 = tailscaleV6.sorted().map { it.address }.distinct()
    val sortedLanV4 = lanV4.sorted().map { it.address }.distinct()

    val reachable = ArrayList<ReachableAddress>(sortedTsV4.size + sortedLanV4.size + 1)
    if (sortedTsV4.isNotEmpty()) {
      for (host in sortedTsV4) {
        reachable.add(ReachableAddress(AddressKind.TAILSCALE, host))
      }
    } else if (sortedTsV6.isNotEmpty()) {
      reachable.add(ReachableAddress(AddressKind.TAILSCALE, "[${sortedTsV6.first()}]"))
    }
    for (host in sortedLanV4) {
      reachable.add(ReachableAddress(AddressKind.LAN, host))
    }

    return DiscoveredAddresses(
      tailscaleIpv4 = sortedTsV4.firstOrNull(),
      tailscaleIpv6 = sortedTsV6.firstOrNull(),
      lanIpv4 = sortedLanV4.firstOrNull(),
      reachable = reachable,
    )
  }

  fun discoverFromSystem(): DiscoveredAddresses =
    discover(enumerateSystemInterfaces(vpnInterfaceNames = emptySet(), vpnAddresses = emptySet()))

  @Suppress("DEPRECATION")
  fun discoverFromContext(context: Context): Pair<DiscoveredAddresses, Set<String>> {
    val vpnIfNames = HashSet<String>()
    val vpnAddrSet = HashSet<String>()
    runCatching {
      val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return@runCatching
      for (network in cm.allNetworks) {
        val caps = cm.getNetworkCapabilities(network) ?: continue
        if (!caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN)) continue
        val lp = cm.getLinkProperties(network) ?: continue
        lp.interfaceName?.takeIf { it.isNotBlank() }?.let { vpnIfNames.add(it.lowercase()) }
        for (linkAddr in lp.linkAddresses) {
          val inet = linkAddr.address ?: continue
          val raw = ServerNetworkPolicy.unwrapIpv4Mapped(inet.address)
          formatAddress(raw)?.let { vpnAddrSet.add(it) }
        }
      }
    }
    val entries = enumerateSystemInterfaces(vpnIfNames, vpnAddrSet)
    val discovered = discover(entries)
    return discovered to vpnAddrSet
  }

  private fun enumerateSystemInterfaces(
    vpnInterfaceNames: Set<String>,
    vpnAddresses: Set<String>,
  ): List<NetworkInterfaceEntry> = runCatching {
    val entries = ArrayList<NetworkInterfaceEntry>()
    val ifaces = NetworkInterface.getNetworkInterfaces()
    while (ifaces != null && ifaces.hasMoreElements()) {
      val iface = ifaces.nextElement()
      val name = iface.name.orEmpty()
      val addrs = ArrayList<InetAddress>()
      var matchesVpnAddr = false
      val enumAddrs = iface.inetAddresses
      while (enumAddrs != null && enumAddrs.hasMoreElements()) {
        val addr = enumAddrs.nextElement()
        addrs.add(addr)
        if (!matchesVpnAddr && vpnAddresses.isNotEmpty()) {
          val raw = ServerNetworkPolicy.unwrapIpv4Mapped(addr.address)
          val formatted = formatAddress(raw)
          if (formatted != null && formatted in vpnAddresses) {
            matchesVpnAddr = true
          }
        }
      }
      entries.add(
        NetworkInterfaceEntry(
          name = name,
          isUp = iface.isUp,
          isLoopback = iface.isLoopback,
          addresses = addrs,
          isVpn = name.lowercase() in vpnInterfaceNames || matchesVpnAddr,
        ),
      )
    }
    entries
  }.getOrDefault(emptyList())

  private fun tailscaleInterfaceRank(lowerName: String): Int =
    if (isTailscaleInterfaceName(lowerName)) 0 else 1

  private fun lanInterfaceRank(lowerName: String): Int = when {
    lowerName.startsWith("wlan") -> 0
    lowerName.startsWith("eth") || lowerName.startsWith("en") || lowerName.startsWith("ap") -> 1
    else -> 2
  }

  private fun lanIpv4PrefixRank(raw: ByteArray): Int {
    val b0 = raw[0].toInt() and 0xFF
    val b1 = raw[1].toInt() and 0xFF
    return when {
      b0 == 192 && b1 == 168 -> 0
      b0 == 10 -> 1
      b0 == 172 && (b1 and 0xF0) == 16 -> 2
      else -> 3
    }
  }

  private fun formatAddress(raw: ByteArray): String? = when (raw.size) {
    4 -> formatIpv4(raw)
    16 -> runCatching {
      InetAddress.getByAddress(raw).hostAddress?.substringBefore('%')
    }.getOrNull()
    else -> null
  }

  private fun formatIpv4(raw: ByteArray): String = buildString(15) {
    append(raw[0].toInt() and 0xFF)
    append('.')
    append(raw[1].toInt() and 0xFF)
    append('.')
    append(raw[2].toInt() and 0xFF)
    append('.')
    append(raw[3].toInt() and 0xFF)
  }
}

internal class NetworkAddressMonitor(
  private val context: Context,
  private val scope: CoroutineScope,
) {
  private val initial = runCatching { NetworkAddresses.discoverFromContext(context) }
    .getOrDefault(DiscoveredAddresses() to emptySet())
  private val _addresses = MutableStateFlow(initial.first.reachable)
  private val vpnAddresses = AtomicReference(initial.second)
  private val refreshGeneration = AtomicLong(0L)
  private val publishLock = Any()
  private var appliedGeneration = 0L

  val addresses: StateFlow<List<ReachableAddress>> = _addresses.asStateFlow()

  private val callback = object : ConnectivityManager.NetworkCallback() {
    override fun onAvailable(network: Network) = refresh()
    override fun onLost(network: Network) = refresh()
    override fun onLinkPropertiesChanged(network: Network, linkProperties: android.net.LinkProperties) = refresh()
    override fun onCapabilitiesChanged(network: Network, networkCapabilities: NetworkCapabilities) = refresh()
  }

  init {
    runCatching {
      val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
      val request = NetworkRequest.Builder()
        .removeCapability(NetworkCapabilities.NET_CAPABILITY_NOT_VPN)
        .build()
      cm?.registerNetworkCallback(request, callback)
    }
  }

  fun currentVpnAddresses(): Set<String> = vpnAddresses.get()

  fun refresh() {
    val gen = refreshGeneration.incrementAndGet()
    scope.launch(Dispatchers.IO) {
      val (discovered, vpns) = runCatching { NetworkAddresses.discoverFromContext(context) }
        .getOrDefault(DiscoveredAddresses() to emptySet())
      synchronized(publishLock) {
        if (gen >= appliedGeneration) {
          appliedGeneration = gen
          vpnAddresses.set(vpns)
          _addresses.value = discovered.reachable
        }
      }
    }
  }
}
