package dev.aegon.chat.ui

import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.server.AddressKind
import dev.aegon.chat.server.LocalServerState
import dev.aegon.chat.server.ReachableAddress
import dev.aegon.chat.server.ServerActivity
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.LocalServerAccess

internal enum class ServerStatusTone { MUTED, ACTIVE, OK, ERROR }

internal data class ServerStatusDisplay(
  val label: String,
  val tone: ServerStatusTone,
)

internal object LocalServerSnippets {
  fun parsePort(raw: String): Int? =
    raw.trim().toIntOrNull()?.takeIf { it in AppSettings.MIN_LOCAL_SERVER_PORT..AppSettings.MAX_LOCAL_SERVER_PORT }

  fun portValidationError(raw: String): String? {
    val trimmed = raw.trim()
    if (trimmed.isEmpty()) {
      return "Enter a port between ${AppSettings.MIN_LOCAL_SERVER_PORT} and ${AppSettings.MAX_LOCAL_SERVER_PORT}."
    }
    return if (parsePort(trimmed) == null) {
      "Port must be between ${AppSettings.MIN_LOCAL_SERVER_PORT} and ${AppSettings.MAX_LOCAL_SERVER_PORT}."
    } else {
      null
    }
  }

  fun segmentLabel(access: LocalServerAccess): String = when (access) {
    LocalServerAccess.LOOPBACK -> "Loopback"
    LocalServerAccess.TAILSCALE -> "Tailscale"
    LocalServerAccess.LAN -> "Network"
  }

  fun settingsRowValue(state: LocalServerState): String = when (state) {
    LocalServerState.Stopped,
    is LocalServerState.Failed,
    -> "Off"
    LocalServerState.Starting -> "Starting"
    is LocalServerState.Running -> when (state.access) {
      LocalServerAccess.LOOPBACK -> "On · ${state.port}"
      LocalServerAccess.TAILSCALE -> "On · Tailscale"
      LocalServerAccess.LAN -> "On · Network"
    }
  }

  fun stoppedSwitchSubtitle(access: LocalServerAccess): String = when (access) {
    LocalServerAccess.LOOPBACK -> "OpenAI-compatible endpoint for apps on this phone"
    LocalServerAccess.TAILSCALE -> "OpenAI-compatible endpoint for your Tailscale devices"
    LocalServerAccess.LAN -> "OpenAI-compatible endpoint for devices on your network"
  }

  fun topBarSubtitle(
    access: LocalServerAccess,
    port: Int,
    primaryHost: String?,
    isMissing: Boolean,
  ): String = when {
    access == LocalServerAccess.LOOPBACK -> "127.0.0.1:$port"
    isMissing && access == LocalServerAccess.TAILSCALE -> "Tailscale · not connected"
    isMissing && access == LocalServerAccess.LAN -> "Local network · not connected"
    else -> "${primaryHost ?: "127.0.0.1"}:$port"
  }

  fun accessNote(access: LocalServerAccess): String = when (access) {
    LocalServerAccess.LOOPBACK -> "Only apps on this phone can connect. No API key needed."
    LocalServerAccess.TAILSCALE ->
      "Devices on your Tailscale network can connect with the API key below. Apps on this phone need no key."
    LocalServerAccess.LAN ->
      "Devices on your Tailscale and local networks can connect with the API key below. " +
        "Apps on this phone need no key. Local traffic is not encrypted, so use a network you trust."
  }

  fun missingAddressNote(access: LocalServerAccess): String? = when (access) {
    LocalServerAccess.LOOPBACK -> null
    LocalServerAccess.TAILSCALE ->
      "Tailscale is not connected on this phone. Open Tailscale and connect to get an address."
    LocalServerAccess.LAN ->
      "No network address found. Connect to Wi-Fi or Tailscale to get one."
  }

  fun examplesNote(access: LocalServerAccess, primary: ReachableAddress?): String? = when {
    access == LocalServerAccess.LOOPBACK -> null
    primary?.kind == AddressKind.TAILSCALE -> "Examples use the Tailscale address."
    primary?.kind == AddressKind.LAN -> "Examples use the local network address."
    access == LocalServerAccess.TAILSCALE ->
      "Examples use this phone’s address until Tailscale connects."
    else -> "Examples use this phone’s address until a network connects."
  }

  fun maskApiKey(apiKey: String): String =
    if (apiKey.length >= 4) {
      "aegon_" + "\u2022".repeat(12) + apiKey.takeLast(4)
    } else {
      "\u2022".repeat(12)
    }

  fun statusDisplay(state: LocalServerState): ServerStatusDisplay = when (state) {
    LocalServerState.Stopped -> ServerStatusDisplay("Off", ServerStatusTone.MUTED)
    LocalServerState.Starting -> ServerStatusDisplay("Starting…", ServerStatusTone.ACTIVE)
    is LocalServerState.Failed -> ServerStatusDisplay(state.message, ServerStatusTone.ERROR)
    is LocalServerState.Running -> {
      val (base, tone) = when (val a = state.activity) {
        is ServerActivity.Idle -> "Idle" to ServerStatusTone.OK
        is ServerActivity.Loading -> "Loading ${a.modelName}" to ServerStatusTone.ACTIVE
        is ServerActivity.Generating -> "Answering" to ServerStatusTone.ACTIVE
      }
      val waiting = state.activity.waiting
      val text = if (waiting > 0) "$base · $waiting waiting" else base
      ServerStatusDisplay(text, tone)
    }
  }

  fun modelContextLine(
    configuredContext: Int,
    engineState: EngineState,
  ): String = when {
    engineState.isLoaded -> "Context up to ${engineState.contextLen} tokens"
    configuredContext == AppSettings.CONTEXT_MAX -> "Context set when the model loads"
    else -> "Context up to $configuredContext tokens"
  }

  fun effectiveContextTokens(
    configuredContext: Int,
    engineState: EngineState,
    modelLimit: Int? = null,
  ): Int = when {
    engineState.isLoaded -> engineState.contextLen
    configuredContext == AppSettings.CONTEXT_MAX ->
      modelLimit?.takeIf { it > 0 } ?: AegonEngine.FALLBACK_MAX_CONTEXT
    else -> modelLimit?.takeIf { it > 0 }?.let { minOf(configuredContext, it) } ?: configuredContext
  }

  fun contextLimitNote(engineState: EngineState): String? =
    engineState.contextLimitNote()

  fun baseUrl(port: Int, host: String = "127.0.0.1"): String = "http://$host:$port/v1"

  fun curlCommand(
    port: Int,
    host: String = "127.0.0.1",
    apiKey: String? = null,
  ): String {
    val auth = if (!apiKey.isNullOrBlank()) "-H 'Authorization: Bearer $apiKey' " else ""
    return "curl -N ${baseUrl(port, host)}/chat/completions " +
      auth +
      "-H 'Content-Type: application/json' " +
      "-d '{\"model\":\"default\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'"
  }

  fun piConfig(
    port: Int,
    modelId: String?,
    modelName: String?,
    contextWindow: Int,
    maxTokens: Int,
    host: String = "127.0.0.1",
    apiKey: String? = null,
  ): String {
    val cleanId = modelId
      ?.let { if (it.endsWith(".aegon", ignoreCase = true)) it.dropLast(6) else it }
      ?.takeIf { it.isNotBlank() }
      ?: "default"
    val cleanName = modelName?.takeIf { it.isNotBlank() } ?: "Aegon active model"
    val cleanKey = apiKey?.takeIf { it.isNotBlank() } ?: "local"
    return buildString {
      appendLine("{")
      appendLine("  \"providers\": {")
      appendLine("    \"aegon\": {")
      appendLine("      \"baseUrl\": \"${baseUrl(port, host)}\",")
      appendLine("      \"api\": \"openai-completions\",")
      appendLine("      \"apiKey\": \"${escapeJson(cleanKey)}\",")
      appendLine("      \"models\": [")
      appendLine("        {")
      appendLine("          \"id\": \"${escapeJson(cleanId)}\",")
      appendLine("          \"name\": \"${escapeJson(cleanName)}\",")
      appendLine("          \"contextWindow\": $contextWindow,")
      appendLine("          \"maxTokens\": $maxTokens,")
      appendLine("          \"reasoning\": false,")
      appendLine("          \"input\": [\"text\"],")
      appendLine("          \"cost\": {")
      appendLine("            \"input\": 0,")
      appendLine("            \"output\": 0,")
      appendLine("            \"cacheRead\": 0,")
      appendLine("            \"cacheWrite\": 0")
      appendLine("          }")
      appendLine("        }")
      appendLine("      ]")
      appendLine("    }")
      appendLine("  }")
      append("}")
    }
  }

  private fun escapeJson(s: String): String = buildString(s.length) {
    for (ch in s) {
      when (ch) {
        '\\' -> append("\\\\")
        '"' -> append("\\\"")
        '\n' -> append("\\n")
        '\r' -> append("\\r")
        '\t' -> append("\\t")
        else -> append(ch)
      }
    }
  }
}
