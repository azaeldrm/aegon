package dev.aegon.chat.ui

import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.server.LocalServerState
import dev.aegon.chat.server.ServerActivity
import dev.aegon.chat.server.ServerSession
import dev.aegon.chat.settings.AppSettings

internal enum class ServerStatusTone { MUTED, ACTIVE, OK, ERROR }

internal data class ServerStatusDisplay(
  val label: String,
  val tone: ServerStatusTone,
)

/** Pure formatting and validation helpers for the Local server UI. */
internal object LocalServerSnippets {
  const val LOOPBACK_NOTE =
    "Only apps on this phone can connect. Nothing else on your network can reach this server."

  const val HEXAGON_CONTEXT_NOTE =
    "Hexagon and Hybrid read at most 2048 tokens. Switch to Vulkan in Settings for longer prompts."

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

  fun settingsRowValue(state: LocalServerState): String = when (state) {
    LocalServerState.Stopped,
    is LocalServerState.Failed,
    -> "Off"
    LocalServerState.Starting -> "Starting"
    is LocalServerState.Running -> "On · ${state.port}"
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

  /** The backend the next request will most likely use. The engine tries Hexagon first for Auto. */
  private fun expectedBackend(
    configuredBackend: Backend,
    activeModel: InstalledModel?,
    loadedBackend: Backend?,
  ): Backend {
    val backend = loadedBackend
      ?: activeModel?.let { DeviceFit.resolveChatBackend(it.vulkanOnly, configuredBackend) }
      ?: configuredBackend
    return if (backend == Backend.AUTO) Backend.HEXAGON else backend
  }

  fun shouldShowHexagonContextNote(
    configuredBackend: Backend,
    activeModel: InstalledModel?,
    loadedBackend: Backend?,
  ): Boolean {
    val backend = expectedBackend(configuredBackend, activeModel, loadedBackend)
    return backend == Backend.HEXAGON || backend == Backend.HYBRID
  }

  fun effectiveContextTokens(
    configuredContext: Int,
    configuredBackend: Backend,
    activeModel: InstalledModel?,
    loadedBackend: Backend?,
  ): Int = ServerSession.effectiveContextLimit(
    expectedBackend(configuredBackend, activeModel, loadedBackend),
    configuredContext,
  )

  fun baseUrl(port: Int): String = "http://127.0.0.1:$port/v1"

  /** Single-line streaming curl command quoted for direct paste into Termux. */
  fun curlCommand(port: Int): String =
    "curl -N http://127.0.0.1:$port/v1/chat/completions " +
      "-H 'Content-Type: application/json' " +
      "-d '{\"model\":\"default\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'"

  /**
   * Provider entry for the pi coding agent (`~/.pi/agent/models.json`, OpenAI-compatible
   * `openai-completions` provider). Strips the internal file extension so the model id matches
   * [ServerSession] lookup while keeping UI text clean.
   */
  fun piConfig(
    port: Int,
    modelId: String?,
    modelName: String?,
    contextWindow: Int,
    maxTokens: Int,
  ): String {
    val cleanId = modelId
      ?.let { if (it.endsWith(".aegon", ignoreCase = true)) it.dropLast(6) else it }
      ?.takeIf { it.isNotBlank() }
      ?: "default"
    val cleanName = modelName?.takeIf { it.isNotBlank() } ?: "Aegon active model"
    return buildString {
      appendLine("{")
      appendLine("  \"providers\": {")
      appendLine("    \"aegon\": {")
      appendLine("      \"baseUrl\": \"http://127.0.0.1:$port/v1\",")
      appendLine("      \"api\": \"openai-completions\",")
      appendLine("      \"apiKey\": \"local\",")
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
