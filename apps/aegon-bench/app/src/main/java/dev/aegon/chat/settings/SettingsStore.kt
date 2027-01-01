package dev.aegon.chat.settings

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.doublePreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.ActiveModelPreference
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import java.security.SecureRandom
import java.util.Base64
import java.util.concurrent.atomic.AtomicReference

private val Context.aegonSettingsDataStore: DataStore<Preferences> by preferencesDataStore(
  name = "aegon_chat_settings",
)

enum class ThemeMode { DARK, LIGHT }

enum class LocalServerAccess { LOOPBACK, TAILSCALE, LAN }

object LocalServerToken {
  const val PREFIX = "aegon_"
  private const val RANDOM_BYTES = 32
  private val secureRandom = SecureRandom()

  fun generate(): String {
    val bytes = ByteArray(RANDOM_BYTES)
    secureRandom.nextBytes(bytes)
    return PREFIX + Base64.getUrlEncoder().withoutPadding().encodeToString(bytes)
  }
}

fun contextLabel(choice: Int): String = when {
  choice == AppSettings.CONTEXT_MAX -> "Max"
  choice % 1024 == 0 -> "${choice / 1024}K"
  else -> "$choice"
}

data class AppSettings(
  val theme: ThemeMode = ThemeMode.DARK,
  val backend: Backend = Backend.AUTO,
  val temperature: Double = DEFAULT_TEMPERATURE,
  val maxOutputTokens: Int = DEFAULT_MAX_OUTPUT_TOKENS,
  val contextSize: Int = DEFAULT_CONTEXT_SIZE,
  val speculativeDecoding: Boolean = DEFAULT_SPECULATIVE,
  val chatTemplate: ChatTemplateFamily = ChatTemplateFamily.AUTO,
  val systemPrompt: String = "",
  val profile: PackProfile = PackProfile.DEFAULT,
  val activeModelId: String? = null,
  val localServerPort: Int = DEFAULT_LOCAL_SERVER_PORT,
  val localServerAccess: LocalServerAccess = LocalServerAccess.LOOPBACK,
  val localServerToken: String = "",
  val loops: Int = DEFAULT_LOOPS,
  val contextOverrides: Map<String, Int> = emptyMap(),
  val lastFitContexts: Map<String, Int> = emptyMap(),
) {
  fun contextChoice(modelId: String?): Int = modelId?.let { contextOverrides[it] } ?: contextSize

  fun hasContextOverride(modelId: String?): Boolean = modelId != null && modelId in contextOverrides

  fun lastFitContext(modelId: String?): Int? = modelId?.let { lastFitContexts[it] }

  companion object {
    const val DEFAULT_TEMPERATURE = 0.7
    const val MIN_TEMPERATURE = 0.0
    const val MAX_TEMPERATURE = 1.5

    const val DEFAULT_MAX_OUTPUT_TOKENS = AegonEngine.DEFAULT_MAX_TOKENS
    const val MIN_OUTPUT_TOKENS = 64
    const val MAX_OUTPUT_TOKENS = 4096
    val PRESET_OUTPUT_LENGTHS = listOf(256, 512, 1024, 2048)

    const val DEFAULT_CONTEXT_SIZE = AegonEngine.DEFAULT_CONTEXT_LEN
    const val MIN_CONTEXT_SIZE = 512
    const val MAX_CONTEXT_SIZE = 32768
    const val CONTEXT_MAX = Int.MAX_VALUE
    val PRESET_CONTEXT_SIZES = listOf(2048, 4096, 8192, 16384, 32768)
    val CONTEXT_CHOICES = PRESET_CONTEXT_SIZES + CONTEXT_MAX

    fun normalizeContextChoice(value: Int): Int =
      if (value == CONTEXT_MAX) CONTEXT_MAX else value.coerceIn(MIN_CONTEXT_SIZE, MAX_CONTEXT_SIZE)

    const val DEFAULT_SPECULATIVE = true

    const val DEFAULT_LOCAL_SERVER_PORT = 8080
    const val MIN_LOCAL_SERVER_PORT = 1024
    const val MAX_LOCAL_SERVER_PORT = 65535

    const val DEFAULT_LOOPS = 2
    const val MIN_LOOPS = 1
    const val MAX_LOOPS = 4
    val PRESET_LOOPS = listOf(1, 2, 3, 4)
  }
}

object SettingsKeys {
  const val CONTEXT_OVERRIDE_PREFIX = "context_size:"
  const val LAST_FIT_CONTEXT_PREFIX = "last_fit_context:"

  val THEME = stringPreferencesKey("theme")
  val BACKEND = stringPreferencesKey("backend")
  val TEMPERATURE = doublePreferencesKey("temperature")
  val MAX_OUTPUT_TOKENS = intPreferencesKey("max_output_tokens")
  val CONTEXT_SIZE = intPreferencesKey("context_size")
  val SPECULATIVE_DECODING = booleanPreferencesKey("speculative_decoding")
  val CHAT_TEMPLATE = stringPreferencesKey("chat_template")
  val SYSTEM_PROMPT = stringPreferencesKey("system_prompt")
  val DOWNLOAD_PACK_CHOICE = stringPreferencesKey("download_pack_choice")
  val ACTIVE_MODEL_ID = stringPreferencesKey("active_model_id")
  val LOCAL_SERVER_PORT = intPreferencesKey("local_server_port")
  val LOCAL_SERVER_ACCESS = stringPreferencesKey("local_server_access")
  val LOCAL_SERVER_TOKEN = stringPreferencesKey("local_server_token")
  val LOOPS = intPreferencesKey("loops")

  fun contextOverrideKey(modelId: String) = intPreferencesKey("$CONTEXT_OVERRIDE_PREFIX$modelId")
  fun lastFitContextKey(modelId: String) = intPreferencesKey("$LAST_FIT_CONTEXT_PREFIX$modelId")
}

object SettingsMapper {
  fun fromPreferences(prefs: Preferences): AppSettings {
    val theme = ThemeMode.entries
      .firstOrNull { it.name.equals(prefs[SettingsKeys.THEME], ignoreCase = true) }
      ?: ThemeMode.DARK

    val backend = Backend.entries
      .firstOrNull { it.name.equals(prefs[SettingsKeys.BACKEND], ignoreCase = true) }
      ?: Backend.AUTO

    val temperature = (prefs[SettingsKeys.TEMPERATURE] ?: AppSettings.DEFAULT_TEMPERATURE)
      .takeIf { it.isFinite() }
      ?.coerceIn(AppSettings.MIN_TEMPERATURE, AppSettings.MAX_TEMPERATURE)
      ?: AppSettings.DEFAULT_TEMPERATURE

    val maxOutputTokens = (prefs[SettingsKeys.MAX_OUTPUT_TOKENS] ?: AppSettings.DEFAULT_MAX_OUTPUT_TOKENS)
      .coerceIn(AppSettings.MIN_OUTPUT_TOKENS, AppSettings.MAX_OUTPUT_TOKENS)

    val contextSize = AppSettings.normalizeContextChoice(
      prefs[SettingsKeys.CONTEXT_SIZE] ?: AppSettings.DEFAULT_CONTEXT_SIZE,
    )

    val contextOverrides = LinkedHashMap<String, Int>()
    val lastFitContexts = LinkedHashMap<String, Int>()
    for ((key, value) in prefs.asMap()) {
      if (value !is Int) continue
      when {
        key.name.startsWith(SettingsKeys.CONTEXT_OVERRIDE_PREFIX) -> {
          val modelId = key.name.removePrefix(SettingsKeys.CONTEXT_OVERRIDE_PREFIX)
          if (modelId.isNotBlank()) {
            contextOverrides[modelId] = AppSettings.normalizeContextChoice(value)
          }
        }
        key.name.startsWith(SettingsKeys.LAST_FIT_CONTEXT_PREFIX) -> {
          val modelId = key.name.removePrefix(SettingsKeys.LAST_FIT_CONTEXT_PREFIX)
          if (modelId.isNotBlank() && value > 0) {
            lastFitContexts[modelId] = value
          }
        }
      }
    }

    val speculative = prefs[SettingsKeys.SPECULATIVE_DECODING] ?: AppSettings.DEFAULT_SPECULATIVE

    val template = ChatTemplateFamily.entries
      .firstOrNull { it.name.equals(prefs[SettingsKeys.CHAT_TEMPLATE], ignoreCase = true) }
      ?: ChatTemplateFamily.AUTO

    val systemPrompt = prefs[SettingsKeys.SYSTEM_PROMPT] ?: ""
    val profile = PackProfile.fromStored(prefs[SettingsKeys.DOWNLOAD_PACK_CHOICE])
    val activeModelId = prefs[SettingsKeys.ACTIVE_MODEL_ID]?.takeIf { it.isNotBlank() }
    val localServerPort = prefs[SettingsKeys.LOCAL_SERVER_PORT]
      ?.takeIf { it in AppSettings.MIN_LOCAL_SERVER_PORT..AppSettings.MAX_LOCAL_SERVER_PORT }
      ?: AppSettings.DEFAULT_LOCAL_SERVER_PORT
    val localServerAccess = LocalServerAccess.entries
      .firstOrNull { it.name.equals(prefs[SettingsKeys.LOCAL_SERVER_ACCESS], ignoreCase = true) }
      ?: LocalServerAccess.LOOPBACK
    val localServerToken = prefs[SettingsKeys.LOCAL_SERVER_TOKEN]?.trim().orEmpty()
    val loops = (prefs[SettingsKeys.LOOPS] ?: AppSettings.DEFAULT_LOOPS)
      .coerceIn(AppSettings.MIN_LOOPS, AppSettings.MAX_LOOPS)

    return AppSettings(
      theme = theme,
      backend = backend,
      temperature = temperature,
      maxOutputTokens = maxOutputTokens,
      contextSize = contextSize,
      speculativeDecoding = speculative,
      chatTemplate = template,
      systemPrompt = systemPrompt,
      profile = profile,
      activeModelId = activeModelId,
      localServerPort = localServerPort,
      localServerAccess = localServerAccess,
      localServerToken = localServerToken,
      loops = loops,
      contextOverrides = contextOverrides,
      lastFitContexts = lastFitContexts,
    )
  }

  fun requiresEngineReload(previous: AppSettings, updated: AppSettings): Boolean =
    previous.backend != updated.backend ||
      previous.speculativeDecoding != updated.speculativeDecoding

  fun requiresSessionReset(previous: AppSettings, updated: AppSettings): Boolean =
    requiresEngineReload(previous, updated) ||
      previous.temperature != updated.temperature ||
      previous.chatTemplate != updated.chatTemplate ||
      previous.systemPrompt.trim() != updated.systemPrompt.trim() ||
      previous.loops != updated.loops
}

class SettingsStore(
  private val dataStore: DataStore<Preferences>,
) {
  constructor(context: Context) : this(context.applicationContext.aegonSettingsDataStore)

  val settings: Flow<AppSettings> = dataStore.data.map(SettingsMapper::fromPreferences)

  suspend fun setTheme(theme: ThemeMode) {
    dataStore.edit { it[SettingsKeys.THEME] = theme.name }
  }

  suspend fun setBackend(backend: Backend) {
    dataStore.edit { it[SettingsKeys.BACKEND] = backend.name }
  }

  suspend fun setTemperature(value: Double) {
    val clamped = if (value.isFinite()) {
      value.coerceIn(AppSettings.MIN_TEMPERATURE, AppSettings.MAX_TEMPERATURE)
    } else {
      AppSettings.DEFAULT_TEMPERATURE
    }
    dataStore.edit { it[SettingsKeys.TEMPERATURE] = clamped }
  }

  suspend fun setMaxOutputTokens(value: Int) {
    val clamped = value.coerceIn(AppSettings.MIN_OUTPUT_TOKENS, AppSettings.MAX_OUTPUT_TOKENS)
    dataStore.edit { it[SettingsKeys.MAX_OUTPUT_TOKENS] = clamped }
  }

  suspend fun setContextSize(value: Int) {
    val normalized = AppSettings.normalizeContextChoice(value)
    dataStore.edit { it[SettingsKeys.CONTEXT_SIZE] = normalized }
  }

  suspend fun setModelContextSize(modelId: String, value: Int?) {
    if (modelId.isBlank()) return
    val key = SettingsKeys.contextOverrideKey(modelId)
    dataStore.edit { prefs ->
      if (value == null) {
        prefs.remove(key)
      } else {
        prefs[key] = AppSettings.normalizeContextChoice(value)
      }
    }
  }

  suspend fun setLastFitContext(modelId: String, tokens: Int?) {
    if (modelId.isBlank()) return
    val key = SettingsKeys.lastFitContextKey(modelId)
    dataStore.edit { prefs ->
      if (tokens == null || tokens <= 0) {
        prefs.remove(key)
      } else {
        prefs[key] = tokens
      }
    }
  }

  suspend fun clearModelContextSettings(modelId: String) {
    if (modelId.isBlank()) return
    dataStore.edit { prefs ->
      prefs.remove(SettingsKeys.contextOverrideKey(modelId))
      prefs.remove(SettingsKeys.lastFitContextKey(modelId))
    }
  }

  suspend fun setSpeculativeDecoding(enabled: Boolean) {
    dataStore.edit { it[SettingsKeys.SPECULATIVE_DECODING] = enabled }
  }

  suspend fun setChatTemplate(template: ChatTemplateFamily) {
    dataStore.edit { it[SettingsKeys.CHAT_TEMPLATE] = template.name }
  }

  suspend fun setSystemPrompt(prompt: String) {
    dataStore.edit { it[SettingsKeys.SYSTEM_PROMPT] = prompt }
  }

  suspend fun setProfile(profile: PackProfile) {
    dataStore.edit { it[SettingsKeys.DOWNLOAD_PACK_CHOICE] = profile.name }
  }

  suspend fun setActiveModelId(modelId: String?) {
    dataStore.edit { prefs ->
      if (modelId.isNullOrBlank()) {
        prefs.remove(SettingsKeys.ACTIVE_MODEL_ID)
      } else {
        prefs[SettingsKeys.ACTIVE_MODEL_ID] = modelId
      }
    }
  }

  suspend fun setLocalServerPort(port: Int) {
    val valid = port.takeIf { it in AppSettings.MIN_LOCAL_SERVER_PORT..AppSettings.MAX_LOCAL_SERVER_PORT }
      ?: AppSettings.DEFAULT_LOCAL_SERVER_PORT
    dataStore.edit { it[SettingsKeys.LOCAL_SERVER_PORT] = valid }
  }

  suspend fun setLocalServerAccess(access: LocalServerAccess): String {
    var result = ""
    dataStore.edit { prefs ->
      prefs[SettingsKeys.LOCAL_SERVER_ACCESS] = access.name
      val existing = prefs[SettingsKeys.LOCAL_SERVER_TOKEN]?.trim().orEmpty()
      result = if (access != LocalServerAccess.LOOPBACK && existing.isEmpty()) {
        LocalServerToken.generate().also { prefs[SettingsKeys.LOCAL_SERVER_TOKEN] = it }
      } else {
        existing
      }
    }
    return result
  }

  suspend fun ensureLocalServerToken(): String {
    var result = ""
    dataStore.edit { prefs ->
      val existing = prefs[SettingsKeys.LOCAL_SERVER_TOKEN]?.trim().orEmpty()
      result = existing.ifEmpty {
        LocalServerToken.generate().also { prefs[SettingsKeys.LOCAL_SERVER_TOKEN] = it }
      }
    }
    return result
  }

  suspend fun regenerateLocalServerToken(): String {
    val fresh = LocalServerToken.generate()
    dataStore.edit { prefs ->
      prefs[SettingsKeys.LOCAL_SERVER_TOKEN] = fresh
    }
    return fresh
  }

  suspend fun setLoops(value: Int) {
    val clamped = value.coerceIn(AppSettings.MIN_LOOPS, AppSettings.MAX_LOOPS)
    dataStore.edit { it[SettingsKeys.LOOPS] = clamped }
  }

  suspend fun updateAll(settings: AppSettings) {
    dataStore.edit { prefs ->
      prefs[SettingsKeys.THEME] = settings.theme.name
      prefs[SettingsKeys.BACKEND] = settings.backend.name
      prefs[SettingsKeys.TEMPERATURE] = settings.temperature.coerceIn(
        AppSettings.MIN_TEMPERATURE,
        AppSettings.MAX_TEMPERATURE,
      )
      prefs[SettingsKeys.MAX_OUTPUT_TOKENS] = settings.maxOutputTokens.coerceIn(
        AppSettings.MIN_OUTPUT_TOKENS,
        AppSettings.MAX_OUTPUT_TOKENS,
      )
      prefs[SettingsKeys.CONTEXT_SIZE] = AppSettings.normalizeContextChoice(settings.contextSize)
      val staleKeys = prefs.asMap().keys.filter { key ->
        key.name.startsWith(SettingsKeys.CONTEXT_OVERRIDE_PREFIX) ||
          key.name.startsWith(SettingsKeys.LAST_FIT_CONTEXT_PREFIX)
      }
      for (key in staleKeys) {
        prefs.remove(key)
      }
      for ((modelId, value) in settings.contextOverrides) {
        if (modelId.isNotBlank()) {
          prefs[SettingsKeys.contextOverrideKey(modelId)] = AppSettings.normalizeContextChoice(value)
        }
      }
      for ((modelId, tokens) in settings.lastFitContexts) {
        if (modelId.isNotBlank() && tokens > 0) {
          prefs[SettingsKeys.lastFitContextKey(modelId)] = tokens
        }
      }
      prefs[SettingsKeys.SPECULATIVE_DECODING] = settings.speculativeDecoding
      prefs[SettingsKeys.CHAT_TEMPLATE] = settings.chatTemplate.name
      prefs[SettingsKeys.SYSTEM_PROMPT] = settings.systemPrompt
      prefs[SettingsKeys.DOWNLOAD_PACK_CHOICE] = settings.profile.name
      if (settings.activeModelId.isNullOrBlank()) {
        prefs.remove(SettingsKeys.ACTIVE_MODEL_ID)
      } else {
        prefs[SettingsKeys.ACTIVE_MODEL_ID] = settings.activeModelId
      }
      prefs[SettingsKeys.LOCAL_SERVER_PORT] = settings.localServerPort
        .takeIf { it in AppSettings.MIN_LOCAL_SERVER_PORT..AppSettings.MAX_LOCAL_SERVER_PORT }
        ?: AppSettings.DEFAULT_LOCAL_SERVER_PORT
      prefs[SettingsKeys.LOCAL_SERVER_ACCESS] = settings.localServerAccess.name
      val normalizedToken = settings.localServerToken.trim()
      if (normalizedToken.isEmpty()) {
        prefs.remove(SettingsKeys.LOCAL_SERVER_TOKEN)
      } else {
        prefs[SettingsKeys.LOCAL_SERVER_TOKEN] = normalizedToken
      }
      prefs[SettingsKeys.LOOPS] = settings.loops.coerceIn(
        AppSettings.MIN_LOOPS,
        AppSettings.MAX_LOOPS,
      )
    }
  }
}

class CachedActiveModelPreference(
  initialId: String? = null,
  private val onPersist: (String?) -> Unit = {},
) : ActiveModelPreference {
  private val current = AtomicReference<String?>(initialId)

  override fun getActiveModelId(): String? = current.get()

  override fun setActiveModelId(modelId: String?) {
    val normalized = modelId?.takeIf { it.isNotBlank() }
    val prev = current.getAndSet(normalized)
    if (prev != normalized) {
      onPersist(normalized)
    }
  }

  fun syncFromStore(modelId: String?) {
    current.set(modelId?.takeIf { it.isNotBlank() })
  }
}
