package dev.aegon.chat.settings

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.mutablePreferencesOf
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.PackProfile
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class SettingsStoreTest {

  @get:Rule
  val tempFolder = TemporaryFolder()

  @Test
  fun emptyPreferencesMapToDefaults() {
    val settings = SettingsMapper.fromPreferences(emptyPreferences())
    assertEquals(Backend.AUTO, settings.backend)
    assertEquals(AppSettings.DEFAULT_TEMPERATURE, settings.temperature, 1e-6)
    assertEquals(AppSettings.DEFAULT_MAX_OUTPUT_TOKENS, settings.maxOutputTokens)
    assertEquals(AppSettings.DEFAULT_CONTEXT_SIZE, settings.contextSize)
    assertEquals(16384, AppSettings.DEFAULT_CONTEXT_SIZE)
    assertEquals(32768, AppSettings.MAX_CONTEXT_SIZE)
    assertEquals(listOf(2048, 4096, 8192, 16384, 32768), AppSettings.PRESET_CONTEXT_SIZES)
    assertTrue(settings.speculativeDecoding)
    assertEquals(ChatTemplateFamily.AUTO, settings.chatTemplate)
    assertEquals("", settings.systemPrompt)
    assertEquals(PackProfile.Q4, settings.profile)
    assertNull(settings.activeModelId)
    assertEquals(AppSettings.DEFAULT_LOCAL_SERVER_PORT, settings.localServerPort)
    assertEquals(LocalServerAccess.LOOPBACK, settings.localServerAccess)
    assertEquals("", settings.localServerToken)
    assertEquals(AppSettings.DEFAULT_LOOPS, settings.loops)
    assertEquals(2, AppSettings.DEFAULT_LOOPS)
    assertEquals(listOf(1, 2, 3, 4), AppSettings.PRESET_LOOPS)
  }

  @Test
  fun outOfRangeAndInvalidValuesClampAndFallbackCleanly() {
    val prefs = mutablePreferencesOf(
      SettingsKeys.BACKEND to "BOGUS_BACKEND",
      SettingsKeys.TEMPERATURE to 99.0,
      SettingsKeys.MAX_OUTPUT_TOKENS to 12,
      SettingsKeys.CONTEXT_SIZE to 999_999,
      SettingsKeys.SPECULATIVE_DECODING to false,
      SettingsKeys.CHAT_TEMPLATE to "UNKNOWN",
      SettingsKeys.DOWNLOAD_PACK_CHOICE to "INVALID",
      SettingsKeys.ACTIVE_MODEL_ID to "   ",
    )

    val settings = SettingsMapper.fromPreferences(prefs)
    assertEquals(Backend.AUTO, settings.backend)
    assertEquals(AppSettings.MAX_TEMPERATURE, settings.temperature, 1e-6)
    assertEquals(AppSettings.MIN_OUTPUT_TOKENS, settings.maxOutputTokens)
    assertEquals(AppSettings.MAX_CONTEXT_SIZE, settings.contextSize)
    assertFalse(settings.speculativeDecoding)
    assertEquals(ChatTemplateFamily.AUTO, settings.chatTemplate)
    assertEquals(PackProfile.DEFAULT, settings.profile)
    assertNull(settings.activeModelId)
  }

  @Test
  fun reloadAndSessionResetPredicatesMatchEngineSemantics() {
    val base = AppSettings()

    assertTrue(SettingsMapper.requiresEngineReload(base, base.copy(backend = Backend.HEXAGON)))
    assertTrue(SettingsMapper.requiresEngineReload(base, base.copy(backend = Backend.VULKAN)))
    assertTrue(SettingsMapper.requiresEngineReload(base, base.copy(speculativeDecoding = false)))

    assertFalse(SettingsMapper.requiresEngineReload(base, base.copy(contextSize = 8192)))
    assertFalse(
      SettingsMapper.requiresEngineReload(
        base,
        base.copy(contextOverrides = mapOf("m.aegon" to 4096)),
      ),
    )
    assertFalse(
      SettingsMapper.requiresEngineReload(
        base,
        base.copy(lastFitContexts = mapOf("m.aegon" to 12288)),
      ),
    )
    assertFalse(SettingsMapper.requiresEngineReload(base, base.copy(temperature = 0.2)))
    assertFalse(SettingsMapper.requiresEngineReload(base, base.copy(maxOutputTokens = 1024)))
    assertFalse(SettingsMapper.requiresEngineReload(base, base.copy(systemPrompt = "Be brief.")))
    assertFalse(SettingsMapper.requiresEngineReload(base, base.copy(chatTemplate = ChatTemplateFamily.GEMMA4)))
    assertFalse(SettingsMapper.requiresEngineReload(base, base.copy(loops = 4)))

    assertTrue(SettingsMapper.requiresSessionReset(base, base.copy(temperature = 0.2)))
    assertTrue(SettingsMapper.requiresSessionReset(base, base.copy(systemPrompt = "Be brief.")))
    assertTrue(SettingsMapper.requiresSessionReset(base, base.copy(chatTemplate = ChatTemplateFamily.QWEN35)))
    assertTrue(SettingsMapper.requiresSessionReset(base, base.copy(loops = 3)))
    assertFalse(SettingsMapper.requiresSessionReset(base, base.copy(contextSize = 8192)))
    assertFalse(
      SettingsMapper.requiresSessionReset(
        base,
        base.copy(contextOverrides = mapOf("m.aegon" to 4096)),
      ),
    )
    assertFalse(
      SettingsMapper.requiresSessionReset(
        base,
        base.copy(lastFitContexts = mapOf("m.aegon" to 12288)),
      ),
    )
    assertFalse(SettingsMapper.requiresSessionReset(base, base.copy(maxOutputTokens = 1024)))
    assertFalse(SettingsMapper.requiresSessionReset(base, base.copy(profile = PackProfile.Q4)))
  }

  @Test
  fun dataStoreRoundTripsAllSettings() = runTest {
    val storeFile = tempFolder.newFile("aegon_settings_test.preferences_pb")
    val dataStore = PreferenceDataStoreFactory.create(
      scope = backgroundScope,
      produceFile = { storeFile },
    )
    val store = SettingsStore(dataStore)

    store.setBackend(Backend.VULKAN)
    store.setTemperature(0.35)
    store.setMaxOutputTokens(1024)
    store.setContextSize(8192)
    store.setSpeculativeDecoding(false)
    store.setChatTemplate(ChatTemplateFamily.QWEN4)
    store.setSystemPrompt("Answer concisely.")
    store.setProfile(PackProfile.Q4)
    store.setActiveModelId("Qwen3.5-2B-q4.aegon")

    val loaded = store.settings.first()
    assertEquals(Backend.VULKAN, loaded.backend)
    assertEquals(0.35, loaded.temperature, 1e-6)
    assertEquals(1024, loaded.maxOutputTokens)
    assertEquals(8192, loaded.contextSize)
    assertFalse(loaded.speculativeDecoding)
    assertEquals(ChatTemplateFamily.QWEN4, loaded.chatTemplate)
    assertEquals("Answer concisely.", loaded.systemPrompt)
    assertEquals(PackProfile.Q4, loaded.profile)
    assertEquals("Qwen3.5-2B-q4.aegon", loaded.activeModelId)

    store.setActiveModelId(null)
    assertNull(store.settings.first().activeModelId)
  }

  @Test
  fun dataStoreRoundTripsHexagonBackendAndQ4Profile() = runTest {
    val storeFile = tempFolder.newFile("aegon_settings_hexagon_q4.preferences_pb")
    val dataStore = PreferenceDataStoreFactory.create(
      scope = backgroundScope,
      produceFile = { storeFile },
    )
    val store = SettingsStore(dataStore)

    store.setBackend(Backend.HEXAGON)
    store.setProfile(PackProfile.Q4)

    val loaded = store.settings.first()
    assertEquals(Backend.HEXAGON, loaded.backend)
    assertEquals(PackProfile.Q4, loaded.profile)
  }

  @Test
  fun storedHybridBackendFallsBackToAutoWithoutLosingOtherSettings() = runTest {
    val mapped = SettingsMapper.fromPreferences(
      mutablePreferencesOf(
        SettingsKeys.BACKEND to "HYBRID",
        SettingsKeys.THEME to ThemeMode.LIGHT.name,
        SettingsKeys.CONTEXT_SIZE to 8192,
        SettingsKeys.ACTIVE_MODEL_ID to "gemma-4-E2B-it-q4.aegon",
      ),
    )
    assertEquals(Backend.AUTO, mapped.backend)
    assertEquals(ThemeMode.LIGHT, mapped.theme)
    assertEquals(8192, mapped.contextSize)
    assertEquals("gemma-4-E2B-it-q4.aegon", mapped.activeModelId)

    val storeFile = tempFolder.newFile("aegon_settings_legacy_hybrid.preferences_pb")
    val dataStore = PreferenceDataStoreFactory.create(
      scope = backgroundScope,
      produceFile = { storeFile },
    )
    dataStore.edit { prefs ->
      prefs[SettingsKeys.BACKEND] = "HYBRID"
      prefs[SettingsKeys.TEMPERATURE] = 0.4
      prefs[SettingsKeys.MAX_OUTPUT_TOKENS] = 1024
    }
    val loaded = SettingsStore(dataStore).settings.first()
    assertEquals(Backend.AUTO, loaded.backend)
    assertEquals(0.4, loaded.temperature, 1e-6)
    assertEquals(1024, loaded.maxOutputTokens)
  }

  @Test
  fun darkIsTheDefaultThemeAndTheChoiceIsKept() = runTest {
    assertEquals(ThemeMode.DARK, SettingsMapper.fromPreferences(emptyPreferences()).theme)
    val storeFile = tempFolder.newFile("aegon_settings_theme_test.preferences_pb")
    val store = SettingsStore(
      PreferenceDataStoreFactory.create(scope = backgroundScope, produceFile = { storeFile }),
    )
    store.setTheme(ThemeMode.LIGHT)
    assertEquals(ThemeMode.LIGHT, store.settings.first().theme)
    assertFalse(SettingsMapper.requiresSessionReset(AppSettings(), AppSettings(theme = ThemeMode.LIGHT)))
  }

  @Test
  fun legacyKeepRawAndQ3SChoicesMigrateToDefaultProfile() {
    val keepRaw = mutablePreferencesOf(SettingsKeys.DOWNLOAD_PACK_CHOICE to "KEEP_RAW")
    assertEquals(PackProfile.Q4, SettingsMapper.fromPreferences(keepRaw).profile)

    val q3s = mutablePreferencesOf(SettingsKeys.DOWNLOAD_PACK_CHOICE to "Q3_S")
    assertEquals(PackProfile.Q4, SettingsMapper.fromPreferences(q3s).profile)
  }

  @Test
  fun localServerPortValidatesRoundTripsAndDoesNotReloadEngine() = runTest {
    assertEquals(
      AppSettings.DEFAULT_LOCAL_SERVER_PORT,
      SettingsMapper.fromPreferences(mutablePreferencesOf(SettingsKeys.LOCAL_SERVER_PORT to 80)).localServerPort,
    )
    assertEquals(
      AppSettings.DEFAULT_LOCAL_SERVER_PORT,
      SettingsMapper.fromPreferences(mutablePreferencesOf(SettingsKeys.LOCAL_SERVER_PORT to 70000)).localServerPort,
    )
    assertEquals(
      1024,
      SettingsMapper.fromPreferences(mutablePreferencesOf(SettingsKeys.LOCAL_SERVER_PORT to 1024)).localServerPort,
    )
    assertEquals(
      65535,
      SettingsMapper.fromPreferences(mutablePreferencesOf(SettingsKeys.LOCAL_SERVER_PORT to 65535)).localServerPort,
    )

    val base = AppSettings()
    assertFalse(SettingsMapper.requiresEngineReload(base, base.copy(localServerPort = 9090)))
    assertFalse(SettingsMapper.requiresSessionReset(base, base.copy(localServerPort = 9090)))

    val storeFile = tempFolder.newFile("aegon_settings_port_test.preferences_pb")
    val store = SettingsStore(
      PreferenceDataStoreFactory.create(scope = backgroundScope, produceFile = { storeFile }),
    )
    store.setLocalServerPort(9090)
    assertEquals(9090, store.settings.first().localServerPort)
    store.setLocalServerPort(22)
    assertEquals(AppSettings.DEFAULT_LOCAL_SERVER_PORT, store.settings.first().localServerPort)
  }

  @Test
  fun loopsSettingClampsAndRoundTrips() = runTest {
    assertEquals(
      AppSettings.MIN_LOOPS,
      SettingsMapper.fromPreferences(mutablePreferencesOf(SettingsKeys.LOOPS to 0)).loops,
    )
    assertEquals(
      AppSettings.MAX_LOOPS,
      SettingsMapper.fromPreferences(mutablePreferencesOf(SettingsKeys.LOOPS to 9)).loops,
    )

    val storeFile = tempFolder.newFile("aegon_settings_loops_test.preferences_pb")
    val store = SettingsStore(
      PreferenceDataStoreFactory.create(scope = backgroundScope, produceFile = { storeFile }),
    )
    store.setLoops(4)
    assertEquals(4, store.settings.first().loops)
    store.setLoops(0)
    assertEquals(1, store.settings.first().loops)
    store.setLoops(99)
    assertEquals(4, store.settings.first().loops)
  }

  @Test
  fun localServerAccessAndTokenPersistAutoGenerateRotateAndDoNotReloadEngine() = runTest {
    val base = AppSettings()
    assertFalse(SettingsMapper.requiresEngineReload(base, base.copy(localServerAccess = LocalServerAccess.TAILSCALE)))
    assertFalse(SettingsMapper.requiresSessionReset(base, base.copy(localServerAccess = LocalServerAccess.LAN)))
    assertFalse(SettingsMapper.requiresEngineReload(base, base.copy(localServerToken = LocalServerToken.generate())))
    assertFalse(SettingsMapper.requiresSessionReset(base, base.copy(localServerToken = LocalServerToken.generate())))

    val parsedLower = SettingsMapper.fromPreferences(
      mutablePreferencesOf(
        SettingsKeys.LOCAL_SERVER_ACCESS to "tailscale",
        SettingsKeys.LOCAL_SERVER_TOKEN to "  aegon_abc123  ",
      ),
    )
    assertEquals(LocalServerAccess.TAILSCALE, parsedLower.localServerAccess)
    assertEquals("aegon_abc123", parsedLower.localServerToken)

    val parsedBad = SettingsMapper.fromPreferences(mutablePreferencesOf(SettingsKeys.LOCAL_SERVER_ACCESS to "WAN"))
    assertEquals(LocalServerAccess.LOOPBACK, parsedBad.localServerAccess)

    val storeFile = tempFolder.newFile("aegon_settings_access_test.preferences_pb")
    val store = SettingsStore(
      PreferenceDataStoreFactory.create(scope = backgroundScope, produceFile = { storeFile }),
    )

    assertEquals("", store.setLocalServerAccess(LocalServerAccess.LOOPBACK))
    assertEquals("", store.settings.first().localServerToken)

    val generated = store.setLocalServerAccess(LocalServerAccess.TAILSCALE)
    assertTrue(generated.startsWith(LocalServerToken.PREFIX))
    assertEquals(49, generated.length)
    assertEquals(LocalServerAccess.TAILSCALE, store.settings.first().localServerAccess)
    assertEquals(generated, store.settings.first().localServerToken)

    assertEquals(generated, store.setLocalServerAccess(LocalServerAccess.LAN))
    assertEquals(LocalServerAccess.LAN, store.settings.first().localServerAccess)

    assertEquals(generated, store.setLocalServerAccess(LocalServerAccess.LOOPBACK))
    assertEquals(LocalServerAccess.LOOPBACK, store.settings.first().localServerAccess)
    assertEquals(generated, store.settings.first().localServerToken)

    val rotated = store.regenerateLocalServerToken()
    assertTrue(rotated.startsWith(LocalServerToken.PREFIX))
    assertEquals(49, rotated.length)
    assertNotEquals(generated, rotated)
    assertEquals(rotated, store.settings.first().localServerToken)

    assertEquals(rotated, store.ensureLocalServerToken())

    store.updateAll(AppSettings(localServerAccess = LocalServerAccess.LAN, localServerToken = ""))
    assertEquals(LocalServerAccess.LAN, store.settings.first().localServerAccess)
    assertEquals("", store.settings.first().localServerToken)
  }

  @Test
  fun contextMaxOverridesAndLastFitRoundTripClearAndSurviveUpdateAll() = runTest {
    assertEquals(
      listOf(2048, 4096, 8192, 16384, 32768, AppSettings.CONTEXT_MAX),
      AppSettings.CONTEXT_CHOICES,
    )
    assertEquals(AppSettings.CONTEXT_MAX, AppSettings.normalizeContextChoice(AppSettings.CONTEXT_MAX))
    assertEquals(AppSettings.MAX_CONTEXT_SIZE, AppSettings.normalizeContextChoice(999_999))
    assertEquals(AppSettings.MIN_CONTEXT_SIZE, AppSettings.normalizeContextChoice(128))
    assertEquals("Max", contextLabel(AppSettings.CONTEXT_MAX))
    assertEquals("8K", contextLabel(8192))
    assertEquals("9472", contextLabel(9472))

    val mapped = SettingsMapper.fromPreferences(
      mutablePreferencesOf(
        SettingsKeys.CONTEXT_SIZE to AppSettings.CONTEXT_MAX,
        SettingsKeys.contextOverrideKey("model-a.aegon") to 8192,
        SettingsKeys.contextOverrideKey("model-b.aegon") to AppSettings.CONTEXT_MAX,
        SettingsKeys.contextOverrideKey("model-c.aegon") to 999_999,
        SettingsKeys.lastFitContextKey("model-b.aegon") to 49152,
        SettingsKeys.lastFitContextKey("model-zero.aegon") to 0,
      ),
    )
    assertEquals(AppSettings.CONTEXT_MAX, mapped.contextSize)
    assertEquals(8192, mapped.contextChoice("model-a.aegon"))
    assertEquals(AppSettings.CONTEXT_MAX, mapped.contextChoice("model-b.aegon"))
    assertEquals(AppSettings.MAX_CONTEXT_SIZE, mapped.contextChoice("model-c.aegon"))
    assertEquals(AppSettings.CONTEXT_MAX, mapped.contextChoice("unknown.aegon"))
    assertTrue(mapped.hasContextOverride("model-a.aegon"))
    assertFalse(mapped.hasContextOverride("unknown.aegon"))
    assertEquals(49152, mapped.lastFitContext("model-b.aegon"))
    assertNull(mapped.lastFitContext("model-zero.aegon"))

    val storeFile = tempFolder.newFile("aegon_settings_context_overrides.preferences_pb")
    val store = SettingsStore(
      PreferenceDataStoreFactory.create(scope = backgroundScope, produceFile = { storeFile }),
    )
    store.setContextSize(AppSettings.CONTEXT_MAX)
    assertEquals(AppSettings.CONTEXT_MAX, store.settings.first().contextSize)

    store.setModelContextSize("model-a.aegon", 4096)
    store.setModelContextSize("model-b.aegon", AppSettings.CONTEXT_MAX)
    store.setModelContextSize("   ", 4096)
    store.setLastFitContext("model-b.aegon", 24576)
    store.setLastFitContext("model-a.aegon", 12288)
    store.setLastFitContext("   ", 8192)

    val loaded = store.settings.first()
    assertEquals(mapOf("model-a.aegon" to 4096, "model-b.aegon" to AppSettings.CONTEXT_MAX), loaded.contextOverrides)
    assertEquals(mapOf("model-a.aegon" to 12288, "model-b.aegon" to 24576), loaded.lastFitContexts)

    store.clearModelContextSettings("model-a.aegon")
    val afterClear = store.settings.first()
    assertEquals(mapOf("model-b.aegon" to AppSettings.CONTEXT_MAX), afterClear.contextOverrides)
    assertEquals(mapOf("model-b.aegon" to 24576), afterClear.lastFitContexts)

    store.setModelContextSize("model-b.aegon", null)
    store.setLastFitContext("model-b.aegon", 0)
    val afterRemove = store.settings.first()
    assertTrue(afterRemove.contextOverrides.isEmpty())
    assertTrue(afterRemove.lastFitContexts.isEmpty())

    store.setModelContextSize("stale.aegon", 2048)
    store.setLastFitContext("stale.aegon", 4096)
    store.updateAll(
      AppSettings(
        contextSize = AppSettings.CONTEXT_MAX,
        contextOverrides = mapOf("fresh.aegon" to 32768),
        lastFitContexts = mapOf("fresh.aegon" to 65536),
      ),
    )
    val afterUpdateAll = store.settings.first()
    assertEquals(AppSettings.CONTEXT_MAX, afterUpdateAll.contextSize)
    assertEquals(mapOf("fresh.aegon" to 32768), afterUpdateAll.contextOverrides)
    assertEquals(mapOf("fresh.aegon" to 65536), afterUpdateAll.lastFitContexts)
  }
}
