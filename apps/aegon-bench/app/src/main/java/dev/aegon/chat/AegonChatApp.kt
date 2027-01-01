package dev.aegon.chat

import android.app.Application
import android.content.ComponentCallbacks2
import android.content.ComponentName
import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import android.service.quicksettings.TileService
import android.util.Log
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.ProcessLifecycleOwner
import dev.aegon.chat.bench.AndroidDeviceProbe
import dev.aegon.chat.bench.BenchController
import dev.aegon.chat.bench.BenchStore
import dev.aegon.chat.bench.NativeBenchEngine
import dev.aegon.chat.chat.ChatController
import dev.aegon.chat.chat.ChatImageAttachment
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.chat.ImageDecodeException
import dev.aegon.chat.chat.ImageDecoder
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.AegonNativeLoadState
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.DspAssets
import dev.aegon.chat.engine.EngineReloadSignal
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.ByteFormat
import dev.aegon.chat.models.CatalogRepository
import dev.aegon.chat.models.CatalogState
import dev.aegon.chat.models.DownloadPackPipeline
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.DownloadStart
import dev.aegon.chat.models.DrafterStorage
import dev.aegon.chat.models.HttpUrlConnectionFetchClient
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelDownloader
import dev.aegon.chat.models.ModelStore
import dev.aegon.chat.models.ModelUrlValidator
import dev.aegon.chat.models.PendingDownload
import dev.aegon.chat.models.PipelineControl
import dev.aegon.chat.models.PipelineProgress
import dev.aegon.chat.models.PipelineResult
import dev.aegon.chat.models.TransferOrigin
import dev.aegon.chat.models.TransferView
import dev.aegon.chat.models.UserText
import dev.aegon.chat.models.shortName
import dev.aegon.chat.server.BackgroundGraceController
import dev.aegon.chat.server.EngineGate
import dev.aegon.chat.server.LocalServerControlAction
import dev.aegon.chat.server.LocalServerController
import dev.aegon.chat.server.LocalServerLifecyclePolicy
import dev.aegon.chat.server.LocalServerState
import dev.aegon.chat.server.LocalServerToggle
import dev.aegon.chat.server.LocalServerToggleResult
import dev.aegon.chat.server.NetworkAddressMonitor
import dev.aegon.chat.server.ReachableAddress
import dev.aegon.chat.server.ServerSession
import dev.aegon.chat.server.ToolTemplates
import dev.aegon.chat.service.LocalServerService
import dev.aegon.chat.service.LocalServerTileService
import dev.aegon.chat.service.ModelTransferService
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.CachedActiveModelPreference
import dev.aegon.chat.settings.LocalServerAccess
import dev.aegon.chat.settings.SettingsStore
import dev.aegon.chat.settings.ThemeMode
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.distinctUntilChangedBy
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

data class ImportTransferProgress(
  val fileName: String,
  val bytesCopied: Long,
  val totalBytes: Long?,
  val bytesPerSec: Long,
) {
  val fraction: Float?
    get() {
      val total = totalBytes ?: return null
      if (total <= 0L) return null
      return (bytesCopied.toDouble() / total.toDouble()).toFloat().coerceIn(0f, 1f)
    }

  val percent: Int?
    get() = fraction?.let { (it * 100f).toInt().coerceIn(0, 100) }
}

data class ModelManagerUiState(
  val installed: List<InstalledModel> = emptyList(),
  val activeModel: InstalledModel? = null,
  val availableFreeBytes: Long = 0L,
  val adbPushPath: String = "",
  val pendingDownloads: List<PendingDownload> = emptyList(),
  val activeTransfer: PipelineProgress? = null,
  val importProgress: ImportTransferProgress? = null,
  val statusBanner: String? = null,
  val recentlyInstalledModelId: String? = null,
  val errorMessage: String? = null,
  val transferError: String? = null,
  val failedSpec: DownloadSpec? = null,
  val failedCanResume: Boolean = false,
  val transferOrigin: TransferOrigin = TransferOrigin.DOWNLOAD,
  val isScanning: Boolean = false,
  val hasScanned: Boolean = false,
  val benchModelId: String? = null,
  val catalogState: CatalogState = CatalogState(),
) {
  val isTransferActive: Boolean
    get() = activeTransfer != null || importProgress != null

  val transfer: TransferView?
    get() {
      importProgress?.let {
        return TransferView.ofCopy(it.fileName, it.fraction, it.bytesCopied, it.totalBytes, it.bytesPerSec)
      }
      activeTransfer?.let { return TransferView.ofProgress(it, transferOrigin) }
      val failedFile = failedSpec?.fileName ?: return null
      return TransferView.ofFailure(
        fileName = failedFile,
        message = transferError.orEmpty(),
        origin = transferOrigin,
      )
    }

  val pausedDownloads: List<PendingDownload>
    get() {
      val shown = activeTransfer?.sourceFileName ?: failedSpec?.fileName
      return pendingDownloads.filterNot { it.fileName == shown }
    }

  fun isBeingPrepared(modelId: String): Boolean = activeTransfer?.sourceFileName == modelId

  fun isInUse(modelId: String): Boolean = isBeingPrepared(modelId) || benchModelId == modelId
}

class AegonChatApp : Application() {
  val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

  lateinit var modelsDir: File
    private set
  var externalDevDir: File? = null
    private set
  val device: DeviceProfile by lazy { DeviceProfile.read(this) }
  lateinit var settingsStore: SettingsStore
    private set
  lateinit var settings: StateFlow<AppSettings>
    private set
  lateinit var activeModelPreference: CachedActiveModelPreference
    private set
  lateinit var catalogRepository: CatalogRepository
    private set
  lateinit var modelStore: ModelStore
    private set
  lateinit var downloader: ModelDownloader
    private set
  lateinit var pipeline: DownloadPackPipeline
    private set
  lateinit var engine: AegonEngine
    private set
  internal val reloadSignal = EngineReloadSignal()
  internal lateinit var engineGate: EngineGate
    private set
  internal lateinit var backgroundGraceController: BackgroundGraceController
    private set
  lateinit var chatController: ChatController
    private set
  internal lateinit var serverSession: ServerSession
    private set
  internal lateinit var networkAddressMonitor: NetworkAddressMonitor
    private set
  internal val reachableAddresses: StateFlow<List<ReachableAddress>>
    get() = networkAddressMonitor.addresses
  internal lateinit var localServerController: LocalServerController
    private set
  lateinit var bench: BenchController
    private set

  @Volatile internal var isAppInForeground: Boolean = false
    private set

  private val _modelManagerState = MutableStateFlow(ModelManagerUiState())
  val modelManagerState: StateFlow<ModelManagerUiState> = _modelManagerState.asStateFlow()

  @Volatile private var activePipelineControl: PipelineControl? = null
  private var importJob: Job? = null
  private var idleReleaseJob: Job? = null
  private var pendingServerStartJob: Job? = null
  private val serverControlMutex = Mutex()
  private val serverStartPending = AtomicBoolean(false)
  private val serverControlGeneration = AtomicLong(0L)
  private val initialSettingsLoaded = AtomicBoolean(false)
  internal var serverStartPromotionTimeoutMs: Long = DEFAULT_PROMOTION_WAIT_MS
  internal val isLocalServerActive: Boolean
    get() = localServerController.isRunningOrStarting ||
      pendingServerStartJob?.isActive == true ||
      serverStartPending.get()
  private lateinit var initialModelScanJob: Job
  private var lastObservedSettings: AppSettings = AppSettings()
  private val liveServerToken = AtomicReference("")
  private val processStartMs: Long = (System.currentTimeMillis() / 1000L) * 1000L

  override fun onCreate() {
    super.onCreate()

    modelsDir = File(filesDir, "models").apply { mkdirs() }
    externalDevDir = getExternalFilesDir(null)?.also { ext ->
      File(ext, "models").mkdirs()
    }

    appScope.launch(Dispatchers.IO) {
      runCatching { DspAssets.extract(this@AegonChatApp) }
        .onFailure { Log.w(TAG, "DSP asset extraction failed: ${it.message}") }
      deleteLegacyAuthPrefs(this@AegonChatApp)
    }

    settingsStore = SettingsStore(this)
    activeModelPreference = CachedActiveModelPreference(
      initialId = null,
      onPersist = { id ->
        appScope.launch { settingsStore.setActiveModelId(id) }
      },
    )
    catalogRepository = CatalogRepository(
      cacheFile = File(filesDir, CatalogRepository.CACHE_FILE_NAME),
    )
    modelStore = ModelStore(
      modelsDir = modelsDir,
      externalDevDir = externalDevDir,
      activePreference = activeModelPreference,
      catalogProvider = { catalogRepository.state.value.presets },
    )
    appScope.launch {
      var previousPresets = catalogRepository.state.value.presets
      catalogRepository.state.collect { updated ->
        val presetsChanged = updated.presets != previousPresets
        previousPresets = updated.presets
        _modelManagerState.update { it.copy(catalogState = updated) }
        if (presetsChanged && _modelManagerState.value.hasScanned) {
          val (installed, active) = withContext(Dispatchers.IO) {
            val list = modelStore.listInstalled()
            list to modelStore.activeModel(list)
          }
          _modelManagerState.update { it.copy(installed = installed, activeModel = active) }
        }
      }
    }
    appScope.launch(Dispatchers.IO) {
      catalogRepository.loadCache()
      catalogRepository.refresh(force = false)
    }
    downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = HttpUrlConnectionFetchClient(),
      freeSpaceProvider = ::availableModelsSpaceBytes,
    )
    pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      freeSpaceProvider = ::availableModelsSpaceBytes,
    )
    engine = AegonEngine(this)
    engineGate = EngineGate()
    chatController = ChatController(
      engine = engine,
      scope = appScope,
      gate = engineGate,
      reloadSignal = reloadSignal,
    )
    serverSession = ServerSession(
      engine = engine,
      gate = engineGate,
      templateFor = ToolTemplates::of,
      installedModels = {
        val current = _modelManagerState.value
        if (current.hasScanned) current.installed else withContext(Dispatchers.IO) { modelStore.listInstalled() }
      },
      activeModel = { _modelManagerState.value.activeModel },
      settings = { settings.value },
      reloadSignal = reloadSignal,
    )
    networkAddressMonitor = NetworkAddressMonitor(this, appScope)
    localServerController = LocalServerController(
      backend = serverSession,
      activity = serverSession.activity,
      scope = appScope,
      tokenProvider = { liveServerToken.get() },
      vpnAddressesProvider = { networkAddressMonitor.currentVpnAddresses() },
    )
    backgroundGraceController = BackgroundGraceController(
      scope = appScope,
      isServerActive = { localServerController.isRunningOrStarting },
      shouldSchedule = { chatController.isBusy || engine.isLoaded },
      onRelease = { chatController.releaseEngine(fromBackground = true) },
    )
    appScope.launch {
      engine.state
        .distinctUntilChangedBy { it.isLoaded }
        .collect { st ->
          if (!st.isLoaded) {
            reloadSignal.clear()
          }
        }
    }
    appScope.launch {
      engine.loadEvents.collect { st ->
        if (st.isLoaded && st.loadId > 0L && st.requestedContextLen == AppSettings.CONTEXT_MAX && st.loadedModelPath != null) {
          val modelId = _modelManagerState.value.installed
            .firstOrNull { it.file.absolutePath == st.loadedModelPath }
            ?.id
            ?: File(st.loadedModelPath).name
          settingsStore.setLastFitContext(modelId, st.contextLen)
        }
      }
    }
    bench = BenchController(
      engine = NativeBenchEngine(this),
      probe = AndroidDeviceProbe(this),
      store = BenchStore(File(filesDir, "bench-runs.json")),
      scope = appScope,
      makeRoom = ::makeRoomForBench,
      gate = engineGate,
      stopChatBeforeBench = { if (chatController.isBusy) chatController.stopGeneration() },
    )
    appScope.launch {
      bench.state.map { it.live?.run?.modelId }.distinctUntilChanged().collect { id ->
        _modelManagerState.update { it.copy(benchModelId = id) }
      }
    }

    appScope.launch(Dispatchers.IO) {
      val keepPaths = buildSet {
        chatController.pendingAttachments.value.forEach { add(it.filePath) }
        chatController.messages.value.forEach { msg -> msg.images.forEach { add(it.filePath) } }
      }
      runCatching {
        ImageDecoder.cleanupStaleCaches(
          chatImagesDir = ImageDecoder.imagesCacheDir(this@AegonChatApp),
          cameraCapturesDir = ImageDecoder.cameraCapturesDir(this@AegonChatApp),
          processStartMs = processStartMs,
          keepPaths = keepPaths,
        )
      }
    }

    settings = settingsStore.settings
      .onEach { initialSettingsLoaded.set(true) }
      .stateIn(
        scope = appScope,
        started = SharingStarted.Eagerly,
        initialValue = AppSettings(),
      )

    appScope.launch {
      settings.collect { updated ->
        val prev = lastObservedSettings
        lastObservedSettings = updated
        activeModelPreference.syncFromStore(updated.activeModelId)
        if (updated.localServerToken.isNotBlank()) {
          liveServerToken.set(updated.localServerToken)
        } else if (updated.localServerAccess == LocalServerAccess.LOOPBACK) {
          liveServerToken.set("")
        } else {
          val ensured = settingsStore.ensureLocalServerToken()
          liveServerToken.set(ensured)
        }
        chatController.onSettingsChanged(prev, updated)
        refreshModels(adoptExternal = false)
      }
    }

    ProcessLifecycleOwner.get().lifecycle.addObserver(object : DefaultLifecycleObserver {
      override fun onStart(owner: LifecycleOwner) {
        isAppInForeground = true
        idleReleaseJob?.cancel()
        idleReleaseJob = null
        backgroundGraceController.onForeground()
        if (engine.isLoaded && !chatController.isBusy && !localServerController.isRunningOrStarting) {
          scheduleIdleRelease()
        }
        networkAddressMonitor.refresh()
        refreshModels(adoptExternal = true)
      }

      override fun onStop(owner: LifecycleOwner) {
        isAppInForeground = false
        idleReleaseJob?.cancel()
        idleReleaseJob = null
        bench.onBackground()
        when (LocalServerLifecyclePolicy.onAppBackground(localServerController.isRunningOrStarting)) {
          LocalServerLifecyclePolicy.OnStopAction.RELEASE_ENGINE -> backgroundGraceController.onBackground()
          LocalServerLifecyclePolicy.OnStopAction.KEEP_ENGINE_STOP_CHAT -> chatController.stopGeneration()
        }
      }
    })

    initialModelScanJob = refreshModels(adoptExternal = true)

    appScope.launch {
      localServerController.state
        .map { state ->
          when (state) {
            LocalServerState.Stopped -> TileServerKey.Stopped
            LocalServerState.Starting -> TileServerKey.Starting
            is LocalServerState.Running -> TileServerKey.Running(state.port, state.access)
            is LocalServerState.Failed -> TileServerKey.Failed
          }
        }
        .distinctUntilChanged()
        .drop(1)
        .collect {
          serverStartPending.set(false)
          requestLocalServerTileUpdate()
        }
    }
    appScope.launch {
      _modelManagerState
        .map { it.hasScanned to it.installed.isNotEmpty() }
        .distinctUntilChanged()
        .drop(1)
        .collect { requestLocalServerTileUpdate() }
    }
  }

  private fun requestLocalServerTileUpdate() {
    runCatching {
      TileService.requestListeningState(
        this,
        ComponentName(this, LocalServerTileService::class.java),
      )
    }
  }

  @Suppress("DEPRECATION")
  override fun onTrimMemory(level: Int) {
    super.onTrimMemory(level)
    if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
      val freed = runCatching { AegonNativeLoadState.trimMemoryIfLoaded(level) }.getOrDefault(0L)
      if (freed > 0L) {
        Log.i(TAG, "onTrimMemory(level=$level): freed ${freed / (1024L * 1024L)} MiB T2 expert RAM")
      }
    }
    if (level >= ComponentCallbacks2.TRIM_MEMORY_COMPLETE) {
      if (!isAppInForeground && !localServerController.isRunningOrStarting) {
        backgroundGraceController.onImmediateMemoryPressure()
      } else {
        appScope.launch {
          LocalServerLifecyclePolicy.releaseIdleServerModelIfFree(
            serverActive = localServerController.isRunningOrStarting,
            gate = engineGate,
            engine = engine,
          )
        }
      }
    }
  }

  @Suppress("DEPRECATION")
  override fun onLowMemory() {
    super.onLowMemory()
    val freed = runCatching {
      AegonNativeLoadState.trimMemoryIfLoaded(ComponentCallbacks2.TRIM_MEMORY_COMPLETE)
    }.getOrDefault(0L)
    if (freed > 0L) {
      Log.i(TAG, "onLowMemory: freed ${freed / (1024L * 1024L)} MiB T2 expert RAM")
    }
    if (!isAppInForeground && !localServerController.isRunningOrStarting) {
      backgroundGraceController.onImmediateMemoryPressure()
    } else {
      appScope.launch {
        LocalServerLifecyclePolicy.releaseIdleServerModelIfFree(
          serverActive = localServerController.isRunningOrStarting,
          gate = engineGate,
          engine = engine,
        )
      }
    }
  }

  fun availableModelsSpaceBytes(): Long {
    modelsDir.mkdirs()
    return modelsDir.usableSpace.coerceAtLeast(0L)
  }

  fun adbPushHintPath(): String {
    val extModels = externalDevDir?.let { File(it, "models") }
    return extModels?.absolutePath
      ?: "/sdcard/Android/data/$packageName/files/models"
  }

  private suspend fun makeRoomForBench(): Boolean {
    idleReleaseJob?.cancel()
    backgroundGraceController.cancel()
    chatController.releaseEngine().join()
    if (!_modelManagerState.value.isTransferActive) return true
    pauseActiveTransfer()
    return withTimeoutOrNull(PAUSE_TIMEOUT_MS) { _modelManagerState.first { !it.isTransferActive } } != null
  }

  private fun waitsForBench(): Boolean {
    if (!bench.isRunning) return false
    _modelManagerState.update {
      it.copy(errorMessage = "A benchmark is running. Stop it in Bench, or try again when it is done.")
    }
    return true
  }

  fun refreshCatalog(force: Boolean = true): Job =
    appScope.launch(Dispatchers.IO) { catalogRepository.refresh(force = force) }

  fun onBrowseOpened() {
    refreshCatalog(force = false)
  }

  fun refreshModels(adoptExternal: Boolean = true): Job =
    appScope.launch {
      _modelManagerState.update { it.copy(isScanning = true) }
      val result = withContext(Dispatchers.IO) {
        val adoptedCount = if (adoptExternal && !bench.isRunning) {
          modelStore.adoptExternalModels().adoptedFiles.size
        } else {
          0
        }
        val installed = modelStore.listInstalled()
        val active = modelStore.activeModel(installed)
        val freeBytes = availableModelsSpaceBytes()
        val pending = listCombinedPendingDownloads()
        RefreshSnapshot(
          installed = installed,
          active = active,
          freeBytes = freeBytes,
          pending = pending,
          adoptedCount = adoptedCount,
        )
      }

      if (result.active != null && activeModelPreference.getActiveModelId() != result.active.id) {
        activeModelPreference.setActiveModelId(result.active.id)
      }

      _modelManagerState.update { current ->
        val banner = when {
          result.adoptedCount > 0 -> if (result.adoptedCount == 1) "Found 1 new model on this device." else "Found ${result.adoptedCount} new models on this device."
          else -> current.statusBanner
        }
        current.copy(
          installed = result.installed,
          activeModel = result.active,
          availableFreeBytes = result.freeBytes,
          adbPushPath = adbPushHintPath(),
          pendingDownloads = result.pending,
          statusBanner = banner,
          isScanning = false,
          hasScanned = true,
        )
      }
    }

  private fun listCombinedPendingDownloads(): List<PendingDownload> =
    downloader.listCombinedPendingDownloads(catalog = catalogRepository.state.value.presets)

  private fun clearCompanionDownloads(fileName: String) {
    downloader.clearCompanionDownload(fileName, catalog = catalogRepository.state.value.presets)
  }

  fun selectActiveModel(modelId: String) {
    appScope.launch {
      val switched = withContext(Dispatchers.IO) {
        if (modelStore.setActiveModel(modelId)) {
          val installed = modelStore.listInstalled()
          installed to modelStore.activeModel(installed)
        } else {
          null
        }
      } ?: return@launch

      val (installed, active) = switched
      chatController.onModelSwitched(active)
      _modelManagerState.update {
        it.copy(
          installed = installed,
          activeModel = active,
          recentlyInstalledModelId = null,
          statusBanner = active?.let { m -> "${m.shortName} is now the active model." },
          errorMessage = null,
        )
      }
    }
  }

  fun deleteModel(modelId: String) {
    appScope.launch {
      if (_modelManagerState.value.isBeingPrepared(modelId) || bench.modelInUse == modelId) return@launch
      val wasActive = _modelManagerState.value.activeModel?.id == modelId
      val targetPath = _modelManagerState.value.installed.firstOrNull { it.id == modelId }?.file?.absolutePath
      val isLoadedInEngine = targetPath != null && engine.state.value.loadedModelPath == targetPath
      if (wasActive || isLoadedInEngine) {
        chatController.releaseEngine().join()
      }
      withContext(Dispatchers.IO) {
        modelStore.deleteModel(modelId)
      }
      settingsStore.clearModelContextSettings(modelId)
      val installed = withContext(Dispatchers.IO) { modelStore.listInstalled() }
      val nextActive = modelStore.activeModel(installed)
      if (wasActive) {
        chatController.onModelSwitched(nextActive)
      }
      _modelManagerState.update { current ->
        current.copy(
          installed = installed,
          activeModel = nextActive,
          availableFreeBytes = availableModelsSpaceBytes(),
          recentlyInstalledModelId = current.recentlyInstalledModelId.takeUnless { it == modelId },
          statusBanner = "Model deleted.",
        )
      }
    }
  }

  fun startDownload(spec: DownloadSpec) {
    val state = _modelManagerState.value
    if (state.isTransferActive || waitsForBench()) return
    val target = File(modelsDir, spec.fileName)
    when (DownloadStart.of(targetExists = target.exists())) {
      DownloadStart.DOWNLOAD -> Unit
      DownloadStart.NAME_TAKEN -> {
        _modelManagerState.update {
          it.copy(errorMessage = "A model with this file name is already on this device. Delete it first to get it again.")
        }
        return
      }
    }
    _modelManagerState.update {
      it.copy(
        errorMessage = null,
        transferError = null,
        statusBanner = null,
        failedSpec = null,
        failedCanResume = false,
        transferOrigin = TransferOrigin.DOWNLOAD,
      )
    }
    ModelTransferService.startDownload(this, spec)
  }

  fun retryFailedTransfer() {
    val state = _modelManagerState.value
    if (state.isTransferActive || waitsForBench()) return
    val spec = state.failedSpec ?: return
    startDownload(spec)
  }

  fun discardTransfer() {
    val state = _modelManagerState.value
    if (state.isTransferActive) return
    val partial = state.failedSpec?.fileName
    appScope.launch {
      withContext(Dispatchers.IO) {
        if (partial != null) clearCompanionDownloads(partial)
      }
      _modelManagerState.update {
        it.copy(
          failedSpec = null,
          failedCanResume = false,
          errorMessage = null,
          transferError = null,
        )
      }
      refreshModels(adoptExternal = false)
    }
  }

  fun pauseActiveTransfer() {
    activePipelineControl?.pause()
    ModelTransferService.pauseTransfer(this)
  }

  fun cancelActiveTransfer() {
    if (_modelManagerState.value.importProgress != null) {
      importJob?.cancel()
      return
    }
    val control = activePipelineControl
    val currentFileName = _modelManagerState.value.activeTransfer?.sourceFileName
    if (control != null) {
      control.cancel()
      ModelTransferService.cancelTransfer(this, fileName = currentFileName)
    } else if (!currentFileName.isNullOrBlank()) {
      clearPendingDownload(currentFileName)
    }
  }

  fun clearPendingDownload(fileName: String) {
    appScope.launch {
      withContext(Dispatchers.IO) {
        clearCompanionDownloads(fileName)
      }
      _modelManagerState.update {
        it.copy(
          errorMessage = null,
          transferError = null,
          failedSpec = null,
          failedCanResume = false,
        )
      }
      refreshModels(adoptExternal = false)
    }
  }

  fun importFromDocumentUri(uri: Uri) {
    if (_modelManagerState.value.isTransferActive || waitsForBench()) return

    importJob = appScope.launch {
      var tempFile: File? = null
      try {
        val meta = withContext(Dispatchers.IO) { queryDocumentMeta(uri) }
        val validationError = ModelUrlValidator.validateLocalFileName(meta.displayName)
        if (validationError != null) {
          _modelManagerState.update { it.copy(errorMessage = validationError) }
          return@launch
        }
        val sanitizedName = ModelStore.sanitizeFileName(meta.displayName)

        val expectedSize = meta.sizeBytes?.takeIf { it > 0L }
        if (expectedSize != null) {
          val available = availableModelsSpaceBytes()
          val needed = expectedSize + ByteFormat.DEFAULT_FREE_HEADROOM_BYTES
          if (available < needed) {
            _modelManagerState.update {
              it.copy(
                errorMessage = "Not enough free storage to import this model " +
                  "(need ${ByteFormat.formatBytes(needed)}, ${ByteFormat.formatBytes(available)} available).",
              )
            }
            return@launch
          }
        }

        _modelManagerState.update {
          it.copy(
            errorMessage = null,
            transferError = null,
            statusBanner = null,
            failedSpec = null,
            transferOrigin = TransferOrigin.IMPORT,
            importProgress = ImportTransferProgress(
              fileName = sanitizedName,
              bytesCopied = 0L,
              totalBytes = expectedSize,
              bytesPerSec = 0L,
            ),
          )
        }

        val targetFile = withContext(Dispatchers.IO) {
          val target = modelStore.uniqueTargetFile(sanitizedName)
          val tmp = File(target.parentFile, "${target.name}.importing.tmp")
          tempFile = tmp

          val input = contentResolver.openInputStream(uri)
            ?: throw IllegalStateException("The selected file could not be opened.")

          copyImportStreamToTarget(
            input = input,
            tmp = tmp,
            target = target,
            onProgress = { copied, bytesPerSec ->
              _modelManagerState.update { state ->
                state.copy(
                  importProgress = ImportTransferProgress(
                    fileName = sanitizedName,
                    bytesCopied = copied,
                    totalBytes = expectedSize,
                    bytesPerSec = bytesPerSec,
                  ),
                )
              }
            },
          )
          DrafterStorage.deleteDrafterForModel(target)
          tempFile = null
          target
        }

        _modelManagerState.update { it.copy(importProgress = null) }
        onNewModelInstalled(targetFile)
      } catch (ce: CancellationException) {
        tempFile?.delete()
        _modelManagerState.update {
          it.copy(
            importProgress = null,
            statusBanner = "Import cancelled.",
          )
        }
        throw ce
      } catch (t: Throwable) {
        tempFile?.delete()
        _modelManagerState.update {
          it.copy(
            importProgress = null,
            errorMessage = "Import failed: ${UserText.plain(t.message ?: t.javaClass.simpleName)}",
          )
        }
      } finally {
        _modelManagerState.update { it.copy(importProgress = null) }
        importJob = null
      }
    }
  }

  fun dismissBanner() {
    _modelManagerState.update {
      it.copy(
        statusBanner = null,
        errorMessage = null,
        recentlyInstalledModelId = null,
      )
    }
  }

  fun sendMessage(rawText: String, images: List<ChatImageAttachment> = emptyList()) {
    if (bench.isRunning) return
    idleReleaseJob?.cancel()
    val model = _modelManagerState.value.activeModel
    val job = chatController.sendMessage(
      rawText = rawText,
      model = model,
      settings = settings.value,
      images = images,
    )
    job?.invokeOnCompletion {
      scheduleIdleRelease()
    }
  }

  fun attachImagesFromUris(uris: List<Uri>) {
    if (uris.isEmpty()) return
    appScope.launch {
      val cacheDir = ImageDecoder.imagesCacheDir(this@AegonChatApp)
      var remaining = ChatController.MAX_ATTACHED_IMAGES - chatController.pendingAttachments.value.size
      if (remaining <= 0) {
        chatController.setAttachmentError("You can attach up to ${ChatController.MAX_ATTACHED_IMAGES} images.")
        return@launch
      }
      for (uri in uris) {
        if (remaining <= 0) {
          chatController.setAttachmentError("You can attach up to ${ChatController.MAX_ATTACHED_IMAGES} images.")
          break
        }
        try {
          val attachment = ImageDecoder.importFromUri(contentResolver, uri, cacheDir)
          if (chatController.addAttachment(attachment)) {
            remaining -= 1
          } else {
            break
          }
        } catch (e: ImageDecodeException) {
          chatController.setAttachmentError(e.message)
        } catch (_: Throwable) {
          chatController.setAttachmentError("Couldn't open that image. Try another photo.")
        }
      }
    }
  }

  fun attachCapturedPhoto(captureFile: File, success: Boolean) {
    if (!success || !captureFile.isFile || captureFile.length() <= 0L) {
      runCatching { captureFile.delete() }
      return
    }
    appScope.launch {
      val cacheDir = ImageDecoder.imagesCacheDir(this@AegonChatApp)
      try {
        val attachment = ImageDecoder.importFromUri(
          contentResolver = contentResolver,
          uri = Uri.fromFile(captureFile),
          cacheDir = cacheDir,
        )
        chatController.addAttachment(attachment)
      } catch (e: ImageDecodeException) {
        chatController.setAttachmentError(e.message)
      } catch (_: Throwable) {
        chatController.setAttachmentError("Couldn't read that photo. Try taking it again.")
      } finally {
        runCatching { captureFile.delete() }
      }
    }
  }

  fun removePendingImage(id: String) {
    chatController.removeAttachment(id)
  }

  fun clearPendingImages() {
    chatController.clearPendingAttachments()
  }

  fun dismissAttachmentError() {
    chatController.setAttachmentError(null)
  }

  fun regenerateLast() {
    if (bench.isRunning) return
    idleReleaseJob?.cancel()
    chatController.regenerateLast(_modelManagerState.value.activeModel, settings.value)
      ?.invokeOnCompletion { scheduleIdleRelease() }
  }

  fun stopGeneration() {
    chatController.stopGeneration()
  }

  fun newChat() {
    chatController.newChat()
  }

  fun updateTheme(theme: ThemeMode) {
    appScope.launch { settingsStore.setTheme(theme) }
  }

  fun updateBackend(backend: Backend) {
    appScope.launch { settingsStore.setBackend(backend) }
  }

  fun updateTemperature(value: Double) {
    appScope.launch { settingsStore.setTemperature(value) }
  }

  fun updateMaxOutputTokens(value: Int) {
    appScope.launch { settingsStore.setMaxOutputTokens(value) }
  }

  fun updateContextSize(value: Int) {
    appScope.launch { settingsStore.setContextSize(value) }
  }

  fun updateModelContextSize(modelId: String, value: Int?) {
    appScope.launch { settingsStore.setModelContextSize(modelId, value) }
  }

  fun requestContextReload(modelPath: String) {
    reloadSignal.request(modelPath)
  }

  fun updateSpeculativeDecoding(enabled: Boolean) {
    appScope.launch { settingsStore.setSpeculativeDecoding(enabled) }
  }

  fun updateChatTemplate(template: ChatTemplateFamily) {
    appScope.launch { settingsStore.setChatTemplate(template) }
  }

  fun updateSystemPrompt(prompt: String) {
    appScope.launch { settingsStore.setSystemPrompt(prompt) }
  }

  fun updateProfile(profile: PackProfile) {
    appScope.launch { settingsStore.setProfile(profile) }
  }

  fun updateLocalServerPort(port: Int) {
    appScope.launch { settingsStore.setLocalServerPort(port) }
  }

  fun updateLocalServerAccess(access: LocalServerAccess) {
    appScope.launch {
      val token = settingsStore.setLocalServerAccess(access)
      if (token.isNotBlank()) {
        liveServerToken.set(token)
      }
    }
  }

  fun regenerateLocalServerToken() {
    appScope.launch {
      val fresh = settingsStore.regenerateLocalServerToken()
      liveServerToken.set(fresh)
    }
  }

  fun updateLoops(loops: Int) {
    appScope.launch { settingsStore.setLoops(loops) }
  }

  fun refreshNetworkAddresses() {
    networkAddressMonitor.refresh()
  }

  internal suspend fun awaitReadyForToggle(): AppSettings? {
    val loadedSettings = withTimeoutOrNull(TOGGLE_READY_TIMEOUT_MS) {
      settingsStore.settings.first()
    }
    val resolvedSettings = if (loadedSettings != null) {
      initialSettingsLoaded.set(true)
      loadedSettings
    } else if (initialSettingsLoaded.get()) {
      settings.value
    } else {
      return null
    }
    activeModelPreference.syncFromStore(resolvedSettings.activeModelId)
    if (resolvedSettings.localServerToken.isNotBlank()) {
      liveServerToken.set(resolvedSettings.localServerToken)
    }
    if (::initialModelScanJob.isInitialized) {
      withTimeoutOrNull(TOGGLE_READY_TIMEOUT_MS) { initialModelScanJob.join() }
    }
    if (!_modelManagerState.value.hasScanned) {
      val (installed, active) = withContext(Dispatchers.IO) {
        val list = modelStore.listInstalled()
        list to modelStore.activeModel(list)
      }
      _modelManagerState.update {
        it.copy(
          installed = installed,
          activeModel = active,
          hasScanned = true,
          isScanning = false,
        )
      }
    }
    return resolvedSettings
  }

  internal suspend fun executeLocalServerControl(
    action: LocalServerControlAction,
  ): LocalServerToggleResult {
    if (action == LocalServerControlAction.STOP) {
      serverControlGeneration.incrementAndGet()
      return if (!isLocalServerActive) {
        LocalServerToggleResult(
          action = action,
          started = false,
          stopped = false,
          message = LocalServerToggle.ALREADY_STOPPED_MESSAGE,
        )
      } else {
        stopLocalServer()
        LocalServerToggleResult(
          action = action,
          started = false,
          stopped = true,
          message = LocalServerToggle.STOPPED_MESSAGE,
        )
      }
    }
    return try {
      serverControlMutex.withLock {
        if (action == LocalServerControlAction.TOGGLE && isLocalServerActive) {
          serverControlGeneration.incrementAndGet()
          stopLocalServer()
          return@withLock LocalServerToggleResult(
            action = action,
            started = false,
            stopped = true,
            message = LocalServerToggle.STOPPED_MESSAGE,
          )
        }
        val gen = serverControlGeneration.get()
        val loadedSettings = awaitReadyForToggle()
          ?: return@withLock LocalServerToggleResult(
            action = action,
            started = false,
            stopped = false,
            message = SETTINGS_UNAVAILABLE_MESSAGE,
            errorMessage = SETTINGS_UNAVAILABLE_MESSAGE,
          )
        if (serverControlGeneration.get() != gen) {
          return@withLock LocalServerToggleResult(
            action = action,
            started = false,
            stopped = false,
            message = LocalServerToggle.STOPPED_MESSAGE,
          )
        }
        LocalServerToggle.execute(
          action = action,
          isRunningOrStarting = { isLocalServerActive },
          hasInstalledModels = { _modelManagerState.value.installed.isNotEmpty() },
          readSettings = { loadedSettings },
          ensureToken = {
            val token = settingsStore.ensureLocalServerToken()
            liveServerToken.set(token)
            token
          },
          startServer = { port, access -> startLocalServerServiceNow(port, access) },
          stopServer = { stopLocalServer() },
        )
      }
    } catch (ce: CancellationException) {
      throw ce
    } catch (_: Throwable) {
      LocalServerToggleResult(
        action = action,
        started = false,
        stopped = false,
        message = CONTROL_ERROR_MESSAGE,
        errorMessage = CONTROL_ERROR_MESSAGE,
      )
    }
  }

  internal suspend fun awaitLocalServerStartResult(
    initialResult: LocalServerToggleResult,
  ): LocalServerToggleResult {
    if (!initialResult.started || serverStartPromotionTimeoutMs <= 0L) {
      return initialResult
    }
    val current = localServerController.state.value
    if (current is LocalServerState.Starting || current is LocalServerState.Running) {
      return initialResult
    }
    val settled = withTimeoutOrNull(serverStartPromotionTimeoutMs) {
      localServerController.state.first {
        it is LocalServerState.Starting ||
          it is LocalServerState.Running ||
          it is LocalServerState.Failed
      }
    }
    if (settled is LocalServerState.Failed) {
      return initialResult.copy(
        started = false,
        message = settled.message,
        errorMessage = settled.message,
      )
    }
    return initialResult
  }

  private fun startLocalServerServiceNow(port: Int, access: LocalServerAccess): String? {
    idleReleaseJob?.cancel()
    idleReleaseJob = null
    backgroundGraceController.cancel()
    pendingServerStartJob?.cancel()
    pendingServerStartJob = null
    serverStartPending.set(true)
    val startError = LocalServerService.start(this, port, access)
    if (startError != null) {
      serverStartPending.set(false)
      localServerController.markFailed(startError)
    }
    return startError
  }

  fun startLocalServer(
    port: Int = settings.value.localServerPort,
    access: LocalServerAccess = settings.value.localServerAccess,
  ) {
    if (_modelManagerState.value.installed.isEmpty()) return
    idleReleaseJob?.cancel()
    idleReleaseJob = null
    backgroundGraceController.cancel()
    pendingServerStartJob?.cancel()
    pendingServerStartJob = null
    if (access != LocalServerAccess.LOOPBACK) {
      pendingServerStartJob = appScope.launch {
        settingsStore.setLocalServerPort(port)
        val token = settingsStore.setLocalServerAccess(access)
        liveServerToken.set(token)
        val startError = LocalServerService.start(this@AegonChatApp, port, access)
        if (startError != null) {
          localServerController.markFailed(startError)
        }
      }
    } else {
      updateLocalServerPort(port)
      appScope.launch { settingsStore.setLocalServerAccess(access) }
      val startError = LocalServerService.start(this, port, access)
      if (startError != null) {
        localServerController.markFailed(startError)
      }
    }
  }

  fun stopLocalServer() {
    pendingServerStartJob?.cancel()
    pendingServerStartJob = null
    serverStartPending.set(false)
    localServerController.stop()
    LocalServerService.stop(this)
    onLocalServerStopped()
  }

  internal fun onLocalServerStopped() {
    if (LocalServerLifecyclePolicy.shouldReleaseOnServerStop(
        appInForeground = isAppInForeground,
        chatBusy = chatController.isBusy,
        benchRunning = bench.isRunning,
      )
    ) {
      chatController.releaseEngine()
    } else if (isAppInForeground && engine.isLoaded && !chatController.isBusy) {
      scheduleIdleRelease()
    }
  }

  internal fun onTransferStarted(control: PipelineControl, initialProgress: PipelineProgress) {
    activePipelineControl = control
    _modelManagerState.update {
      it.copy(
        activeTransfer = initialProgress,
        errorMessage = null,
        statusBanner = null,
      )
    }
  }

  internal fun onTransferProgress(progress: PipelineProgress) {
    _modelManagerState.update { it.copy(activeTransfer = progress) }
  }

  internal fun onTransferFinished(result: PipelineResult) {
    activePipelineControl = null
    appScope.launch {
      when (result) {
        is PipelineResult.Installed -> onNewModelInstalled(result.modelFile)

        is PipelineResult.PausedDownload -> {
          _modelManagerState.update { it.copy(activeTransfer = null) }
          refreshModels(adoptExternal = false)
        }

        PipelineResult.Cancelled -> {
          _modelManagerState.update { it.copy(activeTransfer = null, statusBanner = "Cancelled.") }
          refreshModels(adoptExternal = false)
        }

        is PipelineResult.Failed -> {
          _modelManagerState.update {
            val message = UserText.plain(result.message)
            val hasCard = result.failedSpec != null
            it.copy(
              activeTransfer = null,
              errorMessage = message.takeUnless { hasCard },
              transferError = message.takeIf { hasCard },
              failedSpec = result.failedSpec,
              failedCanResume = result.canResumeDownload,
            )
          }
          refreshModels(adoptExternal = false)
        }
      }
    }
  }

  private suspend fun onNewModelInstalled(modelFile: File) {
    val previousActive = _modelManagerState.value.activeModel
    val installed = withContext(Dispatchers.IO) { modelStore.listInstalled() }
    val installedEntry = installed.firstOrNull { it.file.name == modelFile.name }

    val hadActiveBefore = previousActive != null && previousActive.file.exists()
    val active = if (!hadActiveBefore && installedEntry != null) {
      withContext(Dispatchers.IO) { modelStore.setActiveModel(installedEntry.id) }
      installedEntry
    } else {
      modelStore.activeModel(installed)
    }

    if (previousActive != null && !previousActive.file.exists() && !chatController.isBusy) {
      chatController.onModelSwitched(active)
    }

    _modelManagerState.update {
      it.copy(
        installed = installed,
        activeModel = active,
        availableFreeBytes = availableModelsSpaceBytes(),
        pendingDownloads = withContext(Dispatchers.IO) { listCombinedPendingDownloads() },
        activeTransfer = null,
        importProgress = null,
        statusBanner = null,
        recentlyInstalledModelId = installedEntry?.id,
        errorMessage = null,
        transferError = null,
        failedSpec = null,
        failedCanResume = false,
      )
    }
  }

  private fun scheduleIdleRelease() {
    idleReleaseJob?.cancel()
    if (!isAppInForeground && !localServerController.isRunningOrStarting) {
      backgroundGraceController.onTurnCompletedInBackground()
      return
    }
    idleReleaseJob = appScope.launch {
      delay(IDLE_RELEASE_TIMEOUT_MS)
      if (LocalServerLifecyclePolicy.shouldReleaseOnIdleTimeout(
          chatBusy = chatController.isBusy,
          serverActive = localServerController.isRunningOrStarting,
        )
      ) {
        chatController.releaseEngine()
      }
    }
  }

  private sealed interface TileServerKey {
    data object Stopped : TileServerKey
    data object Starting : TileServerKey
    data class Running(val port: Int, val access: LocalServerAccess) : TileServerKey
    data object Failed : TileServerKey
  }

  private data class DocumentMeta(
    val displayName: String,
    val sizeBytes: Long?,
  )

  private data class RefreshSnapshot(
    val installed: List<InstalledModel>,
    val active: InstalledModel?,
    val freeBytes: Long,
    val pending: List<PendingDownload>,
    val adoptedCount: Int,
  )

  private fun queryDocumentMeta(uri: Uri): DocumentMeta {
    var name: String? = null
    var size: Long? = null
    contentResolver.query(
      uri,
      arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE),
      null,
      null,
      null,
    )?.use { cursor ->
      if (cursor.moveToFirst()) {
        val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
        if (nameIdx >= 0 && !cursor.isNull(nameIdx)) {
          name = cursor.getString(nameIdx)
        }
        val sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE)
        if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) {
          size = cursor.getLong(sizeIdx)
        }
      }
    }
    val fallbackName = uri.lastPathSegment?.substringAfterLast('/') ?: ""
    return DocumentMeta(
      displayName = name?.takeIf { it.isNotBlank() } ?: fallbackName,
      sizeBytes = size,
    )
  }

  companion object {
    private const val TAG = "AegonChatApp"
    private const val IDLE_RELEASE_TIMEOUT_MS = 5L * 60L * 1000L
    private const val PAUSE_TIMEOUT_MS = 15_000L
    private const val TOGGLE_READY_TIMEOUT_MS = 5_000L
    private const val DEFAULT_PROMOTION_WAIT_MS = 1_500L
    internal const val SETTINGS_UNAVAILABLE_MESSAGE = "Could not load local server settings right now."
    internal const val CONTROL_ERROR_MESSAGE = "Could not update local server right now."

    internal fun deleteLegacyAuthPrefs(context: Context) {
      val appContext = context.applicationContext ?: context
      runCatching { appContext.deleteSharedPreferences("aegon_hf_auth") }
    }

    internal suspend fun copyImportStreamToTarget(
      input: InputStream,
      tmp: File,
      target: File,
      bufferSize: Int = 1 shl 20,
      onProgress: (bytesCopied: Long, bytesPerSec: Long) -> Unit = { _, _ -> },
    ) {
      val cancelHook = kotlin.coroutines.coroutineContext[Job]?.invokeOnCompletion { cause ->
        if (cause is CancellationException) {
          runCatching { input.close() }
        }
      }
      try {
        input.use { stream ->
          FileOutputStream(tmp).use { out ->
            val buffer = ByteArray(bufferSize.coerceAtLeast(4096))
            var copied = 0L
            var lastEmitNs = System.nanoTime()
            var lastSampleNs = lastEmitNs
            var bytesSinceSample = 0L
            var smoothedSpeed = 0.0

            while (true) {
              kotlin.coroutines.coroutineContext.ensureActive()
              val read = try {
                stream.read(buffer)
              } catch (ioe: IOException) {
                kotlin.coroutines.coroutineContext.ensureActive()
                throw ioe
              }
              if (read < 0) break
              if (read == 0) continue
              kotlin.coroutines.coroutineContext.ensureActive()
              out.write(buffer, 0, read)
              copied += read
              bytesSinceSample += read

              val nowNs = System.nanoTime()
              val deltaNs = nowNs - lastSampleNs
              if (deltaNs >= 250_000_000L) {
                val instant = bytesSinceSample.toDouble() / (deltaNs / 1e9)
                smoothedSpeed = if (smoothedSpeed <= 0.0) instant else 0.35 * instant + 0.65 * smoothedSpeed
                lastSampleNs = nowNs
                bytesSinceSample = 0L
              }
              if (nowNs - lastEmitNs >= 200_000_000L) {
                onProgress(copied, smoothedSpeed.toLong())
                lastEmitNs = nowNs
              }
            }
            out.flush()
            runCatching { out.fd.sync() }
          }
        }

        kotlin.coroutines.coroutineContext.ensureActive()
        if (!tmp.renameTo(target)) {
          tmp.delete()
          throw IllegalStateException("The model could not be saved on this device.")
        }
      } catch (ce: CancellationException) {
        tmp.delete()
        throw ce
      } finally {
        cancelHook?.dispose()
      }
    }
  }
}
