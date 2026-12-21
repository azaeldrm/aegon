package dev.aegon.chat

import android.app.Application
import android.content.ComponentCallbacks2
import android.net.Uri
import android.provider.OpenableColumns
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
import dev.aegon.chat.engine.AegonPacker
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.DownloadPackChoice
import dev.aegon.chat.engine.DspAssets
import dev.aegon.chat.engine.PackNaming
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.ByteFormat
import dev.aegon.chat.models.DownloadPackPipeline
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.DownloadStart
import dev.aegon.chat.models.DrafterStorage
import dev.aegon.chat.models.HttpUrlConnectionFetchClient
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelCatalog
import dev.aegon.chat.models.ModelDownloader
import dev.aegon.chat.models.ModelPreset
import dev.aegon.chat.models.ModelStore
import dev.aegon.chat.models.ModelUrlValidator
import dev.aegon.chat.models.PendingDownload
import dev.aegon.chat.models.PipelineControl
import dev.aegon.chat.models.PipelineProgress
import dev.aegon.chat.models.PipelineResult
import dev.aegon.chat.models.PipelineStage
import dev.aegon.chat.models.TransferOrigin
import dev.aegon.chat.models.TransferView
import dev.aegon.chat.models.UserText
import dev.aegon.chat.models.shortName
import dev.aegon.chat.service.ModelTransferService
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.CachedActiveModelPreference
import dev.aegon.chat.settings.SettingsStore
import dev.aegon.chat.settings.ThemeMode
import java.io.File
import java.io.FileOutputStream
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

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
  val pausedPack: PipelineResult.PausedPack? = null,
  val importProgress: ImportTransferProgress? = null,
  val statusBanner: String? = null,
  val recentlyInstalledModelId: String? = null,
  /** A problem that is not about the model being prepared, such as a file that cannot be imported. */
  val errorMessage: String? = null,
  /** Why the model described by [failedSpec] or [failedSource] could not be prepared. */
  val transferError: String? = null,
  val failedSpec: DownloadSpec? = null,
  val failedCanResume: Boolean = false,
  val failedPackChoice: DownloadPackChoice = DownloadPackChoice.DEFAULT,
  /** Copy that could not be optimized. It is kept, so Retry optimizes again without downloading. */
  val failedSource: File? = null,
  val failedVisionSource: File? = null,
  val transferOrigin: TransferOrigin = TransferOrigin.DOWNLOAD,
  val isScanning: Boolean = false,
  /** False until the first scan of the device has finished, so the UI can tell "none" from "not known yet". */
  val hasScanned: Boolean = false,
  /** The model a benchmark is running on. */
  val benchModelId: String? = null,
) {
  val isTransferActive: Boolean
    get() = activeTransfer != null || importProgress != null

  /** The one model being prepared right now, paused while optimizing, or failed. */
  val transfer: TransferView?
    get() {
      importProgress?.let {
        return TransferView.ofCopy(it.fileName, it.fraction, it.bytesCopied, it.totalBytes, it.bytesPerSec)
      }
      activeTransfer?.let { return TransferView.ofProgress(it, transferOrigin) }
      pausedPack?.let { return TransferView.ofPausedOptimize(it, transferOrigin) }
      val failedFile = failedSource?.name ?: failedSpec?.fileName ?: return null
      return TransferView.ofFailure(
        fileName = failedFile,
        message = transferError.orEmpty(),
        optimizing = failedSource != null,
        profile = failedPackChoice.profile,
        origin = transferOrigin,
      )
    }

  /** Paused downloads other than the one already shown by [transfer]. */
  val pausedDownloads: List<PendingDownload>
    get() {
      val shown = activeTransfer?.sourceFileName ?: failedSpec?.fileName
      return pendingDownloads.filterNot { it.fileName == shown }
    }

  /**
   * The copy that is being turned into a model, or that still can be. It is hidden from the installed
   * list so a half-prepared model is never offered, or picked, as a finished one.
   */
  val unfinishedSourceName: String?
    get() = if (transferOrigin == TransferOrigin.EXISTING) {
      null
    } else {
      activeTransfer?.sourceFileName ?: pausedPack?.sourceGgufFile?.name ?: failedSource?.name
    }

  /** True while [modelId] is the file being read by the running transfer, so it must not be deleted. */
  fun isBeingPrepared(modelId: String): Boolean = activeTransfer?.sourceFileName == modelId

  /** True while something reads the files of [modelId]: a transfer or a benchmark. */
  fun isInUse(modelId: String): Boolean = isBeingPrepared(modelId) || benchModelId == modelId

  /** [all] without the copy still being prepared. [justFinished] is done, whatever the transfer says. */
  fun finishedModels(all: List<InstalledModel>, justFinished: String? = null): List<InstalledModel> =
    all.filterNot { it.file.name == unfinishedSourceName && it.file.name != justFinished }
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
  lateinit var modelStore: ModelStore
    private set
  lateinit var downloader: ModelDownloader
    private set
  lateinit var packer: AegonPacker
    private set
  lateinit var pipeline: DownloadPackPipeline
    private set
  lateinit var engine: AegonEngine
    private set
  lateinit var chatController: ChatController
    private set
  lateinit var bench: BenchController
    private set

  private val _modelManagerState = MutableStateFlow(ModelManagerUiState())
  val modelManagerState: StateFlow<ModelManagerUiState> = _modelManagerState.asStateFlow()

  @Volatile private var activePipelineControl: PipelineControl? = null
  private var importJob: Job? = null
  private var resumeOptimizeOnStart = false
  private var replacingModelId: String? = null
  private var idleReleaseJob: Job? = null
  private var lastObservedSettings: AppSettings = AppSettings()
  // Whole-second floor matches filesystem mtime granularity so files created right at startup are kept.
  private val processStartMs: Long = (System.currentTimeMillis() / 1000L) * 1000L

  override fun onCreate() {
    super.onCreate()

    modelsDir = File(filesDir, "models").apply { mkdirs() }
    externalDevDir = getExternalFilesDir(null)?.also { ext ->
      File(ext, "models").mkdirs()
    }

    // Extract bundled Hexagon v75 DSP skeleton in background at startup.
    appScope.launch(Dispatchers.IO) {
      runCatching { DspAssets.extract(this@AegonChatApp) }
        .onFailure { Log.w(TAG, "DSP asset extraction failed: ${it.message}") }
    }

    settingsStore = SettingsStore(this)
    activeModelPreference = CachedActiveModelPreference(
      initialId = null,
      onPersist = { id ->
        appScope.launch { settingsStore.setActiveModelId(id) }
      },
    )
    modelStore = ModelStore(
      modelsDir = modelsDir,
      externalDevDir = externalDevDir,
      activePreference = activeModelPreference,
    )
    downloader = ModelDownloader(
      modelsDir = modelsDir,
      httpClient = HttpUrlConnectionFetchClient(),
      freeSpaceProvider = ::availableModelsSpaceBytes,
    )
    packer = AegonPacker()
    pipeline = DownloadPackPipeline(
      modelsDir = modelsDir,
      downloader = downloader,
      packer = packer,
      freeSpaceProvider = ::availableModelsSpaceBytes,
    )
    engine = AegonEngine(this)
    chatController = ChatController(engine = engine, scope = appScope)
    bench = BenchController(
      engine = NativeBenchEngine(this),
      probe = AndroidDeviceProbe(this),
      store = BenchStore(File(filesDir, "bench-runs.json")),
      scope = appScope,
      makeRoom = ::makeRoomForBench,
    )
    appScope.launch {
      bench.state.map { it.live?.run?.modelId }.distinctUntilChanged().collect { id ->
        _modelManagerState.update { it.copy(benchModelId = id) }
      }
    }

    // Remove leftover cached photos from previous runs without touching in-flight camera captures
    // or anything attached in this process.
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

    settings = settingsStore.settings.stateIn(
      scope = appScope,
      started = SharingStarted.Eagerly,
      initialValue = AppSettings(),
    )

    appScope.launch {
      settings.collect { updated ->
        val prev = lastObservedSettings
        lastObservedSettings = updated
        activeModelPreference.syncFromStore(updated.activeModelId)
        chatController.onSettingsChanged(prev, updated)
        refreshModels(adoptExternal = false)
      }
    }

    ProcessLifecycleOwner.get().lifecycle.addObserver(object : DefaultLifecycleObserver {
      override fun onStart(owner: LifecycleOwner) {
        idleReleaseJob?.cancel()
        idleReleaseJob = null
        refreshModels(adoptExternal = true)
        if (resumeOptimizeOnStart) {
          resumeOptimizeOnStart = false
          resumePausedPack()
        }
      }

      override fun onStop(owner: LifecycleOwner) {
        idleReleaseJob?.cancel()
        idleReleaseJob = null
        bench.onBackground()
        chatController.releaseEngine()
      }
    })

    refreshModels(adoptExternal = true)
  }

  override fun onTrimMemory(level: Int) {
    super.onTrimMemory(level)
    if (level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND) {
      val freed = runCatching { AegonNativeLoadState.trimMemoryIfLoaded(level) }.getOrDefault(0L)
      if (freed > 0L) {
        Log.i(TAG, "onTrimMemory(level=$level): freed ${freed / (1024L * 1024L)} MiB T2 expert RAM")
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
  }

  fun availableModelsSpaceBytes(): Long {
    modelsDir.mkdirs()
    return modelsDir.usableSpace.coerceAtLeast(0L)
  }

  fun adbPushHintPath(): String {
    val extModels = externalDevDir?.let { File(it, "models") }
    return extModels?.absolutePath
      ?: "/sdcard/Android/data/${packageName}/files/models"
  }

  /** Frees Chat's model (it loads again with the next message) and pauses a model being prepared. */
  private suspend fun makeRoomForBench(): Boolean {
    idleReleaseJob?.cancel()
    chatController.releaseEngine().join()
    if (!_modelManagerState.value.isTransferActive) return true
    pauseActiveTransfer()
    return withTimeoutOrNull(PAUSE_TIMEOUT_MS) { _modelManagerState.first { !it.isTransferActive } } != null
  }

  /** Heavy work would slow a running benchmark down, so it has to wait. Says so and returns true. */
  private fun waitsForBench(): Boolean {
    if (!bench.isRunning) return false
    _modelManagerState.update {
      it.copy(errorMessage = "A benchmark is running. Stop it in Bench, or try again when it is done.")
    }
    return true
  }

  fun refreshModels(adoptExternal: Boolean = true) {
    appScope.launch {
      _modelManagerState.update { it.copy(isScanning = true) }
      val result = withContext(Dispatchers.IO) {
        // Taking over a model can copy gigabytes, which would slow a benchmark down.
        val adoptedCount = if (adoptExternal && !bench.isRunning) {
          modelStore.adoptExternalModels().adoptedFiles.size
        } else {
          0
        }
        val installed = listFinishedModels()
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
  }

  private fun listFinishedModels(justFinished: String? = null): List<InstalledModel> =
    _modelManagerState.value.finishedModels(modelStore.listInstalled(), justFinished)

  private fun listCombinedPendingDownloads(): List<PendingDownload> =
    downloader.listCombinedPendingDownloads()

  private fun clearCompanionDownloads(fileName: String) {
    downloader.clearCompanionDownload(fileName)
  }

  fun selectActiveModel(modelId: String) {
    appScope.launch {
      val switched = withContext(Dispatchers.IO) {
        if (modelStore.setActiveModel(modelId)) {
          val installed = listFinishedModels()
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
      if (wasActive) {
        chatController.releaseEngine().join()
      }
      withContext(Dispatchers.IO) {
        modelStore.deleteModel(modelId)
      }
      val installed = withContext(Dispatchers.IO) { listFinishedModels() }
      val nextActive = modelStore.activeModel(installed)
      if (wasActive) {
        chatController.onModelSwitched(nextActive)
      }
      _modelManagerState.update { current ->
        val clearedPausedPack = current.pausedPack?.takeIf { it.sourceGgufFile.exists() }
        val failedSourceGone = current.failedSource?.exists() == false
        current.copy(
          installed = installed,
          activeModel = nextActive,
          availableFreeBytes = availableModelsSpaceBytes(),
          pausedPack = clearedPausedPack,
          failedSource = current.failedSource.takeUnless { failedSourceGone },
          failedVisionSource = current.failedVisionSource.takeUnless { failedSourceGone },
          transferError = current.transferError.takeUnless { failedSourceGone },
          recentlyInstalledModelId = current.recentlyInstalledModelId.takeUnless { it == modelId },
          statusBanner = "Model deleted.",
        )
      }
    }
  }

  fun startDownloadAndPack(
    spec: DownloadSpec,
    packChoice: DownloadPackChoice,
    replacesModelId: String? = null,
  ) {
    val state = _modelManagerState.value
    if (state.isTransferActive || waitsForBench()) return
    appScope.launch {
      settingsStore.setDownloadPackChoice(packChoice)
    }
    // A download replaces a file with the same name, and cancelling it removes that file.
    val target = File(modelsDir, spec.fileName)
    when (DownloadStart.of(spec, target.exists(), state.unfinishedSourceName)) {
      DownloadStart.DOWNLOAD -> Unit
      DownloadStart.OPTIMIZE_EXISTING -> {
        val origin = if (state.unfinishedSourceName == target.name) state.transferOrigin else TransferOrigin.EXISTING
        val visionFile = ModelCatalog.companionVisionFile(modelsDir, spec.fileName)
        startOptimize(target, packChoice.profile ?: PackProfile.DEFAULT, origin, visionFile)
        return
      }
      DownloadStart.NAME_TAKEN -> {
        _modelManagerState.update {
          it.copy(errorMessage = "A model with this file name is already on this device. Delete it first to get it again.")
        }
        return
      }
    }
    replacingModelId = replacesModelId
    _modelManagerState.update {
      it.copy(
        errorMessage = null,
        transferError = null,
        statusBanner = null,
        failedSpec = null,
        failedSource = null,
        failedVisionSource = null,
        failedCanResume = false,
        pausedPack = null,
        transferOrigin = TransferOrigin.DOWNLOAD,
      )
    }
    ModelTransferService.startDownloadAndPack(this, spec, packChoice)
  }

  /** Re-downloads a previously installed preset with image support through the normal job. */
  fun getImageSupport(model: InstalledModel, preset: ModelPreset) {
    val profile = PackProfile.fromTag(model.quantTag) ?: settings.value.profile
    startDownloadAndPack(
      spec = preset.toDownloadSpec(),
      packChoice = DownloadPackChoice.of(profile),
      replacesModelId = model.id,
    )
  }

  /** Optimizes a model that was installed before the app did this by itself. */
  fun optimizeExistingModel(model: InstalledModel, profile: PackProfile) {
    if (_modelManagerState.value.isTransferActive || waitsForBench()) return
    val visionFile = ModelCatalog.companionVisionFile(modelsDir, model.file.name)
    startOptimize(model.file, profile, TransferOrigin.EXISTING, visionFile = visionFile)
  }

  /**
   * Optimizes [source], whose copy in app storage is removed once, and only if, that succeeds. The system can
   * refuse to start the work while the app is in the background; it is then left paused and continues
   * when the app is opened again.
   */
  private fun startOptimize(
    source: File,
    profile: PackProfile,
    origin: TransferOrigin,
    visionFile: File? = null,
  ) {
    _modelManagerState.update {
      it.copy(
        errorMessage = null,
        transferError = null,
        statusBanner = null,
        // Waiting until the service reports that it started, so the source is never listed as a model.
        pausedPack = PipelineResult.PausedPack(
          sourceGgufFile = source,
          profile = profile,
          deleteSourceOnComplete = true,
          visionGgufFile = visionFile,
        ),
        failedSpec = null,
        failedSource = null,
        failedVisionSource = null,
        failedCanResume = false,
        transferOrigin = origin,
      )
    }
    try {
      ModelTransferService.startPackLocal(
        context = this,
        sourceFile = source,
        profile = profile,
        deleteSource = true,
        visionFile = visionFile,
        useStagedDrafter = origin != TransferOrigin.IMPORT,
      )
    } catch (e: IllegalStateException) {
      Log.w(TAG, "Optimizing has to wait for the app to be open: ${e.message}")
      resumeOptimizeOnStart = true
      refreshModels(adoptExternal = false)
    }
  }

  fun resumePausedPack() {
    val state = _modelManagerState.value
    val paused = state.pausedPack ?: return
    if (state.isTransferActive || waitsForBench()) return
    startOptimize(paused.sourceGgufFile, paused.profile, state.transferOrigin, paused.visionGgufFile)
  }

  /** Retry after a failure: optimizes the copy that was kept, or downloads (continues) again. */
  fun retryFailedTransfer() {
    val state = _modelManagerState.value
    if (state.isTransferActive || waitsForBench()) return
    val source = state.failedSource
    val spec = state.failedSpec
    when {
      source != null && source.exists() ->
        startOptimize(
          source = source,
          profile = state.failedPackChoice.profile ?: PackProfile.DEFAULT,
          origin = state.transferOrigin,
          visionFile = state.failedVisionSource?.takeIf { it.exists() },
        )
      spec != null -> startDownloadAndPack(spec, state.failedPackChoice, replacesModelId = replacingModelId)
    }
  }

  /** Gives up on the paused or failed model and removes what was fetched for it. Installed models are kept. */
  fun discardTransfer() {
    val state = _modelManagerState.value
    if (state.isTransferActive) return
    replacingModelId = null
    val partial = state.failedSpec?.fileName
    val source = (state.pausedPack?.sourceGgufFile ?: state.failedSource)
      ?.takeIf { state.transferOrigin != TransferOrigin.EXISTING }
    val visionSource = (state.pausedPack?.visionGgufFile ?: state.failedVisionSource)
      ?.takeIf { state.transferOrigin != TransferOrigin.EXISTING }
    appScope.launch {
      withContext(Dispatchers.IO) {
        source?.delete()
        visionSource?.delete()
        if (partial != null) clearCompanionDownloads(partial)
        if (source != null && source.name != partial) clearCompanionDownloads(source.name)
      }
      _modelManagerState.update {
        it.copy(
          pausedPack = null,
          failedSpec = null,
          failedSource = null,
          failedVisionSource = null,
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

  /** Stops the work and removes what was fetched. A model that was already installed is always kept. */
  fun cancelActiveTransfer() {
    val keepSourceGguf = _modelManagerState.value.transferOrigin == TransferOrigin.EXISTING
    if (_modelManagerState.value.importProgress != null) {
      importJob?.cancel()
      return
    }
    val control = activePipelineControl
    val currentFileName = _modelManagerState.value.activeTransfer?.sourceFileName
    if (control != null) {
      control.cancel(keepSourceGguf = keepSourceGguf)
      ModelTransferService.cancelTransfer(this, keepSourceGguf = keepSourceGguf, fileName = currentFileName)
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
          transferError = it.transferError.takeIf { _ -> it.failedSource != null },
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
        val sanitizedName = ModelStore.sanitizeFileName(meta.displayName)
        val format = ModelUrlValidator.formatForFileName(sanitizedName)
        if (format == null) {
          _modelManagerState.update {
            it.copy(errorMessage = "This file is not a model Aegon can run.")
          }
          return@launch
        }

        val expectedSize = meta.sizeBytes?.takeIf { it > 0L }
        if (expectedSize != null) {
          val available = availableModelsSpaceBytes()
          val needed = PackNaming.requiredFreeBytesForDownloadAndPack(
            ggufTotalBytes = expectedSize,
            alreadyDownloadedBytes = 0L,
            profile = settings.value.profile.takeIf { TransferView.needsOptimize(sanitizedName) },
            headroomBytes = ByteFormat.DEFAULT_FREE_HEADROOM_BYTES,
          )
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
            pausedPack = null,
            failedSpec = null,
            failedSource = null,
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

          input.use { stream ->
            FileOutputStream(tmp).use { out ->
              val buffer = ByteArray(1 shl 20)
              var copied = 0L
              var lastEmitNs = System.nanoTime()
              var lastSampleNs = lastEmitNs
              var bytesSinceSample = 0L
              var smoothedSpeed = 0.0

              while (true) {
                val read = stream.read(buffer)
                if (read < 0) break
                if (read == 0) continue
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
                  _modelManagerState.update { state ->
                    state.copy(
                      importProgress = ImportTransferProgress(
                        fileName = sanitizedName,
                        bytesCopied = copied,
                        totalBytes = expectedSize,
                        bytesPerSec = smoothedSpeed.toLong(),
                      ),
                    )
                  }
                  lastEmitNs = nowNs
                }
              }
              out.flush()
              runCatching { out.fd.sync() }
            }
          }

          if (!tmp.renameTo(target)) {
            tmp.delete()
            throw IllegalStateException("The model could not be saved on this device.")
          }
          // Never leave an old drafter attached to a freshly imported model of the same name.
          if (!TransferView.needsOptimize(target.name)) {
            DrafterStorage.deleteDrafterForModel(target)
          }
          tempFile = null
          target
        }

        _modelManagerState.update { it.copy(importProgress = null) }
        if (TransferView.needsOptimize(targetFile.name)) {
          startOptimize(targetFile, settings.value.profile, TransferOrigin.IMPORT)
        } else {
          onNewModelInstalled(targetFile)
        }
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

  fun updateSpeculativeDecoding(enabled: Boolean) {
    appScope.launch { settingsStore.setSpeculativeDecoding(enabled) }
  }

  fun updateChatTemplate(template: ChatTemplateFamily) {
    appScope.launch { settingsStore.setChatTemplate(template) }
  }

  fun updateSystemPrompt(prompt: String) {
    appScope.launch { settingsStore.setSystemPrompt(prompt) }
  }

  fun updateDownloadPackChoice(choice: DownloadPackChoice) {
    appScope.launch { settingsStore.setDownloadPackChoice(choice) }
  }

  internal fun onTransferStarted(control: PipelineControl, initialProgress: PipelineProgress) {
    activePipelineControl = control
    _modelManagerState.update {
      it.copy(
        activeTransfer = initialProgress,
        pausedPack = null,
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

        is PipelineResult.PausedPack -> {
          _modelManagerState.update { it.copy(activeTransfer = null, pausedPack = result) }
          refreshModels(adoptExternal = false)
        }

        is PipelineResult.Cancelled -> {
          val kept = result.keptSourceFile?.takeIf { it.exists() }
          val keptVision = result.keptVisionFile?.takeIf { it.exists() }
          if (kept == null) {
            replacingModelId = null
          }
          _modelManagerState.update {
            if (kept != null && it.transferOrigin != TransferOrigin.EXISTING) {
              // Cancelled from the notification: the download is worth keeping, so it waits as paused.
              it.copy(
                activeTransfer = null,
                pausedPack = PipelineResult.PausedPack(
                  sourceGgufFile = kept,
                  profile = it.activeTransfer?.packProfile ?: PackProfile.DEFAULT,
                  deleteSourceOnComplete = true,
                  visionGgufFile = keptVision,
                ),
              )
            } else {
              it.copy(activeTransfer = null, statusBanner = "Cancelled.")
            }
          }
          refreshModels(adoptExternal = false)
        }

        is PipelineResult.Failed -> {
          _modelManagerState.update {
            // The optimize stage does not report the profile it used, the progress before it does.
            val choice = it.activeTransfer?.packProfile?.let(DownloadPackChoice::of) ?: result.packChoice
            val message = UserText.plain(result.message)
            val hasCard = result.failedSpec != null || result.keptSourceFile != null
            it.copy(
              activeTransfer = null,
              errorMessage = message.takeUnless { hasCard },
              transferError = message.takeIf { hasCard },
              failedSpec = result.failedSpec,
              failedSource = result.keptSourceFile,
              failedVisionSource = result.keptVisionFile,
              failedCanResume = result.canResumeDownload,
              failedPackChoice = choice,
            )
          }
          refreshModels(adoptExternal = false)
        }
      }
    }
  }

  private suspend fun onNewModelInstalled(modelFile: File) {
    val previousActive = _modelManagerState.value.activeModel
    val replaceId = replacingModelId
    replacingModelId = null

    var finalFile = modelFile
    var replacedOldActive = false
    if (replaceId != null && replaceId != modelFile.name) {
      val oldFile = File(modelsDir, replaceId)
      if (oldFile.exists()) {
        val wasActive = previousActive?.id == replaceId
        if (wasActive) {
          chatController.releaseEngine().join()
          replacedOldActive = true
        }
        withContext(Dispatchers.IO) {
          if (oldFile.delete()) {
            if (modelFile.renameTo(oldFile)) {
              DrafterStorage.moveDrafterForRenamedModel(fromModelFile = modelFile, toModelFile = oldFile)
              finalFile = oldFile
            } else {
              DrafterStorage.deleteDrafterForModel(oldFile)
            }
          }
        }
      }
    }

    // Optimizing the active model replaces its file, so the new one takes its place.
    val replacedActive = replacedOldActive || (previousActive != null && !previousActive.file.exists())
    val hadActiveBefore = previousActive != null && !replacedActive
    val installed = withContext(Dispatchers.IO) { listFinishedModels(justFinished = finalFile.name) }
    val installedEntry = installed.firstOrNull { it.file.name == finalFile.name }

    val active = if ((!hadActiveBefore || replacedOldActive) && installedEntry != null) {
      withContext(Dispatchers.IO) { modelStore.setActiveModel(installedEntry.id) }
      installedEntry
    } else {
      modelStore.activeModel(installed)
    }

    if (replacedActive && !chatController.isBusy) {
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
        pausedPack = null,
        statusBanner = null,
        recentlyInstalledModelId = installedEntry?.id,
        errorMessage = null,
        transferError = null,
        failedSpec = null,
        failedSource = null,
        failedVisionSource = null,
        failedCanResume = false,
      )
    }
  }

  private fun scheduleIdleRelease() {
    idleReleaseJob?.cancel()
    idleReleaseJob = appScope.launch {
      delay(IDLE_RELEASE_TIMEOUT_MS)
      if (!chatController.isBusy) {
        chatController.releaseEngine()
      }
    }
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
    val fallbackName = uri.lastPathSegment?.substringAfterLast('/') ?: "model.gguf"
    return DocumentMeta(
      displayName = name?.takeIf { it.isNotBlank() } ?: fallbackName,
      sizeBytes = size,
    )
  }

  companion object {
    private const val TAG = "AegonChatApp"
    private const val IDLE_RELEASE_TIMEOUT_MS = 5L * 60L * 1000L
    private const val PAUSE_TIMEOUT_MS = 15_000L
  }
}
