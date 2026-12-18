package dev.aegon.chat

import android.app.Application
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.ProcessLifecycleOwner
import dev.aegon.chat.chat.ChatController
import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.AegonPacker
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.engine.DownloadPackChoice
import dev.aegon.chat.engine.DspAssets
import dev.aegon.chat.engine.PackProfile
import dev.aegon.chat.models.ByteFormat
import dev.aegon.chat.models.DownloadPackPipeline
import dev.aegon.chat.models.DownloadSpec
import dev.aegon.chat.models.HttpUrlConnectionFetchClient
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.ModelDownloader
import dev.aegon.chat.models.ModelStore
import dev.aegon.chat.models.ModelUrlValidator
import dev.aegon.chat.models.PendingDownload
import dev.aegon.chat.models.PipelineControl
import dev.aegon.chat.models.PipelineProgress
import dev.aegon.chat.models.PipelineResult
import dev.aegon.chat.models.PipelineStage
import dev.aegon.chat.service.ModelTransferService
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.CachedActiveModelPreference
import dev.aegon.chat.settings.SettingsStore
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
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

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
  val errorMessage: String? = null,
  val failedSpec: DownloadSpec? = null,
  val failedCanResume: Boolean = false,
  val failedPackChoice: DownloadPackChoice = DownloadPackChoice.DEFAULT,
  val isScanning: Boolean = false,
  /** False until the first scan of the device has finished, so the UI can tell "none" from "not known yet". */
  val hasScanned: Boolean = false,
) {
  val isTransferActive: Boolean
    get() = activeTransfer != null || importProgress != null

  val hasInstalledModels: Boolean
    get() = installed.isNotEmpty()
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

  private val _modelManagerState = MutableStateFlow(ModelManagerUiState())
  val modelManagerState: StateFlow<ModelManagerUiState> = _modelManagerState.asStateFlow()

  @Volatile private var activePipelineControl: PipelineControl? = null
  private var importJob: Job? = null
  private var idleReleaseJob: Job? = null
  private var lastObservedSettings: AppSettings = AppSettings()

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
      }

      override fun onStop(owner: LifecycleOwner) {
        idleReleaseJob?.cancel()
        idleReleaseJob = null
        chatController.releaseEngine()
      }
    })

    refreshModels(adoptExternal = true)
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

  fun refreshModels(adoptExternal: Boolean = true) {
    appScope.launch {
      _modelManagerState.update { it.copy(isScanning = true) }
      val result = withContext(Dispatchers.IO) {
        val adoptedCount = if (adoptExternal) {
          modelStore.adoptExternalModels().adoptedFiles.size
        } else {
          0
        }
        val installed = modelStore.listInstalled()
        val active = modelStore.activeModel(installed)
        val freeBytes = availableModelsSpaceBytes()
        val pending = downloader.listPendingDownloads()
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
          result.adoptedCount > 0 -> "Discovered ${result.adoptedCount} model file(s) from device storage."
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
          statusBanner = active?.let { m -> "Active model: ${m.displayName}" },
          errorMessage = null,
        )
      }
    }
  }

  fun deleteModel(modelId: String) {
    appScope.launch {
      val wasActive = _modelManagerState.value.activeModel?.id == modelId
      if (wasActive) {
        chatController.releaseEngine().join()
      }
      withContext(Dispatchers.IO) {
        modelStore.deleteModel(modelId)
      }
      val installed = withContext(Dispatchers.IO) { modelStore.listInstalled() }
      val nextActive = modelStore.activeModel(installed)
      if (wasActive) {
        chatController.onModelSwitched(nextActive)
      }
      _modelManagerState.update { current ->
        val clearedPausedPack = current.pausedPack?.takeIf { it.sourceGgufFile.exists() }
        current.copy(
          installed = installed,
          activeModel = nextActive,
          availableFreeBytes = availableModelsSpaceBytes(),
          pausedPack = clearedPausedPack,
          recentlyInstalledModelId = current.recentlyInstalledModelId.takeUnless { it == modelId },
          statusBanner = "Deleted model.",
        )
      }
    }
  }

  fun startDownloadAndPack(
    spec: DownloadSpec,
    packChoice: DownloadPackChoice,
  ) {
    if (_modelManagerState.value.isTransferActive) return
    appScope.launch {
      settingsStore.setDownloadPackChoice(packChoice)
    }
    _modelManagerState.update {
      it.copy(
        errorMessage = null,
        statusBanner = null,
        failedSpec = null,
        failedCanResume = false,
        pausedPack = null,
      )
    }
    ModelTransferService.startDownloadAndPack(this, spec, packChoice)
  }

  fun startPackExistingModel(
    model: InstalledModel,
    profile: PackProfile,
    deleteSource: Boolean,
  ) {
    if (_modelManagerState.value.isTransferActive) return
    _modelManagerState.update {
      it.copy(
        errorMessage = null,
        statusBanner = null,
        pausedPack = null,
      )
    }
    ModelTransferService.startPackLocal(
      context = this,
      sourceFile = model.file,
      profile = profile,
      deleteSource = deleteSource,
    )
  }

  fun resumePausedPack() {
    val paused = _modelManagerState.value.pausedPack ?: return
    if (_modelManagerState.value.isTransferActive) return
    _modelManagerState.update { it.copy(pausedPack = null, errorMessage = null) }
    ModelTransferService.startPackLocal(
      context = this,
      sourceFile = paused.sourceGgufFile,
      profile = paused.profile,
      deleteSource = paused.deleteSourceOnComplete,
    )
  }

  fun discardPausedPack(deleteSourceGguf: Boolean) {
    val paused = _modelManagerState.value.pausedPack ?: return
    appScope.launch {
      if (deleteSourceGguf) {
        withContext(Dispatchers.IO) {
          paused.sourceGgufFile.delete()
        }
      }
      _modelManagerState.update {
        it.copy(
          pausedPack = null,
          statusBanner = if (deleteSourceGguf) {
            "Removed ${paused.sourceGgufFile.name}."
          } else {
            "Kept raw ${paused.sourceGgufFile.name}."
          },
        )
      }
      refreshModels(adoptExternal = false)
    }
  }

  fun pauseActiveTransfer() {
    activePipelineControl?.pause()
    ModelTransferService.pauseTransfer(this)
  }

  fun cancelActiveTransfer(keepSourceGguf: Boolean = false) {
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
        downloader.clearPartialDownload(fileName)
      }
      _modelManagerState.update {
        it.copy(
          errorMessage = null,
          failedSpec = null,
          failedCanResume = false,
        )
      }
      refreshModels(adoptExternal = false)
    }
  }

  fun importFromDocumentUri(uri: Uri) {
    if (_modelManagerState.value.isTransferActive) return

    importJob = appScope.launch {
      var tempFile: File? = null
      try {
        val meta = withContext(Dispatchers.IO) { queryDocumentMeta(uri) }
        val sanitizedName = ModelStore.sanitizeFileName(meta.displayName)
        val format = ModelUrlValidator.formatForFileName(sanitizedName)
        if (format == null) {
          _modelManagerState.update {
            it.copy(errorMessage = "Unsupported file \"$sanitizedName\". Pick a .gguf or .aegon model.")
          }
          return@launch
        }

        val expectedSize = meta.sizeBytes?.takeIf { it > 0L }
        if (expectedSize != null) {
          val available = availableModelsSpaceBytes()
          val needed = expectedSize + ByteFormat.DEFAULT_FREE_HEADROOM_BYTES
          if (available < needed) {
            _modelManagerState.update {
              it.copy(
                errorMessage = "Not enough free storage to import $sanitizedName " +
                  "(need ${ByteFormat.formatBytes(needed)}, ${ByteFormat.formatBytes(available)} available).",
              )
            }
            return@launch
          }
        }

        _modelManagerState.update {
          it.copy(
            errorMessage = null,
            statusBanner = null,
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
            ?: throw IllegalStateException("Could not open selected file.")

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
            throw IllegalStateException("Failed to save imported model to storage.")
          }
          tempFile = null
          target
        }

        onNewModelInstalled(targetFile, "Imported ${targetFile.name}")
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
            errorMessage = "Import failed: ${t.message ?: t.javaClass.simpleName}",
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

  fun sendMessage(rawText: String) {
    idleReleaseJob?.cancel()
    val model = _modelManagerState.value.activeModel
    val job = chatController.sendMessage(
      rawText = rawText,
      model = model,
      settings = settings.value,
    )
    job?.invokeOnCompletion {
      scheduleIdleRelease()
    }
  }

  fun regenerateLast() {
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
        is PipelineResult.Installed -> {
          val msg = if (result.packedFromGguf) {
            "Packed & ready: ${result.modelFile.name}"
          } else {
            "Ready: ${result.modelFile.name}"
          }
          onNewModelInstalled(result.modelFile, msg)
        }

        is PipelineResult.PausedDownload -> {
          _modelManagerState.update {
            it.copy(
              activeTransfer = null,
              statusBanner = "Download paused (${ByteFormat.formatProgressMb(result.bytesDownloaded, result.totalBytes)}).",
            )
          }
          refreshModels(adoptExternal = false)
        }

        is PipelineResult.PausedPack -> {
          _modelManagerState.update {
            it.copy(
              activeTransfer = null,
              pausedPack = result,
              statusBanner = "Packing paused. Downloaded ${result.sourceGgufFile.name} was kept.",
            )
          }
          refreshModels(adoptExternal = false)
        }

        is PipelineResult.Cancelled -> {
          val msg = if (result.keptSourceFile != null) {
            "Cancelled packing. Kept ${result.keptSourceFile.name}."
          } else {
            "Transfer cancelled."
          }
          _modelManagerState.update {
            it.copy(
              activeTransfer = null,
              statusBanner = msg,
            )
          }
          refreshModels(adoptExternal = false)
        }

        is PipelineResult.Failed -> {
          _modelManagerState.update {
            it.copy(
              activeTransfer = null,
              errorMessage = result.message,
              failedSpec = result.failedSpec,
              failedCanResume = result.canResumeDownload,
              failedPackChoice = result.packChoice,
            )
          }
          refreshModels(adoptExternal = false)
        }
      }
    }
  }

  private suspend fun onNewModelInstalled(modelFile: File, message: String) {
    val hadActiveBefore = _modelManagerState.value.activeModel != null
    val installed = withContext(Dispatchers.IO) { modelStore.listInstalled() }
    val installedEntry = installed.firstOrNull { it.file.name == modelFile.name }

    val active = if (!hadActiveBefore && installedEntry != null) {
      withContext(Dispatchers.IO) { modelStore.setActiveModel(installedEntry.id) }
      installedEntry
    } else {
      modelStore.activeModel(installed)
    }

    val offerActivateId = if (hadActiveBefore && installedEntry != null && active?.id != installedEntry.id) {
      installedEntry.id
    } else {
      null
    }

    _modelManagerState.update {
      it.copy(
        installed = installed,
        activeModel = active,
        availableFreeBytes = availableModelsSpaceBytes(),
        pendingDownloads = withContext(Dispatchers.IO) { downloader.listPendingDownloads() },
        activeTransfer = null,
        importProgress = null,
        pausedPack = null,
        statusBanner = message,
        recentlyInstalledModelId = offerActivateId,
        errorMessage = null,
        failedSpec = null,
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
  }
}
