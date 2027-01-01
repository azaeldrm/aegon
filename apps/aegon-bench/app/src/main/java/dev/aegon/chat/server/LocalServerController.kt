package dev.aegon.chat.server

import dev.aegon.chat.engine.ChatEngine
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.LocalServerAccess
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.io.IOException
import java.net.BindException

internal sealed interface LocalServerState {
  data object Stopped : LocalServerState
  data object Starting : LocalServerState
  data class Running(
    val port: Int,
    val activity: ServerActivity,
    val access: LocalServerAccess = LocalServerAccess.LOOPBACK,
  ) : LocalServerState
  data class Failed(val message: String) : LocalServerState
}

internal interface ManagedHttpServer {
  fun start(port: Int): Int
  fun stop()
}

private class RealManagedHttpServer(private val server: LocalApiServer) : ManagedHttpServer {
  override fun start(port: Int): Int = server.start(port)
  override fun stop() = server.stop()
}

internal class LocalServerController(
  private val activity: StateFlow<ServerActivity>,
  private val scope: CoroutineScope,
  private val serverFactory: (LocalServerAccess) -> ManagedHttpServer,
  private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
  private val allowEphemeralPort: Boolean = false,
) {
  constructor(
    backend: ApiBackend,
    activity: StateFlow<ServerActivity>,
    scope: CoroutineScope,
    ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    tokenProvider: () -> String = { "" },
    vpnAddressesProvider: () -> Set<String> = { emptySet() },
  ) : this(
    activity = activity,
    scope = scope,
    serverFactory = { access ->
      RealManagedHttpServer(
        LocalApiServer(
          backend = backend,
          access = access,
          tokenProvider = tokenProvider,
          vpnAddressesProvider = vpnAddressesProvider,
        ),
      )
    },
    ioDispatcher = ioDispatcher,
  )

  private val stateLock = Any()
  private var generation: Long = 0L
  private var activeServer: ManagedHttpServer? = null
  private var activePort: Int? = null
  private var activeAccess: LocalServerAccess? = null
  private var startingPort: Int? = null
  private var startingAccess: LocalServerAccess? = null
  private var startJob: Job? = null
  private var activityJob: Job? = null

  private val _state = MutableStateFlow<LocalServerState>(LocalServerState.Stopped)
  val state: StateFlow<LocalServerState> = _state.asStateFlow()

  val isRunningOrStarting: Boolean
    get() = _state.value is LocalServerState.Starting || _state.value is LocalServerState.Running

  val isRunning: Boolean
    get() = _state.value is LocalServerState.Running

  fun start(port: Int, access: LocalServerAccess = LocalServerAccess.LOOPBACK): Job {
    val valid = (allowEphemeralPort && port == 0) ||
      port in AppSettings.MIN_LOCAL_SERVER_PORT..AppSettings.MAX_LOCAL_SERVER_PORT
    if (!valid) {
      synchronized(stateLock) {
        if (!isRunningOrStarting) {
          _state.value = LocalServerState.Failed(
            "Choose a port between ${AppSettings.MIN_LOCAL_SERVER_PORT} and ${AppSettings.MAX_LOCAL_SERVER_PORT}.",
          )
        }
      }
      return completedJob()
    }

    val prevServer: ManagedHttpServer?
    val prevStart: Job?
    val prevActivity: Job?
    val myGen: Long
    val job: Job

    synchronized(stateLock) {
      val current = _state.value
      if (port != 0 && current is LocalServerState.Running && current.port == port && current.access == access) {
        return completedJob()
      }
      val existingStart = startJob
      if (
        port != 0 &&
        current is LocalServerState.Starting &&
        startingPort == port &&
        startingAccess == access &&
        existingStart?.isActive == true
      ) {
        return existingStart
      }

      generation += 1L
      myGen = generation
      prevServer = activeServer
      prevStart = startJob
      prevActivity = activityJob
      activeServer = null
      activePort = null
      activeAccess = null
      startingPort = port
      startingAccess = access
      activityJob = null
      _state.value = LocalServerState.Starting

      job = scope.launch(ioDispatcher, start = CoroutineStart.LAZY) {
        prevStart?.cancel()
        prevActivity?.cancel()
        runCatching { prevServer?.stop() }

        val server = serverFactory(access)
        val boundPort = try {
          server.start(port)
        } catch (ce: CancellationException) {
          runCatching { server.stop() }
          throw ce
        } catch (t: Throwable) {
          runCatching { server.stop() }
          synchronized(stateLock) {
            if (myGen == generation) {
              startingPort = null
              startingAccess = null
              _state.value = LocalServerState.Failed(plainStartError(port, t))
            }
          }
          return@launch
        }

        val accepted = synchronized(stateLock) {
          if (myGen != generation) {
            false
          } else {
            activeServer = server
            activePort = boundPort
            activeAccess = access
            startingPort = null
            startingAccess = null
            _state.value = LocalServerState.Running(boundPort, activity.value, access)
            activityJob = scope.launch {
              activity.collect { latest ->
                synchronized(stateLock) {
                  if (myGen == generation && activePort == boundPort && activeAccess == access) {
                    _state.value = LocalServerState.Running(boundPort, latest, access)
                  }
                }
              }
            }
            true
          }
        }
        if (!accepted) {
          runCatching { server.stop() }
        }
      }
      startJob = job
    }

    job.start()
    return job
  }

  fun stop() {
    val serverToStop: ManagedHttpServer?
    val startToCancel: Job?
    val activityToCancel: Job?

    synchronized(stateLock) {
      generation += 1L
      serverToStop = activeServer
      startToCancel = startJob
      activityToCancel = activityJob
      activeServer = null
      activePort = null
      activeAccess = null
      startingPort = null
      startingAccess = null
      startJob = null
      activityJob = null
      _state.value = LocalServerState.Stopped
    }

    startToCancel?.cancel()
    activityToCancel?.cancel()
    runCatching { serverToStop?.stop() }
  }

  fun markFailed(message: String) {
    val serverToStop: ManagedHttpServer?
    val startToCancel: Job?
    val activityToCancel: Job?

    synchronized(stateLock) {
      generation += 1L
      serverToStop = activeServer
      startToCancel = startJob
      activityToCancel = activityJob
      activeServer = null
      activePort = null
      activeAccess = null
      startingPort = null
      startingAccess = null
      startJob = null
      activityJob = null
      _state.value = LocalServerState.Failed(message)
    }

    startToCancel?.cancel()
    activityToCancel?.cancel()
    runCatching { serverToStop?.stop() }
  }

  companion object {
    private fun completedJob(): Job = Job().apply { complete() }

    internal fun plainStartError(port: Int, error: Throwable): String = when (error) {
      is BindException -> "Port $port is already in use. Choose another port."
      is SecurityException -> "Port $port is not available on this device. Choose another port."
      is IllegalArgumentException ->
        "Choose a port between ${AppSettings.MIN_LOCAL_SERVER_PORT} and ${AppSettings.MAX_LOCAL_SERVER_PORT}."
      is IOException -> {
        val msg = error.message.orEmpty()
        if (
          msg.contains("address already in use", ignoreCase = true) ||
          msg.contains("EADDRINUSE", ignoreCase = true)
        ) {
          "Port $port is already in use. Choose another port."
        } else {
          "Could not start the local server on port $port."
        }
      }
      else -> "Could not start the local server on port $port."
    }
  }
}

internal object LocalServerLifecyclePolicy {
  enum class OnStopAction {
    RELEASE_ENGINE,
    KEEP_ENGINE_STOP_CHAT,
  }

  fun onAppBackground(serverActive: Boolean): OnStopAction =
    if (serverActive) OnStopAction.KEEP_ENGINE_STOP_CHAT else OnStopAction.RELEASE_ENGINE

  fun shouldReleaseOnIdleTimeout(chatBusy: Boolean, serverActive: Boolean): Boolean =
    !chatBusy && !serverActive

  fun shouldReleaseOnServerStop(appInForeground: Boolean, chatBusy: Boolean, benchRunning: Boolean): Boolean =
    !appInForeground && !chatBusy && !benchRunning

  suspend fun releaseIdleServerModelIfFree(
    serverActive: Boolean,
    gate: EngineGate,
    engine: ChatEngine,
  ): Boolean {
    if (!serverActive || !engine.isLoaded || gate.owner.value != null) return false
    val result = gate.tryWithEngine(
      owner = EngineOwner.SERVER,
      maxWaiting = 0,
      timeoutMs = 0L,
    ) {
      if (engine.isLoaded && !engine.isGenerating) {
        engine.release()
        true
      } else {
        false
      }
    }
    return result is EngineAcquireResult.Acquired && result.value
  }
}

internal class BackgroundGraceController(
  private val scope: CoroutineScope,
  private val graceMs: Long = BACKGROUND_RELEASE_GRACE_MS,
  private val isServerActive: () -> Boolean,
  private val shouldSchedule: () -> Boolean,
  private val onRelease: () -> Unit,
) {
  private var pendingJob: Job? = null

  val hasPendingRelease: Boolean
    get() = pendingJob?.isActive == true

  fun onForeground() {
    cancel()
  }

  fun onBackground(): Boolean {
    cancel()
    if (isServerActive() || !shouldSchedule()) return false
    schedule()
    return true
  }

  fun onTurnCompletedInBackground(): Boolean {
    if (isServerActive()) return false
    if (hasPendingRelease) return true
    if (!shouldSchedule()) return false
    schedule()
    return true
  }

  fun onImmediateMemoryPressure(): Boolean {
    cancel()
    if (isServerActive()) return false
    onRelease()
    return true
  }

  fun cancel() {
    pendingJob?.cancel()
    pendingJob = null
  }

  private fun schedule() {
    pendingJob = scope.launch {
      delay(graceMs)
      pendingJob = null
      if (!isServerActive()) {
        onRelease()
      }
    }
  }

  companion object {
    const val BACKGROUND_RELEASE_GRACE_MS = 15_000L
  }
}

internal object LocalServerNotificationPolicy {
  const val TITLE = "Local server"
  const val UPDATE_MIN_INTERVAL_MS = 500L

  fun needsWakeLock(state: LocalServerState): Boolean {
    val running = state as? LocalServerState.Running ?: return false
    return running.activity !is ServerActivity.Idle || running.activity.waiting > 0
  }

  fun formatText(
    state: LocalServerState,
    configuredPort: Int,
    loadedModelName: String?,
    loadedBackend: String?,
    fallbackModelName: String?,
    fallbackBackend: String,
    access: LocalServerAccess = LocalServerAccess.LOOPBACK,
    displayHost: String? = null,
  ): String = when (state) {
    LocalServerState.Starting -> when (access) {
      LocalServerAccess.LOOPBACK -> "Starting on 127.0.0.1:$configuredPort"
      LocalServerAccess.TAILSCALE,
      LocalServerAccess.LAN,
      -> if (!displayHost.isNullOrBlank()) {
        "Starting on $displayHost:$configuredPort"
      } else {
        "Starting on port $configuredPort"
      }
    }
    LocalServerState.Stopped -> "Stopped"
    is LocalServerState.Failed -> state.message
    is LocalServerState.Running -> {
      val (model, backend, status) = when (val a = state.activity) {
        is ServerActivity.Idle -> Triple(
          loadedModelName ?: fallbackModelName,
          loadedBackend ?: fallbackBackend,
          "Idle",
        )
        is ServerActivity.Loading -> Triple(a.modelName, a.backend, "Loading")
        is ServerActivity.Generating -> Triple(a.modelName, a.backend, "Answering")
      }
      val statusWithQueue = if (state.activity.waiting > 0) {
        "$status (${state.activity.waiting} waiting)"
      } else {
        status
      }
      val endpoint = when (state.access) {
        LocalServerAccess.LOOPBACK -> "127.0.0.1:${state.port}"
        LocalServerAccess.TAILSCALE -> if (!displayHost.isNullOrBlank()) {
          "Tailscale $displayHost:${state.port}"
        } else {
          "Tailscale not connected"
        }
        LocalServerAccess.LAN -> if (!displayHost.isNullOrBlank()) {
          "Local network $displayHost:${state.port}"
        } else {
          "Local network not connected"
        }
      }
      buildString {
        if (!model.isNullOrBlank()) {
          append(model)
          append(" · ")
        }
        append(backend)
        append(" · ")
        append(endpoint)
        append(" · ")
        append(statusWithQueue)
      }
    }
  }
}
