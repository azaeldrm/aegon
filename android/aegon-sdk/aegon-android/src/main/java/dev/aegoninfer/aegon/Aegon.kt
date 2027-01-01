package dev.aegoninfer.aegon

import android.content.Context
import android.content.pm.ApplicationInfo
import android.os.Build
import android.os.Looper
import android.util.Log
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Loaded on-device LLM inference engine owning one model and its hardware lease.
 * Call [load] and [generate] off the main thread; [cancel], [yieldHardware], [resumeHardware], and [close] are thread-safe.
 */
public class Aegon internal constructor(
    enginePtr: Long,
    /** Metadata describing the loaded model. */
    public val model: ModelInfo,
    internal val native: AegonNativeBridge,
) : AutoCloseable {
    private val stateLock = Any()
    private var nativeHandle: Long = enginePtr

    @Volatile
    private var closed: Boolean = (enginePtr == 0L)
    private var inFlight: Int = 0
    private val inFlightDepth = ThreadLocal.withInitial { 0 }
    private val inListenerDepth = ThreadLocal.withInitial { 0 }
    private val openSessions = linkedSetOf<AegonSession>()

    @Volatile
    private var currentHardwareListener: HardwareListener? = null

    /** Returns `true` after [close] has been called. */
    public val isClosed: Boolean
        get() = closed

    /** Route that the next job will try first; throws [AegonException] if closed. */
    public val route: Route
        get() = withEngineHandle { ptr ->
            Route.fromNativeValueOrNull(native.getRoute(ptr)) ?: Route.CPU
        }

    /** `true` if a hardware yield request is currently active; throws [AegonException] if closed. */
    public val isHardwareYielded: Boolean
        get() = withEngineHandle { ptr ->
            native.isYielded(ptr)
        }

    /** `true` if the loaded model embeds a vision encoder; throws [AegonException] if closed. */
    public val hasVision: Boolean
        get() = withEngineHandle { ptr ->
            native.modelHasVision(ptr)
        }

    /** Optional listener receiving ordered hardware transition events on an engine-owned thread. */
    public var hardwareListener: HardwareListener?
        get() = currentHardwareListener
        set(value) {
            val ptr = synchronized(stateLock) {
                if (closed || nativeHandle == 0L) {
                    currentHardwareListener = null
                    return
                }
                currentHardwareListener = value
                inFlight += 1
                nativeHandle
            }
            val prevDepth = inFlightDepth.get() ?: 0
            inFlightDepth.set(prevDepth + 1)
            try {
                val callback = value?.let { listener ->
                    RawHardwareCallback { type, routeValue, reasonValue, job, waitedMs ->
                        val eventType = HardwareEventType.fromNativeValueOrNull(type) ?: return@RawHardwareCallback
                        val eventRoute = Route.fromNativeValueOrNull(routeValue) ?: return@RawHardwareCallback
                        val eventReason = HardwareReason.fromNativeValueOrNull(reasonValue)
                        val event = HardwareEvent(
                            type = eventType,
                            route = eventRoute,
                            reason = eventReason,
                            waitedMs = waitedMs,
                            job = job,
                        )
                        try {
                            listener.onHardwareEvent(event)
                        } catch (_: Throwable) {
                        }
                    }
                }
                native.setHardwareListener(ptr, callback)
            } finally {
                inFlightDepth.set(prevDepth)
                releaseInFlight()
            }
        }

    internal fun registerSession(session: AegonSession) {
        synchronized(stateLock) {
            if (!closed) {
                openSessions.add(session)
            }
        }
    }

    internal fun unregisterSession(session: AegonSession) {
        synchronized(stateLock) {
            openSessions.remove(session)
        }
    }

    internal inline fun <T> withEngineHandle(block: (Long) -> T): T {
        val ptr = synchronized(stateLock) {
            if (closed || nativeHandle == 0L) {
                throw AegonException(ErrorKind.INVALID_USE, false, "Aegon is closed")
            }
            inFlight += 1
            nativeHandle
        }
        val prevDepth = inFlightDepth.get() ?: 0
        inFlightDepth.set(prevDepth + 1)
        return try {
            block(ptr)
        } finally {
            inFlightDepth.set(prevDepth)
            releaseInFlight()
        }
    }

    internal fun requireHandle(): Long = synchronized(stateLock) {
        if (closed || nativeHandle == 0L) {
            throw AegonException(ErrorKind.INVALID_USE, false, "Aegon is closed")
        }
        nativeHandle
    }

    private fun releaseInFlight() {
        val ptrToUnload = synchronized(stateLock) {
            inFlight -= 1
            if (inFlight == 0) {
                (stateLock as Object).notifyAll()
            }
            if (closed && inFlight == 0 && nativeHandle != 0L) {
                val ptr = nativeHandle
                nativeHandle = 0L
                ptr
            } else {
                0L
            }
        }
        if (ptrToUnload != 0L) {
            native.unload(ptrToUnload)
        }
    }

    /**
     * Runs a standalone generation job for [prompt] and streams pieces to [listener].
     * Each call is independent; use [createSession] for multi-turn state.
     * @throws AegonException on invalid use, busy engine, cancellation, or native errors.
     */
    @JvmOverloads
    public fun generate(
        prompt: String,
        options: GenerateOptions = GenerateOptions(),
        listener: GenerateListener? = null,
    ): GenerateResult {
        ensureOffMainThread("Aegon.generate")
        return withEngineHandle { ptr ->
            runStreaming(options.job, listener) { rawCb ->
                native.generate(
                    enginePtr = ptr,
                    promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                    job = options.job,
                    maxNewTokens = options.maxNewTokens,
                    maxContextLen = options.maxContextLen,
                    temperature = options.temperature,
                    topP = options.topP,
                    topK = options.topK,
                    seed = options.seed,
                    speculativeMode = options.speculativeMode.nativeCode,
                    imagesRgb = Array(options.images.size) { options.images[it].rgb },
                    widths = IntArray(options.images.size) { options.images[it].width },
                    heights = IntArray(options.images.size) { options.images.heightsAt(it) },
                    strides = IntArray(options.images.size) { options.images[it].stride },
                    maxTokensPerImage = IntArray(options.images.size) { options.images[it].maxTokens },
                    callback = rawCb,
                )
            }
        }
    }

    /** Cancels the running job matching [job], or the current job when [job] is [CURRENT_JOB]. */
    @JvmOverloads
    public fun cancel(job: Long = CURRENT_JOB) {
        val ptr = synchronized(stateLock) {
            if (nativeHandle == 0L) return
            inFlight += 1
            nativeHandle
        }
        val prevDepth = inFlightDepth.get() ?: 0
        inFlightDepth.set(prevDepth + 1)
        try {
            native.cancel(ptr, job)
        } finally {
            inFlightDepth.set(prevDepth)
            releaseInFlight()
        }
    }

    /**
     * Requests hardware pause and waits up to [timeoutMs] milliseconds for release.
     * Passing `0` only posts the request and is the only form allowed inside a job listener.
     * @return `true` when hardware is free, `false` if the request remains pending after [timeoutMs].
     */
    @JvmOverloads
    public fun yieldHardware(timeoutMs: Int = 1000): Boolean {
        if (timeoutMs < 0) {
            throw AegonException(ErrorKind.INVALID_USE, false, "timeoutMs must be >= 0, got $timeoutMs")
        }
        if ((inListenerDepth.get() ?: 0) > 0 && timeoutMs != 0) {
            throw AegonException(
                ErrorKind.INVALID_USE,
                false,
                "yieldHardware with non-zero timeout is not allowed inside a job listener",
            )
        }
        return withEngineHandle { ptr ->
            native.yieldHardware(ptr, timeoutMs)
        }
    }

    /** Clears any active hardware yield request and resumes paused work; never blocks. */
    public fun resumeHardware() {
        withEngineHandle { ptr ->
            native.resumeHardware(ptr)
        }
    }

    /** Tokenizes [text] into vocabulary token IDs using the loaded model. */
    @JvmOverloads
    public fun tokenize(text: String, addBos: Boolean = true): IntArray =
        withEngineHandle { ptr ->
            native.tokenize(ptr, text.toByteArray(Charsets.UTF_8), addBos)
        }

    /** Creates a stateful multi-turn [AegonSession] attached to this engine. */
    @JvmOverloads
    public fun createSession(options: AegonSessionOptions = AegonSessionOptions()): AegonSession =
        AegonSession.create(this, options)

    /** Cancels active work, clears the hardware listener, waits for completion, and frees resources; idempotent. */
    override fun close() {
        val sessionsToClose: List<AegonSession>
        val ptrToCancel: Long
        synchronized(stateLock) {
            if (closed) {
                sessionsToClose = emptyList()
                ptrToCancel = 0L
            } else {
                closed = true
                currentHardwareListener = null
                sessionsToClose = openSessions.toList()
                openSessions.clear()
                ptrToCancel = nativeHandle
                if (ptrToCancel != 0L) {
                    inFlight += 1
                }
            }
        }
        if (ptrToCancel != 0L) {
            val prevDepth = inFlightDepth.get() ?: 0
            inFlightDepth.set(prevDepth + 1)
            try {
                native.setHardwareListener(ptrToCancel, null)
                native.cancel(ptrToCancel, CURRENT_JOB)
                for (session in sessionsToClose) {
                    session.close()
                }
            } finally {
                inFlightDepth.set(prevDepth)
                releaseInFlight()
            }
        }
        val myDepth = inFlightDepth.get() ?: 0
        if (myDepth > 0) {
            return
        }
        var interrupted = false
        val ptrToUnload = synchronized(stateLock) {
            while (inFlight > 0) {
                try {
                    (stateLock as Object).wait()
                } catch (_: InterruptedException) {
                    interrupted = true
                }
            }
            val ptr = nativeHandle
            nativeHandle = 0L
            ptr
        }
        if (interrupted) {
            Thread.currentThread().interrupt()
        }
        if (ptrToUnload != 0L) {
            native.unload(ptrToUnload)
        }
    }

    internal fun runStreaming(
        job: Long,
        listener: GenerateListener?,
        invokeNative: (RawTokenCallback?) -> NativeResult,
    ): GenerateResult {
        val stopRequested = AtomicBoolean(false)
        val listenerFailure = AtomicReference<Throwable?>(null)
        val assembler = Utf8PieceAssembler()

        fun dispatchToken(tokenId: Int, text: String): Boolean {
            if (listener == null) {
                return true
            }
            val depth = inListenerDepth.get() ?: 0
            inListenerDepth.set(depth + 1)
            return try {
                val shouldContinue = listener.onToken(tokenId, text)
                if (!shouldContinue) {
                    stopRequested.set(true)
                }
                shouldContinue
            } catch (t: Throwable) {
                listenerFailure.compareAndSet(null, t)
                stopRequested.set(true)
                false
            } finally {
                inListenerDepth.set(depth)
            }
        }

        val rawCallback = if (listener == null) {
            null
        } else {
            RawTokenCallback { tokenId, pieceBytes ->
                if (stopRequested.get()) {
                    return@RawTokenCallback false
                }
                if (pieceBytes.isEmpty() && !assembler.hasPendingBytes) {
                    return@RawTokenCallback dispatchToken(tokenId, "")
                }
                val piece = assembler.push(pieceBytes)
                if (piece.isNotEmpty()) {
                    return@RawTokenCallback dispatchToken(tokenId, piece)
                }
                !stopRequested.get()
            }
        }

        val nativeResult = invokeNative(rawCallback)
        listenerFailure.get()?.let { throw it }

        if (listener != null && !stopRequested.get() && !nativeResult.stopped && assembler.hasPendingBytes) {
            val remainder = assembler.flush()
            if (remainder.isNotEmpty()) {
                dispatchToken(-1, remainder)
                listenerFailure.get()?.let { throw it }
            }
        }

        return nativeResult.toPublic(forceStopped = stopRequested.get())
    }

    public companion object {
        /** Sentinel job ID referring to the currently running job in [cancel]. */
        public const val CURRENT_JOB: Long = 0L

        private const val TAG: String = "Aegon"
        private const val VK_CACHE_FILENAME: String = "aegon_vk_pipeline_cache.bin"
        internal const val EXTRACT_NATIVE_LIBS_WARNING: String =
            "android:extractNativeLibs is not enabled on this app; add " +
                "'packaging { jniLibs { useLegacyPackaging = true } }' to your app build.gradle.kts."

        /**
         * Loads [model] and initializes an [Aegon] instance using [options].
         * Must be called off the main thread.
         * @throws AegonException on invalid use, missing or corrupt model, or hardware failure.
         */
        @JvmStatic
        @JvmOverloads
        public fun load(
            context: Context,
            model: File,
            options: AegonOptions = AegonOptions(),
        ): Aegon {
            ensureOffMainThread("Aegon.load")
            validateAndEncodeSkipRoutes(options.skipRoutes)
            val appContext = context.applicationContext ?: context
            val appFlags = runCatching { appContext.applicationInfo.flags }.getOrDefault(0)
            warnIfExtractNativeLibsDisabled(appFlags) { msg ->
                runCatching { Log.w(TAG, msg) }
            }
            val needsDsp = options.dspLibDir == null &&
                (options.route == Route.NPU || (options.route == Route.AUTO && Route.NPU !in options.skipRoutes))
            val dspDir = if (needsDsp) DspAssetExtractor.extract(appContext) else null
            return loadInternal(
                model = model,
                options = options,
                extractedDspDir = dspDir,
                cacheDir = appContext.cacheDir,
                native = JniAegonNativeBridge,
            )
        }

        /** Validates that [model] exists and has a valid readable format without loading weights. */
        @JvmStatic
        public fun verifyModel(model: File) {
            verifyModelInternal(model, JniAegonNativeBridge)
        }

        /** Returns `true` if this device can attempt execution on [route]. */
        @JvmStatic
        public fun isSupported(context: Context, route: Route): Boolean =
            isSupportedForDevice(
                route = route,
                supportedAbis = Build.SUPPORTED_ABIS ?: emptyArray(),
                hexagonAvailable = HexagonSupport.isHexagonAvailable(),
            )

        /** Installs a process-wide diagnostic [logger], or restores default logcat output when `null`. */
        @JvmStatic
        public fun setLogger(logger: LogListener?) {
            setLoggerInternal(logger, JniAegonNativeBridge)
        }

        /** Reclaims memory across active sessions according to [level] and returns bytes released. */
        @JvmStatic
        public fun trimMemory(level: AegonTrimLevel): Long =
            trimMemoryInternal(level = level, native = JniAegonNativeBridge)

        /** Queries the maximum loadable context length in tokens for [model] on [route] without loading weights. */
        @JvmStatic
        public fun modelMaxContext(route: Route, model: File): Int =
            modelMaxContextInternal(route = route, model = model, native = JniAegonNativeBridge)

        internal fun loadInternal(
            model: File,
            options: AegonOptions,
            extractedDspDir: File?,
            cacheDir: File?,
            native: AegonNativeBridge,
        ): Aegon {
            val skipRoutesMask = validateAndEncodeSkipRoutes(options.skipRoutes)
            val resolvedDspDir = options.dspLibDir?.takeIf { it.isNotBlank() }
                ?: extractedDspDir?.absolutePath
            val resolvedVkCachePath = options.vkCachePath?.takeIf { it.isNotBlank() }
                ?: cacheDir?.let { File(it, VK_CACHE_FILENAME).absolutePath }
            val ptr = native.load(
                modelPath = model.absolutePath,
                route = options.route.nativeValue,
                threads = options.threads,
                lowPriority = options.lowPriority,
                npuWaitMs = options.npuWaitMs,
                skipRoutes = skipRoutesMask,
                dspLibDir = resolvedDspDir,
                vkCachePath = resolvedVkCachePath,
                maxContextLen = options.maxContextLen,
                speculativeMode = options.speculativeMode.nativeCode,
                moeTopK = options.moeTopK,
            )
            val info = try {
                val nativeInfo = native.getModelInfo(ptr)
                val catalogMatch = AegonCatalog.models.firstOrNull {
                    it.fileName.equals(model.name, ignoreCase = true)
                }
                nativeInfo.toPublic(fallbackId = model.nameWithoutExtension, catalogMatch = catalogMatch)
            } catch (t: Throwable) {
                native.unload(ptr)
                throw t
            }
            return Aegon(enginePtr = ptr, model = info, native = native)
        }

        internal fun verifyModelInternal(model: File, native: AegonNativeBridge) {
            native.verifyModel(model.absolutePath)
        }

        internal fun isSupportedForDevice(
            route: Route,
            supportedAbis: Array<String>,
            hexagonAvailable: Boolean,
        ): Boolean = when (route) {
            Route.AUTO, Route.CPU -> true
            Route.NPU -> hexagonAvailable
            Route.GPU -> supportedAbis.any { it == "arm64-v8a" }
        }

        internal fun setLoggerInternal(logger: LogListener?, native: AegonNativeBridge) {
            val rawCallback = logger?.let { listener ->
                RawLogCallback { levelValue, message ->
                    val level = LogLevel.fromNativeValueOrNull(levelValue) ?: LogLevel.INFO
                    try {
                        listener.onLog(level, message)
                    } catch (_: Throwable) {
                    }
                }
            }
            native.setLogger(rawCallback)
        }

        internal fun trimMemoryInternal(
            level: AegonTrimLevel,
            native: AegonNativeBridge,
        ): Long = native.trimMemory(level.nativeCode)

        internal fun modelMaxContextInternal(
            route: Route,
            model: File,
            native: AegonNativeBridge,
        ): Int = native.modelMaxContext(route.nativeValue, model.absolutePath)

        internal fun isExtractNativeLibsEnabled(applicationInfoFlags: Int): Boolean =
            (applicationInfoFlags and ApplicationInfo.FLAG_EXTRACT_NATIVE_LIBS) != 0

        internal fun warnIfExtractNativeLibsDisabled(
            applicationInfoFlags: Int,
            warnLog: (String) -> Unit,
        ) {
            if (!isExtractNativeLibsEnabled(applicationInfoFlags)) {
                warnLog(EXTRACT_NATIVE_LIBS_WARNING)
            }
        }

        internal fun ensureOffMainThread(operation: String) {
            val onMain = runCatching {
                Looper.getMainLooper()?.thread === Thread.currentThread()
            }.getOrDefault(false)
            if (onMain) {
                throw AegonException(ErrorKind.INVALID_USE, false, "$operation must not be called on the main thread")
            }
        }
    }
}

private fun List<AegonImage>.heightsAt(index: Int): Int = this[index].height
