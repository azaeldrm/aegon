package dev.aegoninfer.aegon.flutter

import java.util.concurrent.atomic.AtomicBoolean

internal interface ResultSink {
    fun success(value: Any?)

    fun error(code: String, message: String?, details: Any? = null)

    fun notImplemented()
}

internal class OnceResult(
    private val sink: ResultSink,
    private val postMain: (() -> Unit) -> Unit,
    private val onSettled: ((OnceResult) -> Unit)? = null,
) {
    private val answered = AtomicBoolean(false)

    val isAnswered: Boolean
        get() = answered.get()

    fun success(value: Any?): Boolean {
        if (!answered.compareAndSet(false, true)) return false
        onSettled?.invoke(this)
        postMain { runCatching { sink.success(value) } }
        return true
    }

    fun error(code: String, message: String?, details: Any? = null): Boolean {
        if (!answered.compareAndSet(false, true)) return false
        onSettled?.invoke(this)
        postMain { runCatching { sink.error(code, message, details) } }
        return true
    }

    fun notImplemented(): Boolean {
        if (!answered.compareAndSet(false, true)) return false
        onSettled?.invoke(this)
        postMain { runCatching { sink.notImplemented() } }
        return true
    }
}

internal class PendingResultTracker(
    private val postMain: (() -> Unit) -> Unit,
) {
    private val lock = Any()
    private var detached = false
    private var detachCode = AegonContract.ERROR_CANCELLED
    private var detachMessage = "Plugin detached"
    private val pending = LinkedHashSet<OnceResult>()

    val pendingCount: Int
        get() = synchronized(lock) { pending.size }

    fun track(sink: ResultSink): OnceResult {
        var alreadyDetached = false
        var code = detachCode
        var message = detachMessage
        val once = synchronized(lock) {
            if (detached) {
                alreadyDetached = true
                code = detachCode
                message = detachMessage
                OnceResult(sink, postMain)
            } else {
                val created = OnceResult(sink, postMain) { settled ->
                    synchronized(lock) { pending.remove(settled) }
                }
                pending.add(created)
                created
            }
        }
        if (alreadyDetached) {
            once.error(code, message)
        }
        return once
    }

    fun detachAll(
        code: String = AegonContract.ERROR_CANCELLED,
        message: String = "Plugin detached",
    ) {
        val snapshot = synchronized(lock) {
            detached = true
            detachCode = code
            detachMessage = message
            val list = pending.toList()
            pending.clear()
            list
        }
        for (once in snapshot) {
            once.error(code, message)
        }
    }
}
