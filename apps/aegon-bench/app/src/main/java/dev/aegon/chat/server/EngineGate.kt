package dev.aegon.chat.server

import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withTimeoutOrNull

internal enum class EngineOwner { CHAT, SERVER, BENCH }

internal sealed interface EngineAcquireResult<out T> {
  data class Acquired<T>(val value: T) : EngineAcquireResult<T>
  data object QueueFull : EngineAcquireResult<Nothing>
  data object TimedOut : EngineAcquireResult<Nothing>
  data class BlockedBy(val owner: EngineOwner) : EngineAcquireResult<Nothing>
}

/**
 * Fair, cancellable mutual-exclusion gate around the app's single [dev.aegon.chat.engine.ChatEngine].
 *
 * Waiters are served FIFO. Cancelling a waiter (directly or by timeout) removes it immediately
 * without leaking ownership. [useCount] increments on every granted turn so callers can detect
 * when another owner touched the engine in between.
 */
internal class EngineGate {
  private enum class WaiterState { WAITING, GRANTED, REJECTED, CANCELLED }

  private enum class WaitResult { ACQUIRED, QUEUE_FULL, REJECTED }

  private class Waiter(
    val owner: EngineOwner,
    val rejectIfOwner: EngineOwner?,
    val cont: CancellableContinuation<WaitResult>,
    val onWaitEnd: () -> Unit,
    var state: WaiterState = WaiterState.WAITING,
  )

  private val lock = Any()
  private var holder: EngineOwner? = null
  private val queue = ArrayDeque<Waiter>()

  private val _owner = MutableStateFlow<EngineOwner?>(null)
  val owner: StateFlow<EngineOwner?> = _owner.asStateFlow()

  private val _waitingCount = MutableStateFlow(0)
  val waitingCount: StateFlow<Int> = _waitingCount.asStateFlow()

  private val _useCount = AtomicLong(0L)
  val useCount: Long get() = _useCount.get()

  @Volatile
  private var _lastUser: EngineOwner? = null
  val lastUser: EngineOwner? get() = _lastUser

  suspend fun <T> withEngine(owner: EngineOwner, block: suspend () -> T): T {
    currentCoroutineContext().ensureActive()
    if (!tryAcquireImmediate(owner)) {
      val result = awaitGrant(
        owner = owner,
        maxWaiting = Int.MAX_VALUE,
        rejectIfOwner = null,
        onWaitStart = {},
        onWaitEnd = {},
      )
      check(result == WaitResult.ACQUIRED) { "Unexpected wait result for unbounded acquire: $result" }
    }
    return runHeld(block)
  }

  /** Acquires the engine within [timeoutMs] or returns null if the wait expires. */
  suspend fun <T> withEngineOrNull(
    owner: EngineOwner,
    timeoutMs: Long,
    block: suspend () -> T,
  ): T? = when (
    val result = tryWithEngine(
      owner = owner,
      maxWaiting = Int.MAX_VALUE,
      timeoutMs = timeoutMs,
      rejectIfOwner = null,
      block = block,
    )
  ) {
    is EngineAcquireResult.Acquired -> result.value
    EngineAcquireResult.QueueFull,
    EngineAcquireResult.TimedOut,
    is EngineAcquireResult.BlockedBy,
    -> null
  }

  /**
   * Acquires the engine respecting a bounded FIFO queue and optional immediate rejection when
   * [rejectIfOwner] holds (or takes) the gate.
   */
  suspend fun <T> tryWithEngine(
    owner: EngineOwner,
    maxWaiting: Int,
    timeoutMs: Long,
    rejectIfOwner: EngineOwner? = null,
    onWaitStart: () -> Unit = {},
    onWaitEnd: () -> Unit = {},
    block: suspend () -> T,
  ): EngineAcquireResult<T> {
    currentCoroutineContext().ensureActive()

    val rejected = mutableListOf<Waiter>()
    val fastPath = synchronized(lock) {
      when {
        rejectIfOwner != null && holder == rejectIfOwner -> 1
        holder == null && queue.isEmpty() -> {
          grantLocked(owner)
          collectRejectedWaitersLocked(owner, rejected)
          0
        }
        queue.count { it.owner == owner } >= maxWaiting -> 2
        timeoutMs <= 0L -> 3
        else -> 4
      }
    }
    notifyRejected(rejected)

    when (fastPath) {
      0 -> return EngineAcquireResult.Acquired(runHeld(block))
      1 -> return EngineAcquireResult.BlockedBy(rejectIfOwner!!)
      2 -> return EngineAcquireResult.QueueFull
      3 -> return EngineAcquireResult.TimedOut
    }

    val outcome = withTimeoutOrNull(timeoutMs) {
      awaitGrant(
        owner = owner,
        maxWaiting = maxWaiting,
        rejectIfOwner = rejectIfOwner,
        onWaitStart = onWaitStart,
        onWaitEnd = onWaitEnd,
      )
    } ?: return EngineAcquireResult.TimedOut

    return when (outcome) {
      WaitResult.ACQUIRED -> EngineAcquireResult.Acquired(runHeld(block))
      WaitResult.QUEUE_FULL -> EngineAcquireResult.QueueFull
      WaitResult.REJECTED -> EngineAcquireResult.BlockedBy(rejectIfOwner!!)
    }
  }

  private suspend fun awaitGrant(
    owner: EngineOwner,
    maxWaiting: Int,
    rejectIfOwner: EngineOwner?,
    onWaitStart: () -> Unit,
    onWaitEnd: () -> Unit,
  ): WaitResult = suspendCancellableCoroutine { cont ->
    var startedWait = false
    var immediateResult: WaitResult? = null
    var waiter: Waiter? = null
    val rejectedAfterGrant = mutableListOf<Waiter>()

    synchronized(lock) {
      when {
        rejectIfOwner != null && holder == rejectIfOwner -> {
          immediateResult = WaitResult.REJECTED
        }
        holder == null && queue.isEmpty() -> {
          grantLocked(owner)
          collectRejectedWaitersLocked(owner, rejectedAfterGrant)
          immediateResult = WaitResult.ACQUIRED
        }
        queue.count { it.owner == owner } >= maxWaiting -> {
          immediateResult = WaitResult.QUEUE_FULL
        }
        else -> {
          val w = Waiter(owner, rejectIfOwner, cont, onWaitEnd)
          queue.addLast(w)
          _waitingCount.value = queue.size
          waiter = w
          startedWait = true
        }
      }
    }

    if (startedWait) {
      onWaitStart()
    }
    notifyRejected(rejectedAfterGrant)

    when (val imm = immediateResult) {
      WaitResult.ACQUIRED -> cont.resume(WaitResult.ACQUIRED) { _, _, _ -> release() }
      WaitResult.QUEUE_FULL -> cont.resume(WaitResult.QUEUE_FULL, onCancellation = null)
      WaitResult.REJECTED -> cont.resume(WaitResult.REJECTED, onCancellation = null)
      null -> {
        val w = waiter!!
        cont.invokeOnCancellation {
          val removed = synchronized(lock) {
            if (w.state == WaiterState.WAITING) {
              w.state = WaiterState.CANCELLED
              queue.remove(w)
              _waitingCount.value = queue.size
              true
            } else {
              false
            }
          }
          if (removed) {
            w.onWaitEnd()
          }
        }
      }
    }
  }

  private fun tryAcquireImmediate(owner: EngineOwner): Boolean {
    val rejected = mutableListOf<Waiter>()
    val acquired = synchronized(lock) {
      if (holder == null && queue.isEmpty()) {
        grantLocked(owner)
        collectRejectedWaitersLocked(owner, rejected)
        true
      } else {
        false
      }
    }
    notifyRejected(rejected)
    return acquired
  }

  private suspend fun <T> runHeld(block: suspend () -> T): T {
    try {
      return block()
    } finally {
      release()
    }
  }

  private fun grantLocked(owner: EngineOwner) {
    holder = owner
    _lastUser = owner
    _useCount.incrementAndGet()
    _owner.value = owner
  }

  private fun collectRejectedWaitersLocked(newOwner: EngineOwner, out: MutableList<Waiter>) {
    val iter = queue.iterator()
    while (iter.hasNext()) {
      val w = iter.next()
      if (w.state == WaiterState.WAITING && w.rejectIfOwner == newOwner) {
        w.state = WaiterState.REJECTED
        iter.remove()
        out.add(w)
      }
    }
    _waitingCount.value = queue.size
  }

  private fun notifyRejected(waiters: List<Waiter>) {
    for (w in waiters) {
      w.onWaitEnd()
      w.cont.resume(WaitResult.REJECTED, onCancellation = null)
    }
  }

  private fun release() {
    val rejected = mutableListOf<Waiter>()
    val next: Waiter? = synchronized(lock) {
      var candidate: Waiter? = null
      while (queue.isNotEmpty()) {
        val w = queue.removeFirst()
        if (w.state == WaiterState.WAITING) {
          w.state = WaiterState.GRANTED
          grantLocked(w.owner)
          collectRejectedWaitersLocked(w.owner, rejected)
          candidate = w
          break
        }
      }
      if (candidate == null) {
        holder = null
        _owner.value = null
      }
      _waitingCount.value = queue.size
      candidate
    }

    notifyRejected(rejected)
    if (next == null) return

    next.onWaitEnd()
    // If the granted waiter was cancelled before running, onCancellation passes ownership onward.
    next.cont.resume(WaitResult.ACQUIRED) { _, _, _ -> release() }
  }
}
