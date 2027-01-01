package dev.aegon.chat

import android.content.Intent
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.lifecycle.lifecycleScope
import dev.aegon.chat.server.LocalServerControlAction
import dev.aegon.chat.server.LocalServerToggle
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.launch

class ToggleLocalServerActivity : ComponentActivity() {
  private val pendingActions = ArrayDeque<LocalServerControlAction>()
  private var drainJob: Job? = null

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    if (BuildConfig.DEBUG) {
      setShowWhenLocked(true)
    }
    enqueueIntent(intent)
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    enqueueIntent(intent)
  }

  private fun enqueueIntent(intent: Intent?) {
    val chatApp = application as? AegonChatApp ?: run {
      finish()
      return
    }
    pendingActions.addLast(LocalServerToggle.resolveAction(intent?.action))
    if (drainJob?.isActive == true) return
    drainJob = lifecycleScope.launch {
      try {
        while (pendingActions.isNotEmpty()) {
          val action = pendingActions.removeFirst()
          val rawResult = chatApp.appScope.async {
            chatApp.executeLocalServerControl(action)
          }.await()
          val result = if (rawResult.started) {
            chatApp.awaitLocalServerStartResult(rawResult)
          } else {
            rawResult
          }
          if (result.message.isNotBlank()) {
            runCatching {
              Toast.makeText(applicationContext, result.message, Toast.LENGTH_SHORT).show()
            }
          }
        }
      } catch (ce: CancellationException) {
        throw ce
      } catch (_: Throwable) {
        runCatching {
          Toast.makeText(
            applicationContext,
            AegonChatApp.CONTROL_ERROR_MESSAGE,
            Toast.LENGTH_SHORT,
          ).show()
        }
      } finally {
        drainJob = null
        finish()
      }
    }
  }

  companion object {
    const val ACTION_TOGGLE = LocalServerToggle.ACTION_TOGGLE
    const val ACTION_START = LocalServerToggle.ACTION_START
    const val ACTION_STOP = LocalServerToggle.ACTION_STOP
  }
}
