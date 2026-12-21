package dev.aegon.chat

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class ImportCancellationTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  @Test
  fun cancellingMidCopyStopsPromptlyDeletesTempAndNeverInstallsTarget() = runBlocking {
    val dir = tempFolder.newFolder("import_cancel_mid")
    val tmp = File(dir, "model.aegon.importing.tmp")
    val target = File(dir, "model.aegon")

    val firstChunkCopied = CompletableDeferred<Unit>()
    val closed = AtomicBoolean(false)
    val reads = AtomicInteger(0)
    val unblockRead = CountDownLatch(1)

    val slowStream = object : InputStream() {
      override fun read(): Int = throw UnsupportedOperationException()

      override fun read(b: ByteArray, off: Int, len: Int): Int {
        if (closed.get()) throw IOException("Stream closed")
        val n = reads.incrementAndGet()
        if (n == 1) {
          b.fill(0x5A, off, off + 4096.coerceAtMost(len))
          firstChunkCopied.complete(Unit)
          return 4096.coerceAtMost(len)
        }
        // Block on chunk 2 until cancelled (close() unblocks this latch).
        unblockRead.await(5, TimeUnit.SECONDS)
        if (closed.get()) throw IOException("Stream closed")
        return -1
      }

      override fun close() {
        closed.set(true)
        unblockRead.countDown()
      }
    }

    val caughtCancel = AtomicBoolean(false)
    val job = launch(Dispatchers.IO) {
      try {
        AegonChatApp.copyImportStreamToTarget(
          input = slowStream,
          tmp = tmp,
          target = target,
          bufferSize = 4096,
        )
      } catch (ce: CancellationException) {
        caughtCancel.set(true)
        throw ce
      }
    }

    firstChunkCopied.await()
    job.cancelAndJoin()

    assertTrue("Expected CancellationException to be observed", caughtCancel.get())
    assertTrue("Expected input stream to be closed on cancel", closed.get())
    assertFalse("Temp file must be deleted after cancellation", tmp.exists())
    assertFalse("Target file must never be installed after cancellation", target.exists())
  }

  @Test
  fun cancellingBeforeRenameDeletesTempAndNeverInstallsTarget() = runBlocking {
    val dir = tempFolder.newFolder("import_cancel_pre_rename")
    val tmp = File(dir, "model.aegon.importing.tmp")
    val target = File(dir, "model.aegon")

    val jobRef = CompletableDeferred<kotlinx.coroutines.Job>()
    val eofStream = object : InputStream() {
      private var done = false
      override fun read(): Int = -1
      override fun read(b: ByteArray, off: Int, len: Int): Int {
        if (!done) {
          done = true
          b.fill(0x42, off, off + 16.coerceAtMost(len))
          return 16.coerceAtMost(len)
        }
        // Cancel the job right before EOF returns so ensureActive() before renameTo catches it.
        runBlocking { jobRef.await().cancel() }
        return -1
      }
    }

    val caughtCancel = AtomicBoolean(false)
    val job = launch(Dispatchers.IO) {
      try {
        AegonChatApp.copyImportStreamToTarget(
          input = eofStream,
          tmp = tmp,
          target = target,
          bufferSize = 4096,
        )
      } catch (ce: CancellationException) {
        caughtCancel.set(true)
        throw ce
      }
    }
    jobRef.complete(job)
    job.join()

    assertTrue("Expected CancellationException before rename", caughtCancel.get())
    assertFalse("Temp file must be deleted after cancellation", tmp.exists())
    assertFalse("Target file must never be installed when cancelled before rename", target.exists())
  }
}
