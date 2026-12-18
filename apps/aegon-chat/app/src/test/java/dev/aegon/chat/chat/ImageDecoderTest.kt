package dev.aegon.chat.chat

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import androidx.test.core.app.ApplicationProvider
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import java.io.FileOutputStream

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class ImageDecoderTest {
  @get:Rule
  val tempFolder = TemporaryFolder()

  @Test
  fun calculatesSampleSizeAndScalesLongSideTo1536() {
    assertEquals(1, ImageDecoder.calculateInSampleSize(800, 600))
    assertEquals(1, ImageDecoder.calculateInSampleSize(1536, 1024))
    assertEquals(2, ImageDecoder.calculateInSampleSize(4000, 3000))
    assertEquals(4, ImageDecoder.calculateInSampleSize(6400, 4800))

    assertEquals(800 to 600, ImageDecoder.scaledDimensions(800, 600))
    assertEquals(1536 to 1152, ImageDecoder.scaledDimensions(2048, 1536))
    assertEquals(768 to 1536, ImageDecoder.scaledDimensions(1000, 2000))
  }

  @Test
  fun compositesTransparentPixelsOverWhiteWhenConvertingToRgb() {
    val pixels = intArrayOf(
      Color.argb(0, 10, 20, 30),      // fully transparent -> white (255, 255, 255)
      Color.argb(255, 10, 20, 30),    // opaque -> (10, 20, 30)
      Color.argb(128, 0, 0, 0),       // ~50% black over white -> ~127
    )
    val rgb = ImageDecoder.argbPixelsToRgb(pixels)
    assertEquals(9, rgb.size)
    assertEquals(255, rgb[0].toInt() and 0xFF)
    assertEquals(255, rgb[1].toInt() and 0xFF)
    assertEquals(255, rgb[2].toInt() and 0xFF)
    assertEquals(10, rgb[3].toInt() and 0xFF)
    assertEquals(20, rgb[4].toInt() and 0xFF)
    assertEquals(30, rgb[5].toInt() and 0xFF)
    val gray = rgb[6].toInt() and 0xFF
    assertTrue("Expected ~127 gray, got $gray", gray in 126..128)
  }

  @Test
  fun importsScalesCachesJpegAndDecodesRgbBytes() = runTest {
    val app = ApplicationProvider.getApplicationContext<Application>()
    val cacheDir = tempFolder.newFolder("chat_images")
    val srcPng = File(tempFolder.root, "large.png")

    val bmp = Bitmap.createBitmap(2000, 1000, Bitmap.Config.ARGB_8888)
    bmp.eraseColor(Color.argb(0, 0, 0, 0))
    bmp.setPixel(0, 0, Color.argb(255, 240, 20, 10))
    FileOutputStream(srcPng).use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
    bmp.recycle()

    val attachment = ImageDecoder.importFromUri(app.contentResolver, Uri.fromFile(srcPng), cacheDir)
    val cachedFile = File(attachment.filePath)
    assertTrue(cachedFile.isFile)
    assertTrue(attachment.filePath.endsWith(".jpg"))
    assertEquals(1536, attachment.width)
    assertEquals(768, attachment.height)

    // Delete original source to verify cached JPEG survives independently.
    assertTrue(srcPng.delete())

    val pixels = ImageDecoder.decodeFileToRgb(cachedFile, maxTokens = 512)
    assertEquals(1536, pixels.width)
    assertEquals(768, pixels.height)
    assertEquals(1536 * 768 * 3, pixels.rgb.size)
    assertEquals(512, pixels.maxTokens)

    // Center pixel was transparent and must be white after compositing over white.
    val centerIdx = ((768 / 2) * 1536 + (1536 / 2)) * 3
    assertTrue((pixels.rgb[centerIdx].toInt() and 0xFF) >= 245)
    assertTrue((pixels.rgb[centerIdx + 1].toInt() and 0xFF) >= 245)
    assertTrue((pixels.rgb[centerIdx + 2].toInt() and 0xFF) >= 245)

    ImageDecoder.deleteAttachmentFiles(listOf(attachment))
    assertFalse(cachedFile.exists())
  }

  @Test
  fun badImageFileGivesPlainErrorMessage() = runTest {
    val app = ApplicationProvider.getApplicationContext<Application>()
    val cacheDir = tempFolder.newFolder("chat_images_bad")
    val corrupt = File(tempFolder.root, "not-an-image.bin").apply {
      writeText("definitely not a bitmap")
    }
    var caught: ImageDecodeException? = null
    try {
      ImageDecoder.importFromUri(app.contentResolver, Uri.fromFile(corrupt), cacheDir)
    } catch (e: ImageDecodeException) {
      caught = e
    }
    assertTrue("Expected ImageDecodeException", caught != null)
    val msg = caught!!.message.orEmpty()
    assertTrue(msg.isNotBlank())
    assertFalse(Regex("gguf|mmproj|encoder|token", RegexOption.IGNORE_CASE).containsMatchIn(msg))
  }

  @Test
  fun cleanupStaleCachesDeletesPreviousRunFilesWhileKeepingCurrentRunAndRecentCaptures() {
    val chatDir = tempFolder.newFolder("cleanup_chat_images")
    val cameraDir = tempFolder.newFolder("cleanup_camera_captures")
    val processStartMs = 1_700_000_100_000L
    val nowMs = processStartMs + 5_000L

    val oldChat = File(chatDir, "old.jpg").apply {
      writeBytes(byteArrayOf(1))
      setLastModified(processStartMs - 60_000L)
    }
    val currentChat = File(chatDir, "current.jpg").apply {
      writeBytes(byteArrayOf(2))
      setLastModified(processStartMs + 1_000L)
    }
    val explicitlyKept = File(chatDir, "kept.jpg").apply {
      writeBytes(byteArrayOf(3))
      setLastModified(processStartMs - 120_000L)
    }
    val recentCapture = File(cameraDir, "in_flight.jpg").apply {
      writeBytes(byteArrayOf(4))
      setLastModified(processStartMs - 30_000L)
    }
    val dayOldCapture = File(cameraDir, "stale.jpg").apply {
      writeBytes(byteArrayOf(5))
      setLastModified(nowMs - ImageDecoder.CAMERA_CAPTURE_MAX_AGE_MS - 60_000L)
    }

    ImageDecoder.cleanupStaleCaches(
      chatImagesDir = chatDir,
      cameraCapturesDir = cameraDir,
      processStartMs = processStartMs,
      nowMs = nowMs,
      keepPaths = setOf(explicitlyKept.absolutePath),
    )

    assertFalse("Old chat image from previous run must be removed", oldChat.exists())
    assertTrue("Image attached in this run must be kept", currentChat.exists())
    assertTrue("Explicitly kept path must be kept", explicitlyKept.exists())
    assertTrue("Recent camera capture awaiting result after process death must be kept", recentCapture.exists())
    assertFalse("Camera capture older than 1 day must be removed", dayOldCapture.exists())
  }
}
