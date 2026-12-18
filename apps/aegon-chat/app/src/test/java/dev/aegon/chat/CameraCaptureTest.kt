package dev.aegon.chat

import android.app.Application
import android.content.ComponentName
import android.net.Uri
import androidx.activity.ComponentActivity
import androidx.activity.compose.LocalActivityResultRegistryOwner
import androidx.activity.result.ActivityResultRegistry
import androidx.activity.result.ActivityResultRegistryOwner
import androidx.activity.result.contract.ActivityResultContract
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.test.junit4.StateRestorationTester
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.core.app.ActivityOptionsCompat
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.ExternalResource
import org.junit.rules.RuleChain
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], application = Application::class)
class CameraCaptureTest {
  private val composeRule = createComposeRule()

  private val registerComponentActivity = object : ExternalResource() {
    override fun before() {
      val app = ApplicationProvider.getApplicationContext<Application>()
      shadowOf(app.packageManager).addActivityIfNotPresent(
        ComponentName(app, ComponentActivity::class.java),
      )
    }
  }

  @get:Rule
  val chain: RuleChain = RuleChain.outerRule(registerComponentActivity).around(composeRule)

  @get:Rule
  val tempFolder = TemporaryFolder()

  private class DeferredActivityResultRegistry : ActivityResultRegistry() {
    var lastRequestCode: Int? = null
    var lastInput: Any? = null

    override fun <I, O> onLaunch(
      requestCode: Int,
      contract: ActivityResultContract<I, O>,
      input: I,
      options: ActivityOptionsCompat?,
    ) {
      lastRequestCode = requestCode
      lastInput = input
    }
  }

  @Test
  fun cameraCapturePathSurvivesActivityRecreationAndDeliversPhoto() {
    val registry = DeferredActivityResultRegistry()
    val owner = object : ActivityResultRegistryOwner {
      override val activityResultRegistry: ActivityResultRegistry = registry
    }
    var fileIndex = 0
    val createdFiles = mutableListOf<File>()
    val captured = mutableListOf<Pair<File, Boolean>>()

    val restorationTester = StateRestorationTester(composeRule)
    restorationTester.setContent {
      CompositionLocalProvider(LocalActivityResultRegistryOwner provides owner) {
        val takePhoto = rememberCameraPhotoLauncher(
          createCaptureFile = {
            File(tempFolder.root, "capture_${++fileIndex}.jpg").also { createdFiles += it }
          },
          uriForFile = { Uri.fromFile(it) },
          onPhotoCaptured = { file, ok -> captured += file to ok },
          onLaunchError = {},
        )
        Button(onClick = takePhoto) {
          Text("Take photo")
        }
      }
    }

    // Launch camera; external camera has not returned yet.
    composeRule.onNodeWithText("Take photo").performClick()
    val requestCode = registry.lastRequestCode
    assertNotNull("Expected TakePicture launch", requestCode)
    assertEquals(1, createdFiles.size)
    val expectedFile = createdFiles.single()

    // Simulate Android destroying and recreating the activity / process while the camera is open.
    restorationTester.emulateSavedInstanceStateRestore()

    // External camera finishes writing the photo and returns success = true.
    expectedFile.writeBytes(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte()))
    composeRule.runOnUiThread {
      registry.dispatchResult(requestCode!!, true)
    }
    composeRule.waitForIdle()

    assertEquals(1, captured.size)
    assertEquals(expectedFile.absolutePath, captured.single().first.absolutePath)
    assertEquals(true, captured.single().second)
  }
}
