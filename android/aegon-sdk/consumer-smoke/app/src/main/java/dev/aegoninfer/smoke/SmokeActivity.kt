package dev.aegoninfer.smoke

import android.app.Activity
import android.graphics.Bitmap
import android.os.Bundle
import android.widget.TextView
import dev.aegoninfer.aegon.AEGON_IMAGE_MARKER
import dev.aegoninfer.aegon.Aegon
import dev.aegoninfer.aegon.AegonException
import dev.aegoninfer.aegon.AegonImage
import dev.aegoninfer.aegon.AegonOptions
import dev.aegoninfer.aegon.AegonPackProfile
import dev.aegoninfer.aegon.AegonPacker
import dev.aegoninfer.aegon.AegonSession
import dev.aegoninfer.aegon.AegonSessionOptions
import dev.aegoninfer.aegon.AegonTrimLevel
import dev.aegoninfer.aegon.ErrorKind
import dev.aegoninfer.aegon.GenerateOptions
import dev.aegoninfer.aegon.Route
import java.io.File

class SmokeActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val view = TextView(this).apply {
            text = "Aegon SDK consumer smoke ready"
        }
        setContentView(view)
    }

    @Suppress("unused")
    fun exerciseSdkApis(modelPath: String, draftDir: String?, ggufInput: String, aegonOutput: String): String {
        val output = StringBuilder()
        try {
            val modelFile = File(modelPath)
            Aegon.verifyModel(modelFile)
            val npuSupported = Aegon.isSupported(this, Route.NPU)
            val maxModelCtx = Aegon.modelMaxContext(Route.AUTO, modelFile)
            Aegon.load(
                this,
                modelFile,
                AegonOptions(route = Route.AUTO, threads = 0, lowPriority = true, npuWaitMs = 2000, moeTopK = 0),
            ).use { aegon ->
                val tokens = aegon.tokenize("Hello Aegon", addBos = true)
                val visionCapable = aegon.hasVision

                val standalone = aegon.generate("Say hi", GenerateOptions(maxNewTokens = 16)) { _, piece ->
                    output.append(piece)
                    true
                }

                AegonSession.create(
                    aegon,
                    AegonSessionOptions(
                        maxContextLen = 4096,
                        temperature = 0.0f,
                        topP = 0.95f,
                        topK = 64,
                        seed = 42L,
                    ),
                ).use { session ->
                    val sessionCtx = session.maxContext()
                    session.setSampling(temperature = 0.7f, topP = 0.9f, topK = 40, seed = 99L)
                    session.setDraftModel(draftDir)
                    session.prefill(tokens)
                    session.decodeStep()
                    session.reset()

                    session.generate("Say hi", GenerateOptions(maxNewTokens = 16)) { _, piece ->
                        output.append(piece)
                        true
                    }

                    if (visionCapable) {
                        val bmp = Bitmap.createBitmap(4, 4, Bitmap.Config.ARGB_8888)
                        val img = AegonImage.fromBitmap(bmp, maxTokens = 64)
                        bmp.recycle()
                        session.prefillMultimodal("Look: $AEGON_IMAGE_MARKER", listOf(img))
                        session.reset()
                        session.generate(
                            "Describe $AEGON_IMAGE_MARKER",
                            GenerateOptions(maxNewTokens = 16, images = listOf(img)),
                        ) { _, piece ->
                            output.append(piece)
                            true
                        }
                    }

                    val stats = session.getStats()
                    val spec = session.getSpecStats()
                    val vision = session.getVisionStats()
                    val trimmed = Aegon.trimMemory(AegonTrimLevel.MODERATE)
                    output.append(" [")
                        .append(stats.route)
                        .append(", standaloneRoute=")
                        .append(standalone.route)
                        .append(", npu=")
                        .append(npuSupported)
                        .append(", modelCtx=")
                        .append(maxModelCtx)
                        .append(", sessionCtx=")
                        .append(sessionCtx)
                        .append(", trimmed=")
                        .append(trimmed)
                        .append(", mtp=")
                        .append(spec.mtpAccepted)
                        .append(", imgs=")
                        .append(vision.images)
                        .append(']')
                    aegon.yieldHardware(100)
                    aegon.resumeHardware()
                    session.cancel()
                }
            }

            AegonPacker.packFile(
                inputPath = ggufInput,
                outputPath = aegonOutput,
                profile = AegonPackProfile.Q3_M,
                visionGgufPath = null,
            ) { _, _ -> true }
        } catch (e: AegonException) {
            return when (e.kind) {
                ErrorKind.CANCELLED -> "cancelled: ${e.detail}"
                ErrorKind.INPUT_TOO_LONG -> "input_too_long: ${e.detail}"
                else -> "error(${e.kind}): ${e.detail}"
            }
        }
        return output.toString()
    }
}
