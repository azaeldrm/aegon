package dev.aegoninfer.smoke

import android.app.Activity
import android.graphics.Bitmap
import android.os.Bundle
import android.widget.TextView
import dev.aegoninfer.aegon.AEGON_IMAGE_MARKER
import dev.aegoninfer.aegon.AegonCancelledException
import dev.aegoninfer.aegon.AegonContextFullException
import dev.aegoninfer.aegon.AegonEngine
import dev.aegoninfer.aegon.AegonEngineOptions
import dev.aegoninfer.aegon.AegonException
import dev.aegoninfer.aegon.AegonImage
import dev.aegoninfer.aegon.AegonModel
import dev.aegoninfer.aegon.AegonPackProfile
import dev.aegoninfer.aegon.AegonPacker
import dev.aegoninfer.aegon.AegonSession
import dev.aegoninfer.aegon.AegonSessionOptions
import dev.aegoninfer.aegon.AegonTrimLevel
import dev.aegoninfer.aegon.Backend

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
            AegonEngine.create(this, AegonEngineOptions(backend = Backend.AUTO, numThreads = 0)).use { engine ->
                engine.setMoeTopK(0)
                val maxModelCtx = engine.modelMaxContext(modelPath)
                AegonModel.load(engine, modelPath).use { model ->
                    val tokens = model.tokenize("Hello Aegon", addBos = true)
                    val visionCapable = model.hasVision

                    AegonSession.create(
                        model,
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

                        session.generate("Say hi", maxNewTokens = 16) { _, piece ->
                            output.append(piece)
                            false
                        }

                        if (visionCapable) {
                            val bmp = Bitmap.createBitmap(4, 4, Bitmap.Config.ARGB_8888)
                            val img = AegonImage.fromBitmap(bmp, maxTokens = 64)
                            bmp.recycle()
                            session.prefillMultimodal("Look: $AEGON_IMAGE_MARKER", listOf(img))
                            session.reset()
                            session.generateWithImages("Describe $AEGON_IMAGE_MARKER", listOf(img), 16) { _, piece ->
                                output.append(piece)
                                false
                            }
                        }

                        val stats = session.getStats()
                        val spec = session.getSpecStats()
                        val vision = session.getVisionStats()
                        val trimmed = AegonEngine.trimMemory(AegonTrimLevel.MODERATE)
                        output.append(" [")
                            .append(stats.activeBackend)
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
                        session.cancel()
                    }
                }
            }

            AegonPacker.packFile(
                inputPath = ggufInput,
                outputPath = aegonOutput,
                profile = AegonPackProfile.Q3_M,
                visionGgufPath = null,
            ) { _, _ -> false }
        } catch (e: AegonCancelledException) {
            return "cancelled: ${e.message}"
        } catch (e: AegonContextFullException) {
            return "context_full: ${e.message}"
        } catch (e: AegonException) {
            return "error(${e.status}): ${e.message}"
        }
        return output.toString()
    }
}
