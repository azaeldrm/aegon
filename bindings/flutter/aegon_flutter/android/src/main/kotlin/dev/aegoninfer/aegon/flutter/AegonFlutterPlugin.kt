package dev.aegoninfer.aegon.flutter

import android.os.Handler
import android.os.Looper
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.MethodChannel.MethodCallHandler
import io.flutter.plugin.common.MethodChannel.Result

class AegonFlutterPlugin :
    FlutterPlugin,
    MethodCallHandler {

    private val mainHandler = Handler(Looper.getMainLooper())
    private var methodChannel: MethodChannel? = null
    private var runtime: AegonRuntime? = null

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        methodChannel?.setMethodCallHandler(null)
        runtime?.detach()

        val appContext = binding.applicationContext
        val channel = MethodChannel(binding.binaryMessenger, AegonContract.CHANNEL_NAME)
        val createdRuntime = AegonRuntime(
            sdk = RealAegonSdk(appContext),
            imageUriDecoder = ImageUriDecoder { uri, maxTokens ->
                ImageDecoder.decodeToImage(appContext, uri, maxTokens)
            },
            postMain = ::postToMain,
            eventDispatcher = EventDispatcher { method, arguments ->
                channel.invokeMethod(method, arguments)
            },
        )
        methodChannel = channel
        runtime = createdRuntime
        channel.setMethodCallHandler(this)
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        methodChannel?.setMethodCallHandler(null)
        methodChannel = null
        val active = runtime
        runtime = null
        active?.detach()
    }

    override fun onMethodCall(call: MethodCall, result: Result) {
        val active = runtime
        if (active == null) {
            result.error(AegonContract.ERROR_CANCELLED, "Plugin is not attached", null)
            return
        }
        active.handleCall(call.method, call.arguments, FlutterResultSink(result))
    }

    private fun postToMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            block()
        } else {
            mainHandler.post(block)
        }
    }

    private class FlutterResultSink(
        private val delegate: Result,
    ) : ResultSink {
        override fun success(value: Any?) = delegate.success(value)

        override fun error(code: String, message: String?, details: Any?) =
            delegate.error(code, message, details)

        override fun notImplemented() = delegate.notImplemented()
    }
}
