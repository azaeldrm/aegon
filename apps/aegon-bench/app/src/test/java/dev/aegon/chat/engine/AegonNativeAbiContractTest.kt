package dev.aegon.chat.engine

import dev.aegon.chat.chat.ChatTemplate
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Test

class AegonNativeAbiContractTest {

  @Test
  fun jniConstructedTypesPreserveExactConstructorDescriptors() {
    assertNotNull(
      "AegonNativeException must keep JNI constructor descriptor (ILjava/lang/String;)V",
      AegonNativeException::class.java.getConstructor(
        Int::class.javaPrimitiveType,
        String::class.java,
      ),
    )
    assertNotNull(
      "NativeModelInfo must keep JNI constructor descriptor (Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;JIIIZZIJ)V",
      NativeModelInfo::class.java.getConstructor(
        String::class.java,
        String::class.java,
        String::class.java,
        String::class.java,
        Long::class.javaPrimitiveType,
        Int::class.javaPrimitiveType,
        Int::class.javaPrimitiveType,
        Int::class.javaPrimitiveType,
        Boolean::class.javaPrimitiveType,
        Boolean::class.javaPrimitiveType,
        Int::class.javaPrimitiveType,
        Long::class.javaPrimitiveType,
      ),
    )
    assertNotNull(
      "NativeStats must keep JNI constructor descriptor (IIDIDJ)V",
      NativeStats::class.java.getConstructor(
        Int::class.javaPrimitiveType,
        Int::class.javaPrimitiveType,
        Double::class.javaPrimitiveType,
        Int::class.javaPrimitiveType,
        Double::class.javaPrimitiveType,
        Long::class.javaPrimitiveType,
      ),
    )
    assertNotNull(
      "NativeSpecStats must keep JNI constructor descriptor (JJJJJJJDDD)V",
      NativeSpecStats::class.java.getConstructor(
        Long::class.javaPrimitiveType,
        Long::class.javaPrimitiveType,
        Long::class.javaPrimitiveType,
        Long::class.javaPrimitiveType,
        Long::class.javaPrimitiveType,
        Long::class.javaPrimitiveType,
        Long::class.javaPrimitiveType,
        Double::class.javaPrimitiveType,
        Double::class.javaPrimitiveType,
        Double::class.javaPrimitiveType,
      ),
    )
    assertNotNull(
      "NativeVisionStats must keep JNI constructor descriptor (IIDI)V",
      NativeVisionStats::class.java.getConstructor(
        Int::class.javaPrimitiveType,
        Int::class.javaPrimitiveType,
        Double::class.javaPrimitiveType,
        Int::class.javaPrimitiveType,
      ),
    )
  }

  @Test
  fun jniCallbacksPreserveExactMethodDescriptors() {
    val onToken = TokenCallback::class.java.getMethod(
      "onToken",
      Int::class.javaPrimitiveType,
      String::class.java,
    )
    assertEquals(
      "TokenCallback.onToken must return boolean to match (ILjava/lang/String;)Z",
      Boolean::class.javaPrimitiveType,
      onToken.returnType,
    )

    val onProgress = PackProgressListener::class.java.getMethod(
      "onProgress",
      Float::class.javaPrimitiveType,
      String::class.java,
    )
    assertEquals(
      "PackProgressListener.onProgress must return boolean to match (FLjava/lang/String;)Z",
      Boolean::class.javaPrimitiveType,
      onProgress.returnType,
    )
  }

  @Test
  fun imageMarkerMatchesChatTemplateContract() {
    assertEquals(
      "AegonNative.IMAGE_MARKER must match ChatTemplate.IMAGE_MARKER",
      AegonNative.IMAGE_MARKER,
      ChatTemplate.IMAGE_MARKER,
    )
  }

  @Test
  fun routeConstantsMatchBackendMapping() {
    assertEquals(0, AegonNative.ROUTE_AUTO)
    assertEquals(1, AegonNative.ROUTE_NPU)
    assertEquals(2, AegonNative.ROUTE_GPU)
    assertEquals(3, AegonNative.ROUTE_CPU)
    assertEquals(Backend.AUTO, Backend.fromNativeCode(AegonNative.ROUTE_AUTO))
    assertEquals(Backend.HEXAGON, Backend.fromNativeCode(AegonNative.ROUTE_NPU))
    assertEquals(Backend.VULKAN, Backend.fromNativeCode(AegonNative.ROUTE_GPU))
    assertEquals(Backend.CPU, Backend.fromNativeCode(AegonNative.ROUTE_CPU))
    assertEquals(AegonNative.ROUTE_AUTO, Backend.AUTO.nativeCode)
    assertEquals(AegonNative.ROUTE_NPU, Backend.HEXAGON.nativeCode)
    assertEquals(AegonNative.ROUTE_GPU, Backend.VULKAN.nativeCode)
    assertEquals(AegonNative.ROUTE_CPU, Backend.CPU.nativeCode)
  }
}
