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
}
