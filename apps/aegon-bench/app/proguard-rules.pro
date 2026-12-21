# Keep all JNI entry points and engine package types intact for libaegon_jni.so
-keep class dev.aegon.chat.engine.** {
  *;
}

# Keep native method names and parameter descriptors
-keepclasseswithmembernames,includedescriptorclasses class * {
  native <methods>;
}

# Keep SAM / lambda implementations of JNI callback interfaces invoked via GetMethodID
-keepclassmembers class * implements dev.aegon.chat.engine.TokenCallback {
  public boolean onToken(int, java.lang.String);
}

-keepclassmembers class * implements dev.aegon.chat.engine.PackProgressListener {
  public boolean onProgress(float, java.lang.String);
}

# Keep enum values/valueOf/name used for DataStore persistence and settings serialization
-keepclassmembers enum dev.aegon.chat.** {
  public static **[] values();
  public static ** valueOf(java.lang.String);
}

# Keep DataStore preferences protobuf classes if referenced reflectively
-keepclassmembers class * extends androidx.datastore.preferences.protobuf.GeneratedMessageLite {
  <fields>;
}

# Preserve readable stack traces for diagnostics
-keepattributes SourceFile,LineNumberTable
-renamesourcefileattribute SourceFile
