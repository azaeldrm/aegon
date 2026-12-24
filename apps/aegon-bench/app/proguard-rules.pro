-keep class dev.aegon.chat.engine.** {
  *;
}

-keepclasseswithmembernames,includedescriptorclasses class * {
  native <methods>;
}

-keepclassmembers class * implements dev.aegon.chat.engine.TokenCallback {
  public boolean onToken(int, java.lang.String);
}

-keepclassmembers class * implements dev.aegon.chat.engine.PackProgressListener {
  public boolean onProgress(float, java.lang.String);
}

-keepclassmembers enum dev.aegon.chat.** {
  public static **[] values();
  public static ** valueOf(java.lang.String);
}

-keepclassmembers class * extends androidx.datastore.preferences.protobuf.GeneratedMessageLite {
  <fields>;
}

-keepattributes SourceFile,LineNumberTable
-renamesourcefileattribute SourceFile
