# Keep Aegon JNI bridge, native methods, and native-constructed models/exceptions
-keep class dev.aegoninfer.aegon.AegonNative {
  *;
}

-keepclasseswithmembernames,includedescriptorclasses class dev.aegoninfer.aegon.** {
  native <methods>;
}

-keep class dev.aegoninfer.aegon.NativeStats {
  <init>(int, int, double, int, double, long);
}

-keep class dev.aegoninfer.aegon.NativeSpecStats {
  <init>(long, long, long, long, long, long, long, double, double, double);
}

-keep class dev.aegoninfer.aegon.NativeVisionStats {
  <init>(int, int, double, double, int);
}

-keep class dev.aegoninfer.aegon.AegonException {
  public static dev.aegoninfer.aegon.AegonException fromNativeCode(int, java.lang.String);
}

-keep class dev.aegoninfer.aegon.AegonCancelledException {
  *;
}

-keep class dev.aegoninfer.aegon.AegonContextFullException {
  *;
}

# Keep callback interfaces and their SAM/lambda implementations invoked from JNI via GetMethodID
-keep interface dev.aegoninfer.aegon.RawTokenCallback {
  public boolean onTokenBytes(int, byte[]);
}

-keepclassmembers class * implements dev.aegoninfer.aegon.RawTokenCallback {
  public boolean onTokenBytes(int, byte[]);
}

-keep interface dev.aegoninfer.aegon.AegonTokenCallback {
  public boolean onToken(int, java.lang.String);
}

-keepclassmembers class * implements dev.aegoninfer.aegon.AegonTokenCallback {
  public boolean onToken(int, java.lang.String);
}

-keep interface dev.aegoninfer.aegon.AegonPackProgressCallback {
  public boolean onProgress(float, java.lang.String);
}

-keepclassmembers class * implements dev.aegoninfer.aegon.AegonPackProgressCallback {
  public boolean onProgress(float, java.lang.String);
}
