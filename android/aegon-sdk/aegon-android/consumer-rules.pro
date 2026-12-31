-keep class dev.aegoninfer.aegon.AegonNative {
  *;
}

-keepclasseswithmembernames,includedescriptorclasses class dev.aegoninfer.aegon.** {
  native <methods>;
}

-keep class dev.aegoninfer.aegon.NativeModelInfo {
  <init>(java.lang.String, java.lang.String, java.lang.String, java.lang.String, long, int, int, int, boolean, boolean, int, long);
}

-keep class dev.aegoninfer.aegon.NativeResult {
  <init>(long, int, boolean, int, double, double, double, boolean, int, double, int, double, long);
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
  public static dev.aegoninfer.aegon.AegonException fromNativeStatus(int, java.lang.String);
}

-keep interface dev.aegoninfer.aegon.RawTokenCallback {
  public boolean onTokenBytes(int, byte[]);
}

-keepclassmembers class * implements dev.aegoninfer.aegon.RawTokenCallback {
  public boolean onTokenBytes(int, byte[]);
}

-keep interface dev.aegoninfer.aegon.RawHardwareCallback {
  public void onRawHardwareEvent(int, int, int, long, double);
}

-keepclassmembers class * implements dev.aegoninfer.aegon.RawHardwareCallback {
  public void onRawHardwareEvent(int, int, int, long, double);
}

-keep interface dev.aegoninfer.aegon.RawLogCallback {
  public void onRawLog(int, java.lang.String);
}

-keepclassmembers class * implements dev.aegoninfer.aegon.RawLogCallback {
  public void onRawLog(int, java.lang.String);
}

-keep interface dev.aegoninfer.aegon.AegonPackProgressCallback {
  public boolean onProgress(float, java.lang.String);
}

-keepclassmembers class * implements dev.aegoninfer.aegon.AegonPackProgressCallback {
  public boolean onProgress(float, java.lang.String);
}
