-keep class expo.modules.aegon.AegonNative {
    native <methods>;
}
-keep class expo.modules.aegon.AegonNativeException {
    <init>(int, java.lang.String);
}
-keep class expo.modules.aegon.NativeModelInfo {
    <init>(java.lang.String, java.lang.String, java.lang.String, java.lang.String, long, int, int, int, boolean, boolean, int, long);
}
-keep class expo.modules.aegon.NativeGenerateResult {
    <init>(long, int, boolean, int, double, double, double, boolean, int, double, int, double, long);
}
-keep class expo.modules.aegon.NativeStats {
    <init>(int, int, double, int, double, long);
}
-keep class expo.modules.aegon.NativeSpecStats {
    <init>(long, long, long, long, long, long, long, double, double, double);
}
-keep class expo.modules.aegon.NativeVisionStats {
    <init>(int, int, double, double, int);
}
-keep interface expo.modules.aegon.TokenCallback {
    boolean onToken(int, java.lang.String);
}
-keep class * implements expo.modules.aegon.TokenCallback {
    boolean onToken(int, java.lang.String);
}
-keep interface expo.modules.aegon.PackProgressListener {
    boolean onProgress(float, java.lang.String);
}
-keep class * implements expo.modules.aegon.PackProgressListener {
    boolean onProgress(float, java.lang.String);
}
-keep interface expo.modules.aegon.HardwareCallback {
    void onHardwareEvent(int, int, int, double, long);
}
-keep class * implements expo.modules.aegon.HardwareCallback {
    void onHardwareEvent(int, int, int, double, long);
}
-keep interface expo.modules.aegon.LogCallback {
    void onLog(int, java.lang.String);
}
-keep class * implements expo.modules.aegon.LogCallback {
    void onLog(int, java.lang.String);
}
