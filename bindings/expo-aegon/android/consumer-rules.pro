# Keep JNI entrypoints, callback interfaces, and JNI-constructed classes from R8/ProGuard.
-keep class expo.modules.aegon.AegonNative {
    native <methods>;
}
-keep class expo.modules.aegon.AegonNativeException {
    <init>(int, java.lang.String);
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
