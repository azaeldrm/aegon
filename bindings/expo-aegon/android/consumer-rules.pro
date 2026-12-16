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
-keep interface expo.modules.aegon.TokenCallback {
    boolean onToken(int, byte[]);
}
-keep class * implements expo.modules.aegon.TokenCallback {
    boolean onToken(int, byte[]);
}
