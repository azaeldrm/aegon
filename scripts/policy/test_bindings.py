from __future__ import annotations

import repo_policy as policy

from policy.testing import ContractsTest, PolicyTest


class Packaging(PolicyTest):
    def test_dsp_library_in_jnilibs(self):
        for app in ("apps/aegon-bench/app", "bindings/expo-aegon/android", "android/aegon-sdk/aegon-android"):
            path = f"{app}/src/main/jniLibs/arm64-v8a/libaegon_dsp_skel.so"
            with self.subTest(app):
                self.assertCaught("packaging", {path: b"\x7fELF"}, f"{path}: Hexagon ELF32")

    def test_manifest(self):
        m = policy.BENCH_MANIFEST
        self.assertCaught(
            "packaging", self.edit(m, 'extractNativeLibs="true"', 'extractNativeLibs="false"'), "extractNativeLibs"
        )
        self.assertCaught("packaging", self.edit(m, "libcdsprpc.so", "libother.so"), "libcdsprpc.so")
        self.assertCaught("packaging", self.edit(m, "</manifest>", ""), "not valid XML")
        self.assertCaught("packaging", {m: None}, "missing")

    def test_commented_out_manifest_entry_does_not_count(self):
        text = self.real.read(policy.BENCH_MANIFEST)
        start = text.index("<uses-native-library")
        end = text.index("/>", start) + 2
        commented = f"{text[:start]}<!-- {text[start:end]} -->{text[end:]}"
        self.assertCaught("packaging", {policy.BENCH_MANIFEST: commented.encode()}, "uses-native-library")


class Contracts(ContractsTest):
    def test_binding_mirrors(self):
        self.tampered("binding-mirrors", (
            (self.SDK + self.KOTLIN + "Backend.kt", "VULKAN(3)", "VULKAN(4)", "Backend is"),
            (self.SDK + self.KOTLIN + "AegonStatus.kt", "ERR_IO(-2)", "ERR_IO(-3)", "AegonStatus is"),
            (self.SDK + self.KOTLIN + "AegonOptions.kt", "OFF(2)", "OFF(3)", "SpeculativeMode is"),
            (self.SDK + self.KOTLIN + "AegonTrimLevel.kt", "COMPLETE(80)", "COMPLETE(90)", "AegonTrimLevel is"),
            (self.EXPO_NATIVE, "PACK_PROFILE_Q3_S = 2", "PACK_PROFILE_Q3_S = 3", "PACK_PROFILE_* is"),
            (self.APP_NATIVE, "BACKEND_VULKAN = 3", "BACKEND_VULKAN = 2", "BACKEND_* is"),
            (self.APP_NATIVE, "TRIM_LEVEL_COMPLETE = 80", "TRIM_LEVEL_COMPLETE = 60", "TRIM_LEVEL_COMPLETE must be 80"),
            (self.EXPO + "src/index.ts", "Cancelled = -7", "Cancelled = -6", "AegonStatusCode is"),
            (self.EXPO + "src/index.ts", "'<__aegon_image__>'", "'<image>'", "image marker differs"),
        ))
        self.assertClean("binding-mirrors", dict(self.FLUTTER_OVERLAY))
        for path, old, new, expected in (
            (self.FLUTTER_DART_CONTRACT, "'createEngine'", "'makeEngine'", "value mismatch"),
            (self.FLUTTER_KT_CONTRACT, '  const val METHOD_CREATE_ENGINE = "createEngine"\n', "", "only in Dart"),
            (self.FLUTTER_DART_CONTRACT, "  static const String errorCancelled = 'ERR_CANCELLED';\n", "", "ERR_CANCELLED"),
            (self.FLUTTER_TYPES, "vulkan('vulkan')", "hybrid('hybrid')", "AegonBackend wire values"),
            (self.FLUTTER_TYPES, "off('off')", "disabled('disabled')", "AegonSpeculativeMode wire values"),
            (self.FLUTTER_TYPES, "q3S('q3_s')", "q2M('q2_m')", "AegonPackProfile wire values"),
            (self.FLUTTER_TYPES, "uiHidden(20)", "uiHidden(30)", "AegonTrimLevel is"),
            (self.FLUTTER_TYPES, "'<__aegon_image__>'", "'<img>'", "image marker differs"),
        ):
            with self.subTest(path=path, new=new):
                overlay = dict(self.FLUTTER_OVERLAY)
                overlay[path] = overlay[path].decode().replace(old, new, 1).encode()
                self.assertCaught("binding-mirrors", overlay, expected)
        both_missing = dict(self.FLUTTER_OVERLAY)
        both_missing[self.FLUTTER_DART_CONTRACT] = (
            both_missing[self.FLUTTER_DART_CONTRACT].decode().replace("  static const String errorIo = 'ERR_IO';\n", "").encode()
        )
        both_missing[self.FLUTTER_KT_CONTRACT] = (
            both_missing[self.FLUTTER_KT_CONTRACT].decode().replace('  const val ERROR_IO = "ERR_IO"\n', "").encode()
        )
        self.assertCaught("binding-mirrors", both_missing, "ERR_IO")
        for name in ("ModelFileDownloader.kt", "HexagonSupport.kt"):
            sdk_path = f"{self.SDK}{self.KOTLIN}{name}"
            expo_path = f"bindings/expo-aegon/android/src/main/java/expo/modules/aegon/{name}"
            sdk_src = self.real.read(sdk_path)
            expo_body = sdk_src.replace(
                "package dev.aegoninfer.aegon", "package expo.modules.aegon", 1
            ).replace("\n    ", "\n  ")
            mirror_ok = {expo_path: expo_body.encode()}
            self.assertEqual(
                [v for v in self.violations("binding-mirrors", mirror_ok) if name in v],
                [],
            )
            self.assertCaught("binding-mirrors", {expo_path: None}, f"{expo_path}: missing mirror")
            self.assertCaught(
                "binding-mirrors",
                {expo_path: (expo_body + "\ninternal val drift = 1\n").encode()},
                f"{expo_path}: differs from {sdk_path}",
            )

    def test_jni(self):
        sdk, expo = self.SDK + "src/main/cpp/aegon_jni.cpp", self.EXPO + "android/src/main/cpp/aegon_jni.cpp"
        self.tampered("jni", (
            (expo, '"(IIDIDJ)V"', '"(IIDIJJ)V"', "NativeStats.<init> looks up"),
            (sdk, '"onTokenBytes", "(I[B)Z"', '"onTokenBytes", "(J[B)Z"', "onTokenBytes looks up"),
            (expo, "env->NewObject(", "env->NewStringUTF(", "breaks on 4-byte UTF-8"),
            (self.SDK + "consumer-rules.pro", "<init>(int, int, double, double, int)", "<init>(int)", "no keep rule"),
            (self.APP + "proguard-rules.pro", "-keep class dev.aegon.chat.engine.**", "-keep class dev.x.**", "no keep rule"),
            (self.APP_NATIVE, 'loadLibrary("aegon")', 'loadLibrary("aegon_jni")', "must load aegon, then aegon_jni"),
        ))

    def test_native_build(self):
        cmake, android = self.SDK + "src/main/cpp/CMakeLists.txt", "scripts/build-android.sh"
        self.tampered("native-build", (
            (cmake, "    -Werror\n", "", "missing -Werror"),
            (android, "-Wall -Werror ", "", "missing -Wall -Werror"),
            (cmake, "    -Wl,--exclude-libs,ALL\n", "", "missing -Wl,--exclude-libs,ALL"),
            (cmake, '"-l:${AEGON_PREBUILT_NAME}"', '"${AEGON_PREBUILT}"', "missing"),
            (self.EXPO + "android/src/main/AndroidManifest.xml", 'android:required="false"', 'android:required="true"', "libcdsprpc.so"),
            (self.EXPO + "android/build.gradle", "useLegacyPackaging = true", "useLegacyPackaging = false", "useLegacyPackaging"),
            (self.EXPO + "plugin/withAegonAndroid.js", "'expo.useLegacyPackaging': 'true'", "'a': 'b'", "useLegacyPackaging"),
            (android, "--remap-path-prefix=${HOME}=/home-dir", "--remap-path-prefix=${X}=/x", "remap HOME first"),
            ("scripts/setup-toolchain.sh", 'LLVM_COMMIT="a3d', 'LLVM_COMMIT="b3d', "must name LLVM_COMMIT"),
        ))
