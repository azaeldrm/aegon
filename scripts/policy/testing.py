from __future__ import annotations

import unittest

import repo_policy as policy


class OverlayOnly(policy.Repo):
    def files(self):
        return sorted(p for p, data in self.overlay.items() if data is not None)

    packaging_files = files


PER_FILE_CHECKS = {"vendor-sdks", "hmx", "gradle-no-stop", "comments"}
CAUGHT_CHECKS: set[str] = set()
RAN_TESTS: set[str] = set()


class PolicyTest(unittest.TestCase):
    def run(self, result=None):
        RAN_TESTS.add(self.id())
        return super().run(result)

    def setUp(self):
        self.real = policy.Repo()

    def edit(self, path, old, new):
        text = self.real.read(path)
        self.assertIsNotNone(text, path)
        self.assertIn(old, text, f"{path} changed: update this test")
        return {path: text.replace(old, new, 1).encode()}

    def append(self, path, text):
        return {path: self.real.read_bytes(path) + text.encode()}

    def violations(self, check, overlay):
        repo = OverlayOnly if check in PER_FILE_CHECKS else policy.Repo
        return policy.CHECKS[check](repo(policy.ROOT, overlay))

    def assertCaught(self, check, overlay, expected):
        found = self.violations(check, overlay)
        self.assertTrue(any(expected in v for v in found), f"{check}: no {expected!r} in {found}")
        CAUGHT_CHECKS.add(check)

    def assertClean(self, check, overlay):
        self.assertEqual(self.violations(check, overlay), [])

    def shader(self, stem):
        return next(f for f in self.real.files() if f.endswith(f"/{stem}.comp"))


class ContractsTest(PolicyTest):
    HEXAGON = "crates/aegon-hexagon/src/"
    SDK = "android/aegon-sdk/aegon-android/"
    EXPO = "bindings/expo-aegon/"
    APP = "apps/aegon-bench/app/"
    KOTLIN = "src/main/java/dev/aegoninfer/aegon/"
    EXPO_NATIVE = "bindings/expo-aegon/android/src/main/java/expo/modules/aegon/AegonNative.kt"
    APP_NATIVE = "apps/aegon-bench/app/src/main/java/dev/aegon/chat/engine/AegonNative.kt"
    FLUTTER_DART_CONTRACT = "bindings/flutter/aegon_flutter/lib/src/channel_contract.dart"
    FLUTTER_KT_CONTRACT = "bindings/flutter/aegon_flutter/android/src/main/kotlin/dev/aegoninfer/aegon/flutter/AegonContract.kt"
    FLUTTER_TYPES = "bindings/flutter/aegon_flutter/lib/src/types.dart"
    FLUTTER_CHAT = "bindings/flutter/aegon_flutter/lib/src/chat_template.dart"

    FLUTTER_OVERLAY = (
        (
            FLUTTER_DART_CONTRACT,
            b"abstract final class AegonChannelContract {\n"
            b"  static const String channelName = 'dev.aegoninfer.aegon.flutter/methods';\n"
            b"  static const String methodLoad = 'load';\n"
            b"  static const String errorInvalidUse = 'ERR_INVALID_USE';\n"
            b"  static const String errorOutOfMemory = 'ERR_OUT_OF_MEMORY';\n"
            b"  static const String errorModelInvalid = 'ERR_MODEL_INVALID';\n"
            b"  static const String errorHardwareFailed = 'ERR_HARDWARE_FAILED';\n"
            b"  static const String errorNpuBusy = 'ERR_NPU_BUSY';\n"
            b"  static const String errorEngineBusy = 'ERR_ENGINE_BUSY';\n"
            b"  static const String errorCancelled = 'ERR_CANCELLED';\n"
            b"  static const String errorTimeout = 'ERR_TIMEOUT';\n"
            b"  static const String errorInput = 'ERR_INPUT';\n"
            b"  static const String errorInputTooLong = 'ERR_INPUT_TOO_LONG';\n"
            b"  static const String errorPermission = 'ERR_PERMISSION';\n"
            b"  static const String errorInternal = 'ERR_INTERNAL';\n"
            b"}\n",
        ),
        (
            FLUTTER_KT_CONTRACT,
            b"package dev.aegoninfer.aegon.flutter\n"
            b"internal object AegonContract {\n"
            b'  const val CHANNEL_NAME = "dev.aegoninfer.aegon.flutter/methods"\n'
            b'  const val METHOD_LOAD = "load"\n'
            b'  const val ERROR_INVALID_USE = "ERR_INVALID_USE"\n'
            b'  const val ERROR_OUT_OF_MEMORY = "ERR_OUT_OF_MEMORY"\n'
            b'  const val ERROR_MODEL_INVALID = "ERR_MODEL_INVALID"\n'
            b'  const val ERROR_HARDWARE_FAILED = "ERR_HARDWARE_FAILED"\n'
            b'  const val ERROR_NPU_BUSY = "ERR_NPU_BUSY"\n'
            b'  const val ERROR_ENGINE_BUSY = "ERR_ENGINE_BUSY"\n'
            b'  const val ERROR_CANCELLED = "ERR_CANCELLED"\n'
            b'  const val ERROR_TIMEOUT = "ERR_TIMEOUT"\n'
            b'  const val ERROR_INPUT = "ERR_INPUT"\n'
            b'  const val ERROR_INPUT_TOO_LONG = "ERR_INPUT_TOO_LONG"\n'
            b'  const val ERROR_PERMISSION = "ERR_PERMISSION"\n'
            b'  const val ERROR_INTERNAL = "ERR_INTERNAL"\n'
            b"}\n",
        ),
        (
            FLUTTER_TYPES,
            b"const String aegonImageMarker = '<__aegon_image__>';\n"
            b"enum Route {\n"
            b"  auto('auto'), npu('npu'), gpu('gpu'), cpu('cpu');\n"
            b"  const Route(this.wireName);\n"
            b"  final String wireName;\n"
            b"}\n"
            b"enum AegonSpeculativeMode {\n"
            b"  defaultMode('default'), on('on'), off('off');\n"
            b"  const AegonSpeculativeMode(this.wireName);\n"
            b"  final String wireName;\n"
            b"}\n"
            b"enum AegonPackProfile {\n"
            b"  q4('q4'), q3M('q3_m'), q3S('q3_s');\n"
            b"  const AegonPackProfile(this.wireName);\n"
            b"  final String wireName;\n"
            b"}\n"
            b"enum AegonTrimLevel {\n"
            b"  moderate(10), uiHidden(20), background(40), complete(80);\n"
            b"  const AegonTrimLevel(this.value);\n"
            b"  final int value;\n"
            b"}\n",
        ),
        (
            FLUTTER_CHAT,
            b"enum AegonChatTemplate {\n"
            b"  auto, gemma4, qwen35, qwen4, lfm3, minicpm5, granite4, dory2, chatml,\n"
            b"}\n"
            b"String _assistantThinkingSuffix(AegonChatTemplate family, bool enableThinking) => switch (family) {\n"
            b"  AegonChatTemplate.qwen35 || AegonChatTemplate.minicpm5 => enableThinking ? '<think>\\n' : '<think>\\n\\n</think>\\n\\n',\n"
            b"  AegonChatTemplate.qwen4 || AegonChatTemplate.lfm3 => enableThinking ? '<think>' : '<think></think>',\n"
            b"  AegonChatTemplate.granite4 || AegonChatTemplate.dory2 => enableThinking ? '<think>\\n' : '<think></think>',\n"
            b"  AegonChatTemplate.gemma4 || AegonChatTemplate.chatml || AegonChatTemplate.auto => '',\n"
            b"};\n",
        ),
    )

    def tampered(self, check, cases):
        for path, old, new, expected in cases:
            with self.subTest(path=path, new=new):
                self.assertCaught(check, self.edit(path, old, new), expected)
