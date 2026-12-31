from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping

from policy.abi import header_define, header_enums
from policy.lexer import STRING, blank
from policy.repo import (
    ANDROID_NS,
    APP_JNI,
    APP_KOTLIN,
    BENCH_MANIFEST,
    EXPO_JNI,
    EXPO_KOTLIN,
    EXPO_TS,
    FLUTTER_DART_CONTRACT,
    FLUTTER_KOTLIN_CONTRACT,
    FLUTTER_TYPES,
    HEADER,
    SDK_JNI,
    SDK_KOTLIN,
    Repo,
    Source,
    camel,
    code_of,
    constants,
    line_of,
    split_top,
    strip_comments,
    under,
    upper_snake,
)

MIRRORED_KOTLIN = ("ModelFileDownloader.kt", "HexagonSupport.kt")


def check_packaging(repo: Repo) -> list[str]:
    bad = [
        f"{path}: Hexagon ELF32 library under jniLibs (it belongs in assets/dsp/)"
        for path in sorted({*repo.files(), *repo.packaging_files()})
        if "/jniLibs/" in f"/{path}" and path.rsplit("/", 1)[-1].startswith("libaegon_dsp_skel")
    ]
    text = repo.read(BENCH_MANIFEST)
    if text is None:
        return bad + [f"{BENCH_MANIFEST}: missing"]
    try:
        app = ET.fromstring(text).find("application")
    except ET.ParseError as e:
        return bad + [f"{BENCH_MANIFEST}: not valid XML ({e})"]
    if app is None or app.get(f"{ANDROID_NS}extractNativeLibs") != "true":
        bad.append(f'{BENCH_MANIFEST}: <application> needs android:extractNativeLibs="true"')
    libs = [] if app is None else app.findall("uses-native-library")
    if not any(e.get(f"{ANDROID_NS}name") == "libcdsprpc.so" for e in libs):
        bad.append(f'{BENCH_MANIFEST}: needs <uses-native-library android:name="libcdsprpc.so" ... />')
    return bad


def _check_flutter_mirrors(repo: Source, enums: Mapping[str, Mapping[str, int]], marker: str) -> list[str]:
    bad: list[str] = []
    dart_src = repo.read(FLUTTER_DART_CONTRACT)
    kotlin_src = repo.read(FLUTTER_KOTLIN_CONTRACT)
    dart_entries: dict[str, str] = {}
    kotlin_entries: dict[str, str] = {}
    if dart_src is None:
        bad.append(f"{FLUTTER_DART_CONTRACT}: missing")
    else:
        body = re.search(
            r"\babstract\s+final\s+class\s+AegonChannelContract\s*\{([^}]*)\}",
            strip_comments(FLUTTER_DART_CONTRACT, dart_src),
            re.S,
        )
        dart_pat = re.compile(
            r"\bstatic\s+const\s+String\s+([a-z][A-Za-z0-9]*)\s*=\s*(?:'([^']*)'|\"([^\"]*)\")\s*;"
        )
        raw = dart_pat.findall(body[1]) if body else []
        extra = dart_pat.sub("", body[1]).strip() if body else "missing"
        dart_entries = {upper_snake(k): (v1 if v1 or not v2 else v2) for k, v1, v2 in raw}
        if not raw or len(dart_entries) != len(raw) or extra:
            bad.append(f"{FLUTTER_DART_CONTRACT}: AegonChannelContract must contain only static const String lowerCamel constants")
    if kotlin_src is None:
        bad.append(f"{FLUTTER_KOTLIN_CONTRACT}: missing")
    else:
        body = re.search(
            r"\binternal\s+object\s+AegonContract\s*\{([^}]*)\}",
            strip_comments(FLUTTER_KOTLIN_CONTRACT, kotlin_src),
            re.S,
        )
        kt_pat = re.compile(r'\bconst\s+val\s+([A-Z][A-Z0-9_]*)\s*(?::\s*String\s*)?=\s*"([^"]*)"')
        raw = kt_pat.findall(body[1]) if body else []
        extra = kt_pat.sub("", body[1]).strip() if body else "missing"
        kotlin_entries = dict(raw)
        if not raw or len(kotlin_entries) != len(raw) or extra:
            bad.append(f"{FLUTTER_KOTLIN_CONTRACT}: AegonContract must contain only flat const val UPPER_SNAKE constants")
    if dart_entries and kotlin_entries and dart_entries != kotlin_entries:
        only_dart = sorted(dart_entries.keys() - kotlin_entries.keys())
        only_kt = sorted(kotlin_entries.keys() - dart_entries.keys())
        diff_vals = sorted(k for k in dart_entries.keys() & kotlin_entries.keys() if dart_entries[k] != kotlin_entries[k])
        parts = []
        if only_dart:
            parts.append(f"only in Dart: {only_dart}")
        if only_kt:
            parts.append(f"only in Kotlin: {only_kt}")
        if diff_vals:
            parts.append(f"value mismatch: {diff_vals}")
        bad.append(f"{FLUTTER_DART_CONTRACT}: AegonChannelContract differs from AegonContract ({'; '.join(parts)})")

    expected_errs = {name.removeprefix("AEGON_") for name, value in enums.get("aegon_status", {}).items() if value != 0}
    for path, entries in ((FLUTTER_DART_CONTRACT, dart_entries), (FLUTTER_KOTLIN_CONTRACT, kotlin_entries)):
        if not entries:
            continue
        actual_errs = {v for k, v in entries.items() if k.startswith("ERROR_")}
        missing_errs = sorted(expected_errs - actual_errs)
        if missing_errs:
            bad.append(f"{path}: missing aegon_status error codes {missing_errs}")

    types_src = repo.read(FLUTTER_TYPES)
    if types_src is None:
        bad.append(f"{FLUTTER_TYPES}: missing")
        return bad
    types_code = strip_comments(FLUTTER_TYPES, types_src)
    for c_name, prefix, dart_enum in (
        ("aegon_route", "AEGON_ROUTE_", "Route"),
        ("aegon_speculative_mode", "AEGON_SPECULATIVE_", "AegonSpeculativeMode"),
        ("aegon_pack_profile", "AEGON_PACK_", "AegonPackProfile"),
    ):
        want = {name.removeprefix(prefix).lower() for name in enums.get(c_name, {})}
        body = re.search(rf"\benum\s+{dart_enum}\b[^{{]*\{{([^;}}]*)", types_code, re.S)
        got = re.findall(r"\b[a-zA-Z_]\w*\s*\(\s*['\"]([^'\"]*)['\"]", body[1]) if body else []
        if not want or len(got) != len(set(got)) or set(got) != want:
            bad.append(f"{FLUTTER_TYPES}: {dart_enum} wire values are {got}, {HEADER} has {sorted(want)}")
    levels = re.findall(r"^#define\s+AEGON_TRIM_LEVEL_(\w+)\s+(\d+)", code_of(repo, HEADER), re.M)
    trim_want = {(c := camel(name.lower()))[:1].lower() + c[1:]: int(value) for name, value in levels}
    trim_body = re.search(r"\benum\s+AegonTrimLevel\b[^{]*\{([^;}]*)", types_code, re.S)
    trim_got = {n: int(v) for n, v in re.findall(r"\b([a-zA-Z_]\w*)\s*\(\s*(-?\d+)\s*\)", trim_body[1])} if trim_body else {}
    if not trim_want or trim_got != trim_want:
        bad.append(f"{FLUTTER_TYPES}: AegonTrimLevel is {trim_got}, {HEADER} has {trim_want}")
    dart_marker = re.search(r"\bconst\s+(?:String\s+)?aegonImageMarker\s*=\s*['\"]([^'\"]*)['\"]", types_code)
    if not marker or not dart_marker or dart_marker[1] != marker:
        bad.append(f"{FLUTTER_TYPES}: image marker differs from {HEADER} ({marker!r})")
    return bad


def _normalize_mirrored_kotlin(text: str) -> list[str]:
    return [
        line.lstrip()
        for line in text.splitlines()
        if not re.match(r"^\s*package\s+[\w.]+\s*$", line)
    ]


def _check_mirrored_kotlin(repo: Source) -> list[str]:
    bad: list[str] = []
    for name in MIRRORED_KOTLIN:
        sdk_path = f"{SDK_KOTLIN}{name}"
        expo_path = f"{EXPO_KOTLIN}{name}"
        sdk_src = repo.read(sdk_path)
        expo_src = repo.read(expo_path)
        if sdk_src is None:
            bad.append(f"{sdk_path}: missing")
        elif expo_src is None:
            bad.append(f"{expo_path}: missing mirror of {sdk_path}")
        elif _normalize_mirrored_kotlin(sdk_src) != _normalize_mirrored_kotlin(expo_src):
            bad.append(f"{expo_path}: differs from {sdk_path} (only package line and leading whitespace may differ)")
    return bad


def check_binding_mirrors(repo: Source) -> list[str]:
    bad: list[str] = []
    enums = header_enums(repo)
    levels = dict(re.findall(r"^#define\s+AEGON_(TRIM_LEVEL_\w+)\s+(\d+)", code_of(repo, HEADER), re.M))
    native = {
        path: constants(code_of(repo, path), r"\bconst\s+val\s+(\w+)\s*=\s*(\S+)")
        for path in (f"{EXPO_KOTLIN}AegonNative.kt", f"{APP_KOTLIN}engine/AegonNative.kt")
    }
    for name, value in levels.items():
        if native[f"{APP_KOTLIN}engine/AegonNative.kt"].get(name) != value:
            bad.append(f"{APP_KOTLIN}engine/AegonNative.kt: {name} must be {value} as in {HEADER}")
    trim_want = {name.removeprefix("TRIM_LEVEL_"): int(value) for name, value in levels.items()}
    trim_code = code_of(repo, f"{SDK_KOTLIN}AegonTrimLevel.kt")
    trim_body = re.search(r"\benum\s+class\s+AegonTrimLevel\b[^{]*\{(.*?)(?:;|\})", trim_code, re.S)
    trim_entries = re.findall(r"\b([A-Z][A-Z0-9_]*)\((-?\d+)\)", trim_body[1]) if trim_body else []
    trim_got = {name: int(value) for name, value in trim_entries}
    if not trim_want or trim_got != trim_want:
        bad.append(f"{SDK_KOTLIN}AegonTrimLevel.kt: AegonTrimLevel is {trim_got}, {HEADER} has {trim_want}")
    for c_name, prefix, file, kotlin, native_prefix, drop_zero in (
        ("aegon_route", "AEGON_ROUTE_", "Route.kt", "Route", "ROUTE_", False),
        ("aegon_status", "AEGON_ERR_", "ErrorKind.kt", "ErrorKind", "STATUS_", True),
        ("aegon_log_level", "AEGON_LOG_", "Logging.kt", "LogLevel", None, False),
        ("aegon_hardware_event_type", "AEGON_EVENT_", "HardwareEvents.kt", "HardwareEventType", None, False),
        ("aegon_hardware_reason", "AEGON_REASON_", "HardwareEvents.kt", "HardwareReason", None, True),
        ("aegon_pack_profile", "AEGON_PACK_", "AegonPackProfile.kt", "AegonPackProfile", "PACK_PROFILE_", False),
        ("aegon_speculative_mode", "AEGON_SPECULATIVE_", "AegonOptions.kt", "SpeculativeMode", "SPECULATIVE_", False),
    ):
        raw_want = enums.get(c_name, {})
        kt_want = {
            name.removeprefix(prefix): value
            for name, value in raw_want.items()
            if not (drop_zero and value == 0)
        }
        code = code_of(repo, SDK_KOTLIN + file)
        body = re.search(rf"\benum\s+class\s+{kotlin}\b[^{{]*\{{(.*?)(?:;|\}})", code, re.S)
        entries = re.findall(r"\b([A-Z][A-Z0-9_]*)\((-?\d+)\)", body[1]) if body else []
        got = {name: int(value) for name, value in entries}
        if not kt_want or got != kt_want:
            bad.append(f"{SDK_KOTLIN}{file}: {kotlin} is {got}, {HEADER} has {kt_want}")
        if native_prefix is not None:
            native_want = {
                name.removeprefix("AEGON_" if c_name == "aegon_status" else prefix): value
                for name, value in raw_want.items()
            }
            for path, values in native.items():
                ours = {k.removeprefix(native_prefix): int(v) for k, v in values.items() if k.startswith(native_prefix)}
                if ours != native_want:
                    bad.append(f"{path}: {native_prefix}* is {ours}, {HEADER} has {native_want}")
    script = code_of(repo, EXPO_TS)
    body = re.search(r"\benum\s+AegonStatusCode\s*\{([^}]*)\}", script)
    got = {n: int(v) for n, v in re.findall(r"(\w+)\s*=\s*(-?\d+)", body[1])} if body else {}
    want = {
        camel(name.removeprefix("AEGON_").removeprefix("ERR_").lower()): value
        for name, value in enums.get("aegon_status", {}).items()
    }
    if got != want:
        bad.append(f"{EXPO_TS}: AegonStatusCode is {got}, {HEADER} has {want}")
    marker = (header_define(repo, "AEGON_IMAGE_MARKER") or "").strip('"')
    for path in (
        "crates/aegon-core/src/vision.rs",
        f"{SDK_KOTLIN}AegonImage.kt",
        f"{EXPO_KOTLIN}AegonNative.kt",
        f"{APP_KOTLIN}engine/AegonNative.kt",
        EXPO_TS,
    ):
        found = re.search(r"\b(?:AEGON_)?IMAGE_MARKER\b[^=;\n]*=\s*[\"']([^\"']*)[\"']", code_of(repo, path))
        if not marker or not found or found[1] != marker:
            bad.append(f"{path}: image marker differs from {HEADER} ({marker!r})")
    bad.extend(_check_flutter_mirrors(repo, enums, marker))
    bad.extend(_check_mirrored_kotlin(repo))
    return bad


JNI_TYPES = {"I": "int", "J": "long", "F": "float", "D": "double", "Z": "boolean", "B": "byte", "V": "void"}
KOTLIN_TYPES = {
    "Int": "int", "Long": "long", "Float": "float", "Double": "double", "Boolean": "boolean",
    "ByteArray": "byte[]", "String": "java.lang.String",
}
JNI_LOOKUP = re.compile(r'Get(?:Static)?MethodID\(\s*(\w+)\s*,\s*"([\w<>]+)"\s*,\s*(?:"([^"]+)"|(\w+))\s*\)')
JNI_FORBIDDEN = re.compile(r"\b(?:NewStringUTF|GetStringUTFChars|GetPrimitiveArrayCritical|GetStringCritical)\s*\(")
KEEP_RULE = re.compile(r"-keep(?:classmembers)?\s+(?:class|interface)\s+([\w.*]+)[^{\n]*\{([^}]*)\}")


def jni_parameters(signature: str) -> list[str]:
    found = re.findall(r"(\[*)([IJFDZBV]|L[^;]+;)", signature[1 : signature.index(")")])
    return [
        (kind[1:-1].replace("/", ".") if kind[0] == "L" else JNI_TYPES[kind]) + "[]" * len(arrays)
        for arrays, kind in found
    ]


def kotlin_parameters(code: str, owner: str, method: str) -> list[str] | None:
    where = rf"\bclass\s+{owner}\b[^(\n]*\(" if method == "<init>" else rf"\bfun\s+{method}\s*\("
    m = re.search(where, code)
    if m is None:
        return None
    end = code.index(")", m.end())
    kinds = [p.split(":", 1)[1].split("=")[0].strip().rstrip("?") for p in split_top(code[m.end() : end])]
    return [KOTLIN_TYPES.get(kind, kind) for kind in kinds]


def check_jni(repo: Source) -> list[str]:
    bad: list[str] = []
    for jni, kotlin, rules in (
        (f"{SDK_JNI}aegon_jni.cpp", SDK_KOTLIN, "android/aegon-sdk/aegon-android/consumer-rules.pro"),
        (f"{EXPO_JNI}aegon_jni.cpp", EXPO_KOTLIN, "bindings/expo-aegon/android/consumer-rules.pro"),
        (f"{APP_JNI}aegon_jni.cpp", f"{APP_KOTLIN}engine/", "apps/aegon-bench/app/proguard-rules.pro"),
    ):
        code = code_of(repo, jni)
        for m in JNI_FORBIDDEN.finditer(blank(jni, code, STRING)):
            bad.append(f"{jni}:{line_of(code, m.start())}: {m[0].rstrip('(')} breaks on 4-byte UTF-8 or pins the heap")
        names = dict(re.findall(r'\b(k\w+)(?:\[\])?\s*=\s*"([^"]+)"', code))
        classes = dict(re.findall(r'(\w+)\s*=\s*env->FindClass\(\s*"?([\w/]+)"?\s*\)', code))
        source = "\n".join(code_of(repo, p) for p in under(repo, kotlin, (".kt",)))
        keep = [(m[1], " ".join(m[2].split())) for m in KEEP_RULE.finditer(code_of(repo, rules))]
        lookups = 0
        for m in JNI_LOOKUP.finditer(code):
            before = code[: m.start()]
            assigned = re.findall(rf'\b{m[1]}\s*=\s*env->FindClass\(\s*"?([\w/]+)"?\s*\)', before)
            owner = assigned[-1] if assigned else classes.get(m[1], "")
            owner = names.get(owner, owner)
            if owner.startswith("java/"):
                continue
            lookups += 1
            where = f"{jni}:{line_of(code, m.start())}"
            want = jni_parameters(m[3] or names.get(m[4], "()V"))
            simple = owner.rsplit("/", 1)[-1]
            got = kotlin_parameters(source, simple, m[2])
            if got != want:
                bad.append(f"{where}: {simple or 'callback'}.{m[2]} looks up {want}, Kotlin declares {got}")
            spelled = f"{m[2]}({', '.join(want)})"
            dotted = owner.replace("/", ".")
            package = f"{dotted.rpartition('.')[0]}.**"
            if not any(
                (spelled in body and (not dotted or kept == dotted)) or (dotted and kept == package and body == "*;")
                for kept, body in keep
            ):
                bad.append(f"{rules}: no keep rule for {dotted or 'the callback'} {spelled}")
        if not lookups:
            bad.append(f"{jni}: found no JNI lookups to compare")
        loads = re.findall(r'System\.loadLibrary\("(\w+)"\)', code_of(repo, f"{kotlin}AegonNative.kt"))
        if loads != ["aegon", "aegon_jni"]:
            bad.append(f"{kotlin}AegonNative.kt: must load aegon, then aegon_jni (loads {loads})")
    return bad


JNI_BUILDS = (
    f"{SDK_JNI}CMakeLists.txt",
    f"{APP_JNI}CMakeLists.txt",
    "bindings/expo-aegon/android/src/main/CMakeLists.txt",
)
JNI_FLAGS = ("-Wall", "-Werror", "-Wl,-z,max-page-size=16384", "-Wl,--exclude-libs,ALL", '"-l:${AEGON_PREBUILT_NAME}"')
FASTRPC_MANIFESTS = (
    "android/aegon-sdk/aegon-android/src/main/AndroidManifest.xml",
    "bindings/expo-aegon/android/src/main/AndroidManifest.xml",
)
FASTRPC_LIBRARY = re.compile(
    r"<uses-native-library(?=[^>]*android:name=\"libcdsprpc\.so\")(?=[^>]*android:required=\"false\")[^>]*/>"
)


def check_native_build(repo: Source) -> list[str]:
    bad = [f"{p}: missing {flag}" for p in JNI_BUILDS for flag in JNI_FLAGS if flag not in code_of(repo, p)]
    bad += [
        f'{p}: needs <uses-native-library android:name="libcdsprpc.so" android:required="false" />'
        for p in FASTRPC_MANIFESTS
        if not FASTRPC_LIBRARY.search(code_of(repo, p))
    ]
    gradle, plugin = "bindings/expo-aegon/android/build.gradle", "bindings/expo-aegon/plugin/withAegonAndroid.js"
    if not re.search(r"\buseLegacyPackaging\s*=?\s*true\b", code_of(repo, gradle)):
        bad.append(f"{gradle}: needs useLegacyPackaging = true")
    if not re.search(r"'expo\.useLegacyPackaging'\s*:\s*'true'", code_of(repo, plugin)):
        bad.append(f"{plugin}: needs 'expo.useLegacyPackaging': 'true'")
    script = "scripts/build-android.sh"
    code = code_of(repo, script)
    clang_invocations = re.findall(r'"\$\{LLVM_BIN\}/clang".*?(?=\n\S|\Z)', code, re.S)
    if not clang_invocations or any("-Wall -Werror" not in inv for inv in clang_invocations):
        bad.append(f"{script}: missing -Wall -Werror")
    bad += [
        f"{script}: missing {flag}"
        for flag in ("-Wl,-z,max-page-size=16384", "-Wl,-soname,libaegon.so")
        if flag not in code
    ]
    remaps = re.findall(r"--remap-path-prefix=\$\{(\w+)", code)
    if remaps[:1] != ["HOME"] or "ROOT_DIR" not in remaps:
        bad.append(f"{script}: remap HOME first (rustc applies the last match, so a later HOME hides the others)")
    commit = re.search(r'^LLVM_COMMIT="([0-9a-f]{40})"', code_of(repo, "scripts/setup-toolchain.sh"), re.M)
    workflow = ".github/workflows/release-apk.yml"
    cached = re.search(r'\bLLVM_HEXAGON_DIR:\s*"llvm-hexagon-([0-9a-f]+)"', code_of(repo, workflow))
    if not commit or not cached or commit[1][:12] != cached[1]:
        bad.append(f"{workflow}: LLVM_HEXAGON_DIR must name LLVM_COMMIT of scripts/setup-toolchain.sh")
    return bad
