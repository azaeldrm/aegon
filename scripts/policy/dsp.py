from __future__ import annotations

import re

from policy.repo import (
    ABI_SRC,
    APP_KOTLIN,
    DSP_SRC,
    EXPO_KOTLIN,
    HEXAGON_SRC,
    RUST_CONST,
    RUST_STRUCT,
    SDK_KOTLIN,
    Source,
    code_of,
    evaluate,
    line_of,
    snake,
    split_top,
    under,
)

STRUCT_ALIASES = {
    "DspTop2": "aegon_top2_t",
    "StepLinkMem": "step_link_t",
    "Qwen35RestoreEntry": "memcpy_entry_t",
    "Qwen4RestoreEntry": "memcpy_entry_t",
    "Qwen4RestoreDesc": "qwen35_restore_desc_t",
    "DSparkLayerOff": "dspark_layer_off_t",
    "DSparkDesc": "dspark_desc_t",
    "DSparkOut": "dspark_out_t",
    "DFlashLayerOff": "dflash_layer_off_t",
    "DFlashDesc": "dflash_desc_t",
    "DFlashOut": "dflash_out_t",
}
C_DEFINE = re.compile(r"^#\s*define\s+([A-Z][A-Z0-9_]+)[ \t]+(\S.*?)\s*$", re.M)
RUST_SIZE = re.compile(r"size_of::<(\w+)>\(\)\s*==\s*([^,)]+)")
C_SIZE = re.compile(r"_Static_assert\(\s*sizeof\((\w+)\)\s*==\s*([^,]+),")
RPC_INVOKE = re.compile(r"\brpc\s*\.\s*invoke(?:_untimed)?\(\s*[\w.]*handle\s*,\s*(\d+|[A-Z][A-Z0-9_]+)\s*,")
UDMA_PRIVILEGED = re.compile(r"\b(?:dmcfgrd|dmcfgwr|dmsyncht|dmtlbsynch)\b")


def check_dsp_abi(repo: Source) -> list[str]:
    bad: list[str] = []
    rust_paths = under(repo, HEXAGON_SRC, (".rs",))
    rust = {p: code_of(repo, p) for p in rust_paths}
    dsp = {p: code_of(repo, p) for p in under(repo, DSP_SRC, (".c", ".inc", ".h"))}
    c_names = {name: value for code in dsp.values() for name, value in C_DEFINE.findall(code)}
    c_names.pop("NULL", None)
    all_rust = {name: value for code in rust.values() for name, value in RUST_CONST.findall(code)}
    shared = 0
    for path, code in rust.items():
        local = {**all_rust, **dict(RUST_CONST.findall(code))}
        for name, value in RUST_CONST.findall(code):
            if name not in c_names:
                continue
            ours, theirs = evaluate(value, local), evaluate(c_names[name], c_names)
            if ours is None or theirs is None:
                continue
            shared += 1
            if ours != theirs:
                bad.append(f"{path}: {name} is {ours}, dsp/ defines {theirs}")

    c_sizes: dict[str, int] = {}
    for code in dsp.values():
        for name, value in C_SIZE.findall(code):
            size = evaluate(re.sub(r"\bsizeof\(float\)", "4", value), c_names)
            if size is not None:
                c_sizes[name] = size
    pairs = 0
    for path, code in rust.items():
        local = {**all_rust, **dict(RUST_CONST.findall(code))}
        for name, value in RUST_SIZE.findall(code):
            c_name = STRUCT_ALIASES.get(name, snake(name))
            size = evaluate(value, local)
            if c_name not in c_sizes or size is None:
                continue
            pairs += 1
            if size != c_sizes[c_name]:
                bad.append(f"{path}: {name} is {size} bytes, {c_name} is {c_sizes[c_name]} in dsp/")

    skeleton = f"{DSP_SRC}aegon_dsp_skel.c"
    handled = {int(n) for n in re.findall(r"\bcase\s+(\d+)\s*:", dsp.get(skeleton, ""))}
    methods = 0
    for path, code in rust.items():
        for m in RPC_INVOKE.finditer(code):
            number = evaluate(m[1], {**all_rust, **dict(RUST_CONST.findall(code))})
            if number is None:
                continue
            methods += 1
            if number not in handled or number > 31:
                bad.append(f"{path}:{line_of(code, m.start())}: FastRPC method {number} is not handled by {skeleton}")
    for path, code in dsp.items():
        for m in UDMA_PRIVILEGED.finditer(code):
            bad.append(f"{path}:{line_of(code, m.start())}: {m[0]} is privileged and kills the unsigned PD")
    banks = re.findall(r"\bg_ctx\.udma_desc_vtcm\s*=(?!=)\s*([^;]+);", dsp.get(f"{DSP_SRC}skel_init.inc", ""))
    if not banks or any(value.strip() not in ("g_udma_desc_ddr", "NULL", "0") for value in banks):
        bad.append(f"{DSP_SRC}skel_init.inc: UDMA descriptors must live in g_udma_desc_ddr (dmstart from VTCM crashes)")
    steps = re.search(r"\bQ4_TRUNK_STEPS\s*:\s*\[&str;\s*(\d+)\]", "\n".join(rust.values()))
    timers = re.search(r"\benum\s*\w*\s*\{([^}]*\bQ4T_COUNT)\b", dsp.get(f"{DSP_SRC}skel_qwen4_moe.inc", ""))
    if not steps or not timers or len(re.findall(r"\bQ4T_\w+", timers[1])) - 2 != int(steps[1]):
        bad.append(f"{DSP_SRC}skel_qwen4_moe.inc: Q4T_* timers and Q4_TRUNK_STEPS in desc.rs differ in number")
    rotations = set(re.findall(r"\bhad_log2\s*==\s*(\d+)u", dsp.get(f"{DSP_SRC}fwht_hvx.inc", "")))
    accepted = re.search(r"\bmatch\s+had_log2\s*\{\s*([\d\s|]+)=>", code_of(repo, "crates/aegon-core/src/format.rs"))
    if not accepted or set(re.findall(r"\d+", accepted[1])) - {"0"} != rotations:
        bad.append(f"{DSP_SRC}fwht_hvx.inc: handles had_log2 {sorted(rotations)}, format.rs accepts other values")
    if not (shared and pairs and methods):
        bad.append(f"{HEXAGON_SRC}: found no constants, structs or methods shared with dsp/")
    return bad


def variants(code: str, function: str, owner: str) -> set[str]:
    m = re.search(rf"\bfn\s+{function}\b[^{{]*\{{", code)
    if m is None:
        return set()
    depth, end = 1, m.end()
    while depth and end < len(code):
        depth += {"{": 1, "}": -1}.get(code[end], 0)
        end += 1
    return set(re.findall(rf"\b{owner}::(\w+)", code[m.end() : end]))


def check_engine_rules(repo: Source) -> list[str]:
    bad: list[str] = []
    for path in under(repo, "crates/", (".rs",)):
        text = repo.read(path) or ""
        if "MADV_PAGEOUT" in text and "MADV_PAGEOUT" in code_of(repo, path):
            bad.append(f"{path}: MADV_PAGEOUT thrashes zRAM (quantized weights do not compress); use MADV_DONTNEED")
    for path in (f"{HEXAGON_SRC}{n}.rs" for n in ("dspark_dsp", "dflash_dsp", "mtp_gemma4_dsp", "mtp_qwen35_dsp")):
        code = code_of(repo, path)
        owners = 0
        for m in RUST_STRUCT.finditer(code):
            fields = split_top(m[2])
            maps = [i for i, f in enumerate(fields) if re.search(r":\s*(?:Option<)?RpcmemMapping\b", f)]
            model = [i for i, f in enumerate(fields) if re.search(r"\bmodel\s*:\s*Arc<", f)]
            if maps and model:
                owners += 1
                if min(model) < max(maps):
                    bad.append(f"{path}: {m[1]} must declare its RpcmemMapping fields before `model`: they unmap on drop")
        if not owners:
            bad.append(f"{path}: found no drafter that owns RpcmemMapping fields and a model")
    model = variants(code_of(repo, f"{ABI_SRC}model.rs"), "supports_vision", "ModelInner")
    session = variants(code_of(repo, f"{ABI_SRC}session_inner.rs"), "supports_prefill_spans", "SessionInner")
    if not model or model - session:
        bad.append(f"{ABI_SRC}model.rs: supports_vision allows {sorted(model - session)}, supports_prefill_spans does not")
    return bad


DUAL_SKELETONS = ("libaegon_dsp_skel.so", "libaegon_dsp_skel_v68.so")
DSP_PACKAGING_FILES = (
    "scripts/build-android.sh",
    "scripts/build-aar.sh",
    "scripts/build-apk.sh",
    "scripts/verify-apk.sh",
    "scripts/verify-aar/verify.py",
    "scripts/package-release.sh",
    "scripts/package-release/validate.py",
    "scripts/consumer-smoke.sh",
    "android/aegon-sdk/aegon-android/build.gradle.kts",
    f"{SDK_KOTLIN}DspAssetExtractor.kt",
    f"{APP_KOTLIN}engine/DspAssets.kt",
    f"{EXPO_KOTLIN}DspAssets.kt",
    "bindings/expo-aegon/scripts/sync-libs.sh",
    "bindings/expo-aegon/android/gradle/aegon-native.gradle",
)


def check_dsp_packaging(repo: Source) -> list[str]:
    bad: list[str] = []
    for path in DSP_PACKAGING_FILES:
        text = repo.read(path)
        if text is None:
            bad.append(f"{path}: missing")
            continue
        code = code_of(repo, path)
        for skel in DUAL_SKELETONS:
            if skel not in code:
                bad.append(f"{path}: missing dual-skeleton reference {skel}")
    build_script = "scripts/build-android.sh"
    build_code = code_of(repo, build_script)
    v68_block = re.search(
        r"-mcpu=hexagonv68.*?-o\s+\"\$\{OUT_DIR\}/dsp/libaegon_dsp_skel_v68\.so\"",
        build_code,
        re.S,
    )
    if v68_block is None:
        bad.append(f"{build_script}: missing Hexagon v68 skeleton build command")
    else:
        cmd = v68_block[0]
        if "-mhvx=v68" not in cmd:
            bad.append(f"{build_script}: Hexagon v68 build command missing -mhvx=v68")
        if "-Wl,-soname,libaegon_dsp_skel_v68.so" not in cmd:
            bad.append(f"{build_script}: Hexagon v68 build command missing -Wl,-soname,libaegon_dsp_skel_v68.so")
        if "-mhmx" in cmd:
            bad.append(f"{build_script}: Hexagon v68 build command must not pass -mhmx")
    return bad
