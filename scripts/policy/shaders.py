from __future__ import annotations

import re
from pathlib import Path

from policy.repo import (
    RUST_STRUCT,
    SHADER_BUILDS,
    SHADER_DIR,
    VULKAN_SRC,
    Repo,
    Source,
    code_of,
    line_of,
    split_top,
    strip_comments,
    under,
)

SHADER_NAME = re.compile(r'"((?:vk|probe)_\w+)"')
DP4A_LOOP = re.compile(r"\[([^\[\]]*)\]\s*\{\s*let dp4a_src\b")
DP4A_FUNCTION = re.compile(r"\bint\s+aegon_sdot4_acc\s*\(\s*uint\s+\w+\s*,\s*uint\s+\w+\s*,\s*int\s+\w+\s*\)\s*\{")


def check_shaders(repo: Repo) -> list[str]:
    bad: list[str] = []
    registered: set[str] = set()
    patched: set[str] = set()
    for path in SHADER_BUILDS:
        text = repo.read(path)
        if text is None:
            bad.append(f"{path}: missing")
            continue
        code = strip_comments(path, text)
        registered.update(SHADER_NAME.findall(code))
        for block in DP4A_LOOP.findall(code):
            patched.update(SHADER_NAME.findall(block))
    if not patched:
        bad.append(f"{SHADER_BUILDS[0]}: found no DP4A shader list (did its layout change?)")

    seen: dict[str, str] = {}
    for path in repo.files():
        if not path.endswith(".comp"):
            continue
        name = Path(path).stem
        if Path(path).parent != Path(SHADER_DIR):
            bad.append(f"{path}: shaders belong in {SHADER_DIR}")
        if name in seen:
            bad.append(f"{path}: same shader name as {seen[name]} (both compile to {name}.spv)")
        seen[name] = path
        if name not in registered:
            bad.append(f"{path}: not registered in {' or '.join(SHADER_BUILDS)}")
        has_function = bool(DP4A_FUNCTION.search(strip_comments(path, repo.read(path) or "")))
        if (name in patched or "dp4a" in name) and not has_function:
            bad.append(f"{path}: DP4A shader without `int aegon_sdot4_acc(uint, uint, int)`")
        if (has_function or "dp4a" in name) and name not in patched:
            bad.append(f"{path}: DP4A shader missing from the DP4A list, so build.rs would not patch it")
    bad += [f"build.rs registers {n}, but there is no {n}.comp" for n in sorted(registered - seen.keys())]
    return bad


MAX_BINDINGS = 8
MAX_PUSH_BYTES = 128
MAX_WORKGROUP = 1024
NO_SUBGROUPS = re.compile(
    r"vk_(?:attn_q8|attn_q8_combine|deltanet_verify|dspark_\w+|moe_group|moe_topk|mtp_\w+|quant_act_verify)"
)
SAME_INTERFACE = (("vk_vis_attn_f16", "vk_vis_attn_f32"), ("vk_vis_gemm_f16", "vk_vis_gemm_f32"))
SAME_SOFTCAP = ("vk_softcap", "vk_argmax_s1")
PUSH_BLOCK = re.compile(r"layout\s*\(\s*push_constant\s*\)\s*uniform\s+\w+\s*\{([^}]*)\}")
PUSH_FIELD = re.compile(r"\b(?:uint|int|float)\s+(\w+(?:\s*,\s*\w+)*)\s*;")
PIPELINE = re.compile(
    r"\b(?:make_pipe\w*|create_compute_pipeline\w*)\(\s*SPV_(\w+)\s*,\s*(\d+)\s*,\s*"
    r"(?:(\d+)|(?:std::mem::)?size_of::<(?:\w+::)*(\w+)>\(\)(?:\s+as\s+u32)?)\s*[,)]"
)


def check_shader_abi(repo: Source) -> list[str]:
    bad: list[str] = []
    shaders: dict[str, tuple[int, int]] = {}
    sources: dict[str, str] = {}
    for path in repo.files():
        if not path.endswith(".comp"):
            continue
        code = code_of(repo, path)
        block = PUSH_BLOCK.search(code)
        push = 0
        if block:
            push = 4 * sum(len(names.split(",")) for names in PUSH_FIELD.findall(block[1]))
            if PUSH_FIELD.sub("", block[1]).strip():
                bad.append(f"{path}: push constants must be uint, int or float scalars")
        if push > MAX_PUSH_BYTES:
            bad.append(f"{path}: {push} bytes of push constants (Vulkan 1.1 guarantees {MAX_PUSH_BYTES})")
        bindings = {int(n) for n in re.findall(r"\bbinding\s*=\s*(\d+)", code)}
        if bindings and (bindings != set(range(len(bindings))) or len(bindings) > MAX_BINDINGS):
            bad.append(f"{path}: bindings {sorted(bindings)} must be 0..n with n <= {MAX_BINDINGS}")
        size = 1
        for value in re.findall(r"\blocal_size_[xyz]\s*=\s*(\d+)", code):
            size *= int(value)
        if size > MAX_WORKGROUP:
            bad.append(f"{path}: workgroup of {size} invocations (max {MAX_WORKGROUP})")
        name = path.rsplit("/", 1)[-1].removesuffix(".comp")
        shaders[name] = (len(bindings), push)
        sources[name] = " ".join(code.split())
        if NO_SUBGROUPS.fullmatch(name) and re.search(r"subgroup", code):
            bad.append(f"{path}: subgroup operations give wrong results here on Adreno; use shared memory")

    for a, b in SAME_INTERFACE:
        pushes = [m[1] if (m := PUSH_BLOCK.search(sources.get(n, ""))) else None for n in (a, b)]
        if pushes[0] is None or pushes[0] != pushes[1] or shaders[a] != shaders[b]:
            bad.append(f"shaders/{a}.comp: push constants and bindings must equal {b}.comp")
    formulas = [re.findall(r"=\s*(tanh\([^;]*);", sources.get(name, "")) for name in SAME_SOFTCAP]
    if not formulas[0] or formulas[0] != formulas[1]:
        bad.append("shaders/vk_softcap.comp: the softcap formula must equal vk_argmax_s1.comp")

    rust = {p: code_of(repo, p) for p in under(repo, VULKAN_SRC, (".rs",))}
    structs: dict[str, int] = {}
    for code in rust.values():
        for m in RUST_STRUCT.finditer(code):
            kinds = [f.rsplit(":", 1)[-1].strip() for f in split_top(m[2])]
            if m[1].endswith("Push") and all(k in ("u32", "i32", "f32") for k in kinds):
                structs[m[1]] = 4 * len(kinds)
    compared = 0
    for path, code in rust.items():
        for m in PIPELINE.finditer(code):
            shader = f"vk_{m[1].lower()}"
            push = int(m[3]) if m[3] else structs.get(m[4])
            if shader not in shaders or push is None:
                continue
            compared += 1
            if (int(m[2]), push) != shaders[shader]:
                where = f"{path}:{line_of(code, m.start())}"
                bad.append(
                    f"{where}: {shader} is created with {m[2]} bindings and {push} push bytes, "
                    f"the shader has {shaders[shader][0]} and {shaders[shader][1]}"
                )
    if not compared:
        bad.append(f"{VULKAN_SRC}: found no pipelines to compare with shaders/")
    return bad
