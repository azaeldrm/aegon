from __future__ import annotations

import json
import re
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent.parent
USAGE = "Validates models.json and writes the Kotlin, TypeScript and Dart model catalogs from it."

CATALOG = "models.json"
PUBLISH_SCRIPT = "scripts/publish-hf.py"
PUBLISH_SPECS = "scripts/publish_hf/specs.py"
PUBLISH_VALIDATE = "scripts/publish_hf/validate.py"
PUBLISH_FILES = (PUBLISH_VALIDATE, PUBLISH_SPECS)
SDK_KOTLIN = "android/aegon-sdk/aegon-android/src/main/java/dev/aegoninfer/aegon/AegonCatalog.kt"
EXPO_TS = "bindings/expo-aegon/src/catalog.ts"
FLUTTER_DART = "bindings/flutter/aegon_flutter/lib/src/catalog.dart"
BENCH_KOTLIN = "apps/aegon-bench/app/src/main/java/dev/aegon/chat/models/CatalogData.kt"

Reader = Callable[[str], str | None]

SHA256 = re.compile(r"[0-9a-f]{64}")
MODEL_ID = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
PLAIN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
REPO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
FORBIDDEN_NAME_TOKEN = re.compile(r"-(?:it|q4|fitq)(?=-|\.)", re.I)
HF_HOST = "huggingface.co"
MAX_SAFE_INTEGER = 2**53 - 1
MAX_INT32 = 2**31 - 1

FAMILIES = ("gemma4", "qwen35", "qwen4", "lfm3", "minicpm5", "granite4", "dory2")
QUANTS = ("q4", "fitq")
TIERS = ("XS", "S", "M", "L")
DRAFTER_KINDS = ("gemma_assistant", "qwen_mtp", "lfm3_dspark", "dflash")
DORY2_ARCH_ID = 5
ARCH_IDS = (1, 2, 3, 4, DORY2_ARCH_ID)

STRING_FIELDS = ("id", "name", "family", "repo", "fileName", "url", "sha256", "quant", "tier")
INTEGER_FIELDS = ("sizeBytes", "archId", "minRamGb", "defaultMaxCtx")
BOOLEAN_FIELDS = ("hasVision", "isMoE", "vulkanOnly", "supportsLoops", "published")
MODEL_FIELDS = {*STRING_FIELDS, *INTEGER_FIELDS, *BOOLEAN_FIELDS}
DRAFTER_FIELDS = {"kind", "dirName", "files"}
FILE_FIELDS = {"name", "url", "sizeBytes", "sha256"}


class CatalogError(ValueError):
    pass


def require(condition: bool, where: str, message: str) -> None:
    if not condition:
        raise CatalogError(f"{where}: {message}")


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    require(not repeated, CATALOG, f"repeated key {', '.join(repeated)}")
    return dict(pairs)


def check_fields(value: Any, where: str, required: set[str], optional: frozenset[str] = frozenset()) -> None:
    require(isinstance(value, dict), where, "must be an object")
    missing = sorted(required - value.keys())
    unknown = sorted(value.keys() - required - optional)
    require(not missing, where, f"missing {', '.join(missing)}")
    require(not unknown, where, f"unknown {', '.join(unknown)}")


def check_string(value: Any, where: str) -> None:
    require(isinstance(value, str) and bool(value) and value.isprintable(), where, "must be a non-empty string")
    require(value == value.strip(), where, "must not start or end with a space")


def check_integer(value: Any, where: str, limit: int) -> None:
    require(type(value) is int and 0 < value <= limit, where, "must be a positive integer in range")


def check_choice(value: Any, where: str, allowed: tuple[Any, ...]) -> None:
    require(type(value) is type(allowed[0]) and value in allowed, where, f"must be one of {allowed}")


def check_url(url: Any, where: str, expected_path: str) -> None:
    check_string(url, where)
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as e:
        raise CatalogError(f"{where}: not a valid URL ({e})") from None
    require(parts.scheme == "https", where, "must use https")
    require(parts.username is None and parts.password is None, where, "must not hold credentials")
    require(port is None and not parts.netloc.endswith(":"), where, "must not name a port")
    require(url == f"https://{HF_HOST}/{expected_path}", where, f"must be https://{HF_HOST}/{expected_path}")


def check_file(item: dict[str, Any], where: str, expected_path: str) -> None:
    check_integer(item["sizeBytes"], f"{where}.sizeBytes", MAX_SAFE_INTEGER)
    sha256 = item["sha256"]
    require(
        isinstance(sha256, str) and SHA256.fullmatch(sha256) is not None,
        f"{where}.sha256",
        "must be 64 lowercase hex characters",
    )
    check_url(item["url"], f"{where}.url", expected_path)


def check_drafter(drafter: Any, where: str, repo: str) -> None:
    check_fields(drafter, where, DRAFTER_FIELDS)
    check_choice(drafter["kind"], f"{where}.kind", DRAFTER_KINDS)
    folder = drafter["dirName"]
    check_string(folder, f"{where}.dirName")
    require(PLAIN_NAME.fullmatch(folder) is not None, f"{where}.dirName", "must be a plain folder name")
    files = drafter["files"]
    require(isinstance(files, list) and len(files) == 2, f"{where}.files", "must list the config and the weights")
    for i, item in enumerate(files):
        path = f"{where}.files[{i}]"
        check_fields(item, path, FILE_FIELDS)
        check_string(item["name"], f"{path}.name")
        require(PLAIN_NAME.fullmatch(item["name"]) is not None, f"{path}.name", "must be a plain file name")
        check_file(item, path, f"{repo}/resolve/main/{folder}/{item['name']}")
    require(files[0]["name"] == "config.json", f"{where}.files[0].name", "must be config.json")
    require(files[1]["name"].endswith(".safetensors"), f"{where}.files[1].name", "must be a .safetensors file")


def check_former_file_names(value: Any, where: str, current_file: str) -> None:
    require(isinstance(value, list) and bool(value), where, "must be a non-empty list")
    seen: set[str] = set()
    for i, name in enumerate(value):
        path = f"{where}[{i}]"
        check_string(name, path)
        require(
            PLAIN_NAME.fullmatch(name) is not None and name.endswith(".aegon"),
            path,
            "must be a plain .aegon file name",
        )
        lowered = name.lower()
        require(lowered != current_file.lower(), path, "must differ from fileName")
        require(lowered not in seen, path, f"repeated formerFileName {name}")
        seen.add(lowered)


def check_model(model: Any, where: str) -> None:
    check_fields(model, where, MODEL_FIELDS, frozenset({"drafter", "formerFileNames"}))
    for field in STRING_FIELDS:
        check_string(model[field], f"{where}.{field}")
    for field in INTEGER_FIELDS:
        limit = MAX_SAFE_INTEGER if field == "sizeBytes" else MAX_INT32
        check_integer(model[field], f"{where}.{field}", limit)
    for field in BOOLEAN_FIELDS:
        require(type(model[field]) is bool, f"{where}.{field}", "must be true or false")
    require(MODEL_ID.fullmatch(model["id"]) is not None, f"{where}.id", "must be lowercase words joined by . or -")
    check_choice(model["family"], f"{where}.family", FAMILIES)
    check_choice(model["quant"], f"{where}.quant", QUANTS)
    check_choice(model["tier"], f"{where}.tier", TIERS)
    check_choice(model["archId"], f"{where}.archId", ARCH_IDS)
    tier = model["tier"]
    require(REPO_NAME.fullmatch(model["repo"]) is not None, f"{where}.repo", "must be <org>/<name>")
    require(
        model["repo"].endswith(f"-{tier}-aegon"),
        f"{where}.repo",
        "must end in -<tier>-aegon",
    )
    require(
        FORBIDDEN_NAME_TOKEN.search(model["repo"]) is None,
        f"{where}.repo",
        "must not contain -it-, -q4-, or -fitq-",
    )
    file_name = model["fileName"]
    require(
        PLAIN_NAME.fullmatch(file_name) is not None and file_name.endswith(f"-{tier}.aegon"),
        f"{where}.fileName",
        "must be a plain name ending in -<tier>.aegon",
    )
    require(
        FORBIDDEN_NAME_TOKEN.search(file_name) is None,
        f"{where}.fileName",
        "must not contain -it-, -q4-, or -fitq-",
    )
    require(
        model["supportsLoops"] == (model["archId"] == DORY2_ARCH_ID),
        f"{where}.supportsLoops",
        f"must be true exactly for archId {DORY2_ARCH_ID}",
    )
    check_file(model, where, f"{model['repo']}/resolve/main/{file_name}")
    if "drafter" in model:
        check_drafter(model["drafter"], f"{where}.drafter", model["repo"])
    if "formerFileNames" in model:
        check_former_file_names(model["formerFileNames"], f"{where}.formerFileNames", file_name)


def parse_catalog(text: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(text, object_pairs_hook=unique_keys)
    except json.JSONDecodeError as e:
        raise CatalogError(f"{CATALOG}: not valid JSON ({e})") from None
    check_fields(data, CATALOG, {"models"})
    models = data["models"]
    require(isinstance(models, list) and bool(models), "models", "must be a non-empty list")
    for i, model in enumerate(models):
        check_model(model, f"models[{i}]")
    names = {
        "id": [m["id"] for m in models],
        "constant name": [constant_name(m["id"]) for m in models],
        "repo": [m["repo"] for m in models],
        "fileName": [m["fileName"].lower() for m in models],
        "sha256": [m["sha256"] for m in models],
    }
    for what, values in names.items():
        repeated = sorted({v for v in values if values.count(v) > 1})
        require(not repeated, "models", f"repeated {what} {', '.join(repeated)}")
    active_files = set(names["fileName"])
    former_seen: set[str] = set()
    for i, model in enumerate(models):
        for fname in model.get("formerFileNames", ()):
            lowered = fname.lower()
            require(lowered not in active_files, f"models[{i}].formerFileNames", f"collides with active fileName {fname}")
            require(lowered not in former_seen, f"models[{i}].formerFileNames", f"repeated formerFileName {fname}")
            former_seen.add(lowered)
    require(any(is_recommendable(m) and not m["vulkanOnly"] for m in models), "models", "nothing to recommend")
    return models


def is_recommendable(model: dict[str, Any]) -> bool:
    return model["published"] and not model["isMoE"]


def load_publish_package(read: Reader) -> types.ModuleType:
    pkg_name = "_aegon_publish_hf_overlay"
    specs_name = f"{pkg_name}.specs"
    validate_name = f"{pkg_name}.validate"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = []
    specs_mod = types.ModuleType(specs_name)
    specs_mod.__package__ = pkg_name
    specs_mod.__file__ = str(ROOT / PUBLISH_SPECS)
    validate_mod = types.ModuleType(validate_name)
    validate_mod.__package__ = pkg_name
    validate_mod.__file__ = str(ROOT / PUBLISH_VALIDATE)
    saved = {name: sys.modules.get(name) for name in (pkg_name, specs_name, validate_name)}
    sys.modules[pkg_name] = pkg
    sys.modules[specs_name] = specs_mod
    sys.modules[validate_name] = validate_mod
    try:
        specs_src = read(PUBLISH_SPECS)
        validate_src = read(PUBLISH_VALIDATE)
        assert specs_src is not None and validate_src is not None
        exec(compile(specs_src, PUBLISH_SPECS, "exec"), specs_mod.__dict__)
        exec(compile(validate_src, PUBLISH_VALIDATE, "exec"), validate_mod.__dict__)
        pkg.MODEL_REGISTRY = specs_mod.MODEL_REGISTRY
        pkg.DEFAULT_ORG = specs_mod.DEFAULT_ORG
        pkg.ARCH_IDS = validate_mod.ARCH_IDS
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return pkg


def publish_mismatches(models: list[dict[str, Any]], publish: types.ModuleType) -> list[str]:
    entries = {entry.id: entry for entry in publish.MODEL_REGISTRY}
    catalog = {model["id"]: model for model in models}
    bad = [f"{CATALOG}: {name} is not in {PUBLISH_SCRIPT}" for name in sorted(catalog.keys() - entries.keys())]
    bad += [f"{CATALOG}: missing {name} from {PUBLISH_SCRIPT}" for name in sorted(entries.keys() - catalog.keys())]
    if set(publish.ARCH_IDS) != set(ARCH_IDS):
        bad.append(f"{PUBLISH_SCRIPT}: ARCH_IDS differs from scripts/gen_catalog.py")
    for name in sorted(catalog.keys() & entries.keys()):
        model, entry = catalog[name], entries[name]
        drafter = model.get("drafter")
        listed = drafter and (drafter["kind"], *(f"{drafter['dirName']}/{f['name']}" for f in drafter["files"]))
        source = entry.drafter
        pairs = {
            "name": (model["name"], entry.display_name),
            "tier": (model["tier"], entry.tier),
            "minRamGb": (model["minRamGb"], entry.min_ram_gb),
            "repo": (model["repo"], f"{publish.DEFAULT_ORG}/{entry.repo_name}"),
            "files": ({model["quant"]: model["fileName"]}, entry.files),
            "archId": (model["archId"], entry.expected_arch_id),
            "hasVision": (model["hasVision"], entry.vision is not None),
            "isMoE": (model["isMoE"], "moe" in entry.extra_tags),
            "vulkanOnly": (model["vulkanOnly"], entry.backends == ("vulkan",)),
            "drafter": (listed, source and (source.kind, source.config_relpath, source.weights_relpath)),
            "formerFileNames": (tuple(model.get("formerFileNames", ())), entry.former_file_names),
        }
        bad += [
            f"{CATALOG}: {name} {field} is {ours!r}, {PUBLISH_SCRIPT} has {theirs!r}"
            for field, (ours, theirs) in pairs.items()
            if ours != theirs
        ]
    return bad


def constant_name(model_id: str) -> str:
    return re.sub(r"[^A-Z0-9]", "_", model_id.upper())


MODEL_ORDER = (
    "id", "name", "family", "repo", "fileName", "url", "sizeBytes", "sha256", "quant", "archId", "minRamGb",
    "defaultMaxCtx", "hasVision", "isMoE", "vulkanOnly", "supportsLoops", "tier", "published",
)
FILE_ORDER = ("name", "url", "sizeBytes", "sha256")


def load_models(read: Reader) -> tuple[list[dict[str, Any]], list[str]]:
    text = read(CATALOG)
    publish_texts = {path: read(path) for path in PUBLISH_FILES}
    missing = [f"{CATALOG}: missing"] if text is None else []
    missing += [f"{path}: missing" for path, found in publish_texts.items() if found is None]
    if missing:
        return [], missing
    try:
        models = parse_catalog(text)
    except CatalogError as e:
        message = str(e)
        return [], [message if message.startswith(CATALOG) else f"{CATALOG}: {message}"]
    return models, publish_mismatches(models, load_publish_package(read))
