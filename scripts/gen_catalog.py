#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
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
HF_HOST = "huggingface.co"
MAX_SAFE_INTEGER = 2**53 - 1
MAX_INT32 = 2**31 - 1

FAMILIES = ("gemma4", "qwen35", "qwen4", "lfm3", "minicpm5", "granite4", "dory2")
QUANTS = ("q4", "q2_m")
TIERS = ("S", "M", "L")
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


def check_model(model: Any, where: str) -> None:
    check_fields(model, where, MODEL_FIELDS, frozenset({"drafter"}))
    for field in STRING_FIELDS:
        check_string(model[field], f"{where}.{field}")
    for field in INTEGER_FIELDS:
        limit = MAX_SAFE_INTEGER if field == "sizeBytes" else MAX_INT32
        check_integer(model[field], f"{where}.{field}", limit)
    for field in BOOLEAN_FIELDS:
        require(type(model[field]) is bool, f"{where}.{field}", "must be true or false")
    require(MODEL_ID.fullmatch(model["id"]) is not None, f"{where}.id", "must be lowercase words joined by . or -")
    require(REPO_NAME.fullmatch(model["repo"]) is not None, f"{where}.repo", "must be <org>/<name>")
    file_name = model["fileName"]
    require(
        PLAIN_NAME.fullmatch(file_name) is not None and file_name.endswith(f"-{model['quant']}.aegon"),
        f"{where}.fileName",
        "must be a plain name ending in -<quant>.aegon",
    )
    check_choice(model["family"], f"{where}.family", FAMILIES)
    check_choice(model["quant"], f"{where}.quant", QUANTS)
    check_choice(model["tier"], f"{where}.tier", TIERS)
    check_choice(model["archId"], f"{where}.archId", ARCH_IDS)
    require(
        model["supportsLoops"] == (model["archId"] == DORY2_ARCH_ID),
        f"{where}.supportsLoops",
        f"must be true exactly for archId {DORY2_ARCH_ID}",
    )
    check_file(model, where, f"{model['repo']}/resolve/main/{file_name}")
    if "drafter" in model:
        check_drafter(model["drafter"], f"{where}.drafter", model["repo"])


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
            "repo": (model["repo"], f"{publish.DEFAULT_ORG}/{entry.repo_name}"),
            "files": ({model["quant"]: model["fileName"]}, entry.files),
            "archId": (model["archId"], entry.expected_arch_id),
            "hasVision": (model["hasVision"], entry.vision is not None),
            "isMoE": (model["isMoE"], "moe" in entry.extra_tags),
            "vulkanOnly": (model["vulkanOnly"], entry.backends == ("vulkan",)),
            "drafter": (listed, source and (source.kind, source.config_relpath, source.weights_relpath)),
        }
        bad += [
            f"{CATALOG}: {name} {field} is {ours!r}, {PUBLISH_SCRIPT} has {theirs!r}"
            for field, (ours, theirs) in pairs.items()
            if ours != theirs
        ]
    return bad


def constant_name(model_id: str) -> str:
    return re.sub(r"[^A-Z0-9]", "_", model_id.upper())


def kotlin_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return json.dumps(value).replace("$", "\\$")


def typescript_literal(value: Any) -> str:
    if isinstance(value, str):
        return "'" + json.dumps(value)[1:-1].replace('\\"', '"').replace("'", "\\'") + "'"
    return kotlin_literal(value)


def dart_literal(value: Any) -> str:
    if isinstance(value, str):
        escaped = json.dumps(value)[1:-1].replace('\\"', '"').replace("'", "\\'").replace("$", "\\$")
        return f"'{escaped}'"
    return kotlin_literal(value)


SDK_HEAD = """package dev.aegoninfer.aegon

/** One downloadable file of a speculative drafter. */
public data class AegonDrafterFile(
    /** File name inside [AegonDrafterSpec.dirName]. */
    public val name: String,
    /** Direct HTTPS download link. */
    public val url: String,
    /** Exact file size in bytes. */
    public val sizeBytes: Long,
    /** Lowercase hex SHA-256 of the file. */
    public val sha256: String,
)

/** Companion drafter that speeds up decoding of one model. */
public data class AegonDrafterSpec(
    /** Drafter type: `gemma_assistant`, `qwen_mtp`, `dflash`, or `lfm3_dspark` (Vulkan only). */
    public val kind: String,
    /** Folder holding [files] in the model repository. On the device, use one folder per model. */
    public val dirName: String,
    /** Files that must sit together in the folder passed to [AegonSession.setDraftModel]. */
    public val files: List<AegonDrafterFile>,
)

/** Download details and capabilities of one `.aegon` model. */
public data class AegonModelSpec(
    /** Stable catalog identifier. */
    public val id: String,
    /** Human-readable model name. */
    public val name: String,
    /** Chat template family, such as `gemma4` or `qwen35`. */
    public val family: String,
    /** Hugging Face repository as `org/name`. */
    public val repo: String,
    /** Name of the `.aegon` file. */
    public val fileName: String,
    /** Direct HTTPS download link of the `.aegon` file. */
    public val url: String,
    /** Exact size of the `.aegon` file in bytes. */
    public val sizeBytes: Long,
    /** Lowercase hex SHA-256 of the `.aegon` file. */
    public val sha256: String,
    /** Quantization profile: `q4` or `q2_m`. */
    public val quant: String,
    /** Architecture number stored in the `.aegon` header. */
    public val archId: Int,
    /** Smallest advertised phone RAM, in GB, the model is meant for. */
    public val minRamGb: Int,
    /** Suggested context size in tokens. */
    public val defaultMaxCtx: Int,
    /** Whether the model accepts images. */
    public val hasVision: Boolean,
    /** Whether the model is a mixture of experts streamed from storage. */
    public val isMoE: Boolean,
    /** Whether the model is too large for the Hexagon NPU and needs [Backend.VULKAN]. */
    public val vulkanOnly: Boolean,
    /** Whether the model supports a configurable loop count. */
    public val supportsLoops: Boolean,
    /** Phone class the model runs comfortably on: `S` (up to 8 GB of RAM), `M` (12 GB) or `L` (16 GB or more). */
    public val tier: String,
    /** Whether the files can be downloaded publicly. */
    public val published: Boolean,
    /** Companion drafter, or `null` if the model has none. */
    public val drafter: AegonDrafterSpec? = null,
)

/** Catalog of `.aegon` models with verified download details. */
public object AegonCatalog {
    private const val REPORTED_BYTES_PER_GB = 850_000_000L

    /** Every catalog model, including those that are not public yet. */
    @JvmStatic
    public val models: List<AegonModelSpec> = listOf(
"""

SDK_TAIL = """    )

    /** Models that anyone can download. */
    @JvmStatic
    public val publishedModels: List<AegonModelSpec> = models.filter { it.published }

    /** Returns the catalog model with this [id], or `null` if there is none. */
    @JvmStatic
    public fun find(id: String): AegonModelSpec? = models.firstOrNull { it.id == id }

    /**
     * Returns the strongest published model that comfortably fits the phone, or the smallest if none does.
     * @param totalRamBytes Total RAM reported by `ActivityManager.MemoryInfo.totalMem`.
     * @param hasHexagon Whether the Hexagon NPU will be used; skips models that only run on Vulkan.
     */
    @JvmStatic
    @JvmOverloads
    public fun recommendedModel(totalRamBytes: Long, hasHexagon: Boolean = true): AegonModelSpec {
        val phoneRamGb = totalRamBytes / REPORTED_BYTES_PER_GB
        val candidates = publishedModels.filter { !it.isMoE && !(hasHexagon && it.vulkanOnly) }
        return candidates
            .filter { phoneRamGb >= maxOf(it.minRamGb, tierRamGb(it.tier)) }
            .maxWithOrNull(compareBy({ tierRamGb(it.tier) }, { it.hasVision }, { it.sizeBytes }))
            ?: candidates.minBy { it.sizeBytes }
    }

    private fun tierRamGb(tier: String): Int = when (tier) {
        "L" -> 16
        "M" -> 12
        else -> 0
    }
}
"""

EXPO_HEAD = """/** One downloadable file of a speculative drafter. */
export interface AegonDrafterFile {
  /** File name inside `AegonDrafterSpec.dirName`. */
  readonly name: string;
  /** Direct HTTPS download link. */
  readonly url: string;
  /** Exact file size in bytes. */
  readonly sizeBytes: number;
  /** Lowercase hex SHA-256 of the file. */
  readonly sha256: string;
}

/** Companion drafter that speeds up decoding of one model. */
export interface AegonDrafterSpec {
  /** Drafter type; `lfm3_dspark` runs on Vulkan only. */
  readonly kind: 'gemma_assistant' | 'qwen_mtp' | 'lfm3_dspark' | 'dflash';
  /** Folder holding `files` in the model repository. On the device, use one folder per model. */
  readonly dirName: string;
  /** Files that must sit together in the folder passed to `setDraftModel`. */
  readonly files: readonly AegonDrafterFile[];
}

/** Download details and capabilities of one `.aegon` model. */
export interface AegonModelSpec {
  /** Stable catalog identifier. */
  readonly id: string;
  /** Human-readable model name. */
  readonly name: string;
  /** Chat template family, usable as `FormatChatOptions.template`. */
  readonly family: Exclude<ChatTemplateFamily, 'auto' | 'chatml'>;
  /** Hugging Face repository as `org/name`. */
  readonly repo: string;
  /** Name of the `.aegon` file. */
  readonly fileName: string;
  /** Direct HTTPS download link of the `.aegon` file. */
  readonly url: string;
  /** Exact size of the `.aegon` file in bytes. */
  readonly sizeBytes: number;
  /** Lowercase hex SHA-256 of the `.aegon` file. */
  readonly sha256: string;
  /** Quantization profile. */
  readonly quant: 'q4' | 'q2_m';
  /** Architecture number stored in the `.aegon` header. */
  readonly archId: number;
  /** Smallest advertised phone RAM, in GB, the model is meant for. */
  readonly minRamGb: number;
  /** Suggested context size in tokens. */
  readonly defaultMaxCtx: number;
  /** Whether the model accepts images. */
  readonly hasVision: boolean;
  /** Whether the model is a mixture of experts streamed from storage. */
  readonly isMoE: boolean;
  /** Whether the model is too large for the Hexagon NPU and needs the `vulkan` backend. */
  readonly vulkanOnly: boolean;
  /** Whether the model supports a configurable loop count. */
  readonly supportsLoops: boolean;
  /** Phone class the model runs comfortably on: `S` (up to 8 GB of RAM), `M` (12 GB) or `L` (16 GB or more). */
  readonly tier: 'S' | 'M' | 'L';
  /** Whether the files can be downloaded publicly. */
  readonly published: boolean;
  /** Companion drafter, or `null` if the model has none. */
  readonly drafter: AegonDrafterSpec | null;
}

const REPORTED_BYTES_PER_GB = 850_000_000;
const TIER_RAM_GB = { S: 0, M: 12, L: 16 } as const;

/** Every catalog model, including those that are not public yet. */
export const AEGON_MODELS: readonly AegonModelSpec[] = [
"""

EXPO_IMPORT = "import type { ChatTemplateFamily } from './chatTemplate';\n\n"

EXPO_TAIL = """];

/** Models that anyone can download. */
export const PUBLISHED_MODELS: readonly AegonModelSpec[] = AEGON_MODELS.filter(
  (model) => model.published
);

/** Return the catalog model with this `id`, or `undefined` if there is none. */
export function findModel(id: string): AegonModelSpec | undefined {
  return AEGON_MODELS.find((model) => model.id === id);
}

function compareStrength(a: AegonModelSpec, b: AegonModelSpec): number {
  return (
    TIER_RAM_GB[a.tier] - TIER_RAM_GB[b.tier] ||
    Number(a.hasVision) - Number(b.hasVision) ||
    a.sizeBytes - b.sizeBytes
  );
}

/**
 * Return the strongest published model that comfortably fits the phone, or the smallest if none does.
 * `totalRamBytes` is the total RAM reported by the system. Leave `hasHexagon` true when the
 * Hexagon NPU will be used: it skips models that only run on Vulkan.
 */
export function recommendedModel(
  totalRamBytes: number,
  hasHexagon = true
): AegonModelSpec {
  const phoneRamGb = Math.floor(totalRamBytes / REPORTED_BYTES_PER_GB);
  const candidates = PUBLISHED_MODELS.filter(
    (model) => !model.isMoE && !(hasHexagon && model.vulkanOnly)
  );
  const fitting = candidates.filter(
    (model) => phoneRamGb >= Math.max(model.minRamGb, TIER_RAM_GB[model.tier])
  );
  if (fitting.length === 0) {
    return candidates.reduce((a, b) => (b.sizeBytes < a.sizeBytes ? b : a));
  }
  return fitting.reduce((a, b) => (compareStrength(b, a) > 0 ? b : a));
}
"""

BENCH_HEAD = """package dev.aegon.chat.models

data class CatalogFile(
  val name: String,
  val url: String,
  val sizeBytes: Long,
  val sha256: String,
)

data class CatalogDrafter(
  val dirName: String,
  val config: CatalogFile,
  val weights: CatalogFile,
)

data class CatalogModel(
  val name: String,
  val repo: String,
  val quant: String,
  val file: CatalogFile,
  val hasVision: Boolean,
  val vulkanOnly: Boolean,
  val drafter: CatalogDrafter? = null,
)

object CatalogData {
"""

MODEL_ORDER = (
    "id", "name", "family", "repo", "fileName", "url", "sizeBytes", "sha256", "quant", "archId", "minRamGb",
    "defaultMaxCtx", "hasVision", "isMoE", "vulkanOnly", "supportsLoops", "tier", "published",
)
FILE_ORDER = ("name", "url", "sizeBytes", "sha256")


def kotlin_fields(item: dict[str, Any], order: tuple[str, ...], indent: int) -> list[str]:
    pad = " " * indent
    return [f"{pad}{f} = {kotlin_literal(item[f])}{'L' if f == 'sizeBytes' else ''}," for f in order]


def render_sdk(models: list[dict[str, Any]]) -> str:
    lines = []
    for model in models:
        lines += ["        AegonModelSpec(", *kotlin_fields(model, MODEL_ORDER, 12)]
        if "drafter" in model:
            drafter = model["drafter"]
            lines += [
                "            drafter = AegonDrafterSpec(",
                *kotlin_fields(drafter, ("kind", "dirName"), 16),
                "                files = listOf(",
            ]
            for item in drafter["files"]:
                lines += [
                    "                    AegonDrafterFile(",
                    *kotlin_fields(item, FILE_ORDER, 24),
                    "                    ),",
                ]
            lines += ["                ),", "            ),"]
        lines.append("        ),")
    return SDK_HEAD + "\n".join(lines) + "\n" + SDK_TAIL


def typescript_fields(item: dict[str, Any], order: tuple[str, ...], indent: int) -> list[str]:
    return [f"{' ' * indent}{field}: {typescript_literal(item[field])}," for field in order]


def render_expo(models: list[dict[str, Any]]) -> str:
    lines = []
    for model in models:
        lines += ["  {", *typescript_fields(model, MODEL_ORDER, 4)]
        if "drafter" in model:
            drafter = model["drafter"]
            lines += ["    drafter: {", *typescript_fields(drafter, ("kind", "dirName"), 6), "      files: ["]
            for item in drafter["files"]:
                lines += ["        {", *typescript_fields(item, FILE_ORDER, 10), "        },"]
            lines += ["      ],", "    },"]
        else:
            lines.append("    drafter: null,")
        lines.append("  },")
    return EXPO_IMPORT + EXPO_HEAD + "\n".join(lines) + "\n" + EXPO_TAIL


def bench_file(label: str, item: dict[str, Any], indent: int) -> list[str]:
    pad = " " * indent
    return [f"{pad}{label} = CatalogFile(", *kotlin_fields(item, FILE_ORDER, indent + 2), f"{pad}),"]


def render_bench(models: list[dict[str, Any]]) -> str:
    blocks = []
    for model in models:
        if not model["published"]:
            continue
        lines = [
            f"  val {constant_name(model['id'])} = CatalogModel(",
            *kotlin_fields(model, ("name", "repo", "quant"), 4),
            *bench_file("file", {**model, "name": model["fileName"]}, 4),
            *kotlin_fields(model, ("hasVision", "vulkanOnly"), 4),
        ]
        if "drafter" in model:
            config, weights = model["drafter"]["files"]
            lines += [
                "    drafter = CatalogDrafter(",
                *kotlin_fields(model["drafter"], ("dirName",), 6),
                *bench_file("config", config, 6),
                *bench_file("weights", weights, 6),
                "    ),",
            ]
        blocks.append("\n".join([*lines, "  )"]))
    return BENCH_HEAD + "\n\n".join(blocks) + "\n}\n"


FLUTTER_HEAD = """/// One downloadable file of a speculative drafter.
final class AegonDrafterFile {
  /// Creates a drafter file entry.
  const AegonDrafterFile({
    required this.name,
    required this.url,
    required this.sizeBytes,
    required this.sha256,
  });

  /// File name inside [AegonDrafterSpec.dirName].
  final String name;

  /// Direct HTTPS download link.
  final String url;

  /// Exact file size in bytes.
  final int sizeBytes;

  /// Lowercase hex SHA-256 of the file.
  final String sha256;
}

/// Companion drafter that speeds up decoding of one model.
final class AegonDrafterSpec {
  /// Creates a drafter specification.
  const AegonDrafterSpec({
    required this.kind,
    required this.dirName,
    required this.files,
  });

  /// Drafter type: `gemma_assistant`, `qwen_mtp`, `dflash`, or `lfm3_dspark` (Vulkan only).
  final String kind;

  /// Folder holding [files] in the model repository. On the device, use one folder per model.
  final String dirName;

  /// Files that must sit together in the folder passed to `setDraftModel`.
  final List<AegonDrafterFile> files;
}

/// Download details and capabilities of one `.aegon` model.
final class AegonModelSpec {
  /// Creates a model specification.
  const AegonModelSpec({
    required this.id,
    required this.name,
    required this.family,
    required this.repo,
    required this.fileName,
    required this.url,
    required this.sizeBytes,
    required this.sha256,
    required this.quant,
    required this.archId,
    required this.minRamGb,
    required this.defaultMaxCtx,
    required this.hasVision,
    required this.isMoE,
    required this.vulkanOnly,
    required this.supportsLoops,
    required this.tier,
    required this.published,
    this.drafter,
  });

  /// Stable catalog identifier.
  final String id;

  /// Human-readable model name.
  final String name;

  /// Chat template family, such as `gemma4` or `qwen35`.
  final String family;

  /// Hugging Face repository as `org/name`.
  final String repo;

  /// Name of the `.aegon` file.
  final String fileName;

  /// Direct HTTPS download link of the `.aegon` file.
  final String url;

  /// Exact size of the `.aegon` file in bytes.
  final int sizeBytes;

  /// Lowercase hex SHA-256 of the `.aegon` file.
  final String sha256;

  /// Quantization profile: `q4` or `q2_m`.
  final String quant;

  /// Architecture number stored in the `.aegon` header.
  final int archId;

  /// Smallest advertised phone RAM, in GB, the model is meant for.
  final int minRamGb;

  /// Suggested context size in tokens.
  final int defaultMaxCtx;

  /// Whether the model accepts images.
  final bool hasVision;

  /// Whether the model is a mixture of experts streamed from storage.
  final bool isMoE;

  /// Whether the model is too large for the Hexagon NPU and needs the `vulkan` backend.
  final bool vulkanOnly;

  /// Whether the model supports a configurable loop count.
  final bool supportsLoops;

  /// Phone class the model runs comfortably on: `S` (up to 8 GB), `M` (12 GB) or `L` (16 GB+).
  final String tier;

  /// Whether the files can be downloaded publicly.
  final bool published;

  /// Companion drafter, or `null` if the model has none.
  final AegonDrafterSpec? drafter;
}

const int _reportedBytesPerGb = 850000000;

/// Every catalog model, including those that are not public yet.
const List<AegonModelSpec> aegonModels = <AegonModelSpec>[
"""

FLUTTER_TAIL = """];

/// Models that anyone can download.
final List<AegonModelSpec> publishedModels = List<AegonModelSpec>.unmodifiable(
  aegonModels.where((AegonModelSpec model) => model.published),
);

/// Returns the catalog model with this [id], or `null` if there is none.
AegonModelSpec? findModel(String id) {
  for (final AegonModelSpec model in aegonModels) {
    if (model.id == id) {
      return model;
    }
  }
  return null;
}

int _tierRamGb(String tier) => switch (tier) {
  'L' => 16,
  'M' => 12,
  _ => 0,
};

int _compareStrength(AegonModelSpec a, AegonModelSpec b) {
  final int tierDiff = _tierRamGb(a.tier).compareTo(_tierRamGb(b.tier));
  if (tierDiff != 0) {
    return tierDiff;
  }
  final int visionDiff = (a.hasVision ? 1 : 0) - (b.hasVision ? 1 : 0);
  if (visionDiff != 0) {
    return visionDiff;
  }
  return a.sizeBytes.compareTo(b.sizeBytes);
}

/// Returns the strongest published model that fits the phone, or the smallest if none does.
/// [totalRamBytes] is the total RAM reported by the system. Leave [hasHexagon] true when
/// the Hexagon NPU will be used: it skips models that only run on Vulkan.
AegonModelSpec recommendedModel(int totalRamBytes, {bool hasHexagon = true}) {
  final int phoneRamGb = totalRamBytes ~/ _reportedBytesPerGb;
  final List<AegonModelSpec> candidates = <AegonModelSpec>[
    for (final AegonModelSpec model in publishedModels)
      if (!model.isMoE && !(hasHexagon && model.vulkanOnly)) model,
  ];
  AegonModelSpec? best;
  for (final AegonModelSpec model in candidates) {
    final int tierGb = _tierRamGb(model.tier);
    final int requiredGb = model.minRamGb > tierGb ? model.minRamGb : tierGb;
    if (phoneRamGb >= requiredGb) {
      if (best == null || _compareStrength(model, best) > 0) {
        best = model;
      }
    }
  }
  if (best != null) {
    return best;
  }
  AegonModelSpec smallest = candidates.first;
  for (int i = 1; i < candidates.length; i++) {
    if (candidates[i].sizeBytes < smallest.sizeBytes) {
      smallest = candidates[i];
    }
  }
  return smallest;
}
"""


DART_LINE_WIDTH = 80


def dart_fields(item: dict[str, Any], order: tuple[str, ...], indent: int) -> list[str]:
    lines = []
    for field in order:
        name, value = f"{' ' * indent}{field}:", f"{dart_literal(item[field])},"
        if len(name) + 1 + len(value) <= DART_LINE_WIDTH:
            lines.append(f"{name} {value}")
        else:
            lines += [name, f"{' ' * (indent + 4)}{value}"]
    return lines


def render_flutter(models: list[dict[str, Any]]) -> str:
    lines = []
    for model in models:
        lines += ["  AegonModelSpec(", *dart_fields(model, MODEL_ORDER, 4)]
        if "drafter" in model:
            drafter = model["drafter"]
            lines += [
                "    drafter: AegonDrafterSpec(",
                *dart_fields(drafter, ("kind", "dirName"), 6),
                "      files: <AegonDrafterFile>[",
            ]
            for item in drafter["files"]:
                lines += [
                    "        AegonDrafterFile(",
                    *dart_fields(item, FILE_ORDER, 10),
                    "        ),",
                ]
            lines += ["      ],", "    ),"]
        lines.append("  ),")
    return FLUTTER_HEAD + "\n".join(lines) + "\n" + FLUTTER_TAIL


def render_all(models: list[dict[str, Any]]) -> dict[str, str]:
    return {
        SDK_KOTLIN: render_sdk(models),
        EXPO_TS: render_expo(models),
        FLUTTER_DART: render_flutter(models),
        BENCH_KOTLIN: render_bench(models),
    }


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


def catalog_problems(read: Reader) -> list[str]:
    models, bad = load_models(read)
    if bad:
        return bad
    return [
        f"{path}: {'missing' if read(path) is None else 'out of date'}. Run ./scripts/gen_catalog.py"
        for path, expected in render_all(models).items()
        if read(path) != expected
    ]


def reader_for(root: Path) -> Reader:
    def read(path: str) -> str | None:
        try:
            return (root / path).read_bytes().decode("utf-8")
        except FileNotFoundError:
            return None

    return read


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=USAGE)
    parser.add_argument("--check", action="store_true", help="fail if a generated file is out of date; write nothing")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository to use (default: this one)")
    args = parser.parse_args(argv)
    read = reader_for(args.root)
    models, bad = load_models(read)
    if not bad and args.check:
        bad = catalog_problems(read)
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    if args.check:
        print(f"Catalog: {len(models)} models, generated files are up to date")
        return 0
    for path, text in render_all(models).items():
        if read(path) != text:
            target = args.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode("utf-8"))
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
