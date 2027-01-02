from __future__ import annotations

import json
from typing import Any

from .schema import FILE_ORDER, MODEL_ORDER, constant_name


def kotlin_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return json.dumps(value).replace("$", "\\$")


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
    /** Quantization profile: `q4` or `fitq`. */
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
    /** Whether the model is too large for the Hexagon NPU and needs [Route.GPU]. */
    public val vulkanOnly: Boolean,
    /** Whether the model supports a configurable loop count. */
    public val supportsLoops: Boolean,
    /** Phone class the model runs comfortably on: `XS` (6 GB), `S` (8 GB), `M` (12 GB) or `L` (16 GB+). */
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
        "S" -> 8
        else -> 0
    }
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
  val kind: String,
  val dirName: String,
  val config: CatalogFile,
  val weights: CatalogFile,
)

data class CatalogModel(
  val id: String,
  val name: String,
  val family: String,
  val repo: String,
  val quant: String,
  val tier: String,
  val minRamGb: Int,
  val file: CatalogFile,
  val hasVision: Boolean,
  val isMoE: Boolean,
  val vulkanOnly: Boolean,
  val supportsLoops: Boolean,
  val drafter: CatalogDrafter? = null,
  val formerFileNames: List<String> = emptyList(),
)

object CatalogData {
"""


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


def bench_file(label: str, item: dict[str, Any], indent: int) -> list[str]:
    pad = " " * indent
    return [f"{pad}{label} = CatalogFile(", *kotlin_fields(item, FILE_ORDER, indent + 2), f"{pad}),"]


def render_bench(models: list[dict[str, Any]]) -> str:
    blocks = []
    names = []
    for model in models:
        if not model["published"]:
            continue
        const = constant_name(model["id"])
        names.append(const)
        lines = [
            f"  val {const} = CatalogModel(",
            *kotlin_fields(model, ("id", "name", "family", "repo", "quant", "tier", "minRamGb"), 4),
            *bench_file("file", {**model, "name": model["fileName"]}, 4),
            *kotlin_fields(model, ("hasVision", "isMoE", "vulkanOnly", "supportsLoops"), 4),
        ]
        if "drafter" in model:
            config, weights = model["drafter"]["files"]
            lines += [
                "    drafter = CatalogDrafter(",
                *kotlin_fields(model["drafter"], ("kind", "dirName"), 6),
                *bench_file("config", config, 6),
                *bench_file("weights", weights, 6),
                "    ),",
            ]
        if model.get("formerFileNames"):
            lines += [
                "    formerFileNames = listOf(",
                *(f"      {kotlin_literal(fname)}," for fname in model["formerFileNames"]),
                "    ),",
            ]
        blocks.append("\n".join([*lines, "  )"]))
    if names:
        all_lines = [
            "  val ALL: List<CatalogModel> = listOf(",
            *(f"    {name}," for name in names),
            "  )",
        ]
        blocks.append("\n".join(all_lines))
    return BENCH_HEAD + "\n\n".join(blocks) + "\n}\n"
