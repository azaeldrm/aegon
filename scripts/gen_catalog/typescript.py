from __future__ import annotations

import json
from typing import Any

from .kotlin import kotlin_literal
from .schema import FILE_ORDER, MODEL_ORDER


def typescript_literal(value: Any) -> str:
    if isinstance(value, str):
        return "'" + json.dumps(value)[1:-1].replace('\\"', '"').replace("'", "\\'") + "'"
    return kotlin_literal(value)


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
  readonly quant: 'q4' | 'fitq';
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
  /** Phone class the model runs comfortably on: `XS` (6 GB), `S` (8 GB), `M` (12 GB) or `L` (16 GB+). */
  readonly tier: 'XS' | 'S' | 'M' | 'L';
  /** Whether the files can be downloaded publicly. */
  readonly published: boolean;
  /** Companion drafter, or `null` if the model has none. */
  readonly drafter: AegonDrafterSpec | null;
}

const REPORTED_BYTES_PER_GB = 850_000_000;
const TIER_RAM_GB = { XS: 0, S: 8, M: 12, L: 16 } as const;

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
