from __future__ import annotations

import json
from typing import Any

from .kotlin import kotlin_literal
from .schema import FILE_ORDER, MODEL_ORDER


def dart_literal(value: Any) -> str:
    if isinstance(value, str):
        escaped = json.dumps(value)[1:-1].replace('\\"', '"').replace("'", "\\'").replace("$", "\\$")
        return f"'{escaped}'"
    return kotlin_literal(value)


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

  /// Quantization profile: `q4` or `fitq`.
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

  /// Phone class the model runs comfortably on: `XS` (6 GB), `S` (8 GB), `M` (12 GB) or `L` (16 GB+).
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
  'S' => 8,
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
