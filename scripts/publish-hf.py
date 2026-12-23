#!/usr/bin/env python3
"""Hugging Face publishing pipeline for AegonInfer pre-packed `.aegon` models.

Stdlib-only Python 3 script that:
1. Validates local `.aegon` v1 archives (magic, header bounds, tensor table,
   quantization profile dtypes, embedded vision config, exact size, cached
   streamed SHA-256, and optional greedy Vulkan GPU smoke test via `aegon-cli`).
2. Validates companion drafter files (size, SHA-256, JSON config, safetensors header).
3. Generates per-repo `README.md` model cards (with verified S24 Ultra numbers
   parsed directly from `BENCHMARKS.md`) and `manifest.json` files, copying
   upstream `LICENSE` / `NOTICE` files when present.
4. In `--dry-run` mode, writes cards/manifests, prints the exact `hf` CLI
   commands it would run, and prints a summary table without touching the Hub.
5. In live mode, creates repos (private by default) and uploads files in order
   (metadata + drafter, then `.aegon` archives), skipping files whose remote
   LFS SHA-256 / git blob SHA-1 already matches, and verifies remote file sizes
   and hashes afterward via the Hugging Face API.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants matching crates/aegon-core/src/format.rs
# ---------------------------------------------------------------------------

AEGON_MAGIC = b"AEGON\x00\x01\x00"
AEGON_VERSION = 1
HEADER_SIZE = 4096
TENSOR_ENTRY_SIZE = 128
DATA_ALIGN = 128
EXPERT_ALIGN = 4096
TENSOR_FLAG_HAD_MASK = 0x0F
TENSOR_FLAG_EXPERT_ALIGN_4K = 1 << 4
TENSOR_FLAG_VALID_MASK = TENSOR_FLAG_HAD_MASK | TENSOR_FLAG_EXPERT_ALIGN_4K
VALID_HAD_LOG2 = frozenset({0, 6, 7})
EXPERT_2D_SUFFIXES = (".exps_q2g64", ".exps_q2g32", ".exps_q3g32", ".exps_q4g32")

ARCH_IDS = {
    1: "Gemma4Text",
    2: "QwenDense",
    3: "QwenMoE",
    4: "GqaDense",
}

DTYPES = {
    0: "F32",
    1: "F16",
    2: "BF16",
    3: "Q8G32",
    4: "Q4G32",
    5: "Q2G32",
    6: "Q3G32",
    7: "Q2G64",
    8: "U16",
}

SMOKE_PROMPT = "What is the capital of France? Answer in one sentence."
SMOKE_EXPECTED_SUBSTRING = "Paris"
DEFAULT_ORG = "AegonInfer"
DEFAULT_ARTIFACTS_DIR = os.environ.get("AEGON_HF_ARTIFACTS_DIR", ".local/packs/hf-wave1")
DEFAULT_AEGON_CLI = os.environ.get("AEGON_CLI", "target/release/aegon-cli")
DEFAULT_HF_BIN = os.environ.get("HF_BIN") or shutil.which("hf") or os.path.expanduser("~/.local/bin/hf")
AEGON_WEBSITE = "https://aegoninfer.dev"
HF_API_HOST = "huggingface.co"


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DrafterSpec:
    kind: str  # "qwen_mtp" | "gemma_assistant" | "lfm3_dspark"
    config_relpath: str  # e.g. "drafter/config.json"
    weights_relpath: str  # e.g. "drafter/mtp.safetensors" or "drafter/model.safetensors"
    upstream_repo: str
    description: str


@dataclasses.dataclass(frozen=True)
class VisionSpec:
    mmproj_upstream_repo: str
    mmproj_file: str
    mmproj_sha256: str


@dataclasses.dataclass(frozen=True)
class LicenseSpec:
    name: str
    hf_id: str  # HF YAML `license:` tag (e.g. "apache-2.0" or "other")
    url: str
    hf_license_name: str | None = None  # HF YAML `license_name:` when hf_id == "other"
    hf_license_link: str | None = None  # HF YAML `license_link:` when hf_id == "other"
    notes: str | None = None


@dataclasses.dataclass(frozen=True)
class BenchmarkQuoteSpec:
    section_kind: str  # "scoreboard" (§0) | "o1" (§O1) | "o2" (§O2) | "r2" (§R2) | "t1" (§T1)
    section_ref: str  # e.g. "§0 (combining §§2, H3, I, L, M)" or "§O1"
    lookup_key: str  # heading or model prefix in BENCHMARKS.md
    gguf_origin_note: bool = False  # True for Qwen3.5/Gemma 4 phone numbers


@dataclasses.dataclass(frozen=True)
class WeightsSource:
    kind: str  # "bf16_safetensors" | "bf16_gguf"
    repo: str  # HF repo whose weights were fed to aegon-pack
    description: str  # Human-readable phrase for README cards
    file: str | None = None  # Specific file name when single-file GGUF
    revision: str | None = None  # Pinned commit SHA of the weights source repo
    sha256: str | None = None  # SHA-256 of single-file weights source when applicable


@dataclasses.dataclass(frozen=True)
class ModelEntry:
    id: str
    wave: int
    repo_name: str
    display_name: str
    upstream_repo: str
    upstream_revision: str | None
    weights_source: WeightsSource
    local_hf_dirs: tuple[str, ...]
    license: LicenseSpec
    has_upstream_license_file: bool
    arch_blurb: str
    expected_arch_id: int
    files: dict[str, str]  # profile -> filename inside repo
    drafter: DrafterSpec | None
    vision: VisionSpec | None
    backends: tuple[str, ...]
    backend_notes: str | None
    benchmark: BenchmarkQuoteSpec
    extra_tags: tuple[str, ...] = ()
    drafter_omission_note: str | None = None
    in_app_catalog: bool = True  # listed in Aegon Bench's built-in download catalog
    drafter_benchmark: BenchmarkQuoteSpec | None = None


APACHE_2_0 = LicenseSpec(
    name="Apache License 2.0",
    hf_id="apache-2.0",
    url="https://www.apache.org/licenses/LICENSE-2.0",
)

LFM_1_0 = LicenseSpec(
    name="LFM Open License v1.0",
    hf_id="other",
    url="https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE",
    hf_license_name="lfm1.0",
    hf_license_link="LICENSE",
    notes=(
        "Commercial use under the LFM Open License v1.0 is permitted for entities below "
        "the $10,000,000 USD annual revenue threshold; see the included `LICENSE` file for "
        "the complete terms. These `.aegon` files are quantized derivative conversions of "
        "the upstream weights."
    ),
)

MODEL_REGISTRY: tuple[ModelEntry, ...] = (
    # ---------------- Wave 1: 8 Stable Dense Models (>= 5 tok/s on S24 Ultra) ----------------
    ModelEntry(
        id="lfm3-1.7b",
        wave=1,
        repo_name="LFM3-1.7B-aegon",
        display_name="LFM3-1.7B",
        upstream_repo="LiquidAI/LFM3-1.7B",
        upstream_revision="f72dfe953f534820b0cbbbff63b003fd2d43ced5",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="LiquidAI/LFM3-1.7B",
            description="official upstream BF16 safetensors (`LiquidAI/LFM3-1.7B`)",
            revision="f72dfe953f534820b0cbbbff63b003fd2d43ced5",
        ),
        local_hf_dirs=("LFM3-1.7B",),
        license=LFM_1_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "24-layer hybrid short-convolution (`conv_L_cache=7`) + GQA (sliding and full "
            "attention, 16 Q / 4 KV heads, hidden size 2048, vocab 128,000) with companion "
            "DSpark speculative drafter."
        ),
        expected_arch_id=4,
        files={"q4": "LFM3-1.7B-q4.aegon"},
        drafter=DrafterSpec(
            kind="lfm3_dspark",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/model.safetensors",
            upstream_repo="LiquidAI/LFM3-1.7B-DSpark",
            description=(
                "Official Liquid AI DSpark speculative drafter from "
                "`LiquidAI/LFM3-1.7B-DSpark` (`drafter/config.json` + "
                "`drafter/model.safetensors`). Used on Vulkan GPU (+344 MiB peak RSS on "
                "S24 Ultra, drafting up to 7 tokens per round); skipped on Hexagon and "
                "Hybrid where built-in n-gram drafting runs instead."
            ),
        ),
        vision=None,
        backends=("vulkan", "hexagon", "hybrid"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="o1",
            section_ref="§O1",
            lookup_key="LFM3-1.7B",
            gguf_origin_note=False,
        ),
        extra_tags=("lfm3", "dspark", "speculative"),
        drafter_benchmark=BenchmarkQuoteSpec(
            section_kind="t1",
            section_ref="§T1",
            lookup_key="LFM3-1.7B",
            gguf_origin_note=False,
        ),
    ),
    ModelEntry(
        id="minicpm5-2b",
        wave=1,
        repo_name="MiniCPM5-2B-aegon",
        display_name="MiniCPM5-2B",
        upstream_repo="openbmb/MiniCPM5-2B",
        upstream_revision="d51d4c66ed6602a87bb6db31e61f0517e04cac22",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="openbmb/MiniCPM5-2B",
            description="official upstream BF16 safetensors (`openbmb/MiniCPM5-2B`)",
            revision="d51d4c66ed6602a87bb6db31e61f0517e04cac22",
        ),
        local_hf_dirs=("MiniCPM5-2B",),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "42-layer dense GQA + SwiGLU decoder (16 Q / 2 KV heads, hidden size 2048, "
            "intermediate size 6144, vocab 130,560)."
        ),
        expected_arch_id=4,
        files={"q4": "MiniCPM5-2B-q4.aegon"},
        drafter=None,
        vision=None,
        backends=("vulkan", "hexagon", "hybrid"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="o1",
            section_ref="§O1",
            lookup_key="MiniCPM5-2B",
            gguf_origin_note=False,
        ),
        extra_tags=("minicpm5",),
        drafter_omission_note=(
            "No companion drafter is bundled in Wave 1: Aegon Bench does not yet enable "
            "DSpark drafting and `BENCHMARKS.md §O3` shows DSpark does not pay off on "
            "free prose on the phone (built-in n-gram speculative decoding still works)."
        ),
    ),
    ModelEntry(
        id="granite-4.2-3b",
        wave=1,
        repo_name="granite-4.2-3b-aegon",
        display_name="Granite 4.2 3B",
        upstream_repo="ibm-granite/granite-4.2-3b",
        upstream_revision="4e9c275e232f10211ec88644d106a1f6a1b60e06",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="ibm-granite/granite-4.2-3b",
            description="official upstream BF16 safetensors (`ibm-granite/granite-4.2-3b`)",
            revision="4e9c275e232f10211ec88644d106a1f6a1b60e06",
        ),
        local_hf_dirs=("granite-4.2-3b",),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "40-layer dense GQA + SwiGLU decoder (40 Q / 8 KV heads, hidden size 2560, "
            "intermediate size 8192, vocab 100,352)."
        ),
        expected_arch_id=4,
        files={"q4": "granite-4.2-3b-q4.aegon"},
        drafter=None,
        vision=None,
        backends=("vulkan", "hexagon", "hybrid"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="o1",
            section_ref="§O1",
            lookup_key="Granite 4.2 3B",
            gguf_origin_note=False,
        ),
        extra_tags=("granite",),
    ),
    ModelEntry(
        id="granite-4.2-8b",
        wave=1,
        repo_name="granite-4.2-8b-aegon",
        display_name="Granite 4.2 8B",
        upstream_repo="ibm-granite/granite-4.2-8b",
        upstream_revision="a7042144125ce5ae64f89610e8289647fc000b9a",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="ibm-granite/granite-4.2-8b",
            description="official upstream BF16 safetensors (`ibm-granite/granite-4.2-8b`)",
            revision="a7042144125ce5ae64f89610e8289647fc000b9a",
        ),
        local_hf_dirs=("granite-4.2-8b",),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "40-layer dense GQA + SwiGLU decoder (32 Q / 8 KV heads, hidden size 4096, "
            "intermediate size 12800, vocab 100,352)."
        ),
        expected_arch_id=4,
        files={"q4": "granite-4.2-8b-q4.aegon"},
        drafter=None,
        vision=None,
        backends=("vulkan",),
        backend_notes=(
            "**Vulkan only on Snapdragon 8 Gen 3 (S24 Ultra):** the 8B weights exceed the "
            "Hexagon v75 32-bit address window (`BENCHMARKS.md §O1`). Loading requires "
            "`4.6 GB` of pinned GPU memory, so Aegon's memory guard (`BENCHMARKS.md §O4`, "
            "`1.5 GB` default safety margin) requires at least **`6.1 GB` free RAM** "
            "(`MemAvailable`)."
        ),
        benchmark=BenchmarkQuoteSpec(
            section_kind="o1",
            section_ref="§O1 / §O4",
            lookup_key="Granite 4.2 8B",
            gguf_origin_note=False,
        ),
        extra_tags=("granite",),
    ),
    ModelEntry(
        id="qwen3.5-2b",
        wave=1,
        repo_name="Qwen3.5-2B-aegon",
        display_name="Qwen3.5-2B",
        upstream_repo="Qwen/Qwen3.5-2B",
        upstream_revision="15852e8c16360a2fea060d615a32b45270f8a8fc",
        weights_source=WeightsSource(
            kind="bf16_gguf",
            repo="unsloth/Qwen3.5-2B-GGUF",
            file="Qwen3.5-2B-BF16.gguf",
            revision="f6d5376be1edb4d416d56da11e5397a961aca8ae",
            sha256="dc11be2ca4519954a3e4b013ef59497b5522209987d67891851113eda89619f1",
            description=(
                "unsloth's unquantized `Qwen3.5-2B-BF16.gguf` "
                "(`unsloth/Qwen3.5-2B-GGUF`, lossless BF16 copy of `Qwen/Qwen3.5-2B` weights)"
            ),
        ),
        local_hf_dirs=("Qwen3.5-2B",),
        license=APACHE_2_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "24-layer 3:1 Gated DeltaNet + GQA hybrid decoder (hidden size 2048, "
            "intermediate size 6144) with embedded vision encoder and companion MTP drafter."
        ),
        expected_arch_id=2,
        files={
            "q4": "Qwen3.5-2B-q4.aegon",
        },
        drafter=DrafterSpec(
            kind="qwen_mtp",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/mtp.safetensors",
            upstream_repo="Qwen/Qwen3.5-2B",
            description=(
                "Pre-extracted Multi-Token Prediction (MTP) drafter layers from "
                "`Qwen/Qwen3.5-2B` (`drafter/config.json` + `drafter/mtp.safetensors`)."
            ),
        ),
        vision=VisionSpec(
            mmproj_upstream_repo="unsloth/Qwen3.5-2B-GGUF",
            mmproj_file="mmproj-F16.gguf",
            mmproj_sha256="7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7",
        ),
        backends=("vulkan", "hexagon", "hybrid"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0 (combining §§2.B, H3, I1, L1, M1, N1)",
            lookup_key="Qwen3.5-2B",
            gguf_origin_note=True,
        ),
        extra_tags=("qwen3.5", "vision", "mtp"),
    ),
    ModelEntry(
        id="qwen3.5-4b",
        wave=1,
        repo_name="Qwen3.5-4B-aegon",
        display_name="Qwen3.5-4B",
        upstream_repo="Qwen/Qwen3.5-4B",
        upstream_revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        weights_source=WeightsSource(
            kind="bf16_gguf",
            repo="unsloth/Qwen3.5-4B-GGUF",
            file="Qwen3.5-4B-BF16.gguf",
            revision="e87f176479d0855a907a41277aca2f8ee7a09523",
            sha256="9e6e2841a75f503ccb330831832fd7861266e187e0dbf149a954219ccb8c197a",
            description=(
                "unsloth's unquantized `Qwen3.5-4B-BF16.gguf` "
                "(`unsloth/Qwen3.5-4B-GGUF`, lossless BF16 copy of `Qwen/Qwen3.5-4B` weights)"
            ),
        ),
        local_hf_dirs=("Qwen3.5-4B",),
        license=APACHE_2_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "32-layer 3:1 Gated DeltaNet + GQA hybrid decoder (hidden size 2560, "
            "intermediate size 9216) with embedded vision encoder and companion MTP drafter."
        ),
        expected_arch_id=2,
        files={
            "q4": "Qwen3.5-4B-q4.aegon",
        },
        drafter=DrafterSpec(
            kind="qwen_mtp",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/mtp.safetensors",
            upstream_repo="Qwen/Qwen3.5-4B",
            description=(
                "Pre-extracted Multi-Token Prediction (MTP) drafter layers from "
                "`Qwen/Qwen3.5-4B` (`drafter/config.json` + `drafter/mtp.safetensors`)."
            ),
        ),
        vision=VisionSpec(
            mmproj_upstream_repo="unsloth/Qwen3.5-4B-GGUF",
            mmproj_file="mmproj-F16.gguf",
            mmproj_sha256="cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864",
        ),
        backends=("vulkan", "hexagon", "hybrid"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0 (combining §§2.D, H3, I1, L1, M1, M3)",
            lookup_key="Qwen3.5-4B",
            gguf_origin_note=True,
        ),
        extra_tags=("qwen3.5", "vision", "mtp"),
    ),
    ModelEntry(
        id="gemma-4-e2b",
        wave=1,
        repo_name="gemma-4-E2B-it-aegon",
        display_name="Gemma 4 E2B",
        upstream_repo="google/gemma-4-E2B-it",
        upstream_revision="4adf15748de9e1a0097b6274cee9c15836c41c37",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="google/gemma-4-E2B-it-qat-q4_0-unquantized",
            description=(
                "official Google 4-bit QAT safetensors "
                "(`google/gemma-4-E2B-it-qat-q4_0-unquantized`, Apache-2.0)"
            ),
            revision="6befbaca7398925921802abd1f277b495b78b738",
        ),
        local_hf_dirs=("gemma-4-E2B-it-qat-q4_0-unquantized", "gemma-4-E2B-it"),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "35-layer sliding + full attention decoder with Double-Wide MLP, Per-Layer "
            "Embeddings (PLE), embedded vision encoder, and companion Assistant drafter."
        ),
        expected_arch_id=1,
        files={
            "q4": "gemma-4-E2B-it-q4.aegon",
        },
        drafter=DrafterSpec(
            kind="gemma_assistant",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/model.safetensors",
            upstream_repo="google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant",
            description=(
                "Official Google Gemma 4 E2B QAT speculative assistant drafter from "
                "`google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant` (`drafter/config.json` + "
                "`drafter/model.safetensors`, Apache-2.0)."
            ),
        ),
        vision=VisionSpec(
            mmproj_upstream_repo="google/gemma-4-E2B-it-qat-q4_0-gguf",
            mmproj_file="gemma-4-E2B-it-mmproj.gguf",
            mmproj_sha256="021059cce659fe7f9170d5599761d7bbaf644b798dab9503aca30dc43e6beb14",
        ),
        backends=("vulkan", "hexagon", "hybrid"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0 (combining §§2.A, H3, I1, L1, M1)",
            lookup_key="Gemma 4 E2B",
            gguf_origin_note=True,
        ),
        extra_tags=("gemma4", "vision", "speculative"),
    ),
    ModelEntry(
        id="gemma-4-e4b",
        wave=1,
        repo_name="gemma-4-E4B-it-aegon",
        display_name="Gemma 4 E4B",
        upstream_repo="google/gemma-4-E4B-it",
        upstream_revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="google/gemma-4-E4B-it-qat-q4_0-unquantized",
            description=(
                "official Google 4-bit QAT safetensors "
                "(`google/gemma-4-E4B-it-qat-q4_0-unquantized`, Apache-2.0)"
            ),
            revision="476025a01dbf99361c062bbeca3d6a76bb4c4566",
        ),
        local_hf_dirs=("gemma-4-E4B-it-qat-q4_0-unquantized", "gemma-4-E4B-it"),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "42-layer sliding + full attention decoder with Per-Layer Embeddings (PLE), "
            "KV-sharing, embedded vision encoder, and companion Assistant drafter."
        ),
        expected_arch_id=1,
        files={
            "q4": "gemma-4-E4B-it-q4.aegon",
        },
        drafter=DrafterSpec(
            kind="gemma_assistant",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/model.safetensors",
            upstream_repo="google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant",
            description=(
                "Official Google Gemma 4 E4B QAT speculative assistant drafter from "
                "`google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant` (`drafter/config.json` + "
                "`drafter/model.safetensors`, Apache-2.0)."
            ),
        ),
        vision=VisionSpec(
            mmproj_upstream_repo="google/gemma-4-E4B-it-qat-q4_0-gguf",
            mmproj_file="gemma-4-E4B-it-mmproj.gguf",
            mmproj_sha256="7498a37cb619e55f2fcf87eb931f56e99389ed6d432e4c5c66110694c0d65578",
        ),
        backends=("vulkan", "hexagon", "hybrid"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0 (combining §§2.C, H3, I1, L1, M1)",
            lookup_key="Gemma 4 E4B",
            gguf_origin_note=True,
        ),
        extra_tags=("gemma4", "vision", "speculative"),
    ),
    # ---------------- Wave 2: MoE Models (excluded by default until MoE container finalizes) ----------------
    ModelEntry(
        id="qwen4-35b-a3b",
        wave=2,
        repo_name="Qwen4-35B-A3B-aegon",
        display_name="Qwen4-35B-A3B",
        upstream_repo="Qwen/Qwen4-35B-A3B",
        upstream_revision=None,
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="Qwen/Qwen4-35B-A3B",
            description="official upstream BF16 safetensors (`Qwen/Qwen4-35B-A3B`)",
        ),
        local_hf_dirs=("Qwen4-35B-A3B",),
        license=APACHE_2_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "40-layer 256×Top-8 sparse MoE + 20B Engram decoder (3:1 DeltaNet + GQA) "
            "with mixed 2-bit / 3-bit experts streamed from storage."
        ),
        expected_arch_id=3,
        files={"q2_m": "Qwen4-35B-A3B-q2_m.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan", "hybrid"),
        backend_notes=(
            "**Hexagon v75 recommended on 12 GB phones (`BENCHMARKS.md §R2, §R3`):** with about "
            "6 GiB of RAM available, this file used `1.3–1.9 GiB` peak RSS plus a `2.2 GiB` pinned "
            "expert cache. It needs about 3.8 GiB available to load, and runs slower when RAM is "
            "short. The counting prompts below are repetitive and easy for the cache; short everyday "
            "answers decoded at `6.2–6.7 tok/s`. On the phone, this file was tested on Hexagon only."
        ),
        benchmark=BenchmarkQuoteSpec(
            section_kind="r2",
            section_ref="§R2 (this exact file)",
            lookup_key="Qwen4-35B-A3B",
            gguf_origin_note=False,
        ),
        extra_tags=("qwen4", "moe"),
        in_app_catalog=False,
    ),
    ModelEntry(
        id="minicpm5-15b-a2.5b",
        wave=2,
        repo_name="MiniCPM5-15B-A2.5B-aegon",
        display_name="MiniCPM5-15B-A2.5B",
        upstream_repo="openbmb/MiniCPM5-15B-A2.5B",
        upstream_revision=None,
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="openbmb/MiniCPM5-15B-A2.5B",
            description="official upstream BF16 safetensors (`openbmb/MiniCPM5-15B-A2.5B`)",
        ),
        local_hf_dirs=("MiniCPM5-15B-A2.5B",),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "28-layer sparse MoE decoder (15B total / 2.5B active parameters; 160 experts per "
            "MoE layer plus one shared expert; trained with 16 active per token, Aegon runs 12 by default)."
        ),
        expected_arch_id=4,
        files={"q2_m": "MiniCPM5-15B-A2.5B-q2_m.aegon"},
        drafter=None,
        vision=None,
        backends=("hybrid", "hexagon", "vulkan"),
        backend_notes=(
            "**All three backends run on 12 GB phones (`BENCHMARKS.md §U`).** Routed experts are "
            "streamed from flash through a bounded cache, so speed depends on free RAM: the main "
            "figures below come from a freshly restarted phone with background apps closed. "
            "`AEGON_MOE_TOP_K=16` uses all trained experts (closer to the original, slower). Vulkan and "
            "Hybrid refuse to load below about 3.3 GiB of free memory; Hexagon needs the least."
        ),
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0 / §U",
            lookup_key="MiniCPM5-15B-A2.5B",
            gguf_origin_note=False,
        ),
        extra_tags=("minicpm5", "moe"),
        in_app_catalog=False,
    ),
)

PROFILE_EXPLANATIONS: dict[str, str] = {
    "q4": (
        "**`q4`** — All trunk linear projections use symmetric group-32 4-bit SoA "
        "(`Q4_G32`, 4.5 bits/weight: packed 4-bit nibbles with 128-byte-aligned FP16 "
        "per-32-element scales for direct HVX/NEON/Vulkan loads). RMSNorm weights stay FP32."
    ),
    "q3_m": (
        "**`q3_m`** — Quality-preserving mixed-precision profile (`PackProfile::Q3M`): "
        "middle-layer (`1..num_layers-2`) MLP projections (`gate`/`up`/`down`) with "
        "`cols >= 512 && cols % 512 == 0` use MSE-clipped symmetric group-32 3-bit "
        "3-plane SoA (`Q3_G32`, 3.5 bits/weight), while layer 0, the final 2 layers, all "
        "attention / DeltaNet projections, Per-Layer Embeddings (PLE), embeddings, and "
        "`lm_head` stay MSE-clipped `Q4_G32` (4.5 bits/weight)."
    ),
    "q2_g64": (
        "**`q2_g64`** — MoE expert profile using MSE-clipped symmetric group-64 2-bit SoA "
        "(`Q2_G64`, 2.25 bits/weight) for routed experts and `Q4_G32` for shared layers."
    ),
    "q2_m": (
        "**`q2_m`** — Mixed-precision MoE profile: each routed expert is stored either as "
        "group-64 2-bit SoA (`Q2_G64`, 2.25 bits/weight) or, where it lowers measured error most, "
        "as group-32 3-bit SoA (`Q3_G32`, 3.5 bits/weight). Experts are quantized with GPTQ "
        "using a calibration capture from the official BF16 model. Attention, shared experts, "
        "embeddings and `lm_head` use `Q4_G32`. Expert records are 4 KiB-aligned for direct I/O."
    ),
}


# ---------------------------------------------------------------------------
# Helpers: Formatting, Git/Worktree Root Discovery, Caching
# ---------------------------------------------------------------------------


def human_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    val = float(n)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        val /= 1024.0
        if val < 1024.0 or unit == "TiB":
            gb = n / 1e9
            if unit == "GiB":
                return f"{gb:.2f} GB ({val:.2f} GiB)"
            return f"{val:.2f} {unit}"
    return f"{n} B"


def detect_repo_roots() -> list[Path]:
    """Return [this_worktree_root, main_repo_root_if_worktree]."""
    here = Path(__file__).resolve().parent.parent
    roots = [here]
    dot_git = here / ".git"
    if dot_git.is_file():
        try:
            text = dot_git.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (here / gitdir).resolve()
                # <main>/.git/worktrees/<name> -> <main>
                if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                    main_root = gitdir.parent.parent.parent.resolve()
                    if main_root not in roots:
                        roots.append(main_root)
        except OSError:
            pass
    return roots


class HashCache:
    """JSON cache keyed by resolved path -> (size, mtime_ns, sha256, git_blob_sha1)."""

    def __init__(self, cache_path: Path | None) -> None:
        self.cache_path = cache_path
        self._data: dict[str, dict[str, Any]] = {}
        self._dirty = False
        if cache_path and cache_path.is_file():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except (OSError, json.JSONDecodeError):
                self._data = {}

    def hashes(self, path: Path) -> tuple[int, str, str]:
        """Return (size_bytes, sha256_hex, git_blob_sha1_hex) using cache when valid."""
        resolved = str(path.resolve())
        st = path.stat()
        size = st.st_size
        mtime_ns = st.st_mtime_ns
        cached = self._data.get(resolved)
        if (
            isinstance(cached, dict)
            and cached.get("size") == size
            and cached.get("mtime_ns") == mtime_ns
            and isinstance(cached.get("sha256"), str)
            and isinstance(cached.get("git_blob_sha1"), str)
        ):
            return size, cached["sha256"], cached["git_blob_sha1"]

        h_sha256 = hashlib.sha256()
        h_git = hashlib.sha1()
        h_git.update(f"blob {size}\0".encode("ascii"))
        chunk_size = 4 * 1024 * 1024
        with path.open("rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h_sha256.update(chunk)
                h_git.update(chunk)
        sha256_hex = h_sha256.hexdigest()
        git_sha1_hex = h_git.hexdigest()
        self._data[resolved] = {
            "size": size,
            "mtime_ns": mtime_ns,
            "sha256": sha256_hex,
            "git_blob_sha1": git_sha1_hex,
        }
        self._dirty = True
        return size, sha256_hex, git_sha1_hex

    def save(self) -> None:
        if not self._dirty or self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(self.cache_path.suffix + f".tmp.{os.getpid()}")
            tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, self.cache_path)
            self._dirty = False
        except OSError as exc:
            print(f"[warn] could not write SHA-256 cache {self.cache_path}: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Validation: .aegon Header, Drafter Files, and Vulkan Smoke Test
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class AegonHeaderInfo:
    version: int
    arch_id: int
    arch_name: str
    tensor_count: int
    dtype_counts: dict[str, int]
    has_vision: bool


def validate_aegon_file(
    path: Path,
    expected_arch_id: int,
    profile: str,
    expect_vision: bool,
) -> AegonHeaderInfo:
    """Validate `.aegon` v1 binary header, embedded config JSON, and tensor table."""
    if not path.is_file():
        raise ValueError(f"missing .aegon file: {path}")
    file_size = path.stat().st_size
    if file_size < HEADER_SIZE:
        raise ValueError(f"{path}: file too small ({file_size} B < {HEADER_SIZE} B header)")

    with path.open("rb") as f:
        hdr = f.read(HEADER_SIZE)
        if hdr[:8] != AEGON_MAGIC:
            raise ValueError(f"{path}: invalid magic {hdr[:8]!r} (expected {AEGON_MAGIC!r})")

        (
            version,
            arch_id,
            config_offset,
            config_len,
            tokenizer_offset,
            tokenizer_len,
            tensor_table_offset,
            tensor_count,
        ) = struct.unpack("<IIQQQQQI", hdr[8:60])

        if version != AEGON_VERSION:
            raise ValueError(f"{path}: unsupported .aegon version {version} (expected {AEGON_VERSION})")
        if arch_id not in ARCH_IDS:
            raise ValueError(f"{path}: unknown arch_id {arch_id}")
        if arch_id != expected_arch_id:
            raise ValueError(
                f"{path}: arch_id={arch_id} ({ARCH_IDS[arch_id]}) != expected "
                f"{expected_arch_id} ({ARCH_IDS[expected_arch_id]})"
            )

        if config_offset < HEADER_SIZE or config_len == 0 or config_offset + config_len > file_size:
            raise ValueError(
                f"{path}: invalid config range offset={config_offset} len={config_len} size={file_size}"
            )
        if tokenizer_offset < HEADER_SIZE or tokenizer_offset + tokenizer_len > file_size:
            raise ValueError(
                f"{path}: invalid tokenizer range offset={tokenizer_offset} len={tokenizer_len} size={file_size}"
            )
        if tensor_count == 0:
            raise ValueError(f"{path}: tensor_count is 0")
        tbl_bytes = tensor_count * TENSOR_ENTRY_SIZE
        if tensor_table_offset < HEADER_SIZE or tensor_table_offset + tbl_bytes > file_size:
            raise ValueError(
                f"{path}: tensor table out of bounds offset={tensor_table_offset} "
                f"count={tensor_count} size={file_size}"
            )

        # Parse embedded config JSON
        f.seek(config_offset)
        cfg_raw = f.read(config_len)
        try:
            cfg = json.loads(cfg_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}: invalid embedded config JSON: {exc}") from exc
        if not isinstance(cfg, dict):
            raise ValueError(f"{path}: embedded config JSON is not an object")

        has_vision = isinstance(cfg.get("vision"), dict)
        if expect_vision and not has_vision:
            raise ValueError(
                f"{path}: expected embedded vision encoder ('vision' key in config JSON), "
                "but none was found (was it packed with --mmproj?)"
            )

        # Validate every TensorEntry
        f.seek(tensor_table_offset)
        tbl_raw = f.read(tbl_bytes)
        dtype_counts: dict[str, int] = {}
        seen_names: set[str] = set()
        for idx in range(tensor_count):
            off = idx * TENSOR_ENTRY_SIZE
            entry = tbl_raw[off : off + TENSOR_ENTRY_SIZE]
            nul = entry.find(b"\x00", 0, 64)
            name_bytes = entry[:64] if nul == -1 else entry[:nul]
            try:
                name = name_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}: tensor[{idx}] invalid UTF-8 name: {exc}") from exc
            if not name:
                raise ValueError(f"{path}: tensor[{idx}] has empty name")
            if name in seen_names:
                raise ValueError(f"{path}: duplicate tensor name '{name}'")
            seen_names.add(name)

            dtype_id, ndim = struct.unpack("<II", entry[64:72])
            if dtype_id not in DTYPES:
                raise ValueError(f"{path}: tensor '{name}' has unknown dtype {dtype_id}")
            if ndim > 4:
                raise ValueError(f"{path}: tensor '{name}' has invalid ndim={ndim}")
            shape = struct.unpack("<4Q", entry[72:104])
            data_offset, data_size, flags = struct.unpack("<QQI", entry[104:124])
            if (flags & ~TENSOR_FLAG_VALID_MASK) != 0 or (flags & TENSOR_FLAG_HAD_MASK) not in VALID_HAD_LOG2:
                raise ValueError(f"{path}: tensor '{name}' has invalid flags 0x{flags:08x}")
            if data_offset < HEADER_SIZE or (data_offset % DATA_ALIGN) != 0:
                raise ValueError(
                    f"{path}: tensor '{name}' unaligned/invalid data_offset={data_offset}"
                )
            if (flags & TENSOR_FLAG_EXPERT_ALIGN_4K) != 0:
                if (data_offset % EXPERT_ALIGN) != 0:
                    raise ValueError(
                        f"{path}: tensor '{name}' EXPERT_ALIGN_4K set but data_offset={data_offset} "
                        f"is not {EXPERT_ALIGN}-aligned"
                    )
                if (data_size % EXPERT_ALIGN) != 0:
                    raise ValueError(
                        f"{path}: tensor '{name}' EXPERT_ALIGN_4K set but data_size={data_size} "
                        f"is not a {EXPERT_ALIGN}-multiple"
                    )
                if ndim == 2 and name.endswith(EXPERT_2D_SUFFIXES):
                    if (shape[1] % EXPERT_ALIGN) != 0:
                        raise ValueError(
                            f"{path}: tensor '{name}' EXPERT_ALIGN_4K set but expert stride {shape[1]} "
                            f"is not a {EXPERT_ALIGN}-multiple"
                        )
                    if shape[0] * shape[1] != data_size:
                        raise ValueError(
                            f"{path}: tensor '{name}' data_size={data_size} != "
                            f"n_experts ({shape[0]}) * stride ({shape[1]})"
                        )
            if data_offset + data_size > file_size:
                raise ValueError(
                    f"{path}: tensor '{name}' out of bounds offset={data_offset} "
                    f"size={data_size} file_size={file_size}"
                )
            dname = DTYPES[dtype_id]
            dtype_counts[dname] = dtype_counts.get(dname, 0) + 1

    # Sanity-check profile dtype expectations
    if profile == "q4":
        if dtype_counts.get("Q4G32", 0) == 0:
            raise ValueError(f"{path}: profile 'q4' has zero Q4G32 tensors ({dtype_counts})")
        if dtype_counts.get("Q3G32", 0) > 0:
            raise ValueError(
                f"{path}: profile 'q4' unexpectedly contains {dtype_counts['Q3G32']} Q3G32 tensors"
            )
    elif profile == "q3_m":
        if dtype_counts.get("Q3G32", 0) == 0:
            raise ValueError(f"{path}: profile 'q3_m' has zero Q3G32 tensors ({dtype_counts})")
        if dtype_counts.get("Q4G32", 0) == 0:
            raise ValueError(f"{path}: profile 'q3_m' has zero Q4G32 tensors ({dtype_counts})")
    elif profile == "q2_m":
        for need in ("Q2G64", "Q3G32", "Q4G32"):
            if dtype_counts.get(need, 0) == 0:
                raise ValueError(f"{path}: profile 'q2_m' has zero {need} tensors ({dtype_counts})")

    return AegonHeaderInfo(
        version=version,
        arch_id=arch_id,
        arch_name=ARCH_IDS[arch_id],
        tensor_count=tensor_count,
        dtype_counts=dtype_counts,
        has_vision=has_vision,
    )


def validate_drafter_files(config_path: Path, weights_path: Path) -> None:
    """Validate drafter config.json and safetensors header."""
    if not config_path.is_file():
        raise ValueError(f"missing drafter config: {config_path}")
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{config_path}: invalid JSON: {exc}") from exc
    if not isinstance(cfg, dict) or not cfg:
        raise ValueError(f"{config_path}: expected non-empty JSON object")

    if not weights_path.is_file():
        raise ValueError(f"missing drafter weights: {weights_path}")
    wsize = weights_path.stat().st_size
    if wsize < 16:
        raise ValueError(f"{weights_path}: file too small ({wsize} B)")
    with weights_path.open("rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > wsize:
            raise ValueError(
                f"{weights_path}: invalid safetensors header length {hdr_len} (file size {wsize})"
            )
        hdr_raw = f.read(hdr_len)
        try:
            st_hdr = json.loads(hdr_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{weights_path}: invalid safetensors header JSON: {exc}") from exc
        if not isinstance(st_hdr, dict) or not st_hdr:
            raise ValueError(f"{weights_path}: empty safetensors header")


def run_gpu_smoke(aegon_cli: Path, model_file: Path, vk_device: int) -> str:
    """Run greedy Vulkan smoke test; NEVER runs CPU backend."""
    if not aegon_cli.is_file():
        raise RuntimeError(
            f"aegon-cli not found at {aegon_cli} (pass --aegon-cli or build with "
            "CARGO_TARGET_DIR=/tmp/aegon-target-hf-publish-host cargo build --release "
            "-p aegon-abi --bin aegon-cli)"
        )
    cmd = [
        str(aegon_cli),
        str(model_file),
        SMOKE_PROMPT,
        "--backend",
        "vulkan",
        "--temp",
        "0",
        "--max-tokens",
        "48",
    ]
    env = os.environ.copy()
    env["AEGON_VK_DEVICE"] = str(vk_device)
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"GPU smoke failed (exit {proc.returncode}) for {model_file}:\n"
            f"  cmd: AEGON_VK_DEVICE={vk_device} {shlex.join(cmd)}\n"
            f"  stdout: {proc.stdout.strip()}\n"
            f"  stderr: {proc.stderr.strip()}"
        )
    out = proc.stdout.strip()
    if SMOKE_EXPECTED_SUBSTRING not in out:
        raise RuntimeError(
            f"GPU smoke output for {model_file} did not contain {SMOKE_EXPECTED_SUBSTRING!r}:\n"
            f"  stdout: {out!r}\n"
            f"  stderr: {proc.stderr.strip()}"
        )
    first_line = " ".join(out.splitlines()).strip()
    return first_line[:120]


# ---------------------------------------------------------------------------
# BENCHMARKS.md Parser (single source of truth; zero invented figures)
# ---------------------------------------------------------------------------


def _extract_markdown_table(lines: list[str], start_idx: int) -> tuple[list[str], list[list[str]]]:
    """Read the first pipe-delimited Markdown table starting at or after start_idx."""
    i = start_idx
    n = len(lines)
    while i < n and not lines[i].lstrip().startswith("|"):
        i += 1
    if i + 2 >= n:
        return [], []
    header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
    # Skip separator row (| :--- | ...)
    i += 2
    rows: list[list[str]] = []
    while i < n and lines[i].lstrip().startswith("|"):
        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        if len(cells) == len(header):
            rows.append(cells)
        i += 1
    return header, rows


def parse_benchmarks_for_model(bench_md_path: Path, spec: BenchmarkQuoteSpec) -> tuple[list[str], list[list[str]]]:
    """Extract verified S24 Ultra benchmark rows for a model from BENCHMARKS.md."""
    if not bench_md_path.is_file():
        raise FileNotFoundError(f"BENCHMARKS.md not found at {bench_md_path}")
    lines = bench_md_path.read_text(encoding="utf-8").splitlines()

    if spec.section_kind == "scoreboard":
        sec_idx = next((i for i, l in enumerate(lines) if l.startswith("## 0. ")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '## 0.' scoreboard in {bench_md_path}")
        end_idx = next(
            (i for i in range(sec_idx + 1, len(lines)) if lines[i].startswith("## 1. ")),
            len(lines),
        )
        marker = f"**{spec.lookup_key}**"
        for i in range(sec_idx, end_idx):
            if lines[i].strip().startswith(marker):
                header, rows = _extract_markdown_table(lines, i + 1)
                if header and rows:
                    return header, rows
        raise ValueError(f"Could not find scoreboard table for {spec.lookup_key!r} in {bench_md_path}")

    if spec.section_kind == "o1":
        sec_idx = next((i for i, l in enumerate(lines) if l.startswith("**O1.")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '**O1.' table in {bench_md_path}")
        header, rows = _extract_markdown_table(lines, sec_idx + 1)
        matched = [r for r in rows if r and r[0].startswith(spec.lookup_key)]
        if not header or not matched:
            raise ValueError(f"Could not find §O1 rows for {spec.lookup_key!r} in {bench_md_path}")
        # Drop the redundant Model column since the card is already for one model
        return header[1:], [r[1:] for r in matched]

    if spec.section_kind == "o2":
        sec_idx = next((i for i, l in enumerate(lines) if l.startswith("**O2.")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '**O2.' table in {bench_md_path}")
        header, rows = _extract_markdown_table(lines, sec_idx + 1)
        if not header or not rows:
            raise ValueError(f"Could not find §O2 table in {bench_md_path}")
        return header, rows

    if spec.section_kind == "r2":
        sec_idx = next((i for i, l in enumerate(lines) if l.startswith("**R2.")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '**R2.' table in {bench_md_path}")
        header, rows = _extract_markdown_table(lines, sec_idx + 1)
        if not header or not rows:
            raise ValueError(f"Could not find §R2 table in {bench_md_path}")
        return header, rows

    if spec.section_kind == "t1":
        sec_idx = next((i for i, l in enumerate(lines) if l.startswith("**T1.")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '**T1.' table in {bench_md_path}")
        header, rows = _extract_markdown_table(lines, sec_idx + 1)
        if not header or not rows:
            raise ValueError(f"Could not find §T1 table in {bench_md_path}")
        return header, rows

    raise ValueError(f"Unsupported benchmark section_kind: {spec.section_kind!r}")


def format_markdown_table(header: list[str], rows: list[list[str]]) -> str:
    align = [":---"] + [":---:" for _ in header[1:]]
    out = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Upstream License / Revision Discovery
# ---------------------------------------------------------------------------


def resolve_legal_files(
    entry: ModelEntry,
    hf_models_dirs: list[Path],
    hf_bin: str,
    license_cache_dir: Path,
    apache_template_path: Path,
) -> tuple[Path | None, str | None, Path | None]:
    """Locate or fetch LICENSE and NOTICE files.

    Returns (license_path, license_origin, notice_path), where license_origin is
    "upstream" or "standard_apache_2_0" (or None).
    Every Apache-2.0 repo is guaranteed to ship a LICENSE file: upstream's own
    LICENSE when present (checked locally or fetched read-only via `hf download`),
    otherwise the canonical Apache-2.0 text from `scripts/hf_cards/LICENSE-APACHE-2.0`.
    """
    lic_path: Path | None = None
    lic_origin: str | None = None
    notice_path: Path | None = None

    for base in hf_models_dirs:
        for dirname in entry.local_hf_dirs:
            d = base / dirname
            if not d.is_dir():
                continue
            if lic_path is None:
                for cand in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
                    p = d / cand
                    if p.is_file():
                        lic_path = p
                        lic_origin = "upstream"
                        break
            if notice_path is None:
                for cand in ("NOTICE", "NOTICE.txt"):
                    p = d / cand
                    if p.is_file():
                        notice_path = p
                        break

    # Fetch upstream LICENSE via read-only `hf download` when upstream ships one
    # but it is not present in local HF dirs (e.g. Qwen3.5 packed from unsloth BF16 GGUF).
    if lic_path is None and entry.has_upstream_license_file:
        cached_dir = license_cache_dir / entry.repo_name
        cached_lic = cached_dir / "LICENSE"
        if cached_lic.is_file() and cached_lic.stat().st_size > 0:
            lic_path = cached_lic
            lic_origin = "upstream"
        else:
            cached_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                hf_bin,
                "download",
                entry.upstream_repo,
                "LICENSE",
                "--local-dir",
                str(cached_dir),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
                if proc.returncode == 0 and cached_lic.is_file() and cached_lic.stat().st_size > 0:
                    lic_path = cached_lic
                    lic_origin = "upstream"
                else:
                    msg = (proc.stderr or proc.stdout).strip()
                    print(
                        f"  [warn] could not fetch upstream LICENSE from {entry.upstream_repo}: {msg}",
                        file=sys.stderr,
                    )
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(
                    f"  [warn] could not fetch upstream LICENSE from {entry.upstream_repo}: {exc}",
                    file=sys.stderr,
                )

    # Guarantee a LICENSE file for every Apache-2.0 repo
    if lic_path is None and entry.license.hf_id == "apache-2.0":
        if not apache_template_path.is_file():
            raise FileNotFoundError(
                f"Standard Apache-2.0 template missing at {apache_template_path}"
            )
        lic_path = apache_template_path
        lic_origin = "standard_apache_2_0"

    if lic_path is None and entry.license.hf_id == "other":
        raise FileNotFoundError(
            f"Upstream custom LICENSE file required for {entry.upstream_repo} "
            f"({entry.license.name}) could not be found locally or fetched."
        )

    return lic_path, lic_origin, notice_path


def load_upstream_revisions(artifacts_dir: Path, revisions_json: Path | None) -> dict[str, str]:
    """Load optional upstream commit revisions from JSON if available.

    Supports either `{repo_or_upstream: "<sha>"}` or `{"models": ...}` or a
    `files.json`-style list with `upstream_revision` fields.
    """
    candidates: list[Path] = []
    if revisions_json is not None:
        candidates.append(revisions_json)
    else:
        candidates.append(artifacts_dir / "revisions.json")
        candidates.append(artifacts_dir / "files.json")

    revs: dict[str, str] = {}
    for p in candidates:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{7,40}", v):
                    revs[k] = v
                elif isinstance(v, dict) and isinstance(v.get("revision"), str):
                    revs[k] = v["revision"]
        elif isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                rev = item.get("upstream_revision") or item.get("revision")
                key = item.get("repo") or item.get("upstream")
                if isinstance(key, str) and isinstance(rev, str):
                    revs[key] = rev
    return revs


# ---------------------------------------------------------------------------
# Artifact Validation & Card / Manifest Generation
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ValidatedFile:
    relpath: str
    local_path: Path
    size: int
    sha256: str
    git_blob_sha1: str
    kind: str  # "model" | "drafter_config" | "drafter_weights"
    profile: str | None = None
    header_info: AegonHeaderInfo | None = None
    smoke_snippet: str | None = None


@dataclasses.dataclass
class PreparedRepo:
    entry: ModelEntry
    full_repo_id: str
    artifacts_repo_dir: Path
    out_repo_dir: Path
    validated_files: list[ValidatedFile]
    upstream_revision: str | None
    license_src: Path | None
    license_origin: str | None
    notice_src: Path | None
    generated_files: list[tuple[str, Path]]  # (repo_relpath, local_path)


def render_model_card(
    entry: ModelEntry,
    full_repo_id: str,
    validated_files: list[ValidatedFile],
    bench_header: list[str],
    bench_rows: list[list[str]],
    has_license_file: bool,
    license_origin: str | None,
    has_notice_file: bool,
    upstream_revision: str | None,
    drafter_bench_header: list[str] | None = None,
    drafter_bench_rows: list[list[str]] | None = None,
) -> str:
    """Render Hugging Face model card README.md for one repo."""
    pipeline_tag = "image-text-to-text" if entry.vision else "text-generation"
    tags = [
        "aegon",
        "on-device",
        "android",
        "quantized",
        *entry.backends,
        *entry.extra_tags,
    ]
    # Deduplicate tags preserving order
    seen: set[str] = set()
    uniq_tags = [t for t in tags if not (t in seen or seen.add(t))]

    # YAML front matter
    yaml_lines = [
        "---",
        f"license: {entry.license.hf_id}",
    ]
    if entry.license.hf_license_name:
        yaml_lines.append(f"license_name: {entry.license.hf_license_name}")
    if entry.license.hf_license_link:
        link_val = entry.license.hf_license_link if has_license_file else entry.license.url
        yaml_lines.append(f"license_link: {link_val}")
    yaml_lines.extend(
        [
            f"base_model: {entry.upstream_repo}",
            "base_model_relation: quantized",
            "library_name: aegon",
            f"pipeline_tag: {pipeline_tag}",
            "tags:",
            *[f"  - {t}" for t in uniq_tags],
            "---",
        ]
    )

    backend_labels = {
        "vulkan": "Vulkan (Adreno GPU)",
        "hexagon": "Hexagon v75 NPU",
        "hybrid": "Hybrid (Vulkan prefill + Hexagon decode)",
    }
    supported_backends_str = ", ".join(backend_labels.get(b, b) for b in entry.backends)
    primary_file = validated_files[0].relpath
    for vf in validated_files:
        if vf.kind == "model" and vf.profile == "q4":
            primary_file = vf.relpath
            break

    lines: list[str] = []
    lines.extend(yaml_lines)
    lines.append("")
    lines.append(f"# {entry.display_name} (Aegon)")
    lines.append("")
    lines.append(
        f"Pre-packed `.aegon` v1 zero-copy archive(s) of "
        f"[`{entry.upstream_repo}`](https://huggingface.co/{entry.upstream_repo}) for "
        f"[Aegon]({AEGON_WEBSITE}), a zero-SDK on-device LLM inference engine for Android "
        f"(Snapdragon Adreno Vulkan + Hexagon v75 NPU). Architecture: {entry.arch_blurb} "
        f"Supported backends on Snapdragon 8 Gen 3 (S24 Ultra): {supported_backends_str}."
    )
    if entry.backend_notes:
        lines.append("")
        lines.append(f"> {entry.backend_notes}")

    # Upstream Attribution & License
    lines.append("")
    lines.append("## Upstream Attribution & License")
    lines.append("")
    rev_suffix = f" (revision `{upstream_revision}`)" if upstream_revision else ""
    lines.append(
        f"- **Base model:** [`{entry.upstream_repo}`](https://huggingface.co/{entry.upstream_repo}){rev_suffix}"
    )
    ws = entry.weights_source
    if ws.kind == "bf16_gguf" and ws.file:
        ws_details: list[str] = []
        if ws.revision:
            ws_details.append(f"revision `{ws.revision}`")
        if ws.sha256:
            ws_details.append(f"SHA-256 `{ws.sha256}`")
        ws_meta = f" ({', '.join(ws_details)})" if ws_details else ""
        lines.append(
            f"- **Weights source for packing:** `{ws.file}` from "
            f"[`{ws.repo}`](https://huggingface.co/{ws.repo}){ws_meta} — an unquantized, "
            f"lossless BF16 copy of `{entry.upstream_repo}`'s weights (used because "
            "`aegon-pack` reads this architecture from GGUF rather than safetensors)."
        )
    else:
        lines.append(
            f"- **Weights source for packing:** official upstream BF16 safetensors from "
            f"[`{ws.repo}`](https://huggingface.co/{ws.repo})."
        )
    lines.append(f"- **License:** [{entry.license.name}]({entry.license.url})")
    if has_license_file:
        if license_origin == "upstream":
            lines.append("- **Included license text:** see [`LICENSE`](./LICENSE) (copied verbatim from upstream).")
        else:
            lines.append(
                "- **Included license text:** see [`LICENSE`](./LICENSE) (standard Apache License 2.0 "
                "text; upstream declares `apache-2.0` in its model card without a standalone `LICENSE` file)."
            )
    if has_notice_file:
        lines.append("- **Included notice:** see [`NOTICE`](./NOTICE) (copied verbatim from upstream).")
    if entry.license.notes:
        lines.append(f"- **Terms note:** {entry.license.notes}")
    if entry.drafter:
        lines.append(
            f"- **Drafter weights:** [`{entry.drafter.upstream_repo}`]"
            f"(https://huggingface.co/{entry.drafter.upstream_repo})"
        )
    if entry.vision:
        lines.append(
            f"- **Embedded vision encoder (`mmproj`):** `{entry.vision.mmproj_file}` from "
            f"[`{entry.vision.mmproj_upstream_repo}`]"
            f"(https://huggingface.co/{entry.vision.mmproj_upstream_repo}) "
            f"(SHA-256 `{entry.vision.mmproj_sha256}`), embedded directly inside each `.aegon` "
            "archive via `aegon-pack --mmproj`."
        )

    # Files Table
    lines.append("")
    lines.append("## Files")
    lines.append("")
    file_rows: list[list[str]] = []
    for vf in validated_files:
        role = f"`{vf.profile}` model" if vf.kind == "model" and vf.profile else vf.kind
        file_rows.append(
            [
                f"`{vf.relpath}`",
                role,
                f"`{vf.size:,}`",
                human_bytes(vf.size),
                f"`{vf.sha256}`",
            ]
        )
    lines.append(
        format_markdown_table(
            ["File", "Profile / Role", "Exact Bytes", "Size", "SHA-256"],
            file_rows,
        )
    )
    lines.append("")
    lines.append("Machine-readable checksums and metadata are also published in [`manifest.json`](./manifest.json).")

    # Quantization Profiles
    lines.append("")
    lines.append("## Quantization Profiles")
    lines.append("")
    for prof in entry.files:
        if prof in PROFILE_EXPLANATIONS:
            lines.append(f"- {PROFILE_EXPLANATIONS[prof]}")
    lines.append(f"- **Weights source:** Packed from {entry.weights_source.description}.")
    lines.append(
        "- All `.aegon` v1 archives align every tensor on 128-byte boundaries with the "
        "config and tokenizer embedded for zero-copy `mmap` startup."
    )

    # Verified S24 Ultra Benchmarks
    lines.append("")
    lines.append("## Verified S24 Ultra Benchmarks")
    lines.append("")
    lines.append(
        f"Measured on **Samsung Galaxy S24 Ultra (SM-S928U1)** — Snapdragon 8 Gen 3 "
        f"(Adreno 750 Vulkan 1.3 + Hexagon v75 NPU, `--temp 0`, zero proprietary vendor SDKs). "
        f"Quoted directly from `BENCHMARKS.md` {entry.benchmark.section_ref}."
    )
    if entry.benchmark.section_kind == "o1":
        lines.append(
            "(`Prose`, `Needle`, and `Needle_long` columns report `plain / spec` decode tok/s "
            "with n-gram speculative decoding, `160` new tokens, `--max-ctx 2048`.)"
        )
    if entry.benchmark.gguf_origin_note:
        lines.append("")
        lines.append(
            "> **Note on pack origin:** The S24 Ultra numbers below were measured on `.aegon` "
            "packs of the same quantization profile built from the upstream GGUF `Q4_K_M`, "
            f"whereas the `.aegon` files in this repository are packed from "
            f"{entry.weights_source.description} (avoiding double quantization)."
        )
    lines.append("")
    lines.append(format_markdown_table(bench_header, bench_rows))

    if entry.drafter_benchmark is not None and drafter_bench_header and drafter_bench_rows:
        lines.append("")
        lines.append(
            f"### Companion DSpark Drafter on Vulkan (`BENCHMARKS.md` {entry.drafter_benchmark.section_ref})"
        )
        lines.append("")
        lines.append(
            "Greedy decode tok/s (`--temp 0`, 256 new tokens, `--max-ctx 2048`, medians of 3 pairs) "
            "comparing plain Vulkan decode (`AEGON_SPECULATIVE=0`) against `LFM3-1.7B-DSpark` on "
            "a hot/charging S24 Ultra (cool 1,000 MHz code pair: `43.4 -> 67.9 tok/s`). "
            "Peak RSS rises from `1,187 MiB` plain to `1,531 MiB` with DSpark (`+344 MiB`, §T3); "
            "outputs were byte-identical across all 37 plain/DSpark pairs (§T4)."
        )
        lines.append("")
        lines.append(format_markdown_table(drafter_bench_header, drafter_bench_rows))
        lines.append("")
        lines.append(
            "¹ GPU limit dipped to 366 MHz when the DSpark run started vs. 500–1,000 MHz "
            "for its plain partner; kept in the medians (see `BENCHMARKS.md` §T1)."
        )

    # Vision & Drafter Notes
    lines.append("")
    lines.append("## Vision & Speculative Decoding")
    lines.append("")
    if entry.vision:
        lines.append(
            "- **Vision:** Supported out of the box. The vision encoder weights are embedded "
            "inside each `.aegon` file (no separate `mmproj` file download required)."
        )
    else:
        lines.append("- **Vision:** Text-only model (no vision encoder).")
    if entry.drafter:
        lines.append(f"- **Drafter (`{entry.drafter.kind}`):** {entry.drafter.description}")
        if entry.drafter.kind == "lfm3_dspark":
            lines.append(
                "  Aegon Bench downloads the `drafter/` files automatically alongside the model "
                "and attaches DSpark on Vulkan GPU (skipping it on Hexagon and Hybrid to save "
                "344 MiB RAM); with `aegon-cli`, pass `--backend vulkan --draft-model ./drafter`."
            )
        else:
            lines.append(
                "  Aegon Bench downloads the `drafter/` files automatically alongside the model; "
                "with `aegon-cli`, pass `--draft-model ./drafter`."
            )
    elif entry.drafter_omission_note:
        lines.append(f"- **Drafter:** {entry.drafter_omission_note}")
    else:
        lines.append(
            "- **Drafter:** No companion neural drafter; built-in n-gram speculative "
            "decoding (`AEGON_SPECULATIVE=1`) is supported automatically."
        )

    # Usage
    lines.append("")
    lines.append("## Usage")
    lines.append("")
    if entry.in_app_catalog:
        lines.append("### Aegon Bench (Android)")
        lines.append("")
        lines.append(
            f"Open **Aegon Bench** (see [{AEGON_WEBSITE}]({AEGON_WEBSITE})), go to **Models**, "
            f"and pick **{entry.display_name}** from the catalog. The app downloads the pre-packed "
            "`.aegon` directly with SHA-256 verification (no on-device GGUF conversion)."
        )
        lines.append("")
    lines.append("### CLI (`aegon-cli`)")
    lines.append("")
    cli_lines = [
        "```bash",
        f"# Download from https://huggingface.co/{full_repo_id}",
        f'aegon-cli {primary_file} "What is the capital of France? Answer in one sentence." --backend vulkan',
    ]
    if "hexagon" in entry.backends:
        cli_lines.append(
            f'aegon-cli {primary_file} "What is the capital of France? Answer in one sentence." --backend hexagon'
        )
    if entry.drafter:
        cli_lines.append(
            f'aegon-cli {primary_file} "Explain how Vulkan compute shaders work." --backend vulkan --draft-model ./drafter'
        )
    if entry.vision:
        cli_lines.append(
            f'aegon-cli {primary_file} "Describe this image." --backend vulkan --image photo.ppm'
        )
    cli_lines.append("```")
    lines.extend(cli_lines)
    lines.append("")

    return "\n".join(lines)


def build_manifest(
    entry: ModelEntry,
    full_repo_id: str,
    validated_files: list[ValidatedFile],
    upstream_revision: str | None,
) -> dict[str, Any]:
    """Build manifest.json payload per schema v1."""
    ws = entry.weights_source
    weights_source_obj: dict[str, Any] = {
        "kind": ws.kind,
        "repo": ws.repo,
    }
    if ws.file is not None:
        weights_source_obj["file"] = ws.file
    if ws.revision is not None:
        weights_source_obj["revision"] = ws.revision
    if ws.sha256 is not None:
        weights_source_obj["sha256"] = ws.sha256

    upstream_obj: dict[str, Any] = {
        "repo": entry.upstream_repo,
        "license": entry.license.name,
        "weights_source": weights_source_obj,
    }
    if upstream_revision:
        upstream_obj["revision"] = upstream_revision

    files_list: list[dict[str, Any]] = []
    for vf in validated_files:
        item: dict[str, Any] = {
            "path": vf.relpath,
            "bytes": vf.size,
            "sha256": vf.sha256,
            "kind": vf.kind,
        }
        if vf.profile is not None:
            item["profile"] = vf.profile
        files_list.append(item)

    drafter_obj: dict[str, Any] | None = None
    if entry.drafter is not None:
        drafter_obj = {
            "kind": entry.drafter.kind,
            "dir": "drafter",
            "upstream_repo": entry.drafter.upstream_repo,
            "config": entry.drafter.config_relpath,
            "weights": entry.drafter.weights_relpath,
        }

    return {
        "schema": 1,
        "repo": full_repo_id,
        "upstream": upstream_obj,
        "files": files_list,
        "vision": entry.vision is not None,
        "drafter": drafter_obj,
        "backends": list(entry.backends),
        "generated_by": "scripts/publish-hf.py",
    }


# ---------------------------------------------------------------------------
# Hugging Face Hub CLI + API Integration (never prints token)
# ---------------------------------------------------------------------------


def resolve_hf_token(hf_bin: str) -> str | None:
    """Read HF token from env, `hf auth token`, or local cache. NEVER print it."""
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()

    try:
        proc = subprocess.run(
            [hf_bin, "auth", "token"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            tok = proc.stdout.strip()
            if tok and "\n" not in tok and " " not in tok:
                return tok
    except OSError:
        pass

    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_file = hf_home / "token"
    if token_file.is_file():
        try:
            tok = token_file.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        except OSError:
            pass
    return None


def verify_hf_auth(token: str, org: str) -> tuple[str, str]:
    """Verify HF token via /api/whoami-v2 and check membership/write access in `org`.

    Returns (username, role_in_org). Never prints the token.
    """
    url = f"https://{HF_API_HOST}/api/whoami-v2"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": "aegon-publish-hf/1",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"HF authentication check failed (HTTP {exc.code}: {exc.reason}). "
            "Re-run `hf auth login`."
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"HF authentication check failed: {exc.reason}") from exc

    username = str(info.get("name") or "")
    if not username:
        raise RuntimeError("HF whoami-v2 response missing username; re-run `hf auth login`.")

    if org.lower() == username.lower():
        return username, "owner"

    orgs = info.get("orgs") or []
    for o in orgs:
        if isinstance(o, dict) and str(o.get("name") or "").lower() == org.lower():
            role = str(o.get("roleInOrg") or "member")
            if role.lower() not in ("admin", "write"):
                raise RuntimeError(
                    f"Authenticated as '{username}' in org '{org}' with role '{role}' "
                    "(need 'write' or 'admin' to publish)."
                )
            return username, role

    known = [str(o.get("name")) for o in orgs if isinstance(o, dict) and o.get("name")]
    raise RuntimeError(
        f"Authenticated as '{username}', which does not belong to org '{org}' "
        f"(orgs: {', '.join(known) if known else 'none'})."
    )


@dataclasses.dataclass
class RemoteFileInfo:
    rfilename: str
    size: int | None
    lfs_sha256: str | None
    blob_id: str | None


@dataclasses.dataclass
class RemoteRepoState:
    private: bool | None
    files: dict[str, RemoteFileInfo]


def fetch_remote_repo_state(repo_id: str, token: str | None) -> RemoteRepoState | None:
    """Query HF API for repo visibility + siblings + LFS metadata. Returns None on 404."""
    url = f"https://{HF_API_HOST}/api/models/{urllib.parse.quote(repo_id, safe='/')}?blobs=true"
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != HF_API_HOST:
        raise ValueError(f"Refusing to send HF API request to unexpected URL: {url}")

    headers = {"Accept": "application/json", "User-Agent": "aegon-publish-hf/1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise RuntimeError(f"HF API GET {repo_id} failed with HTTP {exc.code}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"HF API GET {repo_id} failed: {exc.reason}") from exc

    siblings = payload.get("siblings") or []
    out: dict[str, RemoteFileInfo] = {}
    for s in siblings:
        if not isinstance(s, dict) or not isinstance(s.get("rfilename"), str):
            continue
        rfn = s["rfilename"]
        lfs = s.get("lfs") if isinstance(s.get("lfs"), dict) else {}
        size = s.get("size")
        if size is None and isinstance(lfs.get("size"), int):
            size = lfs["size"]
        lfs_sha = lfs.get("sha256") or lfs.get("oid")
        blob_id = s.get("blobId")
        out[rfn] = RemoteFileInfo(
            rfilename=rfn,
            size=size if isinstance(size, int) else None,
            lfs_sha256=lfs_sha if isinstance(lfs_sha, str) else None,
            blob_id=blob_id if isinstance(blob_id, str) else None,
        )
    is_priv = payload.get("private")
    return RemoteRepoState(private=is_priv if isinstance(is_priv, bool) else None, files=out)


def fetch_remote_repo_files(repo_id: str, token: str | None) -> dict[str, RemoteFileInfo] | None:
    """Convenience wrapper returning just the sibling map (or None on 404)."""
    state = fetch_remote_repo_state(repo_id, token)
    return state.files if state is not None else None


def remote_matches_local(
    remote: RemoteFileInfo | None,
    size: int,
    sha256: str,
    git_blob_sha1: str,
) -> bool:
    """Return True if remote file already matches local file byte-for-byte."""
    if remote is None:
        return False
    if remote.size is not None and remote.size != size:
        return False
    if remote.lfs_sha256 is not None:
        return remote.lfs_sha256.lower() == sha256.lower()
    if remote.blob_id is not None:
        return remote.blob_id.lower() == git_blob_sha1.lower()
    return False


def build_repo_upload_plan(
    prep: PreparedRepo,
    hf_bin: str,
    private: bool,
) -> tuple[list[str], list[tuple[str, Path, list[str]]]]:
    """Return (create_cmd, [(repo_relpath, local_path, upload_cmd), ...]) in upload order:
    1. create repo
    2. LICENSE, NOTICE, README.md, manifest.json
    3. drafter files
    4. large `.aegon` model files
    """
    vis_flag = "--private" if private else "--public"
    create_cmd = [
        hf_bin,
        "repos",
        "create",
        prep.full_repo_id,
        "--type",
        "model",
        vis_flag,
        "--exist-ok",
    ]

    ordered_uploads: list[tuple[str, Path, str]] = []
    # Metadata first (LICENSE, NOTICE, README.md, manifest.json)
    for relpath, local_path in prep.generated_files:
        ordered_uploads.append((relpath, local_path, f"Update {relpath}"))
    # Drafter files next
    for vf in prep.validated_files:
        if vf.kind in ("drafter_config", "drafter_weights"):
            ordered_uploads.append((vf.relpath, vf.local_path, f"Upload {vf.relpath}"))
    # Large `.aegon` model archives last
    for vf in prep.validated_files:
        if vf.kind == "model":
            ordered_uploads.append((vf.relpath, vf.local_path, f"Upload {vf.relpath}"))

    upload_steps: list[tuple[str, Path, list[str]]] = []
    for relpath, local_path, msg in ordered_uploads:
        cmd = [
            hf_bin,
            "upload",
            prep.full_repo_id,
            str(local_path),
            relpath,
            "--type",
            "model",
        ]
        if private:
            cmd.append("--private")
        cmd.extend(["--commit-message", msg])
        upload_steps.append((relpath, local_path, cmd))
    return create_cmd, upload_steps


def run_hf_cmd(cmd: list[str]) -> None:
    print(f"  $ {shlex.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {shlex.join(cmd)}")


# ---------------------------------------------------------------------------
# Model Selection & CLI
# ---------------------------------------------------------------------------


def select_models(requested: list[str] | None, include_wave2: bool) -> list[ModelEntry]:
    if not requested:
        max_wave = 2 if include_wave2 else 1
        return [m for m in MODEL_REGISTRY if m.wave <= max_wave]

    by_key: dict[str, ModelEntry] = {}
    for m in MODEL_REGISTRY:
        for k in (m.id, m.repo_name, m.display_name, m.display_name.replace(" ", "-")):
            by_key[k.lower()] = m

    selected: list[ModelEntry] = []
    seen_ids: set[str] = set()
    unknown: list[str] = []
    for raw in requested:
        entry = by_key.get(raw.strip().lower())
        if entry is None:
            unknown.append(raw)
        elif entry.id not in seen_ids:
            seen_ids.add(entry.id)
            selected.append(entry)

    if unknown:
        valid = ", ".join(f"{m.id} (wave {m.wave})" for m in MODEL_REGISTRY)
        raise SystemExit(f"ERROR: unknown model id(s): {', '.join(unknown)}\nValid ids: {valid}")
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = detect_repo_roots()[0]
    default_bench = str(repo_root / "BENCHMARKS.md")
    wave1_ids = ", ".join(m.id for m in MODEL_REGISTRY if m.wave == 1)
    wave2_ids = ", ".join(m.id for m in MODEL_REGISTRY if m.wave == 2)

    p = argparse.ArgumentParser(
        description=(
            "Validate, generate cards/manifests for, and publish AegonInfer `.aegon` "
            "models to Hugging Face."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            f"Wave 1 model ids (default): {wave1_ids}\n"
            f"Wave 2 model ids (excluded by default): {wave2_ids}\n"
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate files, write README.md/manifest.json, print `hf` commands and summary without uploading.",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="ID",
        help="Model id(s) or repo name(s) to process (default: all Wave 1 dense models).",
    )
    p.add_argument(
        "--org",
        default=DEFAULT_ORG,
        help=f"Hugging Face organization/namespace (default: {DEFAULT_ORG}).",
    )
    vis = p.add_mutually_exclusive_group()
    vis.add_argument(
        "--private",
        dest="private",
        action="store_true",
        default=True,
        help="Create Hugging Face repos as private (default).",
    )
    vis.add_argument(
        "--public",
        dest="private",
        action="store_false",
        help="Create Hugging Face repos as public.",
    )
    p.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(DEFAULT_ARTIFACTS_DIR),
        help=f"Directory containing per-repo `.aegon` and drafter artifacts (default: {DEFAULT_ARTIFACTS_DIR}).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write generated README.md, manifest.json, and LICENSE (default: <artifacts-dir>/<repo>/).",
    )
    p.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip greedy Vulkan GPU smoke tests via aegon-cli.",
    )
    p.add_argument(
        "--vk-device",
        type=int,
        default=0,
        help="Vulkan GPU index for AEGON_VK_DEVICE during smoke tests (default: 0).",
    )
    p.add_argument(
        "--aegon-cli",
        type=Path,
        default=Path(DEFAULT_AEGON_CLI),
        help=f"Path to host `aegon-cli` binary (default: {DEFAULT_AEGON_CLI}).",
    )
    p.add_argument(
        "--bench-md",
        type=Path,
        default=Path(default_bench),
        help=f"Path to BENCHMARKS.md for S24 Ultra numbers (default: {default_bench}).",
    )
    p.add_argument(
        "--hf-bin",
        default=DEFAULT_HF_BIN,
        help=f"Path to Hugging Face CLI binary (default: {DEFAULT_HF_BIN}).",
    )
    p.add_argument(
        "--hf-models-dir",
        type=Path,
        default=None,
        help="Optional directory with local upstream HF snapshots for LICENSE/NOTICE discovery.",
    )
    p.add_argument(
        "--revisions-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping repo/upstream names to pinned upstream commit SHAs.",
    )
    p.add_argument(
        "--sha-cache",
        type=Path,
        default=None,
        help="Path to JSON SHA-256 cache file (default: <out-dir or artifacts-dir>/.sha256-cache.json).",
    )
    return p


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    selected = select_models(args.models, include_wave2=False)
    for m in selected:
        if m.wave > 1:
            print(
                f"[warn] '{m.id}' is a Wave {m.wave} MoE model (excluded from Wave 1 default).",
                file=sys.stderr,
            )

    artifacts_dir: Path = args.artifacts_dir
    out_root: Path = args.out_dir if args.out_dir is not None else artifacts_dir

    # Discover candidate local upstream HF model directories for LICENSE/NOTICE files
    hf_models_dirs: list[Path] = []
    if args.hf_models_dir is not None:
        hf_models_dirs.append(args.hf_models_dir)
    for root in detect_repo_roots():
        hf_models_dirs.append(root / ".local" / "models" / "hf")
        hf_models_dirs.append(root / ".local" / "models")
    if env_hf_models := os.environ.get("AEGON_HF_MODELS_DIR"):
        hf_models_dirs.append(Path(env_hf_models))

    # Phase 0: Pre-check that artifacts dir and every expected input file exist
    missing: list[str] = []
    if not artifacts_dir.is_dir():
        missing.append(f"artifacts directory does not exist: {artifacts_dir}")
    for entry in selected:
        repo_dir = artifacts_dir / entry.repo_name
        for _profile, fname in entry.files.items():
            fpath = repo_dir / fname
            if not fpath.is_file():
                missing.append(str(fpath))
        if entry.drafter is not None:
            for rel in (entry.drafter.config_relpath, entry.drafter.weights_relpath):
                dpath = repo_dir / rel
                if not dpath.is_file():
                    missing.append(str(dpath))

    if missing:
        print("ERROR: Missing required artifact(s); aborting before any generation or upload:", file=sys.stderr)
        for mpath in missing:
            print(f"  - {mpath}", file=sys.stderr)
        return 1

    # Phase 1: Parse BENCHMARKS.md up front (fail loudly if any benchmark lookup fails)
    bench_tables: dict[str, tuple[list[str], list[list[str]]]] = {}
    drafter_bench_tables: dict[str, tuple[list[str], list[list[str]]]] = {}
    for entry in selected:
        bench_tables[entry.id] = parse_benchmarks_for_model(args.bench_md, entry.benchmark)
        if entry.drafter_benchmark is not None:
            drafter_bench_tables[entry.id] = parse_benchmarks_for_model(
                args.bench_md, entry.drafter_benchmark
            )

    # Phase 2: Full validation (headers, drafters, SHA-256, GPU smoke) before uploading anything
    cache_path = args.sha_cache if args.sha_cache is not None else (out_root / ".sha256-cache.json")
    hash_cache = HashCache(cache_path)
    revisions = load_upstream_revisions(artifacts_dir, args.revisions_json)

    prepared: list[PreparedRepo] = []
    validation_errors: list[str] = []

    print(
        f"Validating {len(selected)} repo(s) from {artifacts_dir} "
        f"(org={args.org}, visibility={'private' if args.private else 'public'}, "
        f"smoke={'skip' if args.skip_smoke else f'vulkan:gpu{args.vk_device}'})..."
    )

    for entry in selected:
        full_repo_id = f"{args.org}/{entry.repo_name}"
        repo_dir = artifacts_dir / entry.repo_name
        out_repo_dir = out_root / entry.repo_name
        vfiles: list[ValidatedFile] = []
        repo_failed = False

        print(f"\n[{entry.id}] -> {full_repo_id}")

        # Validate `.aegon` model files
        for profile, fname in entry.files.items():
            fpath = repo_dir / fname
            try:
                hdr_info = validate_aegon_file(
                    path=fpath,
                    expected_arch_id=entry.expected_arch_id,
                    profile=profile,
                    expect_vision=entry.vision is not None,
                )
                size, sha256_hex, git_sha1 = hash_cache.hashes(fpath)
                smoke_snippet: str | None = None
                if not args.skip_smoke:
                    print(f"  smoke (GPU {args.vk_device}): {fname} ...", end=" ", flush=True)
                    smoke_snippet = run_gpu_smoke(args.aegon_cli, fpath, args.vk_device)
                    print(f"OK ({smoke_snippet!r})")
                else:
                    print(
                        f"  valid: {fname} ({human_bytes(size)}, arch={hdr_info.arch_name}, "
                        f"tensors={hdr_info.tensor_count}, vision={hdr_info.has_vision}, "
                        f"sha256={sha256_hex[:12]}...)"
                    )
                vfiles.append(
                    ValidatedFile(
                        relpath=fname,
                        local_path=fpath,
                        size=size,
                        sha256=sha256_hex,
                        git_blob_sha1=git_sha1,
                        kind="model",
                        profile=profile,
                        header_info=hdr_info,
                        smoke_snippet=smoke_snippet,
                    )
                )
            except Exception as exc:
                validation_errors.append(f"{entry.id}/{fname}: {exc}")
                repo_failed = True

        # Validate drafter files
        if entry.drafter is not None:
            cfg_path = repo_dir / entry.drafter.config_relpath
            wt_path = repo_dir / entry.drafter.weights_relpath
            try:
                validate_drafter_files(cfg_path, wt_path)
                cfg_size, cfg_sha, cfg_git = hash_cache.hashes(cfg_path)
                wt_size, wt_sha, wt_git = hash_cache.hashes(wt_path)
                print(
                    f"  valid drafter: {entry.drafter.config_relpath} ({cfg_size} B) + "
                    f"{entry.drafter.weights_relpath} ({human_bytes(wt_size)}, sha256={wt_sha[:12]}...)"
                )
                vfiles.append(
                    ValidatedFile(
                        relpath=entry.drafter.config_relpath,
                        local_path=cfg_path,
                        size=cfg_size,
                        sha256=cfg_sha,
                        git_blob_sha1=cfg_git,
                        kind="drafter_config",
                    )
                )
                vfiles.append(
                    ValidatedFile(
                        relpath=entry.drafter.weights_relpath,
                        local_path=wt_path,
                        size=wt_size,
                        sha256=wt_sha,
                        git_blob_sha1=wt_git,
                        kind="drafter_weights",
                    )
                )
            except Exception as exc:
                validation_errors.append(f"{entry.id}/drafter: {exc}")
                repo_failed = True

        if repo_failed:
            continue

        apache_template = Path(__file__).resolve().parent / "hf_cards" / "LICENSE-APACHE-2.0"
        license_cache_dir = out_root / ".upstream-licenses"
        try:
            lic_src, lic_origin, notice_src = resolve_legal_files(
                entry=entry,
                hf_models_dirs=hf_models_dirs,
                hf_bin=args.hf_bin,
                license_cache_dir=license_cache_dir,
                apache_template_path=apache_template,
            )
        except Exception as exc:
            validation_errors.append(f"{entry.id}/LICENSE: {exc}")
            continue

        upstream_rev = (
            revisions.get(entry.repo_name)
            or revisions.get(entry.upstream_repo)
            or revisions.get(entry.id)
            or entry.upstream_revision
        )
        prepared.append(
            PreparedRepo(
                entry=entry,
                full_repo_id=full_repo_id,
                artifacts_repo_dir=repo_dir,
                out_repo_dir=out_repo_dir,
                validated_files=vfiles,
                upstream_revision=upstream_rev,
                license_src=lic_src,
                license_origin=lic_origin,
                notice_src=notice_src,
                generated_files=[],
            )
        )

    hash_cache.save()

    if validation_errors:
        print("\nERROR: Validation failed; aborting and uploading NOTHING:", file=sys.stderr)
        for err in validation_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    # Phase 3: Write LICENSE / NOTICE (if upstream has them), README.md, and manifest.json
    for prep in prepared:
        prep.out_repo_dir.mkdir(parents=True, exist_ok=True)
        generated: list[tuple[str, Path]] = []

        has_license_file = False
        if prep.license_src is not None:
            lic_dst = prep.out_repo_dir / "LICENSE"
            if prep.license_src.resolve() != lic_dst.resolve():
                shutil.copyfile(prep.license_src, lic_dst)
            generated.append(("LICENSE", lic_dst))
            has_license_file = True

        has_notice_file = False
        if prep.notice_src is not None:
            notice_dst = prep.out_repo_dir / "NOTICE"
            if prep.notice_src.resolve() != notice_dst.resolve():
                shutil.copyfile(prep.notice_src, notice_dst)
            generated.append(("NOTICE", notice_dst))
            has_notice_file = True

        b_hdr, b_rows = bench_tables[prep.entry.id]
        db_hdr, db_rows = drafter_bench_tables.get(prep.entry.id, (None, None))
        readme_text = render_model_card(
            entry=prep.entry,
            full_repo_id=prep.full_repo_id,
            validated_files=prep.validated_files,
            bench_header=b_hdr,
            bench_rows=b_rows,
            has_license_file=has_license_file,
            license_origin=prep.license_origin,
            has_notice_file=has_notice_file,
            upstream_revision=prep.upstream_revision,
            drafter_bench_header=db_hdr,
            drafter_bench_rows=db_rows,
        )
        readme_path = prep.out_repo_dir / "README.md"
        readme_path.write_text(readme_text, encoding="utf-8")
        generated.append(("README.md", readme_path))

        manifest = build_manifest(
            entry=prep.entry,
            full_repo_id=prep.full_repo_id,
            validated_files=prep.validated_files,
            upstream_revision=prep.upstream_revision,
        )
        manifest_path = prep.out_repo_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        generated.append(("manifest.json", manifest_path))

        prep.generated_files = generated

    # Phase 4: Dry-run output OR live upload + remote verification
    if args.dry_run:
        print("\n=== DRY RUN: planned `hf` commands ===")
        for prep in prepared:
            create_cmd, upload_steps = build_repo_upload_plan(prep, args.hf_bin, args.private)
            print(f"\n# {prep.full_repo_id} (generated cards in {prep.out_repo_dir})")
            print(shlex.join(create_cmd))
            for _rel, _local, cmd in upload_steps:
                print(shlex.join(cmd))

        print("\n=== DRY RUN SUMMARY ===")
        summary_rows: list[list[str]] = []
        grand_total = 0
        for prep in prepared:
            repo_bytes = sum(vf.size for vf in prep.validated_files)
            grand_total += repo_bytes
            model_count = sum(1 for vf in prep.validated_files if vf.kind == "model")
            drafter_label = prep.entry.drafter.kind if prep.entry.drafter else "none"
            smoke_label = "skipped" if args.skip_smoke else f"PASS (GPU {args.vk_device})"
            lic_label = prep.entry.license.hf_id + (" + LICENSE" if prep.license_src else "")
            summary_rows.append(
                [
                    prep.full_repo_id,
                    "private" if args.private else "public",
                    str(model_count),
                    drafter_label,
                    "yes" if prep.entry.vision else "no",
                    human_bytes(repo_bytes),
                    lic_label,
                    smoke_label,
                ]
            )
        print(
            format_markdown_table(
                ["Repo", "Visibility", "Packs", "Drafter", "Vision", "Artifact Size", "License", "Smoke"],
                summary_rows,
            )
        )
        print(f"\nTotal artifact payload across {len(prepared)} repo(s): {human_bytes(grand_total)} ({grand_total:,} bytes)")
        return 0

    # Live upload mode
    if not shutil.which(args.hf_bin) and not Path(args.hf_bin).is_file():
        print(f"ERROR: hf CLI not found at {args.hf_bin}", file=sys.stderr)
        return 1

    token = resolve_hf_token(args.hf_bin)
    if not token:
        print(
            "ERROR: No Hugging Face token found. Run `hf auth login` (or set HF_TOKEN) first.",
            file=sys.stderr,
        )
        return 1

    try:
        username, role = verify_hf_auth(token, args.org)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Authenticated to Hugging Face as '{username}' (org '{args.org}': {role}).")

    print("\n=== UPLOADING TO HUGGING FACE ===")
    for prep in prepared:
        print(f"\n>>> Publishing {prep.full_repo_id}")
        create_cmd, upload_steps = build_repo_upload_plan(prep, args.hf_bin, args.private)
        run_hf_cmd(create_cmd)

        # Inspect existing remote state for idempotent re-runs
        remote_state = fetch_remote_repo_state(prep.full_repo_id, token)
        remote_files = remote_state.files if remote_state is not None else {}
        if remote_state is not None and remote_state.private is not None and remote_state.private != args.private:
            cur_vis = "private" if remote_state.private else "public"
            want_flag = "--private" if args.private else "--public"
            print(
                f"  [note] {prep.full_repo_id} already exists as {cur_vis} (`hf repos create` "
                f"preserves existing visibility). To change it, run:\n"
                f"         {shlex.join([args.hf_bin, 'repos', 'settings', prep.full_repo_id, '--type', 'model', want_flag])}"
            )

        # Compute local hashes for generated metadata files too so skipping is exact
        local_meta: dict[str, tuple[int, str, str]] = {}
        for vf in prep.validated_files:
            local_meta[vf.relpath] = (vf.size, vf.sha256, vf.git_blob_sha1)
        for relpath, lpath in prep.generated_files:
            local_meta[relpath] = hash_cache.hashes(lpath)

        for relpath, _local_path, cmd in upload_steps:
            size, sha256_hex, git_sha1 = local_meta[relpath]
            if remote_matches_local(remote_files.get(relpath), size, sha256_hex, git_sha1):
                print(f"  [skip] {relpath} already matches remote ({size:,} B)")
                continue
            run_hf_cmd(cmd)

        # Post-upload verification via HF API
        print(f"  Verifying remote files on {prep.full_repo_id}...")
        verified = fetch_remote_repo_files(prep.full_repo_id, token)
        if verified is None:
            raise RuntimeError(f"Post-upload verification failed: {prep.full_repo_id} returned 404")

        verify_errors: list[str] = []
        for relpath, (size, sha256_hex, git_sha1) in local_meta.items():
            rinfo = verified.get(relpath)
            if rinfo is None:
                verify_errors.append(f"missing on remote: {relpath}")
            elif not remote_matches_local(rinfo, size, sha256_hex, git_sha1):
                verify_errors.append(
                    f"mismatch for {relpath}: local=({size} B, sha256={sha256_hex[:12]}..., "
                    f"blob={git_sha1[:12]}...) vs remote=({rinfo.size} B, "
                    f"lfs={rinfo.lfs_sha256}, blob={rinfo.blob_id})"
                )
        if verify_errors:
            print(f"ERROR: Remote verification failed for {prep.full_repo_id}:", file=sys.stderr)
            for verr in verify_errors:
                print(f"  - {verr}", file=sys.stderr)
            return 1
        print(f"  Verified {len(local_meta)}/{len(local_meta)} files on {prep.full_repo_id} OK.")

    hash_cache.save()
    print(f"\nPublished and verified {len(prepared)} repo(s) cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
