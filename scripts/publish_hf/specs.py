from __future__ import annotations

import dataclasses
import os
import shutil

SMOKE_PROMPT = "What is the capital of France? Answer in one sentence."
SMOKE_EXPECTED_SUBSTRING = "Paris"
DEFAULT_ORG = "AegonInfer"
DEFAULT_ARTIFACTS_DIR = os.environ.get("AEGON_HF_ARTIFACTS_DIR", ".local/packs/hf-wave1")
DEFAULT_AEGON_CLI = os.environ.get("AEGON_CLI", "target/release/aegon-cli")
DEFAULT_HF_BIN = os.environ.get("HF_BIN") or shutil.which("hf") or os.path.expanduser("~/.local/bin/hf")
AEGON_WEBSITE = "https://aegoninfer.dev"
HF_API_HOST = "huggingface.co"


@dataclasses.dataclass(frozen=True)
class DrafterSpec:
    kind: str
    config_relpath: str
    weights_relpath: str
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
    hf_id: str
    url: str
    hf_license_name: str | None = None
    hf_license_link: str | None = None
    notes: str | None = None


@dataclasses.dataclass(frozen=True)
class BenchmarkQuoteSpec:
    section_kind: str
    section_ref: str
    lookup_key: str
    gguf_origin_note: bool = False


@dataclasses.dataclass(frozen=True)
class WeightsSource:
    kind: str
    repo: str
    description: str
    file: str | None = None
    revision: str | None = None
    sha256: str | None = None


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
    files: dict[str, str]
    drafter: DrafterSpec | None
    vision: VisionSpec | None
    backends: tuple[str, ...]
    backend_notes: str | None
    benchmark: BenchmarkQuoteSpec
    extra_tags: tuple[str, ...] = ()
    drafter_omission_note: str | None = None
    in_app_catalog: bool = True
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

OPENMDW_1_1 = LicenseSpec(
    name="OpenMDW-1.1",
    hf_id="other",
    url="https://openmdw.ai/license/1-1/",
    hf_license_name="openmdw-1.1",
    hf_license_link="https://openmdw.ai/license/1-1/",
    notes="See the upstream OpenMDW-1.1 license at https://openmdw.ai/license/1-1/ for complete terms.",
)

MODEL_REGISTRY: tuple[ModelEntry, ...] = (
    ModelEntry(
        id="lfm3-1.7b",
        wave=1,
        repo_name="LFM3-1.7B-S-aegon",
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
        files={"q4": "LFM3-1.7B-S.aegon"},
        drafter=DrafterSpec(
            kind="lfm3_dspark",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/model.safetensors",
            upstream_repo="LiquidAI/LFM3-1.7B-DSpark",
            description=(
                "Official Liquid AI DSpark speculative drafter from "
                "`LiquidAI/LFM3-1.7B-DSpark` (`drafter/config.json` + "
                "`drafter/model.safetensors`). Used on Vulkan GPU (+344 MiB peak RSS on "
                "S24 Ultra, drafting up to 7 tokens per round); skipped on Hexagon, "
                "where built-in n-gram drafting runs instead."
            ),
        ),
        vision=None,
        backends=("vulkan", "hexagon"),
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
        repo_name="MiniCPM5-2B-S-aegon",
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
        files={"q4": "MiniCPM5-2B-S.aegon"},
        drafter=None,
        vision=None,
        backends=("vulkan", "hexagon"),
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
        repo_name="Granite-4.2-3B-S-aegon",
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
        files={"q4": "Granite-4.2-3B-S.aegon"},
        drafter=DrafterSpec(
            kind="dflash",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/model.safetensors",
            upstream_repo="intel-ai/granite-4.2-3b-speculator.dflash",
            description=(
                "Apache-2.0 DFlash v1 speculative drafter from "
                "`intel-ai/granite-4.2-3b-speculator.dflash` (`drafter/config.json` + "
                "`drafter/model.safetensors`). Runs on Hexagon NPU and Vulkan GPU "
                "(+50 MiB NPU RSS on S24 Ultra, 1.24x-2.14x decode speedup, lossless)."
            ),
        ),
        vision=None,
        backends=("vulkan", "hexagon"),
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
        id="granite-4.2-8b-m",
        wave=2,
        repo_name="Granite-4.2-8B-M-aegon",
        display_name="Granite 4.2 8B (M)",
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
            "intermediate size 12800, vocab 100,352) packed with 2.5-bit dense FITQ."
        ),
        expected_arch_id=4,
        files={"fitq": "Granite-4.2-8B-M.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0",
            lookup_key="Granite 4.2 8B (M)",
            gguf_origin_note=False,
        ),
        extra_tags=("granite", "fitq"),
        in_app_catalog=False,
    ),
    ModelEntry(
        id="granite-4.2-8b",
        wave=1,
        repo_name="Granite-4.2-8B-L-aegon",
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
        files={"q4": "Granite-4.2-8B-L.aegon"},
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
        repo_name="Qwen3.5-2B-S-aegon",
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
            "q4": "Qwen3.5-2B-S.aegon",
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
        backends=("vulkan", "hexagon"),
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
        id="qwen3.5-4b-s",
        wave=2,
        repo_name="Qwen3.5-4B-S-aegon",
        display_name="Qwen3.5-4B (S)",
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
            "intermediate size 9216) with embedded vision encoder packed with FITQ."
        ),
        expected_arch_id=2,
        files={"fitq": "Qwen3.5-4B-S.aegon"},
        drafter=None,
        vision=VisionSpec(
            mmproj_upstream_repo="unsloth/Qwen3.5-4B-GGUF",
            mmproj_file="mmproj-F16.gguf",
            mmproj_sha256="cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0",
            lookup_key="Qwen3.5-4B",
            gguf_origin_note=True,
        ),
        extra_tags=("qwen3.5", "vision", "fitq"),
        in_app_catalog=False,
    ),
    ModelEntry(
        id="qwen3.5-4b",
        wave=1,
        repo_name="Qwen3.5-4B-M-aegon",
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
            "q4": "Qwen3.5-4B-M.aegon",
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
        backends=("vulkan", "hexagon"),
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
        id="gemma-4-e2b-s",
        wave=2,
        repo_name="Gemma-4-E2B-S-aegon",
        display_name="Gemma 4 E2B (S)",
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
            "Embeddings (PLE), and embedded vision encoder packed with FITQ."
        ),
        expected_arch_id=1,
        files={"fitq": "Gemma-4-E2B-S.aegon"},
        drafter=None,
        vision=VisionSpec(
            mmproj_upstream_repo="google/gemma-4-E2B-it-qat-q4_0-gguf",
            mmproj_file="gemma-4-E2B-it-mmproj.gguf",
            mmproj_sha256="021059cce659fe7f9170d5599761d7bbaf644b798dab9503aca30dc43e6beb14",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0",
            lookup_key="Gemma 4 E2B",
            gguf_origin_note=True,
        ),
        extra_tags=("gemma4", "vision", "fitq"),
        in_app_catalog=False,
    ),
    ModelEntry(
        id="gemma-4-e2b",
        wave=1,
        repo_name="Gemma-4-E2B-M-aegon",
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
            "q4": "Gemma-4-E2B-M.aegon",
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
        backends=("vulkan", "hexagon"),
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
        id="gemma-4-e4b-m",
        wave=2,
        repo_name="Gemma-4-E4B-M-aegon",
        display_name="Gemma 4 E4B (M)",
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
            "KV-sharing, and embedded vision encoder packed with FITQ."
        ),
        expected_arch_id=1,
        files={"fitq": "Gemma-4-E4B-M.aegon"},
        drafter=None,
        vision=VisionSpec(
            mmproj_upstream_repo="google/gemma-4-E4B-it-qat-q4_0-gguf",
            mmproj_file="gemma-4-E4B-it-mmproj.gguf",
            mmproj_sha256="7498a37cb619e55f2fcf87eb931f56e99389ed6d432e4c5c66110694c0d65578",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0",
            lookup_key="Gemma 4 E4B",
            gguf_origin_note=True,
        ),
        extra_tags=("gemma4", "vision", "fitq"),
        in_app_catalog=False,
    ),
    ModelEntry(
        id="gemma-4-e4b",
        wave=1,
        repo_name="Gemma-4-E4B-L-aegon",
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
            "q4": "Gemma-4-E4B-L.aegon",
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
        backends=("vulkan", "hexagon"),
        backend_notes=None,
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0 (combining §§2.C, H3, I1, L1, M1)",
            lookup_key="Gemma 4 E4B",
            gguf_origin_note=True,
        ),
        extra_tags=("gemma4", "vision", "speculative"),
    ),
    ModelEntry(
        id="nemotron-dory2.0-4b-s",
        wave=2,
        repo_name="Nemotron-Dory2.0-4B-S-aegon",
        display_name="Nemotron-Dory2.0-4B (S)",
        upstream_repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        upstream_revision="d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
            description="official upstream BF16 safetensors (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`)",
            revision="d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
        ),
        local_hf_dirs=("Nemotron-Dory2.0-4B", "nemotron-dory2-4b-bf16"),
        license=OPENMDW_1_1,
        has_upstream_license_file=False,
        arch_blurb=(
            "52-layer elastic looped hybrid decoder (14 input + 24 recurrent layers run "
            "1 to 4 times per token, 2 by default + 14 output; Gated DeltaProduct + "
            "Attention + ReLU² MLP) packed with FITQ."
        ),
        expected_arch_id=5,
        files={"fitq": "Nemotron-Dory2.0-4B-S.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=(
            "Runs 1 to 4 loops over the middle 24 layers per token (`--loops`, default `2`). "
            "More loops increase compute and state memory while weights stay fixed."
        ),
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0",
            lookup_key="Nemotron-Dory2.0-4B",
            gguf_origin_note=False,
        ),
        extra_tags=("dory2", "nemotron", "looped", "fitq"),
        in_app_catalog=False,
    ),
    ModelEntry(
        id="nemotron-dory2.0-4b",
        wave=2,
        repo_name="Nemotron-Dory2.0-4B-M-aegon",
        display_name="Nemotron-Dory2.0-4B",
        upstream_repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        upstream_revision="d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
            description="official upstream BF16 safetensors (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`)",
            revision="d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
        ),
        local_hf_dirs=("Nemotron-Dory2.0-4B", "nemotron-dory2-4b-bf16"),
        license=OPENMDW_1_1,
        has_upstream_license_file=False,
        arch_blurb=(
            "52-layer elastic looped hybrid decoder (14 input + 24 recurrent layers run "
            "1 to 4 times per token, 2 by default + 14 output; Gated DeltaProduct + "
            "Attention + ReLU² MLP)."
        ),
        expected_arch_id=5,
        files={"q4": "Nemotron-Dory2.0-4B-M.aegon"},
        drafter=None,
        vision=None,
        backends=("vulkan", "hexagon"),
        backend_notes=(
            "Runs 1 to 4 loops over the middle 24 layers per token (`--loops`, default `2`). "
            "More loops increase compute and state memory while weights stay fixed."
        ),
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0",
            lookup_key="Nemotron-Dory2.0-4B",
            gguf_origin_note=False,
        ),
        extra_tags=("dory2", "nemotron", "looped"),
        in_app_catalog=False,
    ),
    ModelEntry(
        id="qwen4-35b-a3b-m",
        wave=2,
        repo_name="Qwen4-35B-A3B-M-aegon",
        display_name="Qwen4-35B-A3B (M)",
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
            "with FITQ 2.0 routed experts streamed from storage and an unrotated Q4 trunk."
        ),
        expected_arch_id=3,
        files={"fitq": "Qwen4-35B-A3B-M.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=(
            "Routed experts are streamed from storage through an elastic two-tier cache "
            "with background pre-warming (`--prewarm-wait`); `t4hc` `Q4_G32` (`flags=0`) "
            "trunk enables native Hexagon HMX prefill."
        ),
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0",
            lookup_key="Qwen4-35B-A3B (M)",
            gguf_origin_note=False,
        ),
        extra_tags=("qwen4", "moe", "fitq"),
        in_app_catalog=False,
    ),
    ModelEntry(
        id="qwen4-35b-a3b",
        wave=2,
        repo_name="Qwen4-35B-A3B-L-aegon",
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
            "with FITQ 2.0 routed experts streamed from storage and an unrotated Q4 trunk."
        ),
        expected_arch_id=3,
        files={"fitq": "Qwen4-35B-A3B-L.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=(
            "Routed experts are streamed from storage through an elastic two-tier cache "
            "with background pre-warming (`--prewarm-wait`); `t4hc` `Q4_G32` (`flags=0`) "
            "trunk enables native Hexagon HMX prefill."
        ),
        benchmark=BenchmarkQuoteSpec(
            section_kind="scoreboard",
            section_ref="§0",
            lookup_key="Qwen4-35B-A3B",
            gguf_origin_note=False,
        ),
        extra_tags=("qwen4", "moe", "fitq"),
        in_app_catalog=False,
    ),
)

PROFILE_EXPLANATIONS: dict[str, str] = {
    "q4": (
        "**`q4`** — All trunk linear projections use symmetric group-32 4-bit SoA "
        "(`Q4_G32`, 4.5 bits/weight: packed 4-bit nibbles with 128-byte-aligned FP16 "
        "per-32-element scales for direct HVX/NEON/Vulkan loads). RMSNorm weights stay FP32."
    ),
    "fitq": (
        "**`fitq`** — FITQ 2.0 low-bit quantization profile: 2.5-bit Dense FITQ for dense "
        "models (such as `Granite-4.2-8B-M`), or mixed-precision MoE combining quantized "
        "routed experts (`.exps_fitq`, 4 KiB-aligned for direct I/O) with an unrotated "
        "`Q4_G32` (`flags=0`) MSE GPTQ trunk for native Hexagon HMX prefill."
    ),
    "q2_g64": (
        "**`q2_g64`** — MoE expert profile using MSE-clipped symmetric group-64 2-bit SoA "
        "(`Q2_G64`, 2.25 bits/weight) for routed experts and `Q4_G32` for shared layers."
    ),
}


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
