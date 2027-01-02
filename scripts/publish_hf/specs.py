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
class WeightsSource:
    kind: str
    repo: str
    file: str | None = None
    revision: str | None = None
    sha256: str | None = None


@dataclasses.dataclass(frozen=True)
class SiblingTierSpec:
    tier: str
    repo_name: str
    note: str


@dataclasses.dataclass(frozen=True)
class ModelEntry:
    id: str
    repo_name: str
    display_name: str
    tier: str
    family: str
    min_ram_gb: int
    is_moe: bool
    supports_loops: bool
    family_tags: tuple[str, ...]
    quant_summary: str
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
    extra_tags: tuple[str, ...] = ()
    siblings: tuple[SiblingTierSpec, ...] = ()
    former_file_names: tuple[str, ...] = ()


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
    notes="Commercial use below $10M USD annual revenue threshold; see `LICENSE`.",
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
        repo_name="LFM3-1.7B-XS-aegon",
        display_name="LFM3-1.7B",
        tier="XS",
        family="lfm3",
        min_ram_gb=6,
        is_moe=False,
        supports_loops=False,
        family_tags=("lfm3",),
        quant_summary="4-bit Q4_G32",
        upstream_repo="LiquidAI/LFM3-1.7B",
        upstream_revision="f72dfe953f534820b0cbbbff63b003fd2d43ced5",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="LiquidAI/LFM3-1.7B",
            revision="f72dfe953f534820b0cbbbff63b003fd2d43ced5",
        ),
        local_hf_dirs=("LFM3-1.7B",),
        license=LFM_1_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "24-layer short-convolution (`conv_L_cache=7`) + GQA decoder (16 Q / 4 KV heads, "
            "hidden size 2048, vocab 128,000) with companion DSpark speculative drafter."
        ),
        expected_arch_id=4,
        files={"q4": "LFM3-1.7B-XS.aegon"},
        drafter=DrafterSpec(
            kind="lfm3_dspark",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/model.safetensors",
            upstream_repo="LiquidAI/LFM3-1.7B-DSpark",
            description=(
                "Official Liquid AI DSpark speculative drafter from `LiquidAI/LFM3-1.7B-DSpark`, "
                "runs on Vulkan GPU; Hexagon uses built-in n-gram drafting."
            ),
        ),
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        former_file_names=("LFM3-1.7B-S.aegon",),
    ),
    ModelEntry(
        id="minicpm5-2b",
        repo_name="MiniCPM5-2B-XS-aegon",
        display_name="MiniCPM5-2B",
        tier="XS",
        family="minicpm5",
        min_ram_gb=6,
        is_moe=False,
        supports_loops=False,
        family_tags=("minicpm5",),
        quant_summary="4-bit Q4_G32",
        upstream_repo="openbmb/MiniCPM5-2B",
        upstream_revision="d51d4c66ed6602a87bb6db31e61f0517e04cac22",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="openbmb/MiniCPM5-2B",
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
        files={"q4": "MiniCPM5-2B-XS.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        former_file_names=("MiniCPM5-2B-S.aegon",),
    ),
    ModelEntry(
        id="minicpm5-15b-a2.5b-s",
        repo_name="MiniCPM5-15B-A2.5B-S-aegon",
        display_name="MiniCPM5-15B-A2.5B (S)",
        tier="S",
        family="minicpm5",
        min_ram_gb=8,
        is_moe=True,
        supports_loops=False,
        family_tags=("minicpm5",),
        quant_summary="FITQ 2.0 sparse MoE (compact 8 GB build)",
        upstream_repo="openbmb/MiniCPM5-15B-A2.5B",
        upstream_revision="060a32668a2363f99451509bac436c103e7c5268",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="openbmb/MiniCPM5-15B-A2.5B",
            revision="060a32668a2363f99451509bac436c103e7c5268",
        ),
        local_hf_dirs=("MiniCPM5-15B-A2.5B",),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "28-layer sparse MoE decoder (15B total / 2.5B active parameters; 160 routed experts "
            "plus shared expert) with routed experts streamed from storage."
        ),
        expected_arch_id=4,
        files={"fitq": "MiniCPM5-15B-A2.5B-S.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=(
            "Routed experts stream from storage through an elastic two-tier cache; "
            "unrotated Q4_G32 trunk runs native Hexagon HMX prefill."
        ),
        extra_tags=("moe",),
        siblings=(
            SiblingTierSpec(
                tier="M",
                repo_name="MiniCPM5-15B-A2.5B-M-aegon",
                note="balanced 12 GB FITQ pack",
            ),
            SiblingTierSpec(
                tier="L",
                repo_name="MiniCPM5-15B-A2.5B-L-aegon",
                note="higher-precision 16 GB FITQ pack",
            ),
        ),
    ),
    ModelEntry(
        id="minicpm5-15b-a2.5b-m",
        repo_name="MiniCPM5-15B-A2.5B-M-aegon",
        display_name="MiniCPM5-15B-A2.5B (M)",
        tier="M",
        family="minicpm5",
        min_ram_gb=12,
        is_moe=True,
        supports_loops=False,
        family_tags=("minicpm5",),
        quant_summary="FITQ 2.0 sparse MoE (balanced 12 GB build)",
        upstream_repo="openbmb/MiniCPM5-15B-A2.5B",
        upstream_revision="060a32668a2363f99451509bac436c103e7c5268",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="openbmb/MiniCPM5-15B-A2.5B",
            revision="060a32668a2363f99451509bac436c103e7c5268",
        ),
        local_hf_dirs=("MiniCPM5-15B-A2.5B",),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "28-layer sparse MoE decoder (15B total / 2.5B active parameters; 160 routed experts "
            "plus shared expert) with routed experts streamed from storage."
        ),
        expected_arch_id=4,
        files={"fitq": "MiniCPM5-15B-A2.5B-M.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=(
            "Routed experts stream from storage through an elastic two-tier cache; "
            "unrotated Q4_G32 trunk runs native Hexagon HMX prefill."
        ),
        extra_tags=("moe",),
        siblings=(
            SiblingTierSpec(
                tier="S",
                repo_name="MiniCPM5-15B-A2.5B-S-aegon",
                note="compact 8 GB FITQ pack",
            ),
            SiblingTierSpec(
                tier="L",
                repo_name="MiniCPM5-15B-A2.5B-L-aegon",
                note="higher-precision 16 GB FITQ pack",
            ),
        ),
    ),
    ModelEntry(
        id="minicpm5-15b-a2.5b-l",
        repo_name="MiniCPM5-15B-A2.5B-L-aegon",
        display_name="MiniCPM5-15B-A2.5B (L)",
        tier="L",
        family="minicpm5",
        min_ram_gb=16,
        is_moe=True,
        supports_loops=False,
        family_tags=("minicpm5",),
        quant_summary="FITQ 2.0 sparse MoE (higher-precision 16 GB build)",
        upstream_repo="openbmb/MiniCPM5-15B-A2.5B",
        upstream_revision="060a32668a2363f99451509bac436c103e7c5268",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="openbmb/MiniCPM5-15B-A2.5B",
            revision="060a32668a2363f99451509bac436c103e7c5268",
        ),
        local_hf_dirs=("MiniCPM5-15B-A2.5B",),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "28-layer sparse MoE decoder (15B total / 2.5B active parameters; 160 routed experts "
            "plus shared expert) with routed experts streamed from storage."
        ),
        expected_arch_id=4,
        files={"fitq": "MiniCPM5-15B-A2.5B-L.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=(
            "Routed experts stream from storage through an elastic two-tier cache; "
            "unrotated Q4_G32 trunk runs native Hexagon HMX prefill."
        ),
        extra_tags=("moe",),
        siblings=(
            SiblingTierSpec(
                tier="S",
                repo_name="MiniCPM5-15B-A2.5B-S-aegon",
                note="compact 8 GB FITQ pack",
            ),
            SiblingTierSpec(
                tier="M",
                repo_name="MiniCPM5-15B-A2.5B-M-aegon",
                note="balanced 12 GB FITQ pack",
            ),
        ),
    ),
    ModelEntry(
        id="granite-4.2-3b",
        repo_name="Granite-4.2-3B-S-aegon",
        display_name="Granite 4.2 3B",
        tier="S",
        family="granite4",
        min_ram_gb=8,
        is_moe=False,
        supports_loops=False,
        family_tags=("granite",),
        quant_summary="4-bit Q4_G32",
        upstream_repo="ibm-granite/granite-4.2-3b",
        upstream_revision="4e9c275e232f10211ec88644d106a1f6a1b60e06",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="ibm-granite/granite-4.2-3b",
            revision="4e9c275e232f10211ec88644d106a1f6a1b60e06",
        ),
        local_hf_dirs=("granite-4.2-3b",),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "40-layer dense GQA + SwiGLU decoder (40 Q / 8 KV heads, hidden size 2560, "
            "intermediate size 8192, vocab 100,352) with companion DFlash drafter."
        ),
        expected_arch_id=4,
        files={"q4": "Granite-4.2-3B-S.aegon"},
        drafter=DrafterSpec(
            kind="dflash",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/model.safetensors",
            upstream_repo="intel-ai/granite-4.2-3b-speculator.dflash",
            description=(
                "Apache-2.0 DFlash speculative drafter from `intel-ai/granite-4.2-3b-speculator.dflash`, "
                "runs on Hexagon NPU and Vulkan GPU."
            ),
        ),
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=None,
    ),
    ModelEntry(
        id="granite-4.2-8b-m",
        repo_name="Granite-4.2-8B-M-aegon",
        display_name="Granite 4.2 8B (M)",
        tier="M",
        family="granite4",
        min_ram_gb=12,
        is_moe=False,
        supports_loops=False,
        family_tags=("granite",),
        quant_summary="2.5-bit Dense FITQ 2.0",
        upstream_repo="ibm-granite/granite-4.2-8b",
        upstream_revision="a7042144125ce5ae64f89610e8289647fc000b9a",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="ibm-granite/granite-4.2-8b",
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
        files={"fitq": "Granite-4.2-8B-M.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        siblings=(
            SiblingTierSpec(
                tier="L",
                repo_name="Granite-4.2-8B-L-aegon",
                note="4-bit Q4 Vulkan GPU/CPU pack",
            ),
        ),
    ),
    ModelEntry(
        id="granite-4.2-8b",
        repo_name="Granite-4.2-8B-L-aegon",
        display_name="Granite 4.2 8B",
        tier="L",
        family="granite4",
        min_ram_gb=12,
        is_moe=False,
        supports_loops=False,
        family_tags=("granite",),
        quant_summary="4-bit Q4_G32",
        upstream_repo="ibm-granite/granite-4.2-8b",
        upstream_revision="a7042144125ce5ae64f89610e8289647fc000b9a",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="ibm-granite/granite-4.2-8b",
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
        backend_notes="Adreno Vulkan GPU and CPU (weights exceed the Hexagon v75 32-bit address window).",
        siblings=(
            SiblingTierSpec(
                tier="M",
                repo_name="Granite-4.2-8B-M-aegon",
                note="2.5-bit FITQ pack that fits on Hexagon NPU",
            ),
        ),
    ),
    ModelEntry(
        id="qwen3.5-2b",
        repo_name="Qwen3.5-2B-XS-aegon",
        display_name="Qwen3.5-2B",
        tier="XS",
        family="qwen35",
        min_ram_gb=6,
        is_moe=False,
        supports_loops=False,
        family_tags=("qwen3.5",),
        quant_summary="4-bit Q4_G32",
        upstream_repo="Qwen/Qwen3.5-2B",
        upstream_revision="15852e8c16360a2fea060d615a32b45270f8a8fc",
        weights_source=WeightsSource(
            kind="bf16_gguf",
            repo="unsloth/Qwen3.5-2B-GGUF",
            file="Qwen3.5-2B-BF16.gguf",
            revision="f6d5376be1edb4d416d56da11e5397a961aca8ae",
            sha256="dc11be2ca4519954a3e4b013ef59497b5522209987d67891851113eda89619f1",
        ),
        local_hf_dirs=("Qwen3.5-2B",),
        license=APACHE_2_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "24-layer 3:1 Gated DeltaNet + GQA decoder (hidden size 2048, "
            "intermediate size 6144) with embedded vision encoder and companion MTP drafter."
        ),
        expected_arch_id=2,
        files={"q4": "Qwen3.5-2B-XS.aegon"},
        drafter=DrafterSpec(
            kind="qwen_mtp",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/mtp.safetensors",
            upstream_repo="Qwen/Qwen3.5-2B",
            description="Pre-extracted Multi-Token Prediction (MTP) drafter from `Qwen/Qwen3.5-2B`.",
        ),
        vision=VisionSpec(
            mmproj_upstream_repo="unsloth/Qwen3.5-2B-GGUF",
            mmproj_file="mmproj-F16.gguf",
            mmproj_sha256="7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        former_file_names=("Qwen3.5-2B-S.aegon",),
    ),
    ModelEntry(
        id="qwen3.5-4b-xs",
        repo_name="Qwen3.5-4B-XS-aegon",
        display_name="Qwen3.5-4B (XS)",
        tier="XS",
        family="qwen35",
        min_ram_gb=6,
        is_moe=False,
        supports_loops=False,
        family_tags=("qwen3.5",),
        quant_summary="2.5-bit healed Dense FITQ 2.0",
        upstream_repo="Qwen/Qwen3.5-4B",
        upstream_revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="Qwen/Qwen3.5-4B",
            revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        ),
        local_hf_dirs=("Qwen3.5-4B",),
        license=APACHE_2_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "32-layer 3:1 Gated DeltaNet + GQA decoder (hidden size 2560, "
            "intermediate size 9216) with embedded vision encoder."
        ),
        expected_arch_id=2,
        files={"fitq": "Qwen3.5-4B-XS.aegon"},
        drafter=None,
        vision=VisionSpec(
            mmproj_upstream_repo="unsloth/Qwen3.5-4B-GGUF",
            mmproj_file="mmproj-F16.gguf",
            mmproj_sha256="cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        siblings=(
            SiblingTierSpec(
                tier="M",
                repo_name="Qwen3.5-4B-M-aegon",
                note="4-bit Q4 pack with companion MTP drafter",
            ),
        ),
        former_file_names=("Qwen3.5-4B-S.aegon",),
    ),
    ModelEntry(
        id="qwen3.5-4b",
        repo_name="Qwen3.5-4B-M-aegon",
        display_name="Qwen3.5-4B",
        tier="M",
        family="qwen35",
        min_ram_gb=12,
        is_moe=False,
        supports_loops=False,
        family_tags=("qwen3.5",),
        quant_summary="4-bit Q4_G32",
        upstream_repo="Qwen/Qwen3.5-4B",
        upstream_revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        weights_source=WeightsSource(
            kind="bf16_gguf",
            repo="unsloth/Qwen3.5-4B-GGUF",
            file="Qwen3.5-4B-BF16.gguf",
            revision="e87f176479d0855a907a41277aca2f8ee7a09523",
            sha256="9e6e2841a75f503ccb330831832fd7861266e187e0dbf149a954219ccb8c197a",
        ),
        local_hf_dirs=("Qwen3.5-4B",),
        license=APACHE_2_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "32-layer 3:1 Gated DeltaNet + GQA decoder (hidden size 2560, "
            "intermediate size 9216) with embedded vision encoder and companion MTP drafter."
        ),
        expected_arch_id=2,
        files={"q4": "Qwen3.5-4B-M.aegon"},
        drafter=DrafterSpec(
            kind="qwen_mtp",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/mtp.safetensors",
            upstream_repo="Qwen/Qwen3.5-4B",
            description="Pre-extracted Multi-Token Prediction (MTP) drafter from `Qwen/Qwen3.5-4B`.",
        ),
        vision=VisionSpec(
            mmproj_upstream_repo="unsloth/Qwen3.5-4B-GGUF",
            mmproj_file="mmproj-F16.gguf",
            mmproj_sha256="cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        siblings=(
            SiblingTierSpec(
                tier="XS",
                repo_name="Qwen3.5-4B-XS-aegon",
                note="2.5-bit FITQ pack for 6 GB+ devices",
            ),
        ),
    ),
    ModelEntry(
        id="gemma-4-e2b-xs",
        repo_name="Gemma-4-E2B-XS-aegon",
        display_name="Gemma 4 E2B (XS)",
        tier="XS",
        family="gemma4",
        min_ram_gb=6,
        is_moe=False,
        supports_loops=False,
        family_tags=("gemma4",),
        quant_summary="2.5-bit healed Dense FITQ 2.0",
        upstream_repo="google/gemma-4-E2B-it",
        upstream_revision="4adf15748de9e1a0097b6274cee9c15836c41c37",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="google/gemma-4-E2B-it",
            revision="4adf15748de9e1a0097b6274cee9c15836c41c37",
        ),
        local_hf_dirs=("gemma-4-E2B-it-qat-q4_0-unquantized", "gemma-4-E2B-it"),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "35-layer sliding + full attention decoder with Double-Wide MLP, Per-Layer "
            "Embeddings (PLE), and embedded vision encoder."
        ),
        expected_arch_id=1,
        files={"fitq": "Gemma-4-E2B-XS.aegon"},
        drafter=None,
        vision=VisionSpec(
            mmproj_upstream_repo="google/gemma-4-E2B-it-qat-q4_0-gguf",
            mmproj_file="gemma-4-E2B-it-mmproj.gguf",
            mmproj_sha256="021059cce659fe7f9170d5599761d7bbaf644b798dab9503aca30dc43e6beb14",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        siblings=(
            SiblingTierSpec(
                tier="M",
                repo_name="Gemma-4-E2B-M-aegon",
                note="4-bit Q4 pack with companion Assistant drafter",
            ),
        ),
        former_file_names=("Gemma-4-E2B-S.aegon",),
    ),
    ModelEntry(
        id="gemma-4-e2b",
        repo_name="Gemma-4-E2B-M-aegon",
        display_name="Gemma 4 E2B",
        tier="M",
        family="gemma4",
        min_ram_gb=12,
        is_moe=False,
        supports_loops=False,
        family_tags=("gemma4",),
        quant_summary="4-bit Q4_G32",
        upstream_repo="google/gemma-4-E2B-it",
        upstream_revision="4adf15748de9e1a0097b6274cee9c15836c41c37",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="google/gemma-4-E2B-it-qat-q4_0-unquantized",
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
        files={"q4": "Gemma-4-E2B-M.aegon"},
        drafter=DrafterSpec(
            kind="gemma_assistant",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/model.safetensors",
            upstream_repo="google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant",
            description=(
                "Official Google Gemma 4 E2B QAT assistant drafter from "
                "`google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant`."
            ),
        ),
        vision=VisionSpec(
            mmproj_upstream_repo="google/gemma-4-E2B-it-qat-q4_0-gguf",
            mmproj_file="gemma-4-E2B-it-mmproj.gguf",
            mmproj_sha256="021059cce659fe7f9170d5599761d7bbaf644b798dab9503aca30dc43e6beb14",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        siblings=(
            SiblingTierSpec(
                tier="XS",
                repo_name="Gemma-4-E2B-XS-aegon",
                note="2.5-bit FITQ pack for 6 GB+ devices",
            ),
        ),
    ),
    ModelEntry(
        id="gemma-4-e4b-s",
        repo_name="Gemma-4-E4B-S-aegon",
        display_name="Gemma 4 E4B (S)",
        tier="S",
        family="gemma4",
        min_ram_gb=8,
        is_moe=False,
        supports_loops=False,
        family_tags=("gemma4",),
        quant_summary="2.5-bit healed Dense FITQ 2.0",
        upstream_repo="google/gemma-4-E4B-it",
        upstream_revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="google/gemma-4-E4B-it",
            revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        ),
        local_hf_dirs=("gemma-4-E4B-it-qat-q4_0-unquantized", "gemma-4-E4B-it"),
        license=APACHE_2_0,
        has_upstream_license_file=False,
        arch_blurb=(
            "42-layer sliding + full attention decoder with Per-Layer Embeddings (PLE), "
            "KV-sharing, and embedded vision encoder."
        ),
        expected_arch_id=1,
        files={"fitq": "Gemma-4-E4B-S.aegon"},
        drafter=None,
        vision=VisionSpec(
            mmproj_upstream_repo="google/gemma-4-E4B-it-qat-q4_0-gguf",
            mmproj_file="gemma-4-E4B-it-mmproj.gguf",
            mmproj_sha256="7498a37cb619e55f2fcf87eb931f56e99389ed6d432e4c5c66110694c0d65578",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        siblings=(
            SiblingTierSpec(
                tier="L",
                repo_name="Gemma-4-E4B-L-aegon",
                note="4-bit Q4 pack with companion Assistant drafter",
            ),
        ),
        former_file_names=("Gemma-4-E4B-M.aegon",),
    ),
    ModelEntry(
        id="gemma-4-e4b",
        repo_name="Gemma-4-E4B-L-aegon",
        display_name="Gemma 4 E4B",
        tier="L",
        family="gemma4",
        min_ram_gb=12,
        is_moe=False,
        supports_loops=False,
        family_tags=("gemma4",),
        quant_summary="4-bit Q4_G32",
        upstream_repo="google/gemma-4-E4B-it",
        upstream_revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="google/gemma-4-E4B-it-qat-q4_0-unquantized",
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
        files={"q4": "Gemma-4-E4B-L.aegon"},
        drafter=DrafterSpec(
            kind="gemma_assistant",
            config_relpath="drafter/config.json",
            weights_relpath="drafter/model.safetensors",
            upstream_repo="google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant",
            description=(
                "Official Google Gemma 4 E4B QAT assistant drafter from "
                "`google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant`."
            ),
        ),
        vision=VisionSpec(
            mmproj_upstream_repo="google/gemma-4-E4B-it-qat-q4_0-gguf",
            mmproj_file="gemma-4-E4B-it-mmproj.gguf",
            mmproj_sha256="7498a37cb619e55f2fcf87eb931f56e99389ed6d432e4c5c66110694c0d65578",
        ),
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        siblings=(
            SiblingTierSpec(
                tier="S",
                repo_name="Gemma-4-E4B-S-aegon",
                note="2.5-bit FITQ pack for 8 GB+ devices",
            ),
        ),
    ),
    ModelEntry(
        id="nemotron-dory2.0-4b-xs",
        repo_name="Nemotron-Dory2.0-4B-XS-aegon",
        display_name="Nemotron-Dory2.0-4B (XS)",
        tier="XS",
        family="dory2",
        min_ram_gb=6,
        is_moe=False,
        supports_loops=True,
        family_tags=("nemotron", "dory2"),
        quant_summary="2.5-bit healed Dense FITQ 2.0",
        upstream_repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        upstream_revision="d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
            revision="d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
        ),
        local_hf_dirs=("Nemotron-Dory2.0-4B", "nemotron-dory2-4b-bf16"),
        license=OPENMDW_1_1,
        has_upstream_license_file=False,
        arch_blurb=(
            "52-layer elastic looped decoder (14 input + 24 recurrent layers + 14 output; "
            "Gated DeltaProduct + Attention + ReLU² MLP)."
        ),
        expected_arch_id=5,
        files={"fitq": "Nemotron-Dory2.0-4B-XS.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        siblings=(
            SiblingTierSpec(
                tier="M",
                repo_name="Nemotron-Dory2.0-4B-M-aegon",
                note="4-bit Q4 pack",
            ),
        ),
        former_file_names=("Nemotron-Dory2.0-4B-S.aegon",),
    ),
    ModelEntry(
        id="nemotron-dory2.0-4b",
        repo_name="Nemotron-Dory2.0-4B-M-aegon",
        display_name="Nemotron-Dory2.0-4B",
        tier="M",
        family="dory2",
        min_ram_gb=12,
        is_moe=False,
        supports_loops=True,
        family_tags=("nemotron", "dory2"),
        quant_summary="4-bit Q4_G32",
        upstream_repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        upstream_revision="d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
            revision="d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
        ),
        local_hf_dirs=("Nemotron-Dory2.0-4B", "nemotron-dory2-4b-bf16"),
        license=OPENMDW_1_1,
        has_upstream_license_file=False,
        arch_blurb=(
            "52-layer elastic looped decoder (14 input + 24 recurrent layers + 14 output; "
            "Gated DeltaProduct + Attention + ReLU² MLP)."
        ),
        expected_arch_id=5,
        files={"q4": "Nemotron-Dory2.0-4B-M.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=None,
        siblings=(
            SiblingTierSpec(
                tier="XS",
                repo_name="Nemotron-Dory2.0-4B-XS-aegon",
                note="2.5-bit FITQ pack for 6 GB+ devices",
            ),
        ),
    ),
    ModelEntry(
        id="qwen4-35b-a3b-m",
        repo_name="Qwen4-35B-A3B-M-aegon",
        display_name="Qwen4-35B-A3B (M)",
        tier="M",
        family="qwen4",
        min_ram_gb=12,
        is_moe=True,
        supports_loops=False,
        family_tags=("qwen4",),
        quant_summary="FITQ 2.0 sparse MoE",
        upstream_repo="Qwen/Qwen4-35B-A3B",
        upstream_revision=None,
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="Qwen/Qwen4-35B-A3B",
        ),
        local_hf_dirs=("Qwen4-35B-A3B",),
        license=APACHE_2_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "40-layer 256×Top-8 sparse MoE + 20B Engram decoder (3:1 DeltaNet + GQA) "
            "with routed experts streamed from storage."
        ),
        expected_arch_id=3,
        files={"fitq": "Qwen4-35B-A3B-M.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=(
            "Routed experts stream from storage through an elastic two-tier cache; "
            "unrotated Q4_G32 trunk runs native Hexagon HMX prefill."
        ),
        extra_tags=("moe",),
        siblings=(
            SiblingTierSpec(
                tier="L",
                repo_name="Qwen4-35B-A3B-L-aegon",
                note="higher-precision flagship FITQ pack",
            ),
        ),
    ),
    ModelEntry(
        id="qwen4-35b-a3b",
        repo_name="Qwen4-35B-A3B-L-aegon",
        display_name="Qwen4-35B-A3B",
        tier="L",
        family="qwen4",
        min_ram_gb=12,
        is_moe=True,
        supports_loops=False,
        family_tags=("qwen4",),
        quant_summary="FITQ 2.0 sparse MoE",
        upstream_repo="Qwen/Qwen4-35B-A3B",
        upstream_revision=None,
        weights_source=WeightsSource(
            kind="bf16_safetensors",
            repo="Qwen/Qwen4-35B-A3B",
        ),
        local_hf_dirs=("Qwen4-35B-A3B",),
        license=APACHE_2_0,
        has_upstream_license_file=True,
        arch_blurb=(
            "40-layer 256×Top-8 sparse MoE + 20B Engram decoder (3:1 DeltaNet + GQA) "
            "with routed experts streamed from storage."
        ),
        expected_arch_id=3,
        files={"fitq": "Qwen4-35B-A3B-L.aegon"},
        drafter=None,
        vision=None,
        backends=("hexagon", "vulkan"),
        backend_notes=(
            "Routed experts stream from storage through an elastic two-tier cache; "
            "unrotated Q4_G32 trunk runs native Hexagon HMX prefill."
        ),
        extra_tags=("moe",),
        siblings=(
            SiblingTierSpec(
                tier="M",
                repo_name="Qwen4-35B-A3B-M-aegon",
                note="lighter active-memory FITQ pack",
            ),
        ),
    ),
)


def select_models(requested: list[str] | None = None) -> list[ModelEntry]:
    if not requested:
        return list(MODEL_REGISTRY)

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
        valid = ", ".join(m.id for m in MODEL_REGISTRY)
        raise SystemExit(f"ERROR: unknown model id(s): {', '.join(unknown)}\nValid ids: {valid}")
    return selected
