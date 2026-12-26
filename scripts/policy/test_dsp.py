from __future__ import annotations

from policy.testing import ContractsTest


class Contracts(ContractsTest):
    def test_dsp_abi(self):
        moe = self.HEXAGON + "qwen4_moe_dsp/"
        self.tampered("dsp-abi", (
            (moe + "mod.rs", "Q4P_FLAG_IS_Q3G32: u32 = 1 << 9", "Q4P_FLAG_IS_Q3G32: u32 = 1 << 11", "Q4P_FLAG_IS_Q3G32 is 2048"),
            (moe + "desc.rs", "size_of::<Qwen4LayerDesc>() == 312", "size_of::<Qwen4LayerDesc>() == 316", "Qwen4LayerDesc is 316"),
            (self.HEXAGON + "lib.rs", "size_of::<DspTop2>() == 24", "size_of::<DspTop2>() == 32", "DspTop2 is 32 bytes"),
            ("dsp/aegon_dsp/aegon_dsp_skel.c", "case 6:", "case 60:", "FastRPC method 6 is not handled"),
            ("dsp/aegon_dsp/step_link.inc", "#endif", '#endif\nasm("dmsyncht");', "dmsyncht is privileged"),
            ("dsp/aegon_dsp/skel_init.inc", "udma_desc_vtcm = g_udma_desc_ddr", "udma_desc_vtcm = base", "g_udma_desc_ddr"),
            ("dsp/aegon_dsp/skel_qwen4_moe.inc", "Q4T_LAYERS, Q4T_COUNT", "Q4T_LAYERS, Q4T_NEW, Q4T_COUNT", "Q4T_* timers"),
            ("crates/aegon-core/src/format.rs", "0 | 6 | 7 =>", "0 | 6 | 7 | 8 =>", "had_log2"),
        ))

    def test_engine_rules(self):
        drafter = self.HEXAGON + "dspark_dsp.rs"
        source = self.real.read(drafter)
        field = next(line for line in source.splitlines() if line.strip().startswith("kv_map: RpcmemMapping"))
        model = next(line for line in source.splitlines() if line.strip().startswith(("model: Arc<", "pub model: Arc<")))
        moved = source.replace(field + "\n", "", 1).replace(model + "\n", model + "\n" + field + "\n", 1)
        self.assertCaught("engine-rules", {drafter: moved.encode()}, "before `model`")
        self.tampered("engine-rules", (
            ("crates/aegon-core/src/moe_ram_tier/page_cache.rs", "const MADV_DONTNEED", "const MADV_PAGEOUT", "MADV_PAGEOUT"),
            (
                "crates/aegon-abi/src/model.rs", "| ModelInner::Qwen35Vulkan(_)",
                "| ModelInner::Qwen35Vulkan(_) | ModelInner::Qwen4MoeCpu(_)", "Qwen4MoeCpu",
            ),
        ))
