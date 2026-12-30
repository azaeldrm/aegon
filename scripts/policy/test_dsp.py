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
            ("crates/aegon-core/src/fitq/mod.rs", "FITQ_MATRIX_MAGIC: u32 = 0x4649_544D", "FITQ_MATRIX_MAGIC: u32 = 0x4649_544E", "FITQ_MATRIX_MAGIC is"),
            ("dsp/aegon_dsp/fitq_hvx.inc", "sizeof(fitq_matrix_hdr_t) == 64u", "sizeof(fitq_matrix_hdr_t) == 68u", "fitq_matrix_hdr_t is 68"),
            ("crates/aegon-core/src/fitq/mod.rs", "    pub rows: u32,\n    pub cols: u32,", "    pub cols: u32,\n    pub rows: u32,", "FitqMatrixHeader fields"),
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

    def test_dsp_packaging(self):
        for path in (
            "scripts/build-aar.sh",
            "scripts/verify-apk.sh",
            self.SDK + self.KOTLIN + "DspAssetExtractor.kt",
            self.APP + "src/main/java/dev/aegon/chat/engine/DspAssets.kt",
            self.EXPO + "android/src/main/java/expo/modules/aegon/DspAssets.kt",
            "bindings/expo-aegon/android/gradle/aegon-native.gradle",
        ):
            with self.subTest(path=path):
                stripped = self.real.read(path).replace("libaegon_dsp_skel_v68.so", "missing_v68.so")
                self.assertCaught(
                    "dsp-packaging",
                    {path: stripped.encode()},
                    "missing dual-skeleton reference libaegon_dsp_skel_v68.so",
                )
        self.tampered("dsp-packaging", (
            (
                "scripts/build-android.sh",
                "-mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b -mhmx",
                "-mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b",
                "missing -mhmx",
            ),
            (
                "scripts/build-android.sh",
                "-mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b -mhmx",
                "-mcpu=hexagonv68 -mhvx=v75 -mhvx-length=128b -mhmx",
                "missing -mhvx=v68",
            ),
            (
                "scripts/build-android.sh",
                "-Wl,-soname,libaegon_dsp_skel_v68.so",
                "-Wl,-soname,libaegon_dsp_skel.so",
                "missing -Wl,-soname,libaegon_dsp_skel_v68.so",
            ),
            (
                "scripts/build-android.sh",
                "-mcpu=hexagonv68",
                "-mcpu=hexagonv73",
                "missing Hexagon v68 skeleton build command",
            ),
        ))
