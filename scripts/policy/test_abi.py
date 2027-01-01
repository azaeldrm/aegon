from __future__ import annotations

import repo_policy as policy

from policy.testing import ContractsTest, PolicyTest

BINDING_HEADER = policy.HEADER_COPIES[0]


class CAbi(PolicyTest):
    LIB = "crates/aegon-abi/src/lib.rs"

    def test_header_copies(self):
        self.assertCaught("c-abi", self.append(BINDING_HEADER, "\n"), f"{BINDING_HEADER}: differs")
        self.assertCaught("c-abi", {BINDING_HEADER: None}, f"{BINDING_HEADER}: missing copy")
        synced = "android/aegon-sdk/aegon-android/src/main/cpp/prebuilt/include/aegon.h"
        self.assertCaught("c-abi", {synced: b"stale"}, f"{synced}: differs")

    def test_declared_but_not_exported(self):
        header = self.append(policy.HEADER, "\nint aegon_ghost(void);\n")
        overlay = {**header, BINDING_HEADER: header[policy.HEADER]}
        self.assertCaught("c-abi", overlay, "aegon_ghost has no export")

    def test_exported_but_not_declared(self):
        fn = '\n#[unsafe(no_mangle)]\npub extern "C" fn aegon_ghost() {}\n'
        self.assertCaught("c-abi", self.append(self.LIB, fn), "aegon_ghost is not declared")
        self.assertCaught("c-abi", {"crates/aegon-abi/src/extra/x.rs": fn.encode()}, "aegon_ghost is not declared")

    def test_export_loses_no_mangle(self):
        self.assertCaught("c-abi", self.edit(self.LIB, "no_mangle", "inline"), "must be #[no_mangle] pub")

    def test_commented_out_declaration_does_not_count(self):
        header = self.append(policy.HEADER, "\n/* int aegon_ghost(void); */\n// int aegon_ghost(void);\n")
        copies = {
            f: header[policy.HEADER]
            for f in (*self.real.files(), *self.real.packaging_files(), BINDING_HEADER)
            if f.endswith("/aegon.h")
        }
        self.assertClean("c-abi", {**header, **copies})


class Contracts(ContractsTest):
    def test_c_abi_types(self):
        self.tampered("c-abi-types", (
            (policy.HEADER, "AEGON_ERR_CANCELLED       = 7", "AEGON_ERR_CANCELLED       = 8", "enum aegon_status"),
            (policy.HEADER, "double      prefill_ms;", "float       prefill_ms;", "struct aegon_stats field prefill_ms"),
            (policy.HEADER, "    uint64_t    vtcm_bytes;\n", "", "struct aegon_model_info"),
            (policy.HEADER, "uint32_t *out_max_context", "uint64_t *out_max_context", "aegon_model_max_context takes"),
            (policy.HEADER, "uint64_t aegon_trim_memory", "uint32_t aegon_trim_memory", "aegon_trim_memory returns"),
            (policy.HEADER, "AEGON_TRIM_LEVEL_BACKGROUND  40", "AEGON_TRIM_LEVEL_BACKGROUND  50", "TRIM_LEVEL_BACKGROUND"),
            ("crates/aegon-abi/src/types.rs", "pub prefill_ms: f64", "pub prefill_ms: f32", "struct aegon_result"),
        ))

    def test_aegon_format(self):
        core = "crates/aegon-core/src/format.rs"
        reader = "apps/aegon-bench/app/src/main/java/dev/aegon/chat/models/AegonHeaderReader.kt"
        self.tampered("aegon-format", (
            (core, "EXPERT_ALIGN: u64 = 4096", "EXPERT_ALIGN: u64 = 8192", "EXPERT_ALIGN is 4096"),
            (core, "GqaDense = 4", "GqaDense = 5", "ARCH_IDS differs"),
            ("scripts/publish_hf/validate.py", '8: "U16"', '9: "U16"', "DTYPES differs"),
            ("scripts/calibrate-q4.py", "ENTRY_SIZE = 128", "ENTRY_SIZE = 64", "ENTRY_SIZE is 64"),
            ("scripts/calibrate-q4.py", 'MAGIC = b"AEGON', 'MAGIC = b"AEGOM', "file magic differs"),
            (reader, "ARCH_QWEN_MOE = 3", "ARCH_QWEN_MOE = 5", "ARCH_* differs"),
            (reader, "HEADER_SIZE = 4096L", "HEADER_SIZE = 8192L", "HEADER_SIZE differs"),
            (self.EXPO + "src/chatTemplate.ts", "  | 'granite4'\n", "", "template families differ"),
        ))
        self.assertClean("aegon-format", dict(self.FLUTTER_OVERLAY))
        bad_chat = dict(self.FLUTTER_OVERLAY)
        bad_chat[self.FLUTTER_CHAT] = bad_chat[self.FLUTTER_CHAT].decode().replace("granite4, ", "").encode()
        self.assertCaught("aegon-format", bad_chat, "template families differ")
        self.tampered("aegon-format", (
            (self.SDK + self.KOTLIN + "AegonChatTemplate.kt", "    GRANITE4,\n", "", "template families differ"),
            (self.SDK + self.KOTLIN + "AegonChatTemplate.kt", 'QWEN4, LFM3 ->\n                if (enableThinking) "<think>" else "<think></think>"', 'QWEN4, LFM3 ->\n                if (enableThinking) "<think>" else "<think>\\n</think>"', "thinking suffix for lfm3"),
            ("crates/aegon-core/src/chat.rs", "    Dory2,\n", "", "ChatTemplate variants"),
            ("crates/aegon-core/src/chat.rs", '(Self::Qwen4 | Self::Lfm3, true) => "<think>"', '(Self::Qwen4 | Self::Lfm3, true) => "<think>\\n"', "thinking suffix for Qwen4"),
        ))
