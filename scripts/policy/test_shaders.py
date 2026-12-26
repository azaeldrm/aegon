from __future__ import annotations

import repo_policy as policy

from policy.testing import ContractsTest, PolicyTest

VK_BUILD, PROBE_BUILD = policy.SHADER_BUILDS


class Shaders(PolicyTest):
    DP4A = "vk_q4_gemm_dp4a"

    def test_unregistered(self):
        path = "shaders/vk_new.comp"
        self.assertCaught("shaders", {path: b"void main() {}"}, f"{path}: not registered")

    def test_outside_the_shader_folder(self):
        for path in ("crates/aegon-vulkan/shaders/vk_new.comp", "shaders/sub/vk_new.comp"):
            with self.subTest(path):
                self.assertCaught("shaders", {path: b"void main() {}"}, f"{path}: shaders belong in shaders/")

    def test_registration_commented_out(self):
        self.assertCaught("shaders", self.edit(VK_BUILD, '"vk_rmsnorm",', '// "vk_rmsnorm",'), "vk_rmsnorm.comp: not reg")
        self.assertCaught("shaders", self.edit(PROBE_BUILD, '"probe_bw", ', ""), "probe_bw.comp: not registered")

    def test_registered_without_a_file(self):
        self.assertCaught("shaders", {self.shader("vk_rmsnorm"): None}, "there is no vk_rmsnorm.comp")

    def test_same_name_twice(self):
        self.assertCaught("shaders", {"crates/aegon-vulkan/shaders/vk_rmsnorm.comp": b""}, "same shader name")

    def test_dp4a_function(self):
        path = self.shader(self.DP4A)
        for old, new in (
            ("int aegon_sdot4_acc(uint", "int sdot4_acc(uint"),
            ("int aegon_sdot4_acc(uint", "int aegon_sdot4_acc(int"),
            ("int aegon_sdot4_acc(uint", "// int aegon_sdot4_acc(uint"),
        ):
            with self.subTest(new):
                self.assertCaught("shaders", self.edit(path, old, new), f"{path}: DP4A shader without")

    def test_dp4a_shader_in_the_wrong_list(self):
        moved = self.edit(VK_BUILD, f'"{self.DP4A}",', "")
        moved = {VK_BUILD: moved[VK_BUILD].replace(b'"vk_rmsnorm",', f'"vk_rmsnorm", "{self.DP4A}",'.encode(), 1)}
        self.assertCaught("shaders", moved, "missing from the DP4A list")


class Contracts(ContractsTest):
    def test_shader_abi(self):
        softcap, gemv = self.shader("vk_softcap"), self.shader("vk_q4_gemv")
        push = "layout(push_constant) uniform Push {"
        self.tampered("shader-abi", (
            (gemv, push, push + "\n    uint extra;", "vk_q4_gemv is created with 3 bindings and 32 push bytes"),
            (gemv, push, push + "\n    vec4 extra;", "must be uint, int or float"),
            (gemv, push, push + "".join(f"\n    uint x{i};" for i in range(32)), "bytes of push constants"),
            (gemv, "binding = 2", "binding = 9", "bindings [0, 1, 9]"),
            (gemv, "local_size_x = 64", "local_size_x = 2048", "workgroup of"),
            (softcap, "-20.0, 20.0", "-15.0, 15.0", "softcap formula"),
            (self.shader("vk_vis_attn_f16"), push, push + "\n    uint pad;", "must equal vk_vis_attn_f32"),
            (self.shader("vk_moe_topk"), "void main() {", "void main() {\n    subgroupAdd(1);", "subgroup operations"),
        ))
