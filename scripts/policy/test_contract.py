from __future__ import annotations

import repo_policy as policy

from policy.testing import ContractsTest


class SharedContract(ContractsTest):
    def test_shared_contract(self):
        self.tampered("shared-contract", (
            (policy.HEADER, "AEGON_ERR_NPU_BUSY        = 5", "AEGON_ERR_NPU_BUSY        = 99", "shared contract enum aegon_status"),
            (policy.HEADER, "AEGON_ROUTE_CPU  = 3", "AEGON_ROUTE_CPU  = 4", "shared contract enum aegon_route"),
            (policy.HEADER, "int32_t aegon_abi_version(void);", "int32_t aegon_abi_ver(void);", "missing shared contract function aegon_abi_version"),
            (policy.HEADER, "    double  waited_ms;\n", "    float   waited_ms;\n", "aegon_hardware_event fields"),
            (policy.HEADER, "    int32_t     skip_routes;\n", "    uint32_t    skip_routes;\n", "struct aegon_options must declare int32_t skip_routes"),
            (self.SDK + self.KOTLIN + "Aegon.kt", "CURRENT_JOB: Long = 0L", "CURRENT_JOB: Long = 1L", "CURRENT_JOB"),
            (self.SDK + self.KOTLIN + "Aegon.kt", "fun yieldHardware(", "fun pauseHardware(", "yieldHardware"),
            (self.SDK + self.KOTLIN + "AegonOptions.kt", "val skipRoutes: Set<Route>", "val ignoredRoutes: Set<Route>", "val skipRoutes: Set<Route>"),
        ))
