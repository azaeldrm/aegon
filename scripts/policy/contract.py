from __future__ import annotations

import re

from policy.abi import C_PROTOTYPE, C_STRUCT, header_enums, split_declarator
from policy.repo import HEADER, SDK_KOTLIN, Source, code_of, under

EXPECTED_C_ENUMS: dict[str, list[tuple[str, int]]] = {
    "aegon_status": [
        ("AEGON_OK", 0),
        ("AEGON_ERR_INVALID_USE", 1),
        ("AEGON_ERR_OUT_OF_MEMORY", 2),
        ("AEGON_ERR_MODEL_INVALID", 3),
        ("AEGON_ERR_HARDWARE_FAILED", 4),
        ("AEGON_ERR_NPU_BUSY", 5),
        ("AEGON_ERR_ENGINE_BUSY", 6),
        ("AEGON_ERR_CANCELLED", 7),
        ("AEGON_ERR_TIMEOUT", 8),
        ("AEGON_ERR_INPUT", 9),
        ("AEGON_ERR_INPUT_TOO_LONG", 10),
        ("AEGON_ERR_PERMISSION", 11),
        ("AEGON_ERR_INTERNAL", 12),
    ],
    "aegon_route": [
        ("AEGON_ROUTE_AUTO", 0),
        ("AEGON_ROUTE_NPU", 1),
        ("AEGON_ROUTE_GPU", 2),
        ("AEGON_ROUTE_CPU", 3),
    ],
    "aegon_log_level": [
        ("AEGON_LOG_INFO", 0),
        ("AEGON_LOG_WARN", 1),
    ],
    "aegon_hardware_event_type": [
        ("AEGON_EVENT_YIELDED", 0),
        ("AEGON_EVENT_RESUMED", 1),
        ("AEGON_EVENT_WAITING", 2),
        ("AEGON_EVENT_FELL_BACK", 3),
        ("AEGON_EVENT_RETURNED", 4),
        ("AEGON_EVENT_NPU_DROPPED", 5),
    ],
    "aegon_hardware_reason": [
        ("AEGON_REASON_NONE", 0),
        ("AEGON_REASON_NPU_BUSY", 1),
        ("AEGON_REASON_NPU_FAILED", 2),
        ("AEGON_REASON_NOT_SUPPORTED", 3),
        ("AEGON_REASON_APP_REQUEST", 4),
    ],
}

EXPECTED_C_FUNCTIONS: tuple[str, ...] = (
    "aegon_abi_version",
    "aegon_status_name",
    "aegon_log_set",
    "aegon_options_init",
    "aegon_generate_params_init",
    "aegon_load",
    "aegon_unload",
    "aegon_verify_model",
    "aegon_last_error",
    "aegon_get_model_info",
    "aegon_generate",
    "aegon_cancel",
    "aegon_yield",
    "aegon_resume",
    "aegon_hardware_listener_set",
    "aegon_active_route",
    "aegon_is_hardware_yielded",
)

EXPECTED_HARDWARE_EVENT_FIELDS: list[tuple[str, str]] = [
    ("struct_size", "size_t"),
    ("type", "int32_t"),
    ("route", "int32_t"),
    ("reason", "int32_t"),
    ("job", "int64_t"),
    ("waited_ms", "double"),
]

EXPECTED_KOTLIN_ENUMS: dict[str, list[str]] = {
    "Route": ["AUTO", "NPU", "GPU", "CPU"],
    "ErrorKind": [
        "INVALID_USE",
        "OUT_OF_MEMORY",
        "MODEL_INVALID",
        "HARDWARE_FAILED",
        "NPU_BUSY",
        "ENGINE_BUSY",
        "CANCELLED",
        "TIMEOUT",
        "INPUT",
        "INPUT_TOO_LONG",
        "PERMISSION",
        "INTERNAL",
    ],
    "LogLevel": ["INFO", "WARN"],
    "HardwareEventType": [
        "YIELDED",
        "RESUMED",
        "WAITING",
        "FELL_BACK",
        "RETURNED",
        "NPU_DROPPED",
    ],
    "HardwareReason": [
        "NPU_BUSY",
        "NPU_FAILED",
        "NOT_SUPPORTED",
        "APP_REQUEST",
    ],
}

REQUIRED_KOTLIN_PATTERNS: tuple[tuple[str, str], ...] = (
    ("class Aegon : AutoCloseable", r"\bclass\s+Aegon\b[^{]*:\s*[^{]*\bAutoCloseable\b"),
    ("const val CURRENT_JOB: Long = 0L", r"\bconst\s+val\s+CURRENT_JOB\s*:\s*Long\s*=\s*0L\b"),
    ("fun load(", r"\bfun\s+load\s*\("),
    ("fun verifyModel(", r"\bfun\s+verifyModel\s*\("),
    ("fun isSupported(", r"\bfun\s+isSupported\s*\("),
    ("fun setLogger(", r"\bfun\s+setLogger\s*\("),
    ("fun generate(", r"\bfun\s+generate\s*\("),
    ("val model: ModelInfo", r"\bval\s+model\s*:\s*ModelInfo\b"),
    ("val route: Route", r"\bval\s+route\s*:\s*Route\b"),
    ("fun cancel(", r"\bfun\s+cancel\s*\("),
    ("fun yieldHardware(", r"\bfun\s+yieldHardware\s*\("),
    ("fun resumeHardware(", r"\bfun\s+resumeHardware\s*\("),
    ("val isHardwareYielded: Boolean", r"\bval\s+isHardwareYielded\s*:\s*Boolean\b"),
    ("var hardwareListener: HardwareListener?", r"\bvar\s+hardwareListener\s*:\s*HardwareListener\?"),
    ("override fun close()", r"\boverride\s+fun\s+close\s*\(\s*\)"),
    ("fun nextJob(): Long", r"\bfun\s+nextJob\s*\(\s*\)\s*:\s*Long\b"),
    ("fun interface LogListener", r"\bfun\s+interface\s+LogListener\b"),
    ("fun interface GenerateListener", r"\bfun\s+interface\s+GenerateListener\b"),
    ("fun interface HardwareListener", r"\bfun\s+interface\s+HardwareListener\b"),
    ("class HardwareEvent", r"\bclass\s+HardwareEvent\b"),
    ("class AegonException", r"\bclass\s+AegonException\b"),
    ("class ModelInfo", r"\bclass\s+ModelInfo\b"),
    ("class AegonOptions", r"\bclass\s+AegonOptions\b"),
    ("val skipRoutes: Set<Route>", r"\bval\s+skipRoutes\s*:\s*Set\s*<\s*Route\s*>"),
    ("class GenerateOptions", r"\bclass\s+GenerateOptions\b"),
    ("class GenerateResult", r"\bclass\s+GenerateResult\b"),
)


def _kotlin_enum_entries(source: str, name: str) -> list[str] | None:
    m = re.search(rf"\benum\s+class\s+{name}\b[^{{]*\{{(.*?)(?:;|\}})", source, re.S)
    if m is None:
        return None
    return re.findall(r"^\s*([A-Z][A-Z0-9_]*)\b", m[1], re.M)


def check_shared_contract(repo: Source) -> list[str]:
    bad: list[str] = []
    header = code_of(repo, HEADER)
    enums = header_enums(repo)

    for enum_name, expected in EXPECTED_C_ENUMS.items():
        actual = list(enums.get(enum_name, {}).items())
        if actual != expected:
            bad.append(f"{HEADER}: shared contract enum {enum_name} is {actual}, expected {expected}")

    declared_fns = {m[2] for m in C_PROTOTYPE.finditer(header) if m[1].split()[0] != "typedef"}
    for fn_name in EXPECTED_C_FUNCTIONS:
        if fn_name not in declared_fns:
            bad.append(f"{HEADER}: missing shared contract function {fn_name}")

    structs = {m[3]: m[2] for m in C_STRUCT.finditer(header) if m[2].strip()}
    for struct_name, body in structs.items():
        fields = [split_declarator(f) for f in body.split(";") if f.strip()]
        if not fields or fields[0] != ("size_t", "struct_size"):
            bad.append(f"{HEADER}: struct {struct_name} must start with size_t struct_size")
    ev_body = structs.get("aegon_hardware_event")
    if ev_body is None:
        bad.append(f"{HEADER}: missing struct aegon_hardware_event")
    else:
        ev_fields = [(name, kind) for kind, name in (split_declarator(f) for f in ev_body.split(";") if f.strip())]
        if ev_fields != EXPECTED_HARDWARE_EVENT_FIELDS:
            bad.append(
                f"{HEADER}: struct aegon_hardware_event fields are {ev_fields}, expected {EXPECTED_HARDWARE_EVENT_FIELDS}"
            )

    opts_body = structs.get("aegon_options")
    if opts_body is None:
        bad.append(f"{HEADER}: missing struct aegon_options")
    else:
        opts_fields = [(name, kind) for kind, name in (split_declarator(f) for f in opts_body.split(";") if f.strip())]
        if ("skip_routes", "int32_t") not in opts_fields:
            bad.append(f"{HEADER}: struct aegon_options must declare int32_t skip_routes")

    kt_source = "\n".join(
        code_of(repo, p) for p in under(repo, SDK_KOTLIN, (".kt",)) if not p.endswith("/AegonNative.kt")
    )
    for enum_name, expected_order in EXPECTED_KOTLIN_ENUMS.items():
        got = _kotlin_enum_entries(kt_source, enum_name)
        if got != expected_order:
            bad.append(f"{SDK_KOTLIN}: enum {enum_name} order is {got}, expected {expected_order}")
    for label, pattern in REQUIRED_KOTLIN_PATTERNS:
        if not re.search(pattern, kt_source):
            bad.append(f"{SDK_KOTLIN}: missing shared contract declaration {label}")
    return bad
