"""Offline scheduling simulation and bucket ladder advising utilities."""

from .advisor import AdvisorResult, advise_ladder
from .simulator import (
    HARDWARE_PRESETS,
    HardwareProfile,
    LadderConfig,
    PackedCoverage,
    SimulationReport,
    compute_packed_coverage,
    default_ladder,
    get_hardware_profile,
    hardware_profile,
    simulate_workload,
)
from .trace import (
    SYNTHETIC_PROFILES,
    TraceRequest,
    generate_synthetic_workload,
    load_trace_jsonl,
    write_trace_jsonl,
)

__all__ = [
    "AdvisorResult",
    "HARDWARE_PRESETS",
    "HardwareProfile",
    "LadderConfig",
    "PackedCoverage",
    "SYNTHETIC_PROFILES",
    "SimulationReport",
    "TraceRequest",
    "advise_ladder",
    "compute_packed_coverage",
    "default_ladder",
    "generate_synthetic_workload",
    "get_hardware_profile",
    "hardware_profile",
    "load_trace_jsonl",
    "simulate_workload",
    "write_trace_jsonl",
]
