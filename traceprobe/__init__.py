"""TraceProbe: per-call attribution of the hidden reasoning phase in reasoning
LLMs, across tokens, latency, energy, carbon, cost, memory, and compute.

Public API::

    from traceprobe import profile, CallContext, SplitResult
    from traceprobe import split_by_marker_ids, lookup_model_spec
    from traceprobe.vllm_patch import instrument_llm
"""

from .core import (CallRecord, SplitResult, resolve_closers,
                   split_by_marker, split_by_marker_ids)
from .energy import GpuEnergyMeter, energy_to_carbon, grid_intensity
from .metrics import (CallContext, CallProfile, ModelSpec, PhaseMetric,
                      PhaseWindows, Pricing, MODEL_REGISTRY, default_extractors,
                      lookup_model_spec, load_config_json, profile)

__version__ = "0.1.0"

__all__ = [
    "CallRecord", "SplitResult", "resolve_closers",
    "split_by_marker", "split_by_marker_ids",
    "GpuEnergyMeter", "energy_to_carbon", "grid_intensity",
    "CallContext", "CallProfile", "ModelSpec", "PhaseMetric", "PhaseWindows",
    "Pricing", "MODEL_REGISTRY", "default_extractors", "lookup_model_spec",
    "load_config_json", "profile", "__version__",
]
