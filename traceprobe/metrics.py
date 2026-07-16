"""Per-phase attribution axes for TraceProbe.

Every axis is a :class:`MetricExtractor`. Given one :class:`CallContext` (the
token split, wall-clock windows, measured energy, model spec, and pricing), an
extractor returns a :class:`PhaseMetric`: a value for the reasoning phase, a
value for the answer phase, an optional value that belongs to neither (e.g.,
prefill), a unit, and a ``method`` label that states how the number was obtained.

The ``method`` label is deliberately exposed everywhere so the tool never
overclaims precision:

    exact       - measured or counted directly (tokens, latency, API cost)
    linear      - a measured total apportioned by token share (decode energy)
    windowed    - a measured total apportioned by the phase's wall-clock share
    sampled     - a hardware counter sampled during each phase window (GPU mem)
    modeled     - computed from a model/constant, not measured (FLOPs, KV bytes)
    unavailable - inputs were missing; nothing is asserted

Design goal: a new axis is a new MetricExtractor, nothing else.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .core import CallRecord, SplitResult
from .energy import ANCHOR_ACTIVE_PARAMS, DEFAULT_J_PER_TOKEN, energy_to_carbon


# --------------------------------------------------------------------------- #
# Model spec: what we need to model KV-cache bytes and decode FLOPs per token. #
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    name: str
    total_params: float          # for reference / dense FLOPs
    active_params: float         # params active per token (== total for dense)
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2         # fp16 / bf16
    kv_bytes_per_token_override: int | None = None  # set for MLA/compressed-KV models

    def kv_bytes_per_token(self) -> int:
        if self.kv_bytes_per_token_override is not None:
            return self.kv_bytes_per_token_override
        # K and V, per layer, per KV head: 2 * L * H_kv * d_head * bytes.
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes

    def decode_flops_per_token(self) -> float:
        # Standard estimate: ~2 FLOPs per active parameter per generated token.
        return 2.0 * self.active_params

    @classmethod
    def from_hf_config(cls, cfg: dict, name: str | None = None,
                       total_params: float | None = None) -> "ModelSpec":
        """Build a spec from a Hugging Face ``config.json`` dict.

        Reads layer count, attention/KV heads, head dim, dtype, and MoE fields.
        Active params are estimated from total params scaled by the MoE
        activation ratio when the config declares experts. This is what makes the
        modeled axes work for any model the user actually runs.
        """
        L = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
        n_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 0)
        n_kv = int(cfg.get("num_key_value_heads") or n_heads or 0)
        hidden = int(cfg.get("hidden_size") or cfg.get("n_embd") or 0)
        head_dim = int(cfg.get("head_dim") or (hidden // n_heads if n_heads else 0))
        dtype_bytes = _dtype_bytes(cfg.get("torch_dtype", "bfloat16"))

        n_exp = cfg.get("num_local_experts") or cfg.get("n_routed_experts") \
            or cfg.get("num_experts")
        n_exp_tok = cfg.get("num_experts_per_tok") or cfg.get("moe_topk")
        active = total_params
        if total_params is not None and n_exp and n_exp_tok:
            active = total_params * (float(n_exp_tok) / float(n_exp))

        kv_override = None
        if cfg.get("kv_lora_rank"):  # MLA (DeepSeek): compressed-latent KV
            rope = int(cfg.get("qk_rope_head_dim", 64))
            kv_override = (int(cfg["kv_lora_rank"]) + rope) * L * dtype_bytes

        return cls(
            name=name or cfg.get("_name_or_path", "unknown"),
            total_params=total_params or 0.0,
            active_params=active or total_params or 0.0,
            num_layers=L,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            dtype_bytes=dtype_bytes,
            kv_bytes_per_token_override=kv_override,
        )


def _dtype_bytes(dtype: str) -> int:
    d = str(dtype).lower()
    if "fp8" in d or "float8" in d or "int8" in d:
        return 1
    if "32" in d:
        return 4
    return 2  # fp16 / bf16 default


# Built-in specs for popular open models, so the demo and "measure your own
# model" work out of the box without downloading a config. Numbers are
# public-config approximations used only for the modeled axes; every value the
# axes emit from these is labeled "modeled".
_MLA_R1_KV = (512 + 64) * 61 * 2  # kv_lora_rank + rope, per layer, bf16
MODEL_REGISTRY: dict[str, ModelSpec] = {
    # --- DeepSeek-R1 family (reasoning) ---
    "deepseek-r1-distill-qwen-1.5b": ModelSpec("r1-distill-qwen-1.5b", 1.5e9, 1.5e9, 28, 2, 128),
    "deepseek-r1-distill-qwen-7b":   ModelSpec("r1-distill-qwen-7b", 7e9, 7e9, 28, 4, 128),
    "deepseek-r1-distill-qwen-14b":  ModelSpec("r1-distill-qwen-14b", 14e9, 14e9, 48, 8, 128),
    "deepseek-r1-distill-qwen-32b":  ModelSpec("r1-distill-qwen-32b", 32e9, 32e9, 64, 8, 128),
    "deepseek-r1-distill-llama-8b":  ModelSpec("r1-distill-llama-8b", 8e9, 8e9, 32, 8, 128),
    "deepseek-r1-distill-llama-70b": ModelSpec("r1-distill-llama-70b", 70e9, 70e9, 80, 8, 128),
    "r1-distill":                    ModelSpec("r1-distill-llama-70b", 70e9, 70e9, 80, 8, 128),
    "deepseek-r1":                   ModelSpec("deepseek-r1-671b", 671e9, 37e9, 61, 128, 128, kv_bytes_per_token_override=_MLA_R1_KV),
    "deepseek-v3":                   ModelSpec("deepseek-v3-671b", 671e9, 37e9, 61, 128, 128, kv_bytes_per_token_override=_MLA_R1_KV),
    # --- Qwen family ---
    "qwq":         ModelSpec("qwq-32b", 32e9, 32e9, 64, 8, 128),          # reasoning, </thought>
    "qwen3-32b":   ModelSpec("qwen3-32b", 32e9, 32e9, 64, 8, 128),        # reasoning, </think>
    "qwen2.5-72b": ModelSpec("qwen2.5-72b", 72e9, 72e9, 80, 8, 128),
    "qwen2.5-32b": ModelSpec("qwen2.5-32b", 32e9, 32e9, 64, 8, 128),
    "qwen2.5-14b": ModelSpec("qwen2.5-14b", 14e9, 14e9, 48, 8, 128),
    "qwen2.5-7b":  ModelSpec("qwen2.5-7b", 7e9, 7e9, 28, 4, 128),
    # --- Llama 3.x ---
    "llama-3.3-70b": ModelSpec("llama-3.3-70b", 70e9, 70e9, 80, 8, 128),
    "llama-3.1-70b": ModelSpec("llama-3.1-70b", 70e9, 70e9, 80, 8, 128),
    "llama-3.1-8b":  ModelSpec("llama-3.1-8b", 8e9, 8e9, 32, 8, 128),
    "llama-3.2-3b":  ModelSpec("llama-3.2-3b", 3e9, 3e9, 28, 8, 128),
    "llama-3.2-1b":  ModelSpec("llama-3.2-1b", 1e9, 1e9, 16, 8, 64),
    # --- Mistral / Mixtral (MoE) ---
    "mixtral-8x22b": ModelSpec("mixtral-8x22b", 141e9, 39e9, 56, 8, 128),
    "mixtral-8x7b":  ModelSpec("mixtral-8x7b", 46.7e9, 12.9e9, 32, 8, 128),
    "mistral-7b":    ModelSpec("mistral-7b", 7e9, 7e9, 32, 8, 128),
    # --- Gemma 2 / Phi ---
    "gemma-2-27b": ModelSpec("gemma-2-27b", 27e9, 27e9, 46, 16, 128),
    "gemma-2-9b":  ModelSpec("gemma-2-9b", 9e9, 9e9, 42, 8, 256),
    "phi-4":       ModelSpec("phi-4-14b", 14e9, 14e9, 40, 10, 128),
}

# Keys tried longest-first so specific names (r1-distill-qwen-32b) win over
# generic substrings (qwen).
_REGISTRY_KEYS = sorted(MODEL_REGISTRY, key=len, reverse=True)


def lookup_model_spec(model: str, config: dict | None = None,
                      total_params: float | None = None) -> ModelSpec | None:
    """Resolve a spec for a model.

    Priority: (1) an explicit HF config dict (works for ANY model), then
    (2) the built-in registry by longest-substring match, else (3) None so the
    modeled axes report "unavailable" rather than guessing.
    """
    if config is not None:
        return ModelSpec.from_hf_config(config, name=model, total_params=total_params)
    name = (model or "").lower()
    for key in _REGISTRY_KEYS:
        if key in name:
            return MODEL_REGISTRY[key]
    return None


def load_config_json(path: str) -> dict:
    """Load a Hugging Face config.json from a local path (portable, offline)."""
    import json
    with open(path, "r") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Pricing: either self-hosted ($/GPU-hour) or API (price per 1k output tokens) #
# --------------------------------------------------------------------------- #
@dataclass
class Pricing:
    mode: str = "self_hosted"                 # "self_hosted" | "api"
    gpu_hourly_usd: float | None = None       # $/GPU-hour (self-hosted)
    num_gpus: int = 1
    api_output_usd_per_1k: float | None = None  # $ per 1k output tokens (API)


# --------------------------------------------------------------------------- #
# Wall-clock windows for the two phases of one generation.                     #
# --------------------------------------------------------------------------- #
@dataclass
class PhaseWindows:
    t_start: float        # first generated token
    t_boundary: float     # boundary token completes; answer begins
    t_end: float          # last generated token
    boundary_measured: bool = True  # False when t_boundary is a token-share estimate

    @property
    def reasoning_time(self) -> float:
        return max(0.0, self.t_boundary - self.t_start)

    @property
    def answer_time(self) -> float:
        return max(0.0, self.t_end - self.t_boundary)

    @property
    def total_time(self) -> float:
        return max(0.0, self.t_end - self.t_start)


@dataclass
class CallContext:
    """Everything an extractor may need for one call."""

    request_id: str
    model: str
    split: SplitResult
    prefill_tokens: int = 0
    windows: PhaseWindows | None = None
    energy_j: float | None = None            # total measured call energy (J)
    energy_source: str = "unknown"           # "nvml" | "model" | "unknown"
    region: str | None = None
    spec: ModelSpec | None = None
    pricing: Pricing | None = None
    num_gpus: int = 1
    gpu_mem_bytes_reasoning: float | None = None
    gpu_mem_bytes_answer: float | None = None
    sm_util_reasoning: float | None = None
    sm_util_answer: float | None = None
    prefill_energy_fraction: float = field(
        default_factory=lambda: float(os.environ.get("TRACEPROBE_PREFILL_FRACTION", 0.11))
    )

    def resolved_spec(self) -> ModelSpec | None:
        return self.spec or lookup_model_spec(self.model)


# --------------------------------------------------------------------------- #
# PhaseMetric: the output of every axis.                                       #
# --------------------------------------------------------------------------- #
@dataclass
class PhaseMetric:
    name: str
    unit: str
    reasoning: float
    answer: float
    method: str
    other: float | None = None       # value belonging to neither phase (prefill)
    other_label: str | None = None

    @property
    def total(self) -> float:
        return self.reasoning + self.answer + (self.other or 0.0)

    @property
    def reasoning_fraction(self) -> float:
        phase_total = self.reasoning + self.answer
        return self.reasoning / phase_total if phase_total else 0.0

    def to_dict(self) -> dict:
        d = {
            "unit": self.unit,
            "reasoning": round(self.reasoning, 6),
            "answer": round(self.answer, 6),
            "method": self.method,
            "reasoning_fraction": round(self.reasoning_fraction, 4),
        }
        if self.other is not None:
            d["other"] = round(self.other, 6)
            d["other_label"] = self.other_label
        return d


@runtime_checkable
class MetricExtractor(Protocol):
    name: str

    def extract(self, ctx: CallContext) -> PhaseMetric: ...


# --------------------------------------------------------------------------- #
# Axis 1: tokens (exact).                                                      #
# --------------------------------------------------------------------------- #
class TokenExtractor:
    name = "tokens"

    def extract(self, ctx: CallContext) -> PhaseMetric:
        return PhaseMetric(
            name=self.name, unit="tokens",
            reasoning=float(ctx.split.reasoning_tokens),
            answer=float(ctx.split.answer_tokens),
            method="exact",
            other=float(ctx.prefill_tokens) or None,
            other_label="prefill" if ctx.prefill_tokens else None,
        )


# --------------------------------------------------------------------------- #
# Axis 2: latency (exact when the boundary was measured).                      #
# --------------------------------------------------------------------------- #
class LatencyExtractor:
    name = "latency_s"

    def extract(self, ctx: CallContext) -> PhaseMetric:
        if ctx.windows is None:
            return PhaseMetric(self.name, "s", 0.0, 0.0, "unavailable")
        w = ctx.windows
        return PhaseMetric(
            name=self.name, unit="s",
            reasoning=w.reasoning_time, answer=w.answer_time,
            method="exact" if w.boundary_measured else "modeled",
        )


# --------------------------------------------------------------------------- #
# Axis 3: energy (linear token-share of measured decode energy).              #
# --------------------------------------------------------------------------- #
class EnergyExtractor:
    name = "energy_j"

    def __init__(self, apportion: str = "linear"):
        self.apportion = apportion  # "linear" | "windowed"

    def _j_per_token(self, ctx: CallContext) -> float:
        # Decode energy is HBM-bandwidth bound, so J/token scales ~linearly with
        # active params. Anchor: dense ~70B at DEFAULT_J_PER_TOKEN on H100.
        anchor = float(os.environ.get("TRACEPROBE_J_PER_TOKEN_70B", DEFAULT_J_PER_TOKEN))
        spec = ctx.resolved_spec()
        if spec and spec.active_params:
            return max(0.05, anchor * (spec.active_params / ANCHOR_ACTIVE_PARAMS))
        return float(os.environ.get("TRACEPROBE_J_PER_TOKEN", anchor))

    def _total_energy(self, ctx: CallContext) -> tuple[float, str]:
        if ctx.energy_j is not None:
            return ctx.energy_j, ctx.energy_source
        return ctx.split.total_tokens * self._j_per_token(ctx), "model"

    def extract(self, ctx: CallContext) -> PhaseMetric:
        total, src = self._total_energy(ctx)
        if src == "model" and ctx.prefill_tokens:
            # The per-token model estimates DECODE energy only. Gross it up so
            # that after carving out the prefill fraction, decode is preserved.
            total = total / (1.0 - ctx.prefill_energy_fraction)
        prefill_e = total * ctx.prefill_energy_fraction if ctx.prefill_tokens else 0.0
        decode_e = max(0.0, total - prefill_e)

        r_tok, a_tok = ctx.split.reasoning_tokens, ctx.split.answer_tokens
        if self.apportion == "windowed" and ctx.windows and ctx.windows.total_time > 0:
            r_share = ctx.windows.reasoning_time / ctx.windows.total_time
        else:
            r_share = r_tok / ((r_tok + a_tok) or 1)

        reasoning_e = decode_e * r_share
        return PhaseMetric(
            name=self.name, unit="J",
            reasoning=reasoning_e, answer=decode_e - reasoning_e,
            method="linear" if src == "nvml" else "modeled",
            other=prefill_e or None,
            other_label="prefill" if prefill_e else None,
        )


# --------------------------------------------------------------------------- #
# Axis 4: carbon (per-phase energy x grid intensity).                         #
# --------------------------------------------------------------------------- #
class CarbonExtractor:
    name = "carbon_g"

    def __init__(self, energy_extractor: EnergyExtractor | None = None):
        self.energy_extractor = energy_extractor or EnergyExtractor()

    def extract(self, ctx: CallContext) -> PhaseMetric:
        e = self.energy_extractor.extract(ctx)
        r_c, intensity, isrc = energy_to_carbon(e.reasoning, ctx.region)
        a_c, _, _ = energy_to_carbon(e.answer, ctx.region)
        o_c = None
        if e.other:
            o_c, _, _ = energy_to_carbon(e.other, ctx.region)
        return PhaseMetric(
            name=self.name, unit=f"gCO2e (@{intensity:.0f} g/kWh, {isrc})",
            reasoning=r_c, answer=a_c, method=e.method,
            other=o_c, other_label=e.other_label,
        )


# --------------------------------------------------------------------------- #
# Axis 5: cost (exact for API per-token; linear for self-hosted GPU-hours).    #
# --------------------------------------------------------------------------- #
class CostExtractor:
    name = "cost_usd"

    def extract(self, ctx: CallContext) -> PhaseMetric:
        p = ctx.pricing
        if p is None:
            return PhaseMetric(self.name, "USD", 0.0, 0.0, "unavailable")

        if p.mode == "api" and p.api_output_usd_per_1k is not None:
            price = p.api_output_usd_per_1k / 1000.0
            return PhaseMetric(
                name=self.name, unit="USD",
                reasoning=ctx.split.reasoning_tokens * price,
                answer=ctx.split.answer_tokens * price, method="exact")

        if p.mode == "self_hosted" and p.gpu_hourly_usd is not None and ctx.windows:
            total_cost = p.gpu_hourly_usd * p.num_gpus * (ctx.windows.total_time / 3600.0)
            r_share = ctx.split.reasoning_tokens / (ctx.split.total_tokens or 1)
            return PhaseMetric(
                name=self.name, unit="USD",
                reasoning=total_cost * r_share, answer=total_cost * (1 - r_share),
                method="linear")

        return PhaseMetric(self.name, "USD", 0.0, 0.0, "unavailable")


# --------------------------------------------------------------------------- #
# Axis 6: memory / KV-cache (modeled bytes; sampled occupancy if provided).    #
# --------------------------------------------------------------------------- #
class MemoryExtractor:
    name = "kv_bytes"

    def extract(self, ctx: CallContext) -> PhaseMetric:
        spec = ctx.resolved_spec()
        if spec is None:
            return PhaseMetric(self.name, "bytes", 0.0, 0.0, "unavailable")
        per_tok = spec.kv_bytes_per_token()
        return PhaseMetric(
            name=self.name, unit="bytes",
            reasoning=float(ctx.split.reasoning_tokens * per_tok),
            answer=float(ctx.split.answer_tokens * per_tok),
            method="modeled",
            other=float(ctx.prefill_tokens * per_tok) or None,
            other_label="prefill" if ctx.prefill_tokens else None,
        )


class GpuMemSampledExtractor:
    name = "gpu_mem_bytes_sampled"

    def extract(self, ctx: CallContext) -> PhaseMetric:
        if ctx.gpu_mem_bytes_reasoning is None or ctx.gpu_mem_bytes_answer is None:
            return PhaseMetric(self.name, "bytes", 0.0, 0.0, "unavailable")
        return PhaseMetric(
            name=self.name, unit="bytes",
            reasoning=float(ctx.gpu_mem_bytes_reasoning),
            answer=float(ctx.gpu_mem_bytes_answer), method="sampled")


# --------------------------------------------------------------------------- #
# Axis 7: compute (modeled FLOPs + GPU-seconds; sampled SM util if provided).  #
# --------------------------------------------------------------------------- #
class ComputeExtractor:
    name = "flops"

    def extract(self, ctx: CallContext) -> PhaseMetric:
        spec = ctx.resolved_spec()
        if spec is None:
            return PhaseMetric(self.name, "FLOPs", 0.0, 0.0, "unavailable")
        per_tok = spec.decode_flops_per_token()
        return PhaseMetric(
            name=self.name, unit="FLOPs",
            reasoning=float(ctx.split.reasoning_tokens) * per_tok,
            answer=float(ctx.split.answer_tokens) * per_tok, method="modeled")


class GpuSecondsExtractor:
    name = "gpu_seconds"

    def extract(self, ctx: CallContext) -> PhaseMetric:
        if ctx.windows is None:
            return PhaseMetric(self.name, "gpu-s", 0.0, 0.0, "unavailable")
        w, g = ctx.windows, ctx.num_gpus
        return PhaseMetric(
            name=self.name, unit="gpu-s",
            reasoning=w.reasoning_time * g, answer=w.answer_time * g,
            method="windowed")


# --------------------------------------------------------------------------- #
# The default axis set and the profiling entry point.                          #
# --------------------------------------------------------------------------- #
def default_extractors() -> list[MetricExtractor]:
    return [
        TokenExtractor(), LatencyExtractor(), EnergyExtractor(), CarbonExtractor(),
        CostExtractor(), MemoryExtractor(), GpuMemSampledExtractor(),
        ComputeExtractor(), GpuSecondsExtractor(),
    ]


@dataclass
class CallProfile:
    request_id: str
    model: str
    reasoning_tokens: int
    answer_tokens: int
    prefill_tokens: int
    metrics: dict[str, PhaseMetric]

    @property
    def trace_fraction(self) -> float:
        t = self.reasoning_tokens + self.answer_tokens
        return self.reasoning_tokens / t if t else 0.0

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id, "model": self.model,
            "reasoning_tokens": self.reasoning_tokens,
            "answer_tokens": self.answer_tokens,
            "prefill_tokens": self.prefill_tokens,
            "trace_fraction": round(self.trace_fraction, 4),
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
        }

    def as_record(self) -> CallRecord:
        e = self.metrics.get("energy_j")
        c = self.metrics.get("carbon_g")
        return CallRecord(
            request_id=self.request_id, model=self.model,
            reasoning_tokens=self.reasoning_tokens,
            answer_tokens=self.answer_tokens, prefill_tokens=self.prefill_tokens,
            energy_j=(e.reasoning + e.answer + (e.other or 0)) if e else None,
            carbon_g=(c.reasoning + c.answer + (c.other or 0)) if c else None,
        )


def profile(ctx: CallContext, extractors: list[MetricExtractor] | None = None) -> CallProfile:
    """Run every axis over one call and collect the per-phase metrics."""
    exts = extractors if extractors is not None else default_extractors()
    metrics: dict[str, PhaseMetric] = {}
    for ext in exts:
        m = ext.extract(ctx)
        metrics[m.name] = m
    return CallProfile(
        request_id=ctx.request_id, model=ctx.model,
        reasoning_tokens=ctx.split.reasoning_tokens,
        answer_tokens=ctx.split.answer_tokens,
        prefill_tokens=ctx.prefill_tokens, metrics=metrics,
    )
