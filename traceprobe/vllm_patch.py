"""Runtime vLLM integration for TraceProbe.

TraceProbe does not modify the vLLM inference kernel, the batching scheduler, or
the request format. It attaches at request completion, reads the generated token
ids, finds the reasoning-to-answer boundary, measures (or estimates) energy, and
emits a full :class:`~traceprobe.metrics.CallProfile` (all axes) per request.

Two entry points:

1. ``instrument_llm(llm, ...)`` wraps an in-process ``vllm.LLM`` so each
   ``generate`` call also yields per-request profiles. Simplest offline path.
2. ``build_profile_from_output(...)`` turns one vLLM ``RequestOutput`` into a
   profile; wire it into an online server's completion callback.

vLLM is imported lazily, so ``import traceprobe`` works on a machine without
vLLM or a GPU; only :func:`instrument_llm` needs vLLM.
"""

from __future__ import annotations

from typing import Any, Callable

from .core import resolve_closers, split_by_marker, split_by_marker_ids
from .energy import GpuEnergyMeter
from .metrics import (CallContext, CallProfile, PhaseWindows, Pricing,
                      lookup_model_spec, profile)

Sink = Callable[[CallProfile], None]


def _windows_from_vllm_metrics(request_output: Any, reasoning_tokens: int,
                               total_tokens: int) -> PhaseWindows | None:
    """Build phase windows from vLLM's RequestOutput.metrics.

    vLLM exposes arrival_time, first_token_time, last_token_time, finished_time
    but NOT the boundary-token time. We take the decode span and estimate the
    boundary by token share, marking boundary_measured=False so the latency axis
    is labeled 'modeled'. For an exact per-phase latency, use a streaming path.
    """
    m = getattr(request_output, "metrics", None)
    if m is None:
        return None
    t0 = getattr(m, "first_token_time", None) or getattr(m, "arrival_time", None)
    t1 = getattr(m, "last_token_time", None) or getattr(m, "finished_time", None)
    if t0 is None or t1 is None or t1 <= t0:
        return None
    frac = (reasoning_tokens / total_tokens) if total_tokens else 0.0
    return PhaseWindows(t_start=t0, t_boundary=t0 + frac * (t1 - t0), t_end=t1,
                        boundary_measured=False)


def build_profile_from_output(
    request_output: Any,
    model: str,
    tokenizer: Any,
    energy_j: float | None = None,
    energy_source: str = "unknown",
    region: str | None = None,
    pricing: Pricing | None = None,
    num_gpus: int = 1,
    config: dict | None = None,
) -> CallProfile:
    """Turn a single vLLM ``RequestOutput`` into a full :class:`CallProfile`."""
    gen = request_output.outputs[0]
    token_ids = list(gen.token_ids)
    prompt_ids = list(getattr(request_output, "prompt_token_ids", []) or [])

    closers = resolve_closers(model)
    marker_ids: list[int] = []
    for c in closers:
        try:
            ids = tokenizer.encode(c, add_special_tokens=False)
            if len(ids) == 1:
                marker_ids.append(ids[0])
        except Exception:
            pass
    if marker_ids:
        split = split_by_marker_ids(token_ids, marker_ids)
    else:
        split = split_by_marker(
            token_ids,
            decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
            closers=closers)

    windows = _windows_from_vllm_metrics(
        request_output, split.reasoning_tokens, split.total_tokens)

    ctx = CallContext(
        request_id=str(getattr(request_output, "request_id", "unknown")),
        model=model, split=split, prefill_tokens=len(prompt_ids),
        windows=windows, energy_j=energy_j, energy_source=energy_source,
        region=region, spec=lookup_model_spec(model, config=config),
        pricing=pricing, num_gpus=num_gpus)
    return profile(ctx)


def instrument_llm(llm: Any, sink: Sink | None = None, region: str | None = None,
                   pricing: Pricing | None = None, device_index: int = 0,
                   num_gpus: int = 1) -> Callable[..., list]:
    """Wrap ``vllm.LLM`` so each generate call also emits per-request profiles.

    Returns a callable with the same signature as ``llm.generate``; it returns
    the usual vLLM outputs and additionally pushes one :class:`CallProfile` per
    request into ``sink`` (defaults to printing JSON lines). GPU energy is
    measured across the batch and apportioned to each request by output-token
    share before the per-phase split.
    """
    import json

    tokenizer = llm.get_tokenizer()
    mcfg = getattr(getattr(llm, "llm_engine", None), "model_config", None)
    model_name = getattr(mcfg, "model", "unknown") if mcfg else "unknown"
    hf_config = getattr(mcfg, "hf_config", None)
    hf_config = vars(hf_config) if hf_config is not None else None

    if sink is None:
        def sink(prof: CallProfile) -> None:  # type: ignore
            print(json.dumps(prof.to_dict()))

    original_generate = llm.generate

    def generate(*args, **kwargs):
        with GpuEnergyMeter(device_index=device_index) as meter:
            outputs = original_generate(*args, **kwargs)
        total_out = sum(len(o.outputs[0].token_ids) for o in outputs) or 1
        meter.output_tokens = total_out
        batch_energy = meter.energy_j or 0.0

        for o in outputs:
            out_tokens = len(o.outputs[0].token_ids) or 1
            prof = build_profile_from_output(
                o, model=model_name, tokenizer=tokenizer,
                energy_j=batch_energy * (out_tokens / total_out),
                energy_source=meter.source or "unknown",
                region=region, pricing=pricing, num_gpus=num_gpus, config=hf_config)
            sink(prof)
        return outputs

    return generate
