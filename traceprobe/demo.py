"""TraceProbe no-GPU demo.

Run:  python -m traceprobe.demo

Loads a set of paper-anchored sample calls, runs the real reasoning/answer
boundary parser on a synthesized token sequence for each (so the split is
recovered by TraceProbe, not hardcoded), attributes all axes per phase, prints a
readable table, and renders a two-panel chart. No GPU and no network required;
energy uses the param-scaled model and carbon uses the static grid table, so the
energy/carbon numbers here are MODELED estimates, not hardware measurements.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import split_by_marker_ids
from .metrics import CallContext, PhaseWindows, Pricing, profile, lookup_model_spec

_DEFAULT = {
    "gpu_hourly_usd": 2.5,
    "calls": [
        {"model": "deepseek-r1", "task": "GAIA-L3", "reasoning_tokens": 3720, "answer_tokens": 300, "prefill_tokens": 850, "decode_rate": 45, "region": "US-MIDA-PJM", "num_gpus": 8},
        {"model": "deepseek-r1", "task": "MATH-500", "reasoning_tokens": 2100, "answer_tokens": 180, "prefill_tokens": 320, "decode_rate": 45, "region": "US-MIDA-PJM", "num_gpus": 8},
        {"model": "deepseek-r1-distill-llama-70b", "task": "GAIA-L3", "reasoning_tokens": 2600, "answer_tokens": 240, "prefill_tokens": 850, "decode_rate": 60, "region": "US-MIDA-PJM", "num_gpus": 2},
        {"model": "qwq-32b", "task": "GAIA-L3", "reasoning_tokens": 1500, "answer_tokens": 260, "prefill_tokens": 850, "decode_rate": 80, "region": "SE", "num_gpus": 1},
        {"model": "qwq-32b", "task": "SWE-bench-Lite", "reasoning_tokens": 1200, "answer_tokens": 320, "prefill_tokens": 1600, "decode_rate": 80, "region": "SE", "num_gpus": 1},
        {"model": "meta-llama/Llama-3.1-8B", "task": "GAIA-L3 (non-reasoning)", "reasoning_tokens": 0, "answer_tokens": 210, "prefill_tokens": 850, "decode_rate": 120, "region": "US-MIDA-PJM", "num_gpus": 1},
    ],
}

_MARKER_ID = 999999  # synthetic single-token reasoning closer for the demo


def _load_traces(path: str | None) -> dict:
    if path:
        return json.loads(Path(path).read_text())
    here = Path(__file__).resolve().parent
    for cand in (here / "sample_traces.json", here.parent / "examples" / "sample_traces.json"):
        if cand.exists():
            return json.loads(cand.read_text())
    return _DEFAULT


def _profile_call(call: dict, gpu_hourly: float):
    """Build a synthetic token sequence, run the REAL parser, then profile."""
    r, a = int(call["reasoning_tokens"]), int(call["answer_tokens"])
    token_ids = ([1] * r + ([_MARKER_ID] if r else []) + [2] * a)
    split = split_by_marker_ids(token_ids, [_MARKER_ID])

    rate = float(call.get("decode_rate", 60))
    windows = PhaseWindows(
        t_start=0.0, t_boundary=split.reasoning_tokens / rate,
        t_end=split.total_tokens / rate, boundary_measured=True)
    ctx = CallContext(
        request_id=f"{call['model']}:{call.get('task','')}",
        model=call["model"], split=split,
        prefill_tokens=int(call.get("prefill_tokens", 0)), windows=windows,
        energy_j=None, region=call.get("region"),
        spec=lookup_model_spec(call["model"]),
        pricing=Pricing(mode="self_hosted", gpu_hourly_usd=gpu_hourly,
                        num_gpus=int(call.get("num_gpus", 1))),
        num_gpus=int(call.get("num_gpus", 1)))
    return profile(ctx)


def _fmt(x: float) -> str:
    ax = abs(x)
    if ax >= 1e9:  return f"{x/1e9:.2f}G"
    if ax >= 1e6:  return f"{x/1e6:.2f}M"
    if ax >= 1e3:  return f"{x/1e3:.2f}k"
    if ax >= 1:    return f"{x:.2f}"
    return f"{x:.4g}"


AXIS_ORDER = ["tokens", "latency_s", "energy_j", "carbon_g", "cost_usd",
              "kv_bytes", "flops", "gpu_seconds"]


def _print_call(prof) -> None:
    print(f"\n=== {prof.model}  |  {prof.request_id.split(':',1)[-1]} ===")
    print(f"  reasoning/answer tokens: {prof.reasoning_tokens}/{prof.answer_tokens}"
          f"   trace fraction: {prof.trace_fraction*100:.1f}%")
    print(f"  {'axis':12s} {'reasoning':>12s} {'answer':>12s} {'trace%':>7s}  method  unit")
    for name in AXIS_ORDER:
        m = prof.metrics.get(name)
        if not m or m.method == "unavailable":
            continue
        print(f"  {name:12s} {_fmt(m.reasoning):>12s} {_fmt(m.answer):>12s} "
              f"{m.reasoning_fraction*100:6.1f}%  {m.method:8s} {m.unit}")


def _aggregate(profiles) -> None:
    print("\n=== aggregate reasoning share across all sample calls ===")
    for ax in ["tokens", "energy_j", "carbon_g", "cost_usd"]:
        r = sum(p.metrics[ax].reasoning for p in profiles if ax in p.metrics)
        a = sum(p.metrics[ax].answer for p in profiles if ax in p.metrics)
        if r + a:
            print(f"  {ax:10s} reasoning={_fmt(r):>10s}  answer={_fmt(a):>10s}  "
                  f"reasoning share = {100*r/(r+a):.1f}%")


def _chart(profiles, out_path: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    labels = [p.request_id.split(":", 1)[-1][:16] for p in profiles]
    x = range(len(profiles))
    dark, light = "#12284b", "#9dbce0"
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))

    r_c = [p.metrics["carbon_g"].reasoning for p in profiles]
    a_c = [p.metrics["carbon_g"].answer for p in profiles]
    axL.bar(x, r_c, color=dark, label="reasoning (hidden)")
    axL.bar(x, a_c, bottom=r_c, color=light, label="answer (visible)")
    axL.set_ylabel("operational carbon per call (gCO2e, modeled)")
    axL.set_title("Where the carbon goes")
    axL.set_xticks(list(x)); axL.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axL.legend(fontsize=8, frameon=False)
    for sp in ("top", "right"): axL.spines[sp].set_visible(False)

    for j, ax in enumerate(["tokens", "energy_j", "carbon_g", "cost_usd"]):
        vals = [100 * p.metrics[ax].reasoning_fraction for p in profiles]
        axR.bar([xi + (j - 1.5) * 0.2 for xi in x], vals, 0.2, label=ax.replace("_", " "))
    axR.set_ylabel("reasoning share (%)"); axR.set_ylim(0, 100)
    axR.set_title("Same split across every axis")
    axR.set_xticks(list(x)); axR.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axR.legend(fontsize=8, frameon=False, ncol=2)
    for sp in ("top", "right"): axR.spines[sp].set_visible(False)

    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="TraceProbe no-GPU demo")
    ap.add_argument("--traces", help="path to a traces JSON (default: bundled)")
    ap.add_argument("--json", action="store_true", help="emit per-call JSON records")
    ap.add_argument("--no-chart", action="store_true", help="skip the chart")
    ap.add_argument("--out", default="traceprobe_demo.png", help="chart output path")
    args = ap.parse_args()

    data = _load_traces(args.traces)
    gpu_hourly = float(data.get("gpu_hourly_usd", 2.5))
    profiles = [_profile_call(c, gpu_hourly) for c in data["calls"]]

    if args.json:
        for p in profiles:
            print(json.dumps(p.to_dict()))
        return

    print("TraceProbe demo - reasoning vs answer attribution across all axes")
    print("(no GPU: energy is the param-scaled MODEL; carbon uses the static grid table)")
    for p in profiles:
        _print_call(p)
    _aggregate(profiles)

    if not args.no_chart:
        out = _chart(profiles, Path(args.out))
        print(f"\nchart written to {out.resolve()}" if out
              else "\n(matplotlib not available; chart skipped)")


if __name__ == "__main__":
    main()
