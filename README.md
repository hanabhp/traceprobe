# TraceProbe

**Per-call attribution of the hidden reasoning phase in reasoning LLMs.**

Reasoning models (DeepSeek-R1, QwQ, the OpenAI o-series, and their distills) emit a long
internal chain-of-thought — the *reasoning trace* — before a short, user-visible answer. The
user never sees the trace, but the accelerator generates it, so most of the tokens, energy,
carbon, latency, memory, and cost of a reasoning call are spent on a phase that per-call
metrics collapse into a single number.

TraceProbe finds the reasoning-to-answer boundary in each call and splits **seven axes**
between the two phases, so you can see — and act on — what the hidden phase actually costs.

> Companion artifact for *The Reasoning Tax: Profiling Test-Time Compute Carbon in Agentic AI
> Workloads* (HotCarbon 2026). The paper reports the study; this repo is the tool.

---

## What it measures

For every call, split into the reasoning phase vs the answer phase:

| Axis | What | How it is obtained |
|---|---|---|
| **tokens** | reasoning vs answer token counts | exact — the boundary token |
| **latency** | time-to-first-answer-token, per-phase seconds | exact when streaming; token-share estimate in batch |
| **energy** | GPU joules per phase | measured (NVML) on a GPU; a param-scaled model off-GPU |
| **carbon** | operational gCO₂e per phase | per-phase energy × grid intensity |
| **cost** | USD per phase | per-token API price, or $/GPU-hour |
| **memory** | KV-cache bytes per phase | modeled from the model's attention config |
| **compute** | FLOPs and GPU-seconds per phase | modeled from active params; GPU-seconds from timing |

Every value carries a `method` label — `exact`, `linear`, `windowed`, `sampled`, `modeled`,
or `unavailable` — so a number is never mistaken for something more precise than it is.

### Honest scope (please read)

- **On a real GPU**, energy comes from the NVML device energy counter (an accumulated
  counter, robust to sampling frequency), and carbon is that energy × your grid intensity.
- **Without a GPU** (e.g. on a laptop, or in the demo), energy is a **modeled estimate** from
  an energy-per-token constant scaled by the model's active parameters, and carbon uses a
  small static table of regional grid averages. These are *estimates for exploration*, not
  hardware measurements — and the tool labels them `modeled` everywhere.
- The token split, the ratio, and the memory/compute shape are properties of the model's
  generation and are the same regardless of hardware; only the absolute joules and grams
  depend on the device and grid.

---

## Install

```bash
pip install -e .            # from a clone
# or, once published:
# pip install traceprobe
```

Requires Python 3.9+. Core has no heavy dependencies; the demo chart needs `matplotlib`,
real GPU energy needs `nvidia-ml-py` (NVML), and live grid intensity needs an Electricity
Maps token. See [requirements.txt](requirements.txt).

## Quickstart — no GPU needed

```bash
python -m traceprobe.demo
```

This runs the real boundary parser on a set of paper-anchored sample calls, attributes all
seven axes per phase, prints a table, and writes a two-panel chart (`traceprobe_demo.png`)
showing where the carbon goes and that the reasoning share is consistent across axes.

Add `--json` for machine-readable per-call records, or `--traces your.json` to use your own.

## Measure your own model

### A) Instrument a running vLLM server

```python
from vllm import LLM, SamplingParams
from traceprobe.vllm_patch import instrument_llm
from traceprobe import Pricing

llm = LLM(model="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B")

# wrap generate() so each call also emits a per-phase profile
generate = instrument_llm(
    llm,
    region="US-MIDA-PJM",                              # your grid zone
    pricing=Pricing(mode="self_hosted", gpu_hourly_usd=2.5, num_gpus=1),
)

outputs = generate(["Prove that sqrt(2) is irrational."],
                   SamplingParams(max_tokens=4096))
# one JSON record per request is printed (or pass sink=... to route it)
```

TraceProbe reads the model's `config.json` straight from the engine, so the modeled axes
self-configure for whatever model you loaded. It does not change the kernel, the model, or
the request format, and adds well under 1% overhead.

### B) Profile from data you already have

If you have completions (token counts, timings), build a `CallContext` and call `profile`:

```python
from traceprobe import (CallContext, SplitResult, PhaseWindows, Pricing,
                        lookup_model_spec, profile)

split = SplitResult(reasoning_tokens=3720, answer_tokens=300,
                    boundary_index=3720, closer_found=True)

ctx = CallContext(
    request_id="demo-1", model="deepseek-r1", split=split,
    prefill_tokens=850,
    windows=PhaseWindows(t_start=0.0, t_boundary=3720/45, t_end=4020/45),
    energy_j=None,                       # None -> modeled; set measured joules on a GPU
    region="US-MIDA-PJM",
    spec=lookup_model_spec("deepseek-r1"),
    pricing=Pricing(mode="api", api_output_usd_per_1k=2.19),
)

prof = profile(ctx)
print(prof.to_dict())                    # every axis, per phase, with method labels
```

### Any model, unknown to the registry

Pass a Hugging Face `config.json` and the memory/compute/energy axes configure themselves:

```python
from traceprobe import ModelSpec, load_config_json
spec = ModelSpec.from_hf_config(load_config_json("path/to/config.json"),
                                name="my-model", total_params=20e9)
```

TraceProbe ships built-in specs for ~25 open models (Llama 3.x 1B–70B, Qwen2.5 7B–72B, the
DeepSeek-R1 distills 1.5B–70B, DeepSeek-R1/V3, QwQ, Mixtral, Gemma-2, Mistral, Phi-4).

---

## Configuration

| Environment variable | Effect |
|---|---|
| `ELECTRICITYMAPS_TOKEN` | use live Electricity Maps grid intensity instead of the static table |
| `TRACEPROBE_REGION` | default grid zone (e.g. `SE`, `DE`, `US-CAL-CISO`, or an AWS alias like `us-east-1`) |
| `TRACEPROBE_J_PER_TOKEN_70B` | energy-model anchor (J/token for a dense ~70B on your hardware) |
| `TRACEPROBE_PREFILL_FRACTION` | fraction of per-call energy attributed to prefill (default 0.11) |

## Extending it

Every axis is a `MetricExtractor` returning a `PhaseMetric`. Adding a new axis is one class
and one line in `default_extractors()` — nothing else changes.

## Tests

```bash
pip install pytest && pytest -q
```

## Citing

If you use TraceProbe, please cite the paper (see [CITATION.cff](CITATION.cff)):

> H. B. Pasandi and T. Nadeem. *The Reasoning Tax: Profiling Test-Time Compute Carbon in
> Agentic AI Workloads.* HotCarbon 2026.

## License

MIT — see [LICENSE](LICENSE).
