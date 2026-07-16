"""Minimal test suite. Run: pytest -q  (or: python -m pytest)"""

from traceprobe.core import (SplitResult, resolve_closers,
                             split_by_marker, split_by_marker_ids)
from traceprobe.metrics import (CallContext, PhaseWindows, Pricing, profile,
                                lookup_model_spec, ModelSpec)


def test_marker_ids_split():
    ids = [1, 1, 1, 999, 2, 2]  # 999 is the closer
    s = split_by_marker_ids(ids, [999])
    assert s.reasoning_tokens == 4  # marker counts as reasoning
    assert s.answer_tokens == 2
    assert s.closer_found


def test_no_marker_is_all_answer():
    s = split_by_marker_ids([1, 1, 1], [999])
    assert s.reasoning_tokens == 0
    assert s.answer_tokens == 3
    assert not s.closer_found


def test_text_split_matches_marker():
    text = "ab</think>cd"          # 12 chars
    ids = list(range(len(text)))   # one token per char, so decode maps cleanly

    def decode(sub):
        return text[: len(sub)]

    s = split_by_marker(ids, decode, ["</think>"])
    assert s.closer_found
    assert s.reasoning_tokens == len("ab</think>")  # up to and incl. the marker
    assert s.answer_tokens == len("cd")


def test_resolve_closers():
    assert resolve_closers("deepseek-r1") == ["</think>"]
    assert resolve_closers("Qwen/QwQ-32B") == ["</thought>"]
    assert "</think>" in resolve_closers("some-unknown-model")


def test_registry_and_mla():
    r1 = lookup_model_spec("deepseek-r1")
    distill = lookup_model_spec("deepseek-r1-distill-llama-70b")
    # MLA compresses R1's KV below the 70B GQA model's, despite 10x params
    assert r1.kv_bytes_per_token() < distill.kv_bytes_per_token()


def test_from_hf_config():
    cfg = {"num_hidden_layers": 48, "num_attention_heads": 48,
           "num_key_value_heads": 8, "hidden_size": 6144, "torch_dtype": "bfloat16"}
    spec = ModelSpec.from_hf_config(cfg, name="x-20b", total_params=20e9)
    assert spec.num_layers == 48 and spec.num_kv_heads == 8


def test_all_axes_present_and_labeled():
    split = SplitResult(1000, 100, 1000, True)
    ctx = CallContext("t", "deepseek-r1", split, prefill_tokens=200,
                      windows=PhaseWindows(0.0, 1000 / 50, 1100 / 50),
                      energy_j=None, region="US-MIDA-PJM",
                      pricing=Pricing("api", api_output_usd_per_1k=2.0))
    p = profile(ctx)
    for axis in ["tokens", "latency_s", "energy_j", "carbon_g", "cost_usd",
                 "kv_bytes", "flops", "gpu_seconds"]:
        assert axis in p.metrics
    # trace fraction is reasoning / (reasoning+answer)
    assert abs(p.trace_fraction - 1000 / 1100) < 1e-6
    # energy is modeled off-GPU, and labeled as such
    assert p.metrics["energy_j"].method == "modeled"


def test_energy_scales_with_params():
    from traceprobe.metrics import EnergyExtractor
    ee = EnergyExtractor()
    small = CallContext("s", "llama-3.2-1b", SplitResult(1000, 0, 1000, True))
    big = CallContext("b", "llama-3.3-70b", SplitResult(1000, 0, 1000, True))
    assert ee._j_per_token(small) < ee._j_per_token(big)
