"""Core TraceProbe logic: find the reasoning-to-answer boundary in a generated
sequence and turn a completed call into a structured telemetry record.

This module has no hard dependency on vLLM or a GPU. It operates on token-id
sequences plus a tokenizer-like callable, so it can be unit-tested and demoed on
CPU with recorded traces. The vLLM hook in ``vllm_patch.py`` feeds real requests
into the same functions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field
from typing import Callable, Sequence

# Default markers that close the reasoning trace, per model family. The value is
# the *closing* marker; everything up to and including it is reasoning, and
# everything after it is the user-visible answer.
DEFAULT_THINK_CLOSERS = {
    "deepseek-r1": "</think>",
    "r1-distill": "</think>",
    "qwq": "</thought>",
    "qwen3": "</think>",
    # Fallback list tried when the model name is unknown.
    "_generic": ["</think>", "</thought>"],
}


def resolve_closers(model: str) -> list[str]:
    """Return the ordered list of closing markers to look for, given a model name."""
    name = (model or "").lower()
    for key, marker in DEFAULT_THINK_CLOSERS.items():
        if key == "_generic":
            continue
        if key in name:
            return [marker]
    return list(DEFAULT_THINK_CLOSERS["_generic"])


@dataclass
class SplitResult:
    """The token-level split of one generated sequence."""

    reasoning_tokens: int
    answer_tokens: int
    boundary_index: int  # index in the decoded-token stream where the answer starts
    closer_found: bool

    @property
    def total_tokens(self) -> int:
        return self.reasoning_tokens + self.answer_tokens

    @property
    def trace_fraction(self) -> float:
        return self.reasoning_tokens / self.total_tokens if self.total_tokens else 0.0


def split_by_marker_ids(
    token_ids: Sequence[int],
    marker_ids: Sequence[int],
) -> SplitResult:
    """Fast split: the reasoning closer is (usually) a single special token, so
    we find its token id directly with no detokenization. O(n) in tokens.

    ``marker_ids`` is the set of closing-marker token ids (e.g., the id of
    ``</think>``). The first occurrence ends the reasoning phase; the marker
    token itself counts as reasoning. If none is present, the whole sequence is
    answer tokens.
    """
    if not token_ids:
        return SplitResult(0, 0, 0, False)
    marker_set = set(marker_ids)
    for i, tid in enumerate(token_ids):
        if tid in marker_set:
            boundary = i + 1  # include the marker token in reasoning
            return SplitResult(boundary, len(token_ids) - boundary, boundary, True)
    return SplitResult(0, len(token_ids), 0, False)


def split_by_marker(
    token_ids: Sequence[int],
    decode: Callable[[Sequence[int]], str],
    closers: Sequence[str],
) -> SplitResult:
    """Split a token-id sequence into (reasoning, answer) at the first closing marker.

    Text-based fallback for when the marker is not a single known token id.
    Decodes the full sequence once, locates the earliest closer, then maps that
    character offset to a token index in a single pass (O(n), not O(n^2)).
    """
    if not token_ids:
        return SplitResult(0, 0, 0, False)

    full = decode(token_ids)
    pos = min((full.find(c) for c in closers if c in full), default=-1)
    if pos == -1:
        return SplitResult(0, len(token_ids), 0, False)
    # Character offset just past the marker; map to a token index.
    marker = next(c for c in closers if full.find(c) == pos)
    char_target = pos + len(marker)

    # Single incremental pass: grow decoded length token by token.
    for i in range(1, len(token_ids) + 1):
        if len(decode(token_ids[:i])) >= char_target:
            return SplitResult(i, len(token_ids) - i, i, True)
    return SplitResult(len(token_ids), 0, len(token_ids), True)


@dataclass
class CallRecord:
    """The per-call telemetry record TraceProbe emits.

    Mirrors the record described in the paper:
        {request_id, model, reasoning_tokens, answer_tokens,
         prefill_tokens, energy_j, region, started_at}
    plus a few derived fields that are convenient downstream.
    """

    request_id: str
    model: str
    reasoning_tokens: int
    answer_tokens: int
    prefill_tokens: int
    energy_j: float | None = None
    region: str | None = None
    started_at: float = field(default_factory=time.time)
    # Derived / optional:
    carbon_g: float | None = None
    grid_intensity_g_per_kwh: float | None = None

    @property
    def total_output_tokens(self) -> int:
        return self.reasoning_tokens + self.answer_tokens

    @property
    def trace_fraction(self) -> float:
        t = self.total_output_tokens
        return self.reasoning_tokens / t if t else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_output_tokens"] = self.total_output_tokens
        d["trace_fraction"] = round(self.trace_fraction, 4)
        return d
