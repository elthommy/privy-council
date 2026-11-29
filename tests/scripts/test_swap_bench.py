"""Tests for scripts/swap_bench.py (no Ollama)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))

import swap_bench


def _call(model: str, index: int, total: float) -> swap_bench.Call:
    return swap_bench.Call("a,b", model, index, 0.0, total, [model])


def test_the_summary_splits_the_first_load_from_the_later_ones():
    calls = [_call("a", 0, 40.0), _call("b", 1, 9.0), _call("a", 2, 30.0)]
    calls += [_call("b", 3, 5.0), _call("a", 4, 20.0), _call("b", 5, 7.0)]
    assert swap_bench.summary(calls).splitlines() == [
        "a,b: a first 40.0 s, later median 25.0 s (2 calls)",
        "a,b: b first 9.0 s, later median 6.0 s (2 calls)",
    ]


def test_a_model_with_one_call_has_no_median():
    lines = swap_bench.summary([_call("a", 0, 40.0)]).splitlines()
    assert lines == ["a,b: a first 40.0 s, later median 0.0 s (0 calls)"]


def test_failed_loads_are_counted_and_left_out_of_the_times():
    failed = swap_bench.Call("a,b", "b", 1, 0.0, 27.0, [], "HTTP 500: out of memory")
    lines = swap_bench.summary([_call("a", 0, 7.0), failed]).splitlines()
    assert lines == [
        "a,b: a first 7.0 s, later median 0.0 s (0 calls)",
        "a,b: b FAILED 1 of 1 loads",
    ]
