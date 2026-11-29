"""Tests for scripts/swap_bench.py (no Ollama)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))

import swap_bench

from privy_council.config import OllamaModelConfig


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


def _client(seen: list[dict]) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "bolt"}]})
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"load_duration": 2_000_000_000})

    return httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handle))


def _settings() -> SimpleNamespace:
    config = OllamaModelConfig(think=False, draft_num_predict=0)
    return SimpleNamespace(ollama=SimpleNamespace(models={"bolt": config}))


def test_the_configured_draft_option_is_sent_like_the_engine():
    seen: list[dict] = []
    load_s, _, resident, error = swap_bench.call(_client(seen), _settings(), "bolt")
    assert seen[0]["options"]["draft_num_predict"] == 0
    assert (load_s, resident, error) == (2.0, ["bolt"], "")


def test_the_draft_option_can_be_left_out_to_reproduce_the_old_failure():
    seen: list[dict] = []
    swap_bench.call(_client(seen), _settings(), "bolt", engine_draft=False)
    assert "draft_num_predict" not in seen[0]["options"]
