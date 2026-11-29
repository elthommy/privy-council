"""Measure what a model swap costs: alternate two local models, time each load (no Claude).

A council whose seats sit on different local models makes Ollama swap them. A big
MoE mostly in RAM (qwen3.8-flash-next, nemotron Super) may then be reloaded from
disk, which adds to every turn after a swap. Each pair is sent `--cycles` times as
A, B, A, B...: a short "Say OK." with the engine's options (`num_ctx`, `think` from
the config, and `draft_num_predict` like the engine), so the time is load and prefill,
not generation. Every call records Ollama's `load_duration`, the wall time and which
models stay loaded (`/api/ps`). A failed load is recorded, not raised.

`--pause S` waits S seconds before each call (does a slow unload cause failures?);
`--ignore-draft-config` leaves `draft_num_predict` out, as `load_gate.py` does without
`+nodraft` (the 2026-11-24 Bolt draft-model OOM).

    uv run python -u scripts/swap_bench.py --pairs qwen3.8-flash-next:iq4xs,gemma4:26b \\
        qwen3.8-flash-next:iq4xs,nemotron-3.5-bolt:latest --cycles 3 \\
        --out data/bench/runs/swap-qf.jsonl

Everything is unloaded before each pair, so the first call of a pair is a cold load.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from load_gate import NS, OLLAMA, TIMEOUT_S, payload, think_option, unload_all

from privy_council.config import OllamaModelConfig, Settings, load_settings

TURN = {"temperature": 0.7, "max_output": 5, "system": "Be brief.", "user": "Say OK."}


@dataclass
class Call:
    """One call in a swap sequence."""

    pair: str
    model: str
    index: int
    load_s: float
    total_s: float
    resident: list[str]
    error: str = ""
    pause_s: float = 0.0
    engine_draft: bool = True


def call(
    client: httpx.Client, settings: Settings, model: str, engine_draft: bool = True
) -> tuple[float, float, list[str], str]:
    """Send the short turn to one model; return load and wall seconds, loaded models, error.

    A failed load (Ollama answers 500, e.g. out of GPU memory) is a result, not a crash.
    """
    config = settings.ollama.models.get(model, OllamaModelConfig())
    body = payload(model, config, TURN, think_option(client, model, config))
    if engine_draft and config.draft_num_predict is not None:
        body["options"]["draft_num_predict"] = config.draft_num_predict
    start = time.monotonic()
    response = client.post("/api/chat", json=body)
    total = time.monotonic() - start
    data = response.json() if response.is_success else {}
    error = "" if response.is_success else f"HTTP {response.status_code}: {response.text[:200]}"
    resident = sorted(m["name"] for m in client.get("/api/ps").json()["models"])
    return round(data.get("load_duration", 0) / NS, 1), round(total, 1), resident, error


def run_pair(
    client: httpx.Client,
    settings: Settings,
    pair: list[str],
    cycles: int,
    pause_s: float = 0.0,
    engine_draft: bool = True,
) -> list[Call]:
    """Alternate the pair's models `cycles` times from a cold start."""
    unload_all(client)
    calls = []
    for index in range(cycles * len(pair)):
        model = pair[index % len(pair)]
        time.sleep(pause_s)
        load_s, total_s, resident, error = call(client, settings, model, engine_draft)
        calls.append(
            Call(
                ",".join(pair),
                model,
                index,
                load_s,
                total_s,
                resident,
                error,
                pause_s,
                engine_draft,
            )
        )
        status = f"FAILED {error}" if error else f"loaded: {resident}"
        print(f"  {model:32} load {load_s:6.1f} s  wall {total_s:6.1f} s  {status}")
    return calls


def summary(calls: list[Call]) -> str:
    """Return one line per pair and model: its first load, then the median of the later ones."""
    lines = []
    for pair in dict.fromkeys(c.pair for c in calls):
        for model in dict.fromkeys(pair.split(",")):
            mine = [c for c in calls if c.pair == pair and c.model == model]
            own = [c.total_s for c in mine if not c.error]
            failed = len(mine) - len(own)
            if failed:
                lines.append(f"{pair}: {model} FAILED {failed} of {len(mine)} loads")
            if not own:
                continue
            later = statistics.median(own[1:]) if own[1:] else 0.0
            lines.append(
                f"{pair}: {model} first {own[0]:.1f} s, later median {later:.1f} s"
                f" ({len(own) - 1} calls)"
            )
    return "\n".join(lines)


def main() -> None:
    """Run every pair and append the calls to `--out`."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--pairs", nargs="+", required=True, help="model,model[,model...]")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default=OLLAMA)
    parser.add_argument("--pause", type=float, default=0.0, help="seconds before each call")
    parser.add_argument("--ignore-draft-config", action="store_true")
    args = parser.parse_args()
    settings = load_settings(None)
    calls: list[Call] = []
    with httpx.Client(base_url=args.base_url, timeout=TIMEOUT_S) as client:
        for pair in args.pairs:
            print(pair)
            new = run_pair(
                client,
                settings,
                pair.split(","),
                args.cycles,
                args.pause,
                not args.ignore_draft_config,
            )
            with args.out.open("a") as out:
                out.writelines(json.dumps(asdict(c)) + "\n" for c in new)
            calls += new
    print(summary(calls))


if __name__ == "__main__":
    main()
