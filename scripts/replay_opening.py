"""Replay a saved session's opening on local or Claude models (no search).

The engine is rebuilt from the session as it stood before the Chair's opening (its
first research notes kept, memory empty, today's date set to the opening's day), and
the opening prompt it would send goes to each model: through Ollama, or through the
claude CLI for a `claude:<model>` entry (e.g. `claude:opus`; uses quota, recorded in
the ledger). Prints each opening and a few counts: lettered readings in the
questions to the user, @-mentions of members, and a `--flag` regex.

    uv run python scripts/replay_opening.py SESSION_DIR --models qwen3.6:latest \\
        --runs 3 [--root DIR] [--flag "disjunct|\\bOR\\b"] [--local-only]

`--local-only` seats the Chair as a local-only session does, so the prompt is
trimmed to the local model's context like in that session.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import tempfile
from datetime import date, datetime, tzinfo
from pathlib import Path
from unittest import mock

from replay_turn import _run, model_draft, model_think

from privy_council.backends.base import CallTag, ChatMessage, CompletionRequest
from privy_council.backends.claude_cli import ClaudeCliBackend
from privy_council.backends.registry import BackendRegistry
from privy_council.config import Settings, load_settings
from privy_council.engine import protocol
from privy_council.engine.budget import Ledger
from privy_council.engine.protocol import DebateEngine
from privy_council.loaders.councils import load_councils
from privy_council.loaders.personas import load_personas
from privy_council.local_only import apply_local_only
from privy_council.memory.store import MemoryStore
from privy_council.models.session import MessageEvent, Phase, SessionState
from privy_council.storage.sessions import SessionStore

READING = re.compile(r"\(([a-d])\)")
CLAUDE = "claude:"


def _frozen_clock(day: date) -> type[datetime]:
    """Return a datetime class whose now() falls on `day` (the opening's own date)."""

    class Frozen(datetime):
        """datetime with now() pinned to the replayed session's day."""

        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Frozen:
            """Return noon on the pinned day."""
            return cls(day.year, day.month, day.day, 12, tzinfo=tz)

    return Frozen


def build_opening(settings: Settings, session: Path, local_only: bool) -> tuple[str, str, float]:
    """Rebuild (system, user, temperature) of the session's opening call."""
    store = SessionStore.open(session, {})
    meta, events = store.load_meta(), store.events()
    personas, _ = load_personas(settings.personas_dir)
    councils, _ = load_councils(settings.councils_dir, personas)
    council = councils[meta.council]
    cut = next(
        i
        for i, e in enumerate(events)
        if isinstance(e, MessageEvent) and e.message.speaker == council.moderator
    )
    opened = events[cut]
    assert isinstance(opened, MessageEvent)
    out = meta.model_copy(deep=True)
    out.state = SessionState.PAUSED
    rt = out.runtime
    rt.phase, rt.round, rt.round_in_progress, rt.pending = Phase.OPENING, 0, False, []
    rt.research = [n for n in rt.research if n.ts <= opened.message.ts]
    if local_only:
        settings, personas = apply_local_only(settings, personas, {council.moderator})
    engine = DebateEngine(
        settings=settings,
        council=council,
        personas=personas,
        registry=BackendRegistry(settings, Ledger.in_data_dir(settings.data_dir)),
        topic=meta.topic,
        memory=MemoryStore(Path(tempfile.mkdtemp(prefix="council-replay-"))),
        restored=(out, events[:cut]),
    )
    with mock.patch.object(
        protocol, "datetime", _frozen_clock(opened.message.ts.astimezone().date())
    ):
        prompt = engine._opening_prompt()
    chat = [ChatMessage(role="user", content=prompt.user)]
    system, localized = engine._localized(prompt.system, chat, "opening")
    return system, localized[-1].content, engine.moderator.meta.temperature


def _counts(text: str, nicks: list[str], flag: re.Pattern[str] | None) -> str:
    """Return the counts printed after each opening."""
    readings = len(READING.findall(text))
    mentions = sum(text.count(f"@{n}") for n in nicks)
    flagged = len(flag.findall(text)) if flag else 0
    return f"readings (a)-(d): {readings} · @members: {mentions} · flag: {flagged}"


def run_claude(
    settings: Settings, model: str, request: tuple[str, str, float, int]
) -> tuple[str, str]:
    """Send the opening to Claude through the CLI backend; return its text and time."""
    system, user, _, max_output = request
    backend = ClaudeCliBackend(settings.claude, Ledger.in_data_dir(settings.data_dir))
    req = CompletionRequest(
        system=system,
        messages=[ChatMessage(role="user", content=user)],
        model=model,
        max_output_tokens=max_output,
        tag=CallTag(persona="chair", purpose="replay-opening"),
    )
    result = asyncio.run(backend.complete(req))
    return f"{result.latency_s:.0f} s", result.text


def main() -> None:
    """Replay the opening on each model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Session directory (data/sessions/...)")
    parser.add_argument("--models", nargs="+", default=["qwen3.6:latest"])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--flag", default=None, help="Regex counted in each opening")
    parser.add_argument("--num-ctx", type=int, default=24576)
    parser.add_argument("--max-output", type=int, default=3000)
    parser.add_argument("--root", type=Path, default=None, help="Directory with config.toml")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    settings = load_settings(args.root or Path.cwd())
    system, user, temperature = build_opening(settings, args.session, args.local_only)
    personas, _ = load_personas(settings.personas_dir)
    nicks = [p.name for p in personas.values()]
    flag = re.compile(args.flag) if args.flag else None
    print(f"prompt: {len(system) + len(user)} chars")
    for raw in args.models:
        for n in range(1, args.runs + 1):
            request = (system, user, temperature, args.max_output)
            if raw.startswith(CLAUDE):
                wall, text = run_claude(settings, raw.removeprefix(CLAUDE), request)
            else:
                model, think = model_think(settings, raw)
                response = _run(model, think, request, args.num_ctx, model_draft(settings, model))
                text = response.get("message", {}).get("content", "")
                wall = f"{response['wall_s']:.0f} s"
            print(f"\n===== {raw} run {n} ({wall})\n{text}")
            print(f"----- {_counts(text, nicks, flag)}")


if __name__ == "__main__":
    main()
