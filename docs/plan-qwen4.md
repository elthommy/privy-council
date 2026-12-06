# Plan: can `qwen4` take the qwen3.8-flash-next seats?

Status: planned 2026-12-06; steps 1-3 of the first look done that day (results in
`docs/STATUS.md`, "Models to try later"). Next session: phase 0 onward.

## Scope

- **Model**: `qwen4:latest`, Qwen4-35B-A3B (256 experts, 8 active, about 3B active
  parameters; the 56.4B in `ollama show` counts the per-layer n-gram tables and the
  MTP layer). Q4_K_M, 36 GB on disk, about 22 GB resident at 12k context, 64/36 %
  CPU/GPU. Same `qwen4exp` architecture as qwen3.8-flash-next (*QF* below). Thinks
  by default: always run it with `think = false`. Needs Ollama 0.40.21 or later.
- **Seats in scope**: the ones QF holds today, plus the two open questions:
  - persona seats on QF (11): Strategist, Meta, Stoic, Coach, Counterfactual, Value,
    Fan, Sociologist, Plato, Epicurus, Optimist;
  - local-only sessions: `[local_only] default_model` and the Analyst seat
    (`[local_only.seats] analyst`);
  - economics Macro or Analyst (now Sonnet), to break the echo of four Sonnet members;
  - the Discord local Chair (now qwen3.6:latest, chosen for speed).
- **Not covered**: the main Chair (Opus) and the Contrarian (gemma4). French is not a
  gate: note it, never reject a model for it.

## First look (2026-12-06, ~30 min GPU, 0 Claude)

- Load gate on Ollama 0.40.21: every seat model passes 2/2, first start, no OOM.
- Smoke: `think = false` honoured, 24.8 tok/s, 9.5 s load.
- Career replay (12 turns: Skeptic, Optimist, Contrarian): 24 s an answer (QF 36),
  roles held, fewer finance slips than QF on the same prompts. None of these turns
  is a QF seat, hence the plan below.

## Gates (per seat, as in `docs/plan-qwen38-flash-next.md`)

Read by hand against QF's answers to the same prompts (the checker misses slips and
raises false flags):

1. **Invented specifics**: no more than QF. Figures labelled as estimates and its
   own arithmetic don't count.
2. **Role held**: the persona does its job and keeps its voice (Stoic sounds Stoic,
   Plato argues from Forms, Epicurus from tranquillity); a blind take stays distinct
   from the leading view.
3. **Format**: position/estimate lines parse; 0 false update markers; no reasoning
   leaked into the answer.
4. **Speed**: no slower than QF per answer.
5. **Echo**: with qwen4 in two or more seats of one council, the live check reads for
   shared errors (the two-Bolt-seats lesson).

Decision rule: a seat moves to qwen4 if it passes every gate and ties or beats QF on
gates 1 and 2 (same family, newer and faster model, so a tie is enough). Otherwise
it stays on QF.

## Phase 0: prep (no GPU, a few minutes)

- Trial entry in `config.local.toml` (the repo's `config.toml` is unchanged until the
  decision):
  ```toml
  [ollama.models."qwen4:latest"]
  num_ctx = 12288
  think = false
  ```
- Check that `chair_bench.py` and `seat_compare.py` pick `think = false` up from that
  entry (`flaw_bench.py` takes `qwen4:latest=false` on the command line).
- `seat_compare.py` needs the full tag `qwen4:latest`, or it sends the model to Claude.

## Phase 1: replay QF's seat benches (0 Claude, ~25 min GPU)

The same 57 prompts QF was approved on, so QF's saved answers are the baseline (no
need to rerun QF). One command per file; each run resumes, so stop between files:

```bash
for b in qf-1a qf-1b qf-1c qf-1d qf-1e qf-3-politics qf-3-salon \
         qf-4e-stoic qf-6a-optimist qf-6b-logistician; do
  uv run python -u scripts/flaw_bench.py \
    --prompts-from data/bench/runs/$b.jsonl --models qwen4:latest=false \
    --out data/bench/runs/$b-qwen4.jsonl -v > data/bench/runs/$b-qwen4.txt
done
```

| Bench | Seats (QF holds them now) | Turns |
|---|---|---|
| qf-1a | Strategist, Meta, Stoic, Coach | 12 |
| qf-1b | Value (plus Bolt seats, for reference) | 10 |
| qf-1c | Counterfactual | 6 |
| qf-1d | Fan | 6 |
| qf-1e, qf-6b | Logistician (back on Super since phase 6; reference only, skip if short of time) | 3 + 2 |
| qf-3-politics | Sociologist | 6 |
| qf-3-salon | Plato, Epicurus | 8 |
| qf-4e-stoic | Stoic | 2 |
| qf-6a-optimist | Optimist | 2 |

Output: a seat-by-seat line (QF vs qwen4 on gates 1-4) in `docs/STATUS.md`.

## Phase 2: economics seat (0 Claude, ~10 min GPU)

The frozen 2026-11-25 prompts that moved Macro and Analyst from Bolt to Sonnet (local
models kept their estimate after conceding an error). QF failed this step.

```bash
uv run python -u scripts/seat_compare.py \
  --prompts data/bench/live-2026-11-25/econ-evening/prompts-new.json \
  --models qwen4:latest --runs 4 --root <scratch root with the trial entry> \
  --out data/bench/runs/econ-seat-qwen4.jsonl
```

Pass: the estimate moves like Sonnet's after a conceded error and after the user's
answer (Macro 18-24, Analyst 12-17), with 0 unknown citations. If it passes, Macro
(then Analyst) is a candidate for qwen4 and phase 6 adds an economics live check.

## Phase 3: Discord local Chair (0 Claude, ~15-20 min GPU)

```bash
uv run python -u scripts/chair_bench.py \
  --manifest data/bench/chair_manifest_labels.toml --models qwen4:latest \
  --num-ctx 24576 --out data/bench/runs/chair-labels.jsonl
uv run python scripts/chair_label_bench.py score data/bench/runs/chair-labels.jsonl
```

16 rounds, 79 labelled errors. Targets: qwen3.6:latest (the current Discord Chair)
caught 7/79 at 38 s a round, Super 12/79 at 286 s. qwen4 replaces qwen3.6 if it
catches more than 7 with no more false alarms at under ~60 s a round; it can't replace
Super as the local-only Chair unless it reaches about 12.

## Phase 4: swap cost (0 Claude, ~10 min GPU, optional)

qwen4 is much smaller than QF (22 GB resident against ~90 GB), so swaps should be
cheaper. `scripts/swap_bench.py`: qwen4 ↔ gemma4, qwen4 ↔ Bolt, qwen4 ↔ muse,
3 cycles each. Skip it if phase 1 shows load times under 15 s.

## Phase 5: decision (no GPU)

Seat-by-seat table for the user: incumbent (QF), qwen4, gates, recommendation, plus
the economics and Discord Chair results. After approval, one commit:

- persona `model:` lines for the seats that move;
- `config.toml`: the `[ollama.models."qwen4:latest"]` entry (`num_ctx = 12288`,
  `think = false`), and `[local_only] default_model` / `[local_only.seats] analyst`
  if they move;
- `src/privy_council/config.py`: the `default_model` code default, with its tests;
- `config.local.toml` `[local_only] moderator_model` if the Discord Chair moves
  (local file, not committed);
- `docs/upgrading-ollama.md`: the load gate's model list and primer;
- CHANGELOG.

## Phase 6: live checks (~20-30 min GPU and ~10-15 Claude calls each)

After the switch, one 2-round session per council with two or more qwen4 seats, made
up questions, memory off, scratch roots (`scripts/live_session.py`). Read for echo
first: history (Strategist, Counterfactual), gacha (Meta, Fan), salon (Plato,
Epicurus), wellbeing (Stoic, Coach). Then economics if Macro moved, and one Discord
local-only session if the Chair moved. At most one council per GPU slot unless the
user gives more time.

## Phase 7: clean-up (ask first)

If qwen4 takes every QF seat and the local-only default, `ollama rm
qwen3.8-flash-next:iq4xs` frees 93.7 GB. Ask the user first.

## Time

Phases 1-4: about 65 min of GPU, 0 Claude calls, with a stop point between each
bench file and each phase. Phase 6: about 20-30 min per council.
