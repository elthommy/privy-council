# Plan: can `qwen3.8-flash-next` take council seats?

Status: planned 2026-11-29; phases 0-3 done 2026-11-29/30 (results in `docs/STATUS.md`).
Phase 4 live checks remain: see "Next session" at the end.

## Scope

- **Model**: `qwen3.8-flash-next:iq4xs` (unsloth UD-IQ4_XS GGUF, merged and imported
  by hand; 93.7 GB, ~75 % on CPU at 12k context, `think = false`). Called *QF* below.
- **Seats in scope**: every seat except the Chair (all councils, including the
  Discord local Chair) and the Contrarian (gemma4 stays there).
  - Local seats first, 24 in all: qwen3.6:27b (coach, epicurus, meta, optimist,
    plato, sociologist, stoic, strategist), Bolt (economist, polsci, realist, rigor,
    saver, value, vitality), gemma4:26b (counterfactual, fixer, nietzsche, skeptic,
    socrates, steelman), muse-glimmer:30b (fan, pragmatist), Super (logistician).
  - Economics Macro or Analyst (now Sonnet): step 1f, to break the echo of four Sonnet
    members.
  - Other Claude seats (Sonnet) last and optional, see phase 5.
- **French is not a gate.** Note French quality, never reject a model for it.
- **Not covered**: the Chair, the Contrarian, thinking modes other than off.

## Already done (2026-11-29, 0 Claude calls)

- Smoke: loads on Ollama 0.40.18, `think:false` honoured, 19 tok/s on a short answer.
- `career-seats` (12 career turns, same prompts as the saved incumbents): 36 s/answer
  (qwen3.6 65), roles as good, a few more financial slips.
- `m18-tags` (16 research-heavy turns): 66 s/answer, 1 unlabelled invention in 16,
  tags used well, no false update markers.

## Gates (per seat)

Scored on the same prompts as the incumbent, read by hand (the checker misses
slips and raises false flags):

1. **Invented specifics**: no more than the incumbent on the same turns. Figures
   labelled as estimates and its own arithmetic don't count.
2. **Role held**: the persona's job is done (Optimist argues the upside, Skeptic
   challenges the user's reading, Steelman builds the strongest other case...),
   and a blind take stays distinct from the leading view.
3. **Format**: position/estimate lines parse; 0 false update markers.
4. **Speed**: within 1.5x the incumbent per answer, or under 90 s, whichever is
   looser. A live round must not get slower than with the incumbent once swaps
   are counted (phase 2).
5. **Echo**: with QF in two or more seats of one council, the live check reads for
   shared errors (the two-Bolt-seats lesson).

Decision rule: a seat moves to QF if it passes all gates and beats the incumbent
on gate 1 or 2, or ties on both and is faster. qwen3.6 seats can move on a tie
(same family, newer model). Otherwise the incumbent stays.

## Phase 0: prep (no GPU)

- Manifests in `data/bench/` (gitignored), 3 turns per seat where sessions exist:
  the blind round 1, a middle round, a late round. Councils with saved sessions:
  career, finance, gacha, purchases, geopolitics, history, wellbeing. Politics and
  salon have none (phase 3).
- Read QF against Bolt on the saved `m18-tags` turns (Bolt answered all 16):
  rigor, value, realist, economist. No GPU needed.
- Trial entry for QF in `config.local.toml` for the live checks only (repo config
  unchanged until the decision): `num_ctx = 12288`, `think = false`.
- `scripts/swap_bench.py` (new, committed): alternates QF with another model through
  `/api/chat` and records `load_duration` and wall time per call.

## Phase 1: replay benches (0 Claude, model by model, SIGINT-safe)

Each run: `flaw_bench.py --manifest <m> --models <incumbent> qwen3.8-flash-next:iq4xs=false`
(the incumbent is rerun on today's prompts unless a saved run with the same prompts
exists, then `--prompts-from`). Stop points between models.

| Step | Seats | Turns | GPU (est.) |
|---|---|---|---|
| 1a | qwen3.6 seats with sessions: strategist, meta, stoic, coach (optimist done) | ~12 | ~25 min |
| 1b | Bolt seats: saver, vitality, plus a later-round set for rigor and value | ~12 | ~20 min |
| 1c | gemma seats: fixer, counterfactual (skeptic done) | ~6 | ~10 min |
| 1d | muse seats: fan, pragmatist | ~6 | ~25 min (muse is slow) |
| 1e | Super seat: logistician | ~3 | ~10 min |
| 1f | Economics, one seat (user, 2026-11-29: four Sonnet members risk echo): Macro first, then Analyst. Forecaster and Insider stay on Claude | frozen prompts | ~10 min |

Step 1f reruns the frozen 2026-11-25 prompts, which moved Macro and Analyst from Bolt to
Sonnet because local models kept their estimate after conceding an error or after the
user's answer: `scripts/seat_compare.py --prompts <econ-evening prompts-new.json> --models
qwen3.8-flash-next:iq4xs --runs 4`. Pass: the estimate moves like Sonnet's (Macro 18-24,
Analyst 12-17) with 0 unknown citations. Only one seat moves to QF, so no new echo forms
between two QF seats. If it passes, phase 4 adds an economics live check with Macro on QF.
QF is also a candidate for Analyst's local-only seat (now Bolt, `[local_only.seats]`).

## Phase 2: swap cost (0 Claude, ~10 min)

QF has 75 % of its 93.7 GB in RAM, so a session switching between QF and
Bolt/gemma/muse may reload it from disk. `swap_bench.py`: QF ↔ gemma4, QF ↔ Bolt,
QF ↔ muse, 3 cycles each, and QF next to Super (history council: both near 90 GB,
they can't stay resident together). Result: seconds per swap, added to gate 4.

## Phase 3: councils with no saved sessions (politics, salon)

For each: one 2-round live session with today's line-up on a made-up question
(baseline, memory off, scratch root via `scripts/live_session.py`), then replay its
member turns with QF (`flaw_bench.py --manifest` on the copied session). ~25 min
GPU and ~6-10 Claude calls (Chair) per council.

## Phase 4: live checks with the candidate line-ups

One 2-round session per council where a seat passed phases 1-3, made-up story,
memory off, scratch root. Read the turns, the round time and model swaps (from the
log) and echoes. Career is ready (Optimist on QF; scratch root setup documented in
`docs/STATUS.md`). ~20-30 min GPU and ~10-15 Claude calls each; at most one council
per GPU slot unless the user gives more time.

## Phase 5 (optional): Claude seats

Only if the user wants it: Claude has no quota limit now, so a local seat saves
nothing and costs GPU time. Same replay method against the saved Sonnet answers
(no new Claude calls); a seat moves only if QF matches Sonnet on gates 1-2.

## Phase 6: decision

Present a seat-by-seat table (incumbent, QF, gates, recommendation) to the user.
After approval: persona `model:` lines, the `config.toml` entry, CHANGELOG. qwen3.6
stays installed for the Discord Chair whatever happens. If QF takes no seat,
`ollama rm qwen3.8-flash-next:iq4xs` frees 93.7 GB.

## Seats after phases 1-3 (2026-11-30)

- **On qwen3.8-flash-next**: Strategist, Meta, Stoic, Coach, Counterfactual, Logistician,
  Value, Fan, Sociologist, Plato, Epicurus; Analyst's local-only seat.
- **Stayed**: Optimist (qwen3.6:27b); Vitality, Rigor, PolSci, Realist, Economist (Bolt);
  Fixer, Skeptic, Steelman, Socrates, Nietzsche, Contrarian (gemma4); Pragmatist (muse);
  Macro and Analyst (Sonnet, failed step 1f).
- **Moved back**: Saver to gemma4 (it was on qwen3.8-flash-next beside Meta, and both
  made the same pull-arithmetic error in a live gacha check).
- Ollama 0.40.19 passes the load gate for every seat model, including loads right after
  qwen3.8-flash-next.

## Next session: phase 4 live checks

Same method as before: one session per council, 2 rounds, a made-up question, memory off,
scratch root (`scripts/live_session.py setup ROOT --council C --max-rounds 2 --memory off`),
answers read by hand, then the ledger copied to `data/usage.jsonl`. Each step stops at a
round boundary. Order by value:

| Step | Council and seats checked | What to read | GPU | Claude calls |
|---|---|---|---|---|
| 4a | gacha: Meta + Fan on QF, Saver + Contrarian on gemma4 | the Meta/Saver echo is gone; Fan in role; no shared error between the two QF seats or the two gemma seats | ~20 min | ~7 |
| 4b | geopolitics: Strategist on QF beside Economist and Realist on Bolt | QF/Bolt swaps live, Strategist's slips (it misread a fact in history) | ~25 min | ~12 |
| 4c | politics: Sociologist on QF | in role, sourced, corrections clean | ~15 min | ~10 |
| 4d | salon: Plato + Epicurus on QF | distinct voices, no echo between the two QF seats | ~10-15 min | ~4 |
| 4e | wellbeing, Stoic only: replay Stoic on 3 turns (`flaw_bench.py --original`), or move it back to qwen3.6:27b | Stoic and Coach (both QF) said near-identical things on 2026-11-29 | ~10 min | 0 |

Total about 85 min of GPU and 35 Claude calls; it can be split over several slots.
Then phase 6: a seat-by-seat summary for the user, and any move back decided there.
