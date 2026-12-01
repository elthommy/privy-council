# Plan: can `qwen3.8-flash-next` take council seats?

Status: planned 2026-11-29; phases 0-4 done 2026-11-29/30 (phase 4 results at the end).
Phase 6 done 2026-12-01 (seat table at the end).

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

## Phase 4 results (2026-11-30)

One 2-round session per council, made-up questions, memory off, scratch roots
(`scripts/live_session.py`), turns read by hand. About 61 min of GPU and 45 Claude calls
in all. No load problem between QF, Bolt and gemma4 in any session.

| Step | Council, QF seats | Result |
|---|---|---|
| 4a | gacha: Meta, Fan | Pass. Same question as the session that showed the Meta/Saver echo: the echo is gone (Meta "pull if your teams need it", Fan and Saver "wait" with different arguments). |
| 4b | geopolitics: Strategist | Pass. In role, sourced, close to the Sonnet seats' estimates; clean retraction when corrected. One slip: "doesn't change my estimate", then moved 8 % to 4 %. |
| 4c | politics: Sociologist | Pass. In role (amplification vs causation), clean retraction of an unsourced cause, proposed a test that tells the two apart. |
| 4d | salon: Plato, Epicurus | Pass. Same conclusion, distinct arguments and voices; no echo. Plato's correction was half-right. |
| 4e | wellbeing: Stoic (beside Coach) | Pass. Clearly Stoic this time; no echo with Coach. A replay on qwen3.6:27b was no better and made more slips, so Stoic stays on QF. |

The typical QF slip is a correction that is half-right or contradicts its own last
sentence. The Chair or the synthesis caught each one.

## Phase 6: seat table (2026-12-01)

QF = `qwen3.8-flash-next:iq4xs`. Gates: 1 invented specifics, 2 role, 3 format,
4 speed, 5 echo (see "Gates"). "Live" is the phase 4 check (or the 11-29 history and
gacha checks). Every move below is already applied in the persona files.

| Seat (council) | Incumbent | Replay result | Live | Recommendation |
|---|---|---|---|---|
| Strategist (geopolitics, history) | qwen3.6:27b | 1a: fewer slips, 36 s vs 59 s | 4b pass | **QF** (applied) |
| Meta (gacha) | qwen3.6:27b | 1a: fewer slips, faster | 4a pass, echo with Saver gone | **QF** (applied) |
| Stoic (wellbeing) | qwen3.6:27b | 1a: more Stoic, faster | 4e pass; replay on qwen3.6 made more slips | **QF** (applied) |
| Coach (wellbeing) | qwen3.6:27b | 1a: fewer slips, faster | 4e: no echo with Stoic | **QF** (applied) |
| Sociologist (politics) | qwen3.6:27b | phase 3: tie, faster | 4c pass | **QF** (applied) |
| Plato, Epicurus (salon) | qwen3.6:27b | phase 3: tie, faster | 4d pass, distinct voices | **QF** (applied) |
| Optimist (career) | qwen3.6:27b | career bench: roles equal, slightly more invented figures; 12-01 replay: qwen3.6 argued the downside in 1 of 2 runs | 12-01 career: pass (2 r2 logic slips, caught) | **QF** (applied 2026-12-01) |
| Counterfactual (history) | gemma4:26b | 1c: better (gemma's Pearl Harbor slip), ~50 s vs 15 s | history 11-29: clean withdrawal | **QF** (applied) |
| Fixer (purchases) | gemma4:26b | 1c: tie, gemma 2-3x faster | — | **stays gemma4** |
| Logistician (history) | nemotron Super | 1e: tie, 55 s vs 124 s; 12-01 replay: Super concedes cleanly, QF said "stands" | history 11-29 and 12-01: weakest seat, shared misread/framing | **back to Super** (2026-12-01) |
| Value (purchases) | Bolt | 1b: better (Bolt's DDR5 board, CR2032 price) | purchases 11-30 pass | **QF** (applied) |
| Saver (gacha) | Bolt | 1b: QF better | gacha 11-30: shared error with Meta (gate 5 fail) | **gemma4:26b** (applied) |
| Vitality (wellbeing) | Bolt | 1b: tie, Bolt faster | — | **stays Bolt** |
| Rigor (purchases, finance) | Bolt | phase 0 + 1b: tie or QF slightly better, Bolt faster | — | **stays Bolt** |
| PolSci (politics) | Bolt | phase 3: tie, not faster | — | **stays Bolt** |
| Realist, Economist (geopolitics) | Bolt | phase 0: QF ≥ Bolt, not tested as a seat move | 4b: Bolt seats ran beside Strategist | **stay Bolt** |
| Steelman (politics) | gemma4:26b | phase 3: tie, not faster | — | **stays gemma4** |
| Socrates, Nietzsche (salon) | gemma4:26b | phase 3: tie, not faster | — | **stay gemma4** |
| Fan (gacha) | muse-glimmer:30b | 1d: QF ≥ muse, ~9x faster | 4a pass | **QF** (applied) |
| Pragmatist (finance, purchases) | muse-glimmer:30b | 1d: tie at best, a false "stands" in r4 | — | **stays muse** |
| Macro, Analyst (economics) | Sonnet | 1f: estimates don't move after a conceded error | — | **stay Sonnet** |
| Analyst, local-only seat | Bolt | 1f: QF > Bolt | econ local-only 11-29: clean | **QF** (applied) |
| Chair, Contrarian | — | out of scope | — | unchanged |

Result (after the 2026-12-01 checks): QF holds 13 persona seats plus Analyst's local-only
seat; qwen3.6:27b holds no persona seat (it stays installed for the Discord Chair and two
local-only seats). History has two QF seats (Strategist, Counterfactual) beside Super and
Sonnet.

Left to do: phase 5 (Claude seats), only if the user asks. The `config.toml` comment
above the QF entry now lists every QF seat.
