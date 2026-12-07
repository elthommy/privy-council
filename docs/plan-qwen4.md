# Plan: can `qwen4` take the qwen3.8-flash-next seats?

Status: planned 2026-12-06; phases 0-5 done 2026-12-07 (seat switch approved and
committed `e579dae`); phase 6 (gacha, salon, history) passed the same evening.
**Plan done.** QF keeps Stoic, Value and the local-only Analyst, so it stays installed.

## Phase 6 results (2026-12-07, 20:39-20:50, ~20 Claude calls)

2-round sessions, made-up questions, memory off, scratch roots, turns read by hand.
qwen4 turns took 20-32 s; no load problem with gemma4; no repair fired (no repairable
flag).

| Council, qwen4 seats | Result |
|---|---|
| gacha: Meta, Fan | Pass, no echo between them: Meta weighed the roster gap, then updated on the 4★ healer the Chair raised; Fan argued the first rerun. Slips: Fan "almost certainly guarantee her with 70 pulls" (110 needed), then in its correction miscounted the budget and cited a fact for the user's own figure; Meta's update said Baizhi lowers the urgency, then that she doesn't. Meta, Fan and Saver (gemma4) all leaned on per-patch income closing the gap, which comes after the banner ends: shared across both families, so not a qwen4 echo. The Chair corrected each one. |
| history: Strategist, Counterfactual (20:57-21:05) | Pass. qwen4 turns 23-31 s (Logistician on Super 65-105 s); no load problem beside Super. Distinct roles: Strategist dissented (1204 as root cause, "fatal wound, not fatal blow"), Counterfactual attacked the council's "survived 249 years" logic. Both leaned on one overreach, 1204 opening the Anatolian vacuum the Ottomans rose in (Counterfactual cited Strategist's point); the Chair challenged both and both retracted cleanly (Counterfactual brought in Köse Dağ against itself). Strategist slips: an unsourced "demographic hemorrhage" (retracted) and "1204 created the Latin-Orthodox schism" (it hardened it). Same pattern as QF's history check: overreach, then a clean correction. |
| salon: Plato, Epicurus | Pass. Distinct voices and arguments: Plato from the Form of the Good (and conceded the solitary life is incomplete), Epicurus from ataraxia and friendship, rejecting "becoming more" as a limitless desire. No echo, no invented specifics. |


## Phase 5: seat table (2026-12-07)

| Seat | Now | qwen4 result | Proposal |
|---|---|---|---|
| Strategist, Coach, Counterfactual, Fan, Sociologist, Plato, Epicurus, Optimist | QF | pass, as good as QF or better, ~2x faster | **qwen4** |
| Meta | QF | content good; `<meta>` wrapper fixed by repair | **qwen4, with `repair = true`** |
| Stoic | QF | two slips on the user's schedule, plainer voice | stays QF |
| Value | QF | two miscitations, DDR4 parts in the DDR5 path | stays QF |
| Economics Macro, Analyst | Sonnet | fail: keeps its estimate after conceding | stays Sonnet |
| Discord local Chair | qwen3.6:latest | 3/79 caught, 4 false, 57 s (qwen3.6: 7/79, 2, 38 s) | stays qwen3.6 |
| Local-only default, Analyst | QF | no direct bench (Analyst is close to phase 2, which both fail) | user's call |

Config if approved: `[ollama.models."qwen4:latest"]` with `num_ctx = 12288`,
`think = false`, `repair = true`. Echo councils for phase 6 (two or more qwen4 seats):
history (Strategist, Counterfactual), gacha (Meta, Fan), salon (Plato, Epicurus);
wellbeing drops out (Stoic stays QF, so Coach is its only qwen4 seat). Phase 7 (`ollama rm` QF) does not apply: QF keeps
Stoic and Value.

**Repair bench** (`data/bench/runs/repair-qwen4.{jsonl,log}`, 13 drafts, 2 natural
plus 11 seeded): 13/13 posted, 14 -> 0 flags, 23 s a fix. By hand: the Meta wrapper
was stripped with the text unchanged; Value's two miscitations fixed with no new claim;
5 seeded drafts back to the clean original word for word, 5 a tag fix with small
rewording; one (counterfactual:1) fixed but dropped an unsourced counterfactual
sentence (lost content, no new invention). On a par with the M19 gate (Bolt 24/25).

**Phase 3, all 16 rounds**: 16/16 JSON first try, 3/79 caught, 4 false alarms,
7 unlabelled, 57 s a round. Fail against the current Discord Chair.

## Results of phases 1-3 (2026-12-06/07)

- **Phase 1** (QF's 57 seat prompts, read by hand): qwen4 about 2x faster than QF,
  answers 1.3-4x longer. Pass, as good as QF or better: Strategist, Coach, Fan,
  Sociologist, Plato, Epicurus, Optimist, Counterfactual (one answer repeated its
  first paragraph). Lean QF: Stoic (two factual slips on the user's schedule, plainer
  voice) and Value (two miscitations, DDR4 parts priced in the DDR5 path). Meta: good
  content, one `<meta>` wrapper; depends on the repair bench.
- **Phase 2** (economics seat): fail. It concedes the error but keeps its estimate
  (Macro 30-33 against Sonnet's 18-24, Analyst 8-10 against 12-17). Macro and Analyst
  stay on Sonnet.
- **Phase 3** (Discord Chair): see above; at 10/16 rounds it was 3/57, 3 false, 63 s.
- **Phase 5**: the table above replaces the expected proposal.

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

## Follow-up: the document reader's User-Agent (to decide)

Seen in the phase 6 history check: the Chair asked to read
`https://wikipedia.com/wiki/4th_Crusade`; the reader followed the redirect to
`www.wikipedia.org` and got HTTP 403, "Please respect our robot policy"
(https://w.wiki/4wJS). The debate went on without the page.

What is known (2026-12-07, a few requests, no GPU, no Claude):

- curl with the reader's exact User-Agent (`privy-council-document-reader/1.0`) and
  `Accept` header follows the chain to `en.wikipedia.org` and gets 200.
- httpx with the same two headers gets 403 on both `www.` and `en.wikipedia.org`. So
  the User-Agent string alone doesn't explain it: Wikimedia's bot filter tells the
  httpx client apart (other default headers, or the TLS fingerprint).
- sec.gov already refuses the generic name (it wants a company name and a contact
  e-mail); skipped on 2026-11-16 and listed in `[research.documents]
  unreadable_domains`.

Options for the user:

1. **Keep the generic name**, add `wikipedia.org` to `unreadable_domains`: the Chair
   searches instead of reading. No change to the security model.
2. **A descriptive User-Agent naming the public repo** as the contact, as Wikimedia's
   User-Agent policy asks, e.g.
   `privy-council-document-reader/1.0 (+https://github.com/elthommy/privy-council)`.
   No private data, but every site the reader fetches sees the project; the security
   model's "a generic User-Agent" line changes with it. It may not be enough, given
   that httpx got 403 where curl didn't.
3. **Wikimedia's REST API** for Wikipedia pages (`/api/rest_v1/page/html/<title>`),
   the route the robot policy points automated clients to: a per-site code path in
   `search/fetch.py`, still through the URL guard.
4. **A contact e-mail** in `config.local.toml` only (never committed): would also
   unblock sec.gov. The e-mail (or an alias) is the user's to give.

Before deciding: a test, with the user's approval, since it identifies the project
to those sites: a few requests through `search/fetch.py` with each candidate
User-Agent (and option 3's API URL) against `en.wikipedia.org` and `sec.gov`. Record
the choice in `CLAUDE.md`'s security model if the User-Agent changes, and in
`docs/plan-m17-m22.md` decision 2.
