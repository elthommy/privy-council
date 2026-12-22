"""The debate protocol: opening, blind round, moderated cross-examination, synthesis.

`DebateEngine` is UI-agnostic. It emits events to listeners (the session store
first, so every event is on disk before any UI sees it) and is driven by
`step()`, `say()` and `close()`. Each `step()` runs one phase and pauses.
Progress is saved at turn boundaries, so a step interrupted by a Claude usage
limit can be retried without re-running the turns that already succeeded.

Shared plumbing lives in `core.py`; research, memory, the roster, `/vote` +
`/summary` and the dossier in their own flows.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from privy_council.backends.base import (
    BackendAuthError,
    BackendError,
    BackendRateLimitError,
    BackendUnavailableError,
    ChatMessage,
    CompletionResult,
    ModelLoadError,
)
from privy_council.backends.registry import BackendRegistry
from privy_council.config import Settings
from privy_council.engine import context, dynamics, prompts
from privy_council.engine.document_flow import DocumentFlow
from privy_council.engine.dossier_flow import DossierFlow
from privy_council.engine.estimate_flow import EstimateFlow
from privy_council.engine.memory_flow import MemoryFlow
from privy_council.engine.moderation import (
    asked_of,
    cap_questions,
    decide,
    drop_answered,
    drop_asked,
    drop_quoted_facts,
    drop_remembered_facts,
    guest_question,
    judged_open,
    keep_user_facts,
    moderator_schema,
    next_question,
    resolve_speaker,
    round_robin,
    split_questions,
    to_pending,
    with_flaw_turns,
)
from privy_council.engine.notices import (
    ASK_LINE,
    NOTICE_ALREADY_CLOSED,
    NOTICE_AUTH_FAILED,
    NOTICE_BUSY,
    NOTICE_CLOSED,
    NOTICE_CONTINUED,
    NOTICE_ENDED,
    NOTICE_ENDED_EARLY,
    NOTICE_LANGUAGE,
    NOTICE_LATE_FACTS,
    NOTICE_LATE_FACTS_AHEAD,
    NOTICE_LOCAL_ONLY,
    NOTICE_LOCAL_ONLY_SEARCH,
    NOTICE_MODERATOR_FALLBACK,
    NOTICE_MODERATOR_PROBLEM,
    NOTICE_MORE,
    NOTICE_NEXT,
    NOTICE_NEXT_QUESTION,
    NOTICE_NO_ANSWER,
    NOTICE_OPENING_FAILED,
    NOTICE_PAUSED,
    NOTICE_PAUSING,
    NOTICE_QUESTIONS_PAUSE,
    NOTICE_RATE_LIMIT,
    NOTICE_REACHED_MAX,
    NOTICE_REASON_LOOPING,
    NOTICE_REASON_MODERATOR,
    NOTICE_REASON_SETTLED,
    NOTICE_RESUMED_CLOSING,
    NOTICE_RUN_AT_END,
    NOTICE_SILENT_ADDED,
    NOTICE_SITS_OUT,
    NOTICE_STEP_FAILED,
    NOTICE_SYNTHESIS_MODEL_LIMITED,
    NOTICE_UNKNOWN_MEMBER,
)
from privy_council.engine.resume import check_resumable, resume_notice
from privy_council.engine.review_flow import ReviewFlow
from privy_council.engine.roster_flow import RosterFlow
from privy_council.engine.scheduler import schedule
from privy_council.memory.store import MemoryStore
from privy_council.models.council import CouncilPreset, RebuttalStyle
from privy_council.models.moderator import ModeratorDecision
from privy_council.models.persona import BackendKind, Persona, Role
from privy_council.models.session import (
    BudgetWarning,
    DebateState,
    ErrorEvent,
    MemoryProposed,
    Message,
    PendingTurn,
    Phase,
    RoundStarted,
    SessionState,
    StateUpdated,
    TurnStarted,
)
from privy_council.storage.sessions import SessionStore
from privy_council.util.language import LANGUAGE_NAMES, LANGUAGES

log = logging.getLogger(__name__)

MODERATOR_SCHEMA: dict[str, Any] = moderator_schema()
# The people's lines repeated in the update's task (shared chats): about 1k tokens.
PEOPLE_LINES_MAX_CHARS = 4000
# Output floor for the moderator's JSON updates. The cap counts streamed characters,
# and a full debate state reached Chair's 4000-token cap in several live sessions
# (cut off, then a repair call).
MODERATE_MIN_OUTPUT_TOKENS = 8000

# A member whose model failed this many turns in a row (load or server errors, after the
# backend's own retries) sits out SIT_OUT_ROUNDS rounds, then gets another chance: on
# 2026-11-24 two members failed all six rounds, about 50 s each time.
FAILURES_TO_SIT_OUT = 2
SIT_OUT_ROUNDS = 2

PHASE_STATES = {
    Phase.OPENING: SessionState.OPENING,
    Phase.ROUND: SessionState.ROUND_RUNNING,
    Phase.SYNTHESIS: SessionState.SYNTHESIZING,
}


class DebateEngine(DocumentFlow, MemoryFlow, RosterFlow, ReviewFlow, DossierFlow, EstimateFlow):
    """Runs one council session; see the module docstring."""

    @classmethod
    def resume(
        cls,
        *,
        settings: Settings,
        council: CouncilPreset,
        personas: Mapping[str, Persona],
        registry: BackendRegistry,
        store: SessionStore,
        memory: MemoryStore | None = None,
    ) -> DebateEngine:
        """Rebuild a saved session's engine (raises ResumeError); then `announce_resume()`."""
        meta = store.load_meta()
        check_resumable(meta, personas, registry.local_only)
        return cls(
            settings=settings,
            council=council,
            personas=personas,
            registry=registry,
            topic=meta.topic,
            store=store,
            memory=memory,
            restored=(meta, store.events()),
        )

    def announce_resume(self) -> None:
        """Tell listeners where a resumed session stands (call after subscribing).

        A session that died while writing memory is closed here: re-running the
        writers could file the same notes twice.
        """
        rt = self.meta.runtime
        if self.state is SessionState.CLOSING:
            rt.phase, rt.pending = Phase.DONE, []
            self._notice(NOTICE_RESUMED_CLOSING)
            self._set_state(SessionState.CLOSED)
            return
        self._save()
        self._notice(resume_notice(self.meta))
        if self.state is SessionState.CLOSED and rt.memory_review.pending:
            self._emit(
                MemoryProposed(facts=rt.memory_review.facts, rewrite=rt.memory_review.rewrite)
            )

    async def step(self) -> None:
        """Run the next phase (opening, one round + moderator update, or synthesis)."""
        if self._needs_topic():
            return
        if self.busy:
            self._notice(NOTICE_BUSY)
            return
        self._pause_requested = False
        self._continue_after_early_stop()
        await self._step()

    async def run(self, rounds: int) -> int:
        """Run up to `rounds` debate rounds, stopping on pause, error or debate end.

        A pending opening runs first without counting. Returns completed rounds.
        """
        if self._needs_topic():
            return 0
        if self.busy:
            self._notice(NOTICE_BUSY)
            return 0
        self._pause_requested = False
        self._continue_after_early_stop()
        done = 0
        while done < rounds and not self._pause_requested:
            if self.phase in (Phase.SYNTHESIS, Phase.DONE):
                if not self.meta.runtime.early_stop:  # an early stop already said why
                    self._notice(NOTICE_RUN_AT_END)
                break
            counts = self.phase is Phase.ROUND
            self._asked_user = False
            await self._step()
            if self.state is not SessionState.PAUSED:
                break
            if counts and not self.meta.runtime.round_in_progress:
                done += 1
            if self._asked_user:  # questions mustn't scroll away under a /run
                self._notice(NOTICE_QUESTIONS_PAUSE.format(nick=self.moderator.name))
                break
        if self._pause_requested:
            self._notice(NOTICE_PAUSED)
        return done

    def request_pause(self) -> None:
        """Ask a running step to stop at the next turn boundary (never mid-call)."""
        if self.busy and not self._pause_requested:
            self._pause_requested = True
            self._notice(NOTICE_PAUSING)

    async def ask(self, who: str, question: str, author: str | None = None) -> None:
        """Put a direct question to one member: a single out-of-round turn.

        `author` names the person asking in a shared chat; None is the owner.
        """
        if self._needs_topic():
            return
        slug = resolve_speaker(who, self.members)
        if slug is None:
            self._notice(NOTICE_UNKNOWN_MEMBER.format(who=who))
            return
        if self.busy:
            self._notice(NOTICE_BUSY)
            return
        persona = self.members[slug]
        self._post("user", ASK_LINE.format(nick=persona.name, question=question), author=author)
        self.busy = True
        try:
            await self._ask_turn(persona, question)
            self._failed_turns.pop(slug, None)
        except BackendError as exc:
            self._emit(ErrorEvent(text=NOTICE_NO_ANSWER.format(nick=persona.name, error=exc)))
        finally:
            self.busy = False

    def estimate_claude_calls(self, rounds: int) -> int:
        """Estimate Claude calls for `rounds` rounds, at most (a ceiling for warnings).

        Claude members + moderator each round, plus the searches the moderator may
        still start on its own (MAX_RESEARCH_REQUESTS per update, within its allowance).
        """
        speakers = [*self.members.values(), self.moderator]
        per_round = sum(
            self.registry.route(p, self.claude_exhausted).kind is BackendKind.CLAUDE_CLI
            for p in speakers
        )
        return per_round * rounds + self._auto_research_ceiling(rounds)

    async def _step(self) -> None:
        """Run one phase, marking the engine busy meanwhile."""
        self._skip_queued()
        self.busy = True
        try:
            await self._step_unguarded()
        finally:
            self.busy = False

    async def _step_unguarded(self) -> None:
        """Run the next phase and settle errors into ERROR_RECOVERABLE."""
        phase = self.phase
        if phase is Phase.DONE:
            self._notice(NOTICE_ALREADY_CLOSED)
            return
        self._set_state(PHASE_STATES[phase])
        try:
            await self._run_phase(phase)
        except BackendRateLimitError as exc:
            when = f", resets {exc.retry_at.astimezone():%a %H:%M}" if exc.retry_at else ""
            self._fail(NOTICE_RATE_LIMIT.format(when=when))
        except BackendAuthError as exc:
            self._fail(NOTICE_AUTH_FAILED.format(error=exc))
        except BackendError as exc:
            self._fail(NOTICE_STEP_FAILED.format(phase=phase.value.capitalize(), error=exc))

    async def close(self) -> None:
        """Skip to the synthesis and close the session."""
        if self.phase is Phase.DONE:
            self._notice(NOTICE_ALREADY_CLOSED)
            return
        if self.busy:
            self._notice(NOTICE_BUSY)
            return
        if self.machine.can(SessionState.SYNTHESIZING):
            rt = self.meta.runtime
            rt.phase, rt.early_stop, rt.pending = Phase.SYNTHESIS, False, []
        await self.step()  # if not (the opening hasn't run), this runs the opening

    @property
    def max_rounds(self) -> int:
        """Return this session's round limit: the council's, plus the `/more` rounds."""
        return self.council.protocol.max_rounds + self.meta.runtime.extra_rounds

    def more(self, rounds: int) -> None:
        """Add `rounds` past the limit, reopening a debate that reached it (`/more N`)."""
        if self.phase is Phase.DONE:
            self._notice(NOTICE_ALREADY_CLOSED)
            return
        if self.busy:
            self._notice(NOTICE_BUSY)
            return
        rt = self.meta.runtime
        rt.extra_rounds += rounds
        if rt.phase is Phase.SYNTHESIS and not rt.early_stop:  # an early stop resumes on /step
            # The last update's plan was dropped (and told the moderator it was the last).
            rt.phase, rt.stop_reason, rt.stalled_rounds = Phase.ROUND, None, 0
            rt.pending = round_robin(list(self.members), self.meta.language)
        self._save()
        self._notice(NOTICE_MORE.format(count=rounds, limit=self.max_rounds))

    def say(self, text: str, author: str | None = None) -> bool:
        """Record a user interjection; the moderator integrates it at the next update.

        `author` names the person in a shared chat; None is the owner. Returns True if
        that person's next queued question was posted: they're being asked again.
        """
        self._post("user", text, author=author)
        rt = self.meta.runtime
        who = author or self.user_name
        question = next_question(rt.queued_questions, who, self.user_name, self.guests)
        if question is None:
            return False
        rt.queued_questions.remove(question)
        self._forward_questions([question])
        self._save()
        return True

    def _skip_queued(self) -> None:
        """Drop the questions never posted: the debate goes on, and they were never asked.

        They stay unanswered for the synthesis, and the moderator may ask them later.
        """
        rt = self.meta.runtime
        if rt.queued_questions:
            rt.asked_questions = [q for q in rt.asked_questions if q not in rt.queued_questions]
            rt.queued_questions = []
            self._save()

    def _answered_late(self) -> list[str]:
        """Return the questions posted since the last update and replied to: none was judged.

        Older ones keep the moderator's verdict: a later line doesn't answer them.
        """
        rt = self.meta.runtime
        posted = "\n".join(m.text for m in self.messages[rt.moderated_upto :] if m.to_user)
        return [q for q in self._questions_to_judge() if q in posted]

    def _questions_to_judge(self) -> list[str]:
        """Return the posted, unanswered questions whose addressee wrote since the update."""
        rt = self.meta.runtime
        posted = [q for q in rt.unanswered_questions if q in rt.asked_questions]
        return asked_of(posted, self._spoke_since(), self.user_name)

    async def _run_phase(self, phase: Phase) -> None:
        """Dispatch one phase and settle the resulting state."""
        if phase is Phase.OPENING:
            await self._opening()
        elif phase is Phase.ROUND:
            await self._round()
        else:
            await self._synthesis()
            return
        self._set_state(SessionState.PAUSED)

    async def _opening(self) -> None:
        """Search first if the session researches; moderator frames; plan round 1."""
        rt = self.meta.runtime
        lang = self.meta.language
        other = next(code for code in LANGUAGES if code != lang)
        self._notice(NOTICE_LANGUAGE.format(name=LANGUAGE_NAMES[lang], other=other))
        if self.meta.local_only:
            searches = self._research_unavailable() is None
            self._notice(NOTICE_LOCAL_ONLY_SEARCH if searches else NOTICE_LOCAL_ONLY)
        await self._first_research()
        prompt = self._opening_prompt()
        try:
            result, fallback = await self._complete(self.moderator, prompt, "opening", stream=True)
            self._post_result(self.moderator, result, fallback)
        except (BackendRateLimitError, BackendAuthError):
            raise
        except BackendError as exc:
            self._notice(NOTICE_OPENING_FAILED.format(error=exc), exc)
        rt.phase = Phase.ROUND
        rt.pending = [PendingTurn(speaker=s) for s in self.members]
        self._save()

    def _opening_prompt(self) -> context.Prompt:
        """Build the moderator's opening prompt (also used by scripts/replay_opening.py)."""
        return context.build_prompt(
            system=self._moderator_system(),
            topic=self.meta.topic,
            facts=self._facts(),
            facts_share=self.settings.research.context_share,
            dossier=self._dossier(),
            dossier_share=self.settings.dossier.context_share,
            task=prompts.opening_task(
                datetime.now().astimezone().date(),  # the owner's day
                self.max_rounds,
                self._estimating(),
                None if self.guests else self.user_name,
                self.meta.topic,
            ),
            budget_tokens=self._budget(self.moderator),
            memory=self._memory(self.moderator),
            memory_share=self.settings.memory.context_share,
            history=context.render_history(
                context.blind_messages(self.messages, self.moderator.slug), self.nick
            ),
        )

    async def _round(self) -> None:
        """Run the pending turns of a round, then the moderator update."""
        rt = self.meta.runtime
        if not rt.round_in_progress:
            if self._estimating() and rt.research:
                await self._look_up_answers()
            self._budget_check()
            rt.round += 1
            rt.round_in_progress = True
            self._emit(RoundStarted(round=rt.round, label=self._round_label()))
            self._save()
        if self._is_blind():
            await self._run_blind(list(rt.pending))
        else:
            for turn in list(rt.pending):
                if self._pause_requested:
                    break
                await self._member_turn(turn)
        if self._pause_requested:
            return  # the round stays in progress; the next step resumes it
        await self._moderate()  # ends the round
        self._save()

    async def _look_up_answers(self) -> None:
        """Search for what the user's answers change, before the round that uses them."""
        if self.meta.runtime.round == 0:
            if exchange := self._opening_exchange():
                await self._terms_research(exchange)
        elif exchange := self._answer_exchange():
            await self._answer_research(exchange)

    def _answer_exchange(self) -> list[str]:
        """Return the questions put to the user since the update and the answers, [] if none.

        Answers the update saw are its own to research (`decision.research`).
        """
        new = self.messages[self.meta.runtime.moderated_upto :]
        asked = next((i for i, m in enumerate(new) if m.to_user), None)
        if asked is None:
            return []
        lines = [m for m in new[asked:] if m.to_user or m.speaker == "user"]
        if not any(m.speaker == "user" for m in lines):
            return []
        return context.render_history(lines, self.nick)

    def _answers_task(self) -> str:
        """Return the user's answers to append to a floor prompt written before them.

        The round's prompts are planned with the questions, so they can't know the
        answers: they named a window the user then changed, and the members who
        followed them were flagged for it (2026-11-25).
        """
        if self.meta.runtime.round == 0 or not (exchange := self._answer_exchange()):
            return ""
        lines, _ = context.fit_messages(exchange, PEOPLE_LINES_MAX_CHARS)
        return "\n\n" + prompts.ANSWERS_AFTER_FLOOR.format(lines="\n".join(lines))

    def _opening_exchange(self) -> list[str]:
        """Return the opening and the users' answers to it as chat lines, [] if none."""
        opening = next(
            (i for i, m in enumerate(self.messages) if m.speaker == self.moderator.slug), None
        )
        if opening is None:
            return []
        answers = [m for m in self.messages[opening + 1 :] if m.speaker == "user"]
        if not answers:
            return []
        return context.render_history([self.messages[opening], *answers], self.nick)

    async def _run_blind(self, turns: list[PendingTurn]) -> None:
        """Run independent turns: Claude concurrently, Ollama sequentially by model.

        Devil's advocates go last and see the blind takes: with
        nothing to oppose, they used to guess the majority wrong.
        """
        advocates = [t for t in turns if self._is_advocate(t)]
        plan = schedule([t for t in turns if t not in advocates], self._placement)

        async def sequential() -> None:
            """Run the local turns one after another, grouped by model."""
            for turn in plan.sequential:
                if self._pause_requested:
                    return
                await self._member_turn(turn)

        outcomes = await asyncio.gather(
            *(self._member_turn(t) for t in plan.concurrent),
            sequential(),
            return_exceptions=True,
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
        for turn in advocates:
            if self._pause_requested:
                return
            await self._member_turn(turn)

    def _is_advocate(self, turn: PendingTurn) -> bool:
        """Return whether a turn belongs to a devil's advocate."""
        return self.members[turn.speaker].meta.role is Role.DEVIL_ADVOCATE

    async def _member_turn(self, turn: PendingTurn) -> None:
        """Run one member turn; a failed turn is skipped, except on a usage limit."""
        persona = self.members[turn.speaker]
        rt = self.meta.runtime
        floor = prompts.floor_line(persona.name, turn.prompt) if turn.prompt else None
        last = next((m for m in reversed(self.messages) if m.speaker != "system"), None)
        # A re-run turn (after a crash or a usage limit) already has its floor line;
        # system lines such as the resume notice may sit in between.
        if floor and not (last and last.speaker == self.moderator.slug and last.text == floor):
            self._post(self.moderator.slug, floor)
        self._emit(TurnStarted(speaker=persona.slug, round=rt.round))
        prompt = self._member_prompt(persona, turn)
        repair = self._repairing(persona)
        try:
            # A draft that may be rewritten isn't streamed: the chat shows only what is posted.
            result, fallback = await self._complete(persona, prompt, "turn", stream=not repair)
            if repair:
                result = await self._repaired(persona, prompt, result)
            self._post_result(persona, result, fallback)
            self._check_turn(persona, prompt, result.text)
            self._track_estimate(persona, result.text)
            self._failed_turns.pop(persona.slug, None)
        except (BackendRateLimitError, BackendAuthError):
            raise
        except BackendError as exc:
            self._notice(NOTICE_NO_ANSWER.format(nick=persona.name, error=exc), exc)
            self._count_failure(persona, exc)
        rt.pending.remove(turn)
        self._save()

    def _count_failure(self, persona: Persona, error: BackendError) -> None:
        """Count a turn lost to a model that doesn't run; sit the member out if it repeats."""
        if not isinstance(error, ModelLoadError | BackendUnavailableError):
            return
        count = self._failed_turns.get(persona.slug, (0, 0))[0] + 1
        self._failed_turns[persona.slug] = (count, self.meta.runtime.round)
        if count >= FAILURES_TO_SIT_OUT:
            self._notice(
                NOTICE_SITS_OUT.format(nick=persona.name, rounds=SIT_OUT_ROUNDS, count=count)
            )

    def _sitting_out(self) -> set[str]:
        """Return the members who get no turn next round: their model keeps failing."""
        next_round = self.meta.runtime.round + 1
        return {
            slug
            for slug, (count, failed_in) in self._failed_turns.items()
            if count >= FAILURES_TO_SIT_OUT and next_round - failed_in <= SIT_OUT_ROUNDS
        }

    def _able(self, turns: list[PendingTurn]) -> list[PendingTurn]:
        """Return the turns of members who aren't sitting out (a round robin if none).

        When every member is sitting out, the turns stay: there is nobody else to ask.
        """
        out = self._sitting_out()
        able = [t for t in turns if t.speaker not in out]
        if able:
            return able
        rest = [slug for slug in self.members if slug not in out]
        return round_robin(rest, self.meta.language) if rest else turns

    def _member_prompt(self, persona: Persona, turn: PendingTurn) -> context.Prompt:
        """Build a member's prompt: blind rounds see only the moderator and the user."""
        rt = self.meta.runtime
        lang = self.meta.language
        blind = self._is_blind()
        if blind and self._is_advocate(turn):
            history = context.advocate_messages(
                self.messages, self.moderator.slug, rt.round, persona.slug
            )
            task = prompts.task(prompts.BLIND_DEVIL_ADVOCATE_TASK, lang)
        elif blind:
            history = context.blind_messages(self.messages, self.moderator.slug)
            task = prompts.task(prompts.BLIND_TASK, lang)
        else:
            history = self._recent()
            task = (
                prompts.task(
                    prompts.CROSS_TASK,
                    lang,
                    round=rt.round,
                    moderator=self.moderator.name,
                    prompt=turn.prompt,
                    example=self._example_nick(persona),
                )
                if turn.prompt
                else prompts.task(prompts.OPEN_ROUND_TASK, lang, round=rt.round)
            )
        task += self._answers_task() if turn.prompt else ""
        task += self._facts_task() + self._estimate_task(persona)
        return context.build_prompt(
            system=self._member_system(persona),
            topic=self.meta.topic,
            facts=self._member_facts(persona, turn.prompt),
            facts_share=self.settings.research.context_share,
            dossier=self._dossier(),
            dossier_share=self.settings.dossier.context_share,
            task=task,
            budget_tokens=self._budget(persona),
            memory=self._memory(persona),
            memory_share=self.settings.memory.context_share,
            state_text=None if blind else context.state_text(rt.debate_state, self.nick),
            history=context.render_history(history, self.nick),
        )

    def _recent(self) -> list[Message]:
        """Return the last K messages plus every user line the moderator hasn't seen."""
        return context.recent_messages(
            self.messages,
            self.settings.engine.context_last_k_messages,
            user_since=self.meta.runtime.moderated_upto,
        )

    async def _moderate(self) -> None:
        """Ask the moderator to update the debate state and plan the next round."""
        rt = self.meta.runtime
        last_round = rt.round >= self.max_rounds
        stats = dynamics.member_stats(self.messages, list(self.members), rt.round)
        judged = self._questions_to_judge()
        request = self._moderate_request(stats, last_round, judged)
        # Lines typed while the call runs aren't in its prompt: the next update gets them.
        seen = len(self.messages)

        async def call(messages: list[ChatMessage], purpose: str) -> CompletionResult:
            """Send the moderator conversation in JSON mode."""
            result, _ = await self._complete(
                self.moderator,
                request,
                purpose,
                messages=messages,
                json_schema=self._moderator_schema(),
                max_output=max(self._max_output(self.moderator), MODERATE_MIN_OUTPUT_TOKENS),
            )
            return result

        decision, problems = await decide(call, request.user, self.members)
        for problem in problems:
            self._notice(NOTICE_MODERATOR_PROBLEM.format(problem=problem))
        if decision is not None:
            rt.unanswered_questions = judged_open(
                rt.unanswered_questions, judged, decision.still_open
            )
            decision = self._settle_questions(decision)
        rt.moderated_upto = seen
        if decision is not None:
            self._record_flaws(self._moderator_flaws(decision))
        planned = self._apply_decision(decision, stats, last_round)
        # `pending` now holds the next round: a crash during the lookups below (minutes)
        # must not resume this one with those turns.
        rt.round_in_progress = False
        self._save()
        if decision is not None:
            await self._follow_decision(decision, planned)

    async def _follow_decision(
        self, decision: ModeratorDecision, planned: list[PendingTurn]
    ) -> None:
        """Act on an update: split, research, the user's questions and a summon proposal."""
        rt = self.meta.runtime
        # Once the debate ends, new facts would reach only the synthesis, with no
        # member left to challenge them (an early stop's research too: rare to resume).
        ending = rt.phase is Phase.SYNTHESIS
        if not ending:
            self._set_split(decision)
        searched = len(rt.research)
        # Counts and URLs only: a run can then be audited for reads asked or not.
        log.info(
            "moderator update, round %d: %d searches and %d page reads asked %s",
            rt.round,
            len(decision.research),
            len(decision.documents),
            [d.url for d in decision.documents],
        )
        relayed: list[str] = []
        self.lookups_for_user = 0
        if not ending:
            # Decided before the lookups run: each one adds a note the rule would count.
            documents = (
                decision.documents
                or self._reads_for_repeats(decision.research)
                or await self._picked_reads()
            )
            relayed = await self._auto_research(
                self._searches_for_unreadable(decision.research, decision.documents)
            )
            relayed += await self._auto_documents(documents)
        if self._drop_answered_flaws(rt.research[searched:]):
            rt.pending = self._with_flaw_turns(planned)
            self._notice(NOTICE_NEXT.format(speakers=self._speaker_list(rt.pending)))
        summon = self._summon_ask(decision.summon)
        # Once the debate ends no member could use an answer (2026-11-01 run): the
        # synthesis lists the questions instead.
        questions = [] if ending else decision.questions_for_user
        first, later = split_questions(questions, self.user_name, self.guests)
        # The requests go in their own message, before the questions: in one message, a
        # reply in words ("ok for me") read as allowing a page read too (2026-11-26).
        self._forward_questions([*relayed, *summon])
        self._forward_questions(first)
        self.lines_for_user = len(first) + len(relayed) + len(summon)
        if later:
            self._notice(NOTICE_NEXT_QUESTION)
        rt.asked_questions.extend(questions)
        rt.queued_questions = later
        rt.unanswered_questions.extend(decision.questions_for_user)

    def _moderate_request(
        self, stats: list[dynamics.MemberStats], last_round: bool, judged: Sequence[str] = ()
    ) -> context.Prompt:
        """Build the moderator's update prompt for the round that just ended."""
        rt = self.meta.runtime
        new_messages = [m for m in self.messages[rt.moderated_upto :] if m.speaker != "system"]
        return context.build_prompt(
            system=self._moderator_system(),
            topic=self.meta.topic,
            facts=self._facts(),
            facts_share=self.settings.research.context_share,
            dossier=self._dossier(),
            dossier_share=self.settings.dossier.context_share,
            task=self._moderate_task(stats, last_round, judged),
            budget_tokens=self._budget(self.moderator),
            memory=self._memory(self.moderator),
            memory_share=self.settings.memory.context_share,
            state_text=context.state_text(rt.debate_state, self.nick),
            history=context.render_history(new_messages, self.nick),
            history_title=prompts.TITLE_ROUND_MESSAGES,
        )

    def _moderate_task(
        self, stats: list[dynamics.MemberStats], last_round: bool, judged: Sequence[str]
    ) -> str:
        """Return the moderator's update task, with the engine's debate dynamics."""
        rt = self.meta.runtime
        protocol = self.council.protocol
        stall_limit = protocol.stall_rounds if protocol.auto_stop_on_consensus else 0
        reading = self._documents_on() and not last_round
        task = prompts.MODERATE_TASK.format(
            questions_cap=prompts.QUESTIONS_CAP_SHARED
            if self.guests
            else prompts.QUESTIONS_CAP_ONE,
            dynamics=prompts.render_dynamics(
                stats,
                self.nick,
                rt.stalled_rounds,
                stall_limit,
                self._round_figure_flaws(),
                self._sitting_out(),
            )
            + self._estimates_block()
            + ("" if last_round else self._readable_block()),
            round=rt.round,
            max_rounds=self.max_rounds,
            stop_rule=prompts.stop_rule(
                protocol.auto_stop_on_consensus, last_round, first_round=rt.round == 1
            ),
            research_rule=(
                prompts.RESEARCH_RULE_LAST
                if last_round
                else prompts.RESEARCH_RULE_OFF
                if self._research_unavailable() in ("off", "needs_claude")
                else prompts.RESEARCH_RULE_ON + (prompts.RESEARCH_RULE_READ if reading else "")
            ),
            documents_rule=prompts.documents_rule(reading, bool(self._readable_block())),
            summon_rule=prompts.summon_rule([] if last_round else self._summon_candidates()),
            split_rule=prompts.split_rule(self._estimating() and not last_round, rt.split),
            asked_rule=prompts.asked_rule(rt.asked_questions, last_round),
            terms_rule=prompts.terms_rule(self._estimating(), last_round),
            still_open_rule=prompts.still_open_rule(judged),
            flaw_rule=prompts.flaw_rule(
                self.settings.engine.max_flaw_prompts_per_round, last_round
            ),
        )
        people = [
            prompts.chat_line(m, self.nick)
            for m in self.messages[rt.moderated_upto :]
            if m.speaker == "user"
        ]
        if not (self.guests and people):  # one person: the prompt stays as it was
            return task
        # Capped: the task is never trimmed, and a flood of lines would push out the rest.
        kept, _ = context.fit_messages(people, PEOPLE_LINES_MAX_CHARS)
        return f"{task}\n\n" + prompts.PEOPLE_LINES_TASK.format(lines="\n".join(kept))

    def _settle_questions(self, decision: ModeratorDecision) -> ModeratorDecision:
        """Drop questions asked before and cap each person's; in a shared chat, mind the guests.

        Answered open questions are dropped, and a guest question the moderator only
        wrote down is forwarded when it asked no guest anything (a local Chair asks
        the owner only, M16 checks).
        """
        rt = self.meta.runtime
        fresh = drop_asked(decision.questions_for_user, rt.asked_questions, self.user_name)
        questions = cap_questions(fresh, self.user_name, self.guests)
        if not self.guests:
            return decision.model_copy(update={"questions_for_user": questions})
        state = drop_answered(rt.debate_state, decision.debate_state, self._spoke_since())
        extra = guest_question(questions, state.open_questions, self.guests, rt.asked_questions)
        update = {"questions_for_user": questions + extra, "debate_state": state}
        return decision.model_copy(update=update)

    def _moderator_schema(self) -> dict[str, Any]:
        """Return the update's JSON schema: room for each person's questions."""
        if not self.guests:
            return MODERATOR_SCHEMA
        return moderator_schema(1 + len(self.guests))

    def _spoke_since(self) -> set[str]:
        """Return the people who wrote since the moderator's last update."""
        rt = self.meta.runtime
        return {
            m.author or self.user_name
            for m in self.messages[rt.moderated_upto :]
            if m.speaker == "user"
        }

    def _forward_questions(self, questions: list[str]) -> None:
        """Post the moderator's questions for the user as one highlighted message."""
        if not questions:
            return
        lines = [self._addressed(q) for q in questions]
        self._post(self.moderator.slug, "\n".join(lines), to_user=True)
        self._asked_user = True

    def _addressed(self, question: str) -> str:
        """Return a question for the user line, @owner first unless it names a person."""
        people = [self.user_name, *self.guests] if self.guests else []
        if any(question.startswith(f"@{name}") for name in people):
            return question
        return prompts.USER_QUESTION_LINE.format(nick=self.user_name, question=question)

    def _apply_decision(
        self,
        decision: ModeratorDecision | None,
        stats: list[dynamics.MemberStats],
        last_round: bool,
    ) -> list[PendingTurn]:
        """Store the new debate state, then plan the next round or stop.

        Returns the planned turns before the flaw turns, to re-plan if flags drop.
        """
        rt = self.meta.runtime
        if decision is None:
            self._notice(NOTICE_MODERATOR_FALLBACK)
        else:
            self._record_judgment(decision, stats)
        planned = self._plan(decision, stats)
        turns = self._with_flaw_turns(planned)
        reason = self._stop_reason(decision, last_round)
        if reason is not None:
            rt.phase, rt.stop_reason, rt.early_stop = Phase.SYNTHESIS, reason, not last_round
            rt.pending = [] if last_round else turns
            notice = NOTICE_ENDED if last_round else NOTICE_ENDED_EARLY
            # The line adds its own full stop.
            self._notice(notice.format(reason=reason.rstrip(" ."), late=self._late_facts_ahead()))
            return planned
        rt.pending = turns
        self._notice(NOTICE_NEXT.format(speakers=self._speaker_list(turns)))
        return planned

    def _record_judgment(
        self, decision: ModeratorDecision, stats: list[dynamics.MemberStats]
    ) -> None:
        """Store the moderator's state and judgment, count stalled rounds, tell the UI.

        Round 1 never counts as stalled: nobody has challenged anybody yet.
        """
        rt = self.meta.runtime
        rt.debate_state = self._settled_state(decision)
        rt.consensus = decision.consensus
        rt.new_arguments, rt.decision_open = decision.new_arguments, decision.decision_open
        progress = rt.round == 1 or not dynamics.stalled(
            decision.new_arguments, decision.decision_open, stats, decision.position_changes
        )
        progress = progress or self._estimates_moved()
        rt.stalled_rounds = 0 if progress else rt.stalled_rounds + 1
        if self.store:
            self.store.save_debate_state(rt.debate_state)
        self._emit(
            StateUpdated(
                state=rt.debate_state,
                consensus=rt.consensus,
                stalled_rounds=rt.stalled_rounds,
                new_arguments=rt.new_arguments,
                decision_open=rt.decision_open,
            )
        )

    def _settled_state(self, decision: ModeratorDecision) -> DebateState:
        """Return the decision's debate state, its user facts limited to the user's own."""
        before = self.meta.runtime.debate_state
        state = keep_user_facts(before, decision.debate_state)
        sources = "\n".join(t for t in (self._facts(), self._dossier()) if t)
        state = drop_quoted_facts(before, state, sources)
        shared = self._memory(self.moderator)[1]
        return drop_remembered_facts(before, state, shared, self._said(), self.user_name)

    def _said(self) -> list[str]:
        """Return the question, the user's messages and what the moderator asked the user."""
        asked = [
            m.text
            for m in self.messages
            if m.speaker == "user"
            or (m.speaker == self.moderator.slug and (m.to_user or m.round == 0))
        ]
        return [self.meta.topic, *asked]

    def _plan(
        self, decision: ModeratorDecision | None, stats: list[dynamics.MemberStats]
    ) -> list[PendingTurn]:
        """Return the next round's turns: the moderator's plan plus members left out too long."""
        turns = to_pending(decision.next_turns) if decision else []
        if not turns or self.council.protocol.rebuttal_style is RebuttalStyle.ROUND_ROBIN:
            return round_robin(list(self.members), self.meta.language)
        limit = self.council.protocol.max_silent_rounds
        skip = {t.speaker for t in turns} | self._sitting_out()
        for slug in dynamics.silent_members(stats, skip, limit):
            turns.append(
                PendingTurn(speaker=slug, prompt=prompts.SILENT_TURN_PROMPT[self.meta.language])
            )
            count = next(s.silent_rounds for s in stats if s.slug == slug)
            self._notice(NOTICE_SILENT_ADDED.format(nick=self.nick(slug), count=count))
        return turns

    def _with_flaw_turns(self, turns: list[PendingTurn]) -> list[PendingTurn]:
        """Return the planned turns with the round's flaw checks in front."""
        cap = self.settings.engine.max_flaw_prompts_per_round
        flaws = self._round_moderator_flaws()
        return self._able(with_flaw_turns(turns, flaws, cap, self.meta.language))

    def _stop_reason(self, decision: ModeratorDecision | None, last_round: bool) -> str | None:
        """Return why the debate ends after this update, or None to go on.

        The moderator stops on consensus; the engine on `stall_rounds` stalled
        rounds in a row (loop detection). Both need auto_stop_on_consensus, and
        neither stops the debate early after round 1, before any cross-examination.
        The engine gives one more round to lookups the moderator just asked for.
        """
        protocol = self.council.protocol
        rt = self.meta.runtime
        early_ok = protocol.auto_stop_on_consensus and rt.round > 1
        if decision is not None and decision.stop and (early_ok or last_round):
            default = NOTICE_REACHED_MAX if last_round else NOTICE_REASON_MODERATOR
            return decision.stop_reason or default
        limit = protocol.stall_rounds
        if early_ok and not last_round and 0 < limit <= rt.stalled_rounds:
            if decision is not None and rt.stalled_rounds == limit and self._looks_up(decision):
                return None
            if decision is not None and not decision.decision_open:
                return NOTICE_REASON_SETTLED
            return NOTICE_REASON_LOOPING.format(count=rt.stalled_rounds)
        return NOTICE_REACHED_MAX if last_round else None

    def _speaker_list(self, turns: list[PendingTurn]) -> str:
        """Return the nicks of the planned speakers, comma-separated."""
        return ", ".join(self.nick(t.speaker) for t in turns)

    def _continue_after_early_stop(self) -> None:
        """Go back to debating after an early stop: the moderator's plan runs next."""
        rt = self.meta.runtime
        if not (rt.early_stop and rt.phase is Phase.SYNTHESIS):
            return
        rt.phase, rt.early_stop, rt.stalled_rounds, rt.stop_reason = Phase.ROUND, False, 0, None
        if not rt.pending:
            rt.pending = round_robin(list(self.members), self.meta.language)
        self._notice(NOTICE_CONTINUED.format(speakers=self._speaker_list(rt.pending)))
        self._save()

    async def _synthesis(self) -> None:
        """Moderator writes the final synthesis; the session closes."""
        rt = self.meta.runtime
        await self._run_late_facts()
        prompt = self._synthesis_prompt()
        for text in self.budget_warnings(self.estimate_close_calls()):
            self._emit(BudgetWarning(text=text))
        result, fallback = await self._synthesis_call(prompt)
        self._post_result(self.moderator, result, fallback)
        if self.store:
            self.store.save_synthesis(result.text)
        self._set_state(SessionState.CLOSING)
        await self._remember(result.text)
        rt.phase, rt.pending = Phase.DONE, []
        self._notice(NOTICE_CLOSED)
        self._set_state(SessionState.CLOSED)
        review = rt.memory_review
        if review.pending:
            self._emit(MemoryProposed(facts=review.facts, rewrite=review.rewrite))

    def _late_facts_ahead(self) -> str:
        """Return the clause naming who /close gives a last turn on late facts, if anyone."""
        turns = self._due_late_facts_turns()
        if not turns:
            return ""
        return NOTICE_LATE_FACTS_AHEAD.format(speakers=self._speaker_list(turns))

    def _due_late_facts_turns(self) -> list[PendingTurn]:
        """Return the late-facts turns of members who aren't sitting out."""
        out = self._sitting_out()
        return [t for t in self._late_facts_turns() if t.speaker not in out]

    async def _run_late_facts(self) -> None:
        """Run the last turns of members whose estimate predates the newest facts.

        A retried synthesis skips those who had theirs: they spoke after the facts.
        """
        turns = self._due_late_facts_turns()
        if not turns:
            return
        self._notice(NOTICE_LATE_FACTS.format(speakers=self._speaker_list(turns)))
        for text in self.budget_warnings(self._claude_turns(turns)):
            self._emit(BudgetWarning(text=text))
        self.meta.runtime.pending = list(turns)
        for turn in turns:
            await self._member_turn(turn)

    def _claude_turns(self, turns: list[PendingTurn]) -> int:
        """Return how many of these turns call Claude."""
        kinds = [
            self.registry.route(self.members[t.speaker], self.claude_exhausted).kind for t in turns
        ]
        return kinds.count(BackendKind.CLAUDE_CLI)

    def _synthesis_prompt(self) -> context.Prompt:
        """Build the synthesis prompt: the task, questions asked, latest vote, errors caught."""
        rt = self.meta.runtime
        task = prompts.task(
            prompts.SYNTHESIS_TASK,
            self.meta.language,
            reason=rt.stop_reason or prompts.SYNTHESIS_REASON_DEFAULT,
        )
        late = self._answered_late()
        unanswered = [q for q in rt.unanswered_questions if q not in late]
        asked = prompts.synthesis_asked(rt.asked_questions, unanswered)
        vote = prompts.synthesis_vote(rt.last_vote, rt.last_vote_round, self.nick)
        # A member who answered a challenge either withdrew the error or kept it, and the
        # moderator's next update, which read the answer, flags it again if it still stands.
        # Super listed withdrawn errors even when shown the answer (2026-10-26). A later
        # flag with the same quote repeats the old turn, not the answer (2026-10-27).
        flagged = [f for f in rt.flaws if f.by == "moderator"]
        answered = {(f.member, f.excerpt) for f in flagged if self._answered(f)}
        flaws = [f for f in flagged if (f.member, f.excerpt) not in answered]
        errors = prompts.synthesis_errors(flaws, self.nick, self.meta.language)
        estimates = self._synthesis_estimates()
        parts = (task, self._synthesis_opening(), asked, vote, *estimates, errors)
        return self._wrapup_prompt("\n\n".join(p for p in parts if p))

    def _synthesis_opening(self) -> str | None:
        """Return the opening's checklist rule for the synthesis, if the Chair opened."""
        slug = self.moderator.slug
        opening = next((m.text for m in self.messages if m.speaker == slug and m.round == 0), None)
        if not opening:
            return None
        return prompts.SYNTHESIS_OPENING.format(opening=opening[: prompts.OPENING_MAX_CHARS])

    async def _synthesis_call(self, prompt: context.Prompt) -> tuple[CompletionResult, bool]:
        """Write the synthesis with synthesis_model, falling back to the usual model."""
        override = self.moderator.meta.synthesis_model
        if override is None:
            return await self._complete(self.moderator, prompt, "synthesis", stream=True)
        try:
            return await self._complete(
                self.moderator, prompt, "synthesis", model=override, stream=True
            )
        except BackendRateLimitError:
            # Stronger models often have tighter limits; the usual model may still work.
            self._notice(
                NOTICE_SYNTHESIS_MODEL_LIMITED.format(
                    model=override, fallback=self.moderator.meta.model
                )
            )
            return await self._complete(self.moderator, prompt, "synthesis", stream=True)

    def _budget_check(self) -> None:
        """Warn when the coming round's Claude calls would cross a soft cap."""
        rt = self.meta.runtime
        speakers = [self.members[t.speaker] for t in rt.pending] + [self.moderator]
        estimate = sum(
            self.registry.route(p, self.claude_exhausted).kind is BackendKind.CLAUDE_CLI
            for p in speakers
        )
        for text in self.budget_warnings(estimate):
            self._emit(BudgetWarning(text=text))

    async def _ask_turn(self, persona: Persona, question: str) -> None:
        """Answer a direct user question with the debate state and recent messages."""
        self._emit(TurnStarted(speaker=persona.slug, round=self.meta.runtime.round))
        recent = self._recent()
        prompt = context.build_prompt(
            system=self._member_system(persona),
            topic=self.meta.topic,
            facts=self._member_facts(persona, question),
            facts_share=self.settings.research.context_share,
            dossier=self._dossier(),
            dossier_share=self.settings.dossier.context_share,
            task=prompts.ASK_TASK.format(question=question)
            + self._facts_task()
            + self._estimate_task(persona),
            budget_tokens=self._budget(persona),
            memory=self._memory(persona),
            memory_share=self.settings.memory.context_share,
            state_text=context.state_text(self.meta.runtime.debate_state, self.nick),
            history=context.render_history(recent, self.nick),
        )
        result, fallback = await self._complete(persona, prompt, "ask", stream=True)
        self._post_result(persona, result, fallback)
        self._track_estimate(persona, result.text, check=False)
