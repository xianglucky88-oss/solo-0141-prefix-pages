"""Round-based decode with admission control and committed deadlines.

The caller publishes a compute budget for every round.  Requests arrive
between rounds and carry a generation limit plus an absolute deadline round.
Admission replays the worst case (the full generation limit and no early EOS)
with earliest-deadline-first packing over atomic billed work.

Billing follows the runtime contract:

* one key/value computation unit for each newly encoded position;
* one target scoring unit for each target decision;
* resident prefix KV is reused and is not billed again;
* speculative trace charges are recorded by ``DecodeSpan.charge`` when the
  legacy speculative path is used.

The committed scheduler uses a chunked, session-persistent target KV history.
Prompt KV can therefore be advanced one billed unit at a time across rounds;
a target position costs exactly two units (one KV and one score).
"""

from dataclasses import dataclass, field
from threading import RLock
from typing import Callable, Mapping, Sequence

from .attention import attend
from .decode_step import verify_span
from .output import logits
from .projection import encode_token
from .scope import Scope


TARGET_KV_UNITS = 1
TARGET_SCORE_UNITS = 1
TARGET_POSITION_COST = TARGET_KV_UNITS + TARGET_SCORE_UNITS


@dataclass(frozen=True)
class ComputeCharge:
    """Billed compute in KV-operation and scoring-operation units."""

    kv: int = 0
    score: int = 0

    @property
    def units(self) -> int:
        return self.kv + self.score


@dataclass(frozen=True)
class RoundReservation:
    round: int
    cost: int
    operations: int


@dataclass(frozen=True)
class AdmissionDecision:
    accepted: bool
    request_id: str
    deadline: int | None
    estimated_cost: int
    prompt_kv_cost: int
    target_cost: int
    plan: tuple[RoundReservation, ...] = ()
    reason: str | None = None
    committed_deadline: int | None = None
    reusable_prompt_tokens: int = 0

    def __bool__(self) -> bool:
        return self.accepted


@dataclass(frozen=True)
class DeadlineEvent:
    request_id: str
    round: int
    offset: int
    token: int
    tokens: tuple[int, ...]
    state: str
    charge: ComputeCharge
    phase: str = 'target'
    reused_tokens: int = 0
    speculative: bool = False


@dataclass(frozen=True)
class RoundReport:
    round: int
    budget: int
    used: int
    events: tuple[DeadlineEvent, ...]

    def __iter__(self):
        return iter(self.events)

    @property
    def target_events(self) -> tuple[DeadlineEvent, ...]:
        return tuple(event for event in self.events if event.phase != 'prefill')


@dataclass(frozen=True)
class DeadlineStatus:
    request_id: str
    state: str
    tokens: tuple[int, ...]
    remaining: int
    stopped_by: str | None
    deadline: int
    current_round: int
    charged: int
    reusable_prompt_tokens: int
    prompt_units_remaining: int


@dataclass
class _PlanJob:
    request_id: str
    deadline: int
    order: int
    costs: list[int]


@dataclass
class DeadlineSession:
    request_id: str
    target: Scope
    prompt: tuple[int, ...]
    quota: int
    deadline: int
    order: int
    eos: int | None = None
    draft: Scope | None = None
    state: str = 'ready'
    stopped_by: str | None = None
    tokens: list[int] = field(default_factory=list)
    charged: int = 0
    reusable_prompt_tokens: int = 0
    prompt_units_remaining: int = 0
    decoder: 'ChunkedTargetDecoder | None' = None

    @property
    def remaining(self) -> int:
        return self.quota - len(self.tokens)

    def append(self, tokens):
        self.tokens.extend(tokens)
        if self.eos is not None and self.tokens and self.tokens[-1] == self.eos:
            self.state, self.stopped_by = 'finished', 'eos'
        elif len(self.tokens) >= self.quota:
            self.state, self.stopped_by = 'finished', 'limit'

    def snapshot(self, current_round: int) -> DeadlineStatus:
        return DeadlineStatus(
            self.request_id,
            self.state,
            tuple(self.tokens),
            self.remaining,
            self.stopped_by,
            self.deadline,
            current_round,
            self.charged,
            self.reusable_prompt_tokens,
            self.prompt_units_remaining,
        )


class BudgetTable:
    """Per-round nonnegative integer compute quotas.

    Accepted forms are a fixed integer, a callable ``round -> budget``, a
    mapping of absolute round numbers, or a 1-based sequence.
    """

    def __init__(self, budgets=None):
        self._values: dict[int, int] = {}
        self._fixed: int | None = None
        self._callable: Callable[[int], int] | None = None
        self._sequence: tuple[int, ...] | None = None

        if budgets is None:
            return
        if isinstance(budgets, bool):
            raise ValueError('round budgets must be nonnegative integers')
        if type(budgets) is int:
            if budgets < 0:
                raise ValueError('round budgets must be nonnegative integers')
            self._fixed = budgets
        elif callable(budgets):
            self._callable = budgets
        elif isinstance(budgets, Mapping):
            for round_no, value in budgets.items():
                self.publish(int(round_no), value)
        elif isinstance(budgets, (list, tuple)):
            self._sequence = tuple(self._validate(value) for value in budgets)
        else:
            raise TypeError('round_budgets must be an int, mapping, sequence, or callable')

    @staticmethod
    def _validate(value) -> int:
        if type(value) is not int or value < 0:
            raise ValueError('round budgets must be nonnegative integers')
        return value

    def publish(self, round_no: int, budget) -> None:
        if type(round_no) is not int or round_no < 1:
            raise ValueError('round number must be a positive integer')
        self._values[round_no] = self._validate(budget)

    def get(self, round_no: int) -> int:
        if self._fixed is not None:
            return self._fixed
        if self._callable is not None:
            return self._validate(self._callable(round_no))
        if round_no in self._values:
            return self._values[round_no]
        if self._sequence is not None and 1 <= round_no <= len(self._sequence):
            return self._sequence[round_no - 1]
        raise KeyError(round_no)

    def has(self, round_no: int) -> bool:
        try:
            self.get(round_no)
        except KeyError:
            return False
        return True


class ChunkedTargetDecoder:
    """Target greedy decoder with resumable prompt KV and persistent history."""

    def __init__(self, engine, scope: Scope, prompt: tuple[int, ...]):
        self.engine = engine
        self.scope = scope
        self.prompt = tuple(prompt)
        self.model = engine.model_for(scope)
        self.history: list = []
        self.lease = None
        self.reused_tokens = 0
        self.last_query = None

        # Pin only complete prefix pages that are already resident.  Missing
        # prompt positions are encoded by :meth:`encode_prompt_token` so the
        # prefill cost can cross round boundaries.
        lease, reused = engine.pin_reusable_prefix(scope, self.prompt)
        self.lease = lease
        self.reused_tokens = reused
        self.history = [entry for page in lease.pages for entry in page.entries]

    @property
    def prompt_complete(self) -> bool:
        return len(self.history) >= len(self.prompt)

    def encode_prompt_token(self) -> int:
        index = len(self.history)
        if index >= len(self.prompt):
            raise RuntimeError('prompt KV is already complete')
        query, kv = encode_token(self.model, self.prompt[index], index)
        self.history.append(kv)
        self.last_query = query
        return 1

    def choose(self) -> int:
        if self.last_query is None:
            raise RuntimeError('prompt KV must be encoded before scoring')
        scores = logits(self.model, attend(self.last_query, self.history))
        return max(range(len(scores)), key=scores.__getitem__)

    def commit(self, token: int) -> None:
        self.last_query, kv = encode_token(self.model, token, len(self.history))
        self.history.append(kv)

    def close(self) -> None:
        if self.lease is not None:
            self.lease.close()
            self.lease = None


def feasible_schedule(jobs: Sequence[_PlanJob], budgets: BudgetTable,
                      current_round: int) -> tuple[dict[str, list[tuple[int, int]]] | None, str | None]:
    """Greedy EDF packing of atomic billed operations into round quotas."""
    if not jobs:
        return {}, None

    max_deadline = max(job.deadline for job in jobs)
    remaining = {job.request_id: list(job.costs) for job in jobs}
    allocations = {job.request_id: [] for job in jobs}

    for round_no in range(current_round + 1, max_deadline + 1):
        try:
            capacity = budgets.get(round_no)
        except KeyError:
            return None, f'round {round_no} has no published compute budget'

        ordered = sorted(jobs, key=lambda job: (job.deadline, job.order, job.request_id))
        for job in ordered:
            queue = remaining[job.request_id]
            while queue and queue[0] <= capacity:
                cost = queue.pop(0)
                capacity -= cost
                allocations[job.request_id].append((round_no, cost))

        for job in jobs:
            if job.deadline == round_no and remaining[job.request_id]:
                return None, (
                    f'request {job.request_id} cannot finish by round {job.deadline} '
                    'under the admitted cold compute envelope'
                )

    if any(remaining.values()):
        return None, 'published budget horizon does not cover all deadlines'
    return allocations, None


class DeadlineScheduler:
    """Admission-controlled scheduler with round compute quotas and deadlines."""

    def __init__(self, engine, *, round_budgets=None, round_budget=None,
                 compute_budgets=None, budgets=None, max_context=256, max_requests=32):
        supplied = round_budgets
        for candidate in (round_budget, compute_budgets, budgets):
            if candidate is not None and supplied is None:
                supplied = candidate
        if any(type(value) is not int or value < 1 for value in (max_context, max_requests)):
            raise ValueError('scheduler limits must be positive integers')
        self._engine = engine
        self._max_context = max_context
        self._max_requests = max_requests
        self._budgets = BudgetTable(supplied)
        self._sessions: dict[str, DeadlineSession] = {}
        self._reports: dict[int, RoundReport] = {}
        self._round = 0
        self._next_order = 0
        self._lock = RLock()

    @property
    def current_round(self) -> int:
        return self._round

    def publish_budget(self, round_no: int, budget: int) -> None:
        with self._lock:
            self._budgets.publish(round_no, budget)

    def budget(self, round_no: int) -> int:
        with self._lock:
            return self._budgets.get(round_no)

    def submit(self, request_id, scope, tokens, *, max_new_tokens, deadline,
               eos=None, draft=None) -> AdmissionDecision:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError('request ID must be a nonempty string')
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError('max_new_tokens must be a positive integer')
        if type(deadline) is not int or isinstance(deadline, bool) or deadline < 1:
            raise ValueError('deadline must be a positive absolute round number')

        prompt, vocab = self._engine.check_request(scope, tokens)
        if len(prompt) + max_new_tokens > self._max_context:
            raise ValueError('request exceeds decode context limit')
        if eos is not None and (type(eos) is not int or not 0 <= eos < vocab):
            raise ValueError('end-of-sequence token is out of vocabulary')
        if draft is not None and self._engine.check_request(draft, prompt)[1] != vocab:
            raise ValueError('target and draft must have the same vocabulary size')

        with self._lock:
            if request_id in self._sessions:
                raise ValueError('decode request ID is already in use')
            if len(self._sessions) >= self._max_requests:
                raise OverflowError('decode session capacity reached')
            if deadline <= self._round:
                raise ValueError('deadline must be after the current completed round')
            for round_no in range(self._round + 1, deadline + 1):
                if not self._budgets.has(round_no):
                    raise ValueError(f'no compute budget published for round {round_no}')

            reusable = 0
            if hasattr(self._engine, 'reusable_tokens'):
                reusable = int(self._engine.reusable_tokens(scope, prompt))
            prompt_units = max(0, len(prompt) - reusable)

            if draft is not None:
                # Width-one verification runs one draft and one target trace at
                # each growing context.  The all-cold bound bills every context
                # KV and one score in each trace.
                candidate_costs = [
                    2 * (len(prompt) + index + 1) for index in range(max_new_tokens)
                ]
                candidate_prompt_cost = 2 * len(prompt)
            else:
                candidate_costs = [TARGET_KV_UNITS] * prompt_units
                candidate_costs.extend([TARGET_POSITION_COST] * max_new_tokens)
                candidate_prompt_cost = prompt_units
            candidate = _PlanJob(request_id, deadline, self._next_order + 1, candidate_costs)

            jobs: list[_PlanJob] = []
            for session in self._sessions.values():
                if session.state != 'ready' or session.remaining <= 0:
                    continue
                if session.draft is not None:
                    context_len = len(session.prompt) + len(session.tokens)
                    costs = [
                        2 * (context_len + index + 1)
                        for index in range(session.remaining)
                    ]
                else:
                    costs = [TARGET_KV_UNITS] * session.prompt_units_remaining
                    costs.extend([TARGET_POSITION_COST] * session.remaining)
                jobs.append(_PlanJob(session.request_id, session.deadline, session.order, costs))
            jobs.append(candidate)

            allocations, reason = feasible_schedule(jobs, self._budgets, self._round)
            estimated = sum(candidate_costs)
            if allocations is None:
                return AdmissionDecision(
                    accepted=False,
                    request_id=request_id,
                    deadline=deadline,
                    estimated_cost=estimated,
                    prompt_kv_cost=candidate_prompt_cost,
                    target_cost=max_new_tokens * TARGET_POSITION_COST,
                    reason=reason,
                    reusable_prompt_tokens=reusable,
                )

            session = DeadlineSession(
                request_id=request_id,
                target=scope,
                prompt=prompt,
                quota=max_new_tokens,
                deadline=deadline,
                order=self._next_order + 1,
                eos=eos,
                draft=draft,
                reusable_prompt_tokens=reusable,
                prompt_units_remaining=prompt_units,
            )
            self._sessions[request_id] = session
            self._next_order += 1

            aggregated: dict[int, list[int]] = {}
            for round_no, cost in allocations[request_id]:
                bucket = aggregated.setdefault(round_no, [0, 0])
                bucket[0] += cost
                bucket[1] += 1
            plan = tuple(
                RoundReservation(round_no, cost, operations)
                for round_no, (cost, operations) in sorted(aggregated.items())
            )
            return AdmissionDecision(
                accepted=True,
                request_id=request_id,
                deadline=deadline,
                estimated_cost=estimated,
                prompt_kv_cost=candidate_prompt_cost,
                target_cost=max_new_tokens * TARGET_POSITION_COST,
                plan=plan,
                committed_deadline=deadline,
                reusable_prompt_tokens=reusable,
            )

    def status(self, request_id: str) -> DeadlineStatus:
        with self._lock:
            return self._sessions[request_id].snapshot(self._round)

    def cancel(self, request_id: str) -> DeadlineStatus:
        with self._lock:
            session = self._sessions[request_id]
            if session.state == 'ready':
                session.state = 'cancelled'
                session.stopped_by = 'client'
            if session.decoder is not None:
                session.decoder.close()
            return session.snapshot(self._round)

    def collect(self, request_id: str) -> DeadlineStatus:
        with self._lock:
            session = self._sessions[request_id]
            if session.state not in {'cancelled', 'finished'}:
                raise ValueError('request must be terminal before collection')
            if session.decoder is not None:
                session.decoder.close()
            status = session.snapshot(self._round)
            del self._sessions[request_id]
            return status

    def round_report(self, round_no: int) -> RoundReport | None:
        with self._lock:
            return self._reports.get(round_no)

    def reports(self) -> tuple[RoundReport, ...]:
        with self._lock:
            return tuple(self._reports.values())

    def tick(self, compute_budget=None) -> tuple[DeadlineEvent, ...]:
        """Run the next round and return all ordered work events."""
        return self.run_round(compute_budget).events

    def run_round(self, compute_budget=None) -> RoundReport:
        if compute_budget is not None and (
            type(compute_budget) is not int or isinstance(compute_budget, bool) or compute_budget < 0
        ):
            raise ValueError('round compute budget must be a nonnegative integer')

        with self._lock:
            round_no = self._round + 1
            if compute_budget is not None:
                self._budgets.publish(round_no, compute_budget)
            try:
                budget = self._budgets.get(round_no)
            except KeyError as exc:
                raise ValueError(f'no compute budget published for round {round_no}') from exc

            events: list[DeadlineEvent] = []
            used = 0
            sessions = sorted(
                (session for session in self._sessions.values() if session.state == 'ready'),
                key=lambda item: (item.deadline, item.order, item.request_id),
            )

            for session in sessions:
                if session.draft is not None:
                    while session.state == 'ready' and session.remaining > 0:
                        context_len = len(session.prompt) + len(session.tokens)
                        max_event_cost = 2 * (context_len + 1)
                        if used + max_event_cost > budget:
                            break
                        event = self._execute_speculative(session, round_no)
                        events.append(event)
                        used += event.charge.units
                        session.charged += event.charge.units
                    continue

                if session.decoder is None:
                    decoder = ChunkedTargetDecoder(self._engine, session.target, session.prompt)
                    session.decoder = decoder
                    session.reusable_prompt_tokens = decoder.reused_tokens
                    session.prompt_units_remaining = max(
                        0, len(session.prompt) - decoder.reused_tokens
                    )

                while session.state == 'ready' and (
                    session.prompt_units_remaining > 0 or session.remaining > 0
                ):
                    if session.prompt_units_remaining > 0:
                        if used + TARGET_KV_UNITS > budget:
                            break
                        event = self._execute_prefill(session, round_no)
                        events.append(event)
                        used += event.charge.units
                        session.charged += event.charge.units
                    elif session.remaining > 0:
                        if used + TARGET_POSITION_COST > budget:
                            break
                        event = self._execute_target(session, round_no)
                        events.append(event)
                        used += event.charge.units
                        session.charged += event.charge.units
                    else:
                        break

            report = RoundReport(round_no, budget, used, tuple(events))
            self._reports[round_no] = report
            self._round = round_no
            return report

    def _execute_prefill(self, session: DeadlineSession, round_no: int) -> DeadlineEvent:
        decoder = session.decoder
        decoder.encode_prompt_token()
        session.prompt_units_remaining -= 1
        return DeadlineEvent(
            request_id=session.request_id,
            round=round_no,
            offset=len(session.tokens),
            token=-1,
            tokens=(),
            state=session.state,
            charge=ComputeCharge(kv=TARGET_KV_UNITS),
            phase='prefill',
            reused_tokens=session.reusable_prompt_tokens,
        )

    def _execute_target(self, session: DeadlineSession, round_no: int) -> DeadlineEvent:
        decoder = session.decoder
        token = decoder.choose()
        offset = len(session.tokens)
        session.append((token,))
        decoder.commit(token)

        if session.state != 'ready':
            decoder.close()

        return DeadlineEvent(
            request_id=session.request_id,
            round=round_no,
            offset=offset,
            token=token,
            tokens=(token,),
            state=session.state,
            charge=ComputeCharge(kv=TARGET_KV_UNITS, score=TARGET_SCORE_UNITS),
            phase='target',
            reused_tokens=session.reusable_prompt_tokens if offset == 0 else 0,
        )

    def _execute_speculative(self, session: DeadlineSession, round_no: int) -> DeadlineEvent:
        offset = len(session.tokens)
        span = verify_span(
            self._engine,
            session.target,
            session.draft,
            (*session.prompt, *session.tokens),
            width=1,
            eos=session.eos,
        )
        session.append(span.tokens)
        charge = span.charge or ComputeCharge()
        return DeadlineEvent(
            request_id=session.request_id,
            round=round_no,
            offset=offset,
            token=span.tokens[-1],
            tokens=span.tokens,
            state=session.state,
            charge=ComputeCharge(kv=charge.kv, score=charge.score),
            phase='speculative',
            speculative=True,
        )


DeadlineDecodeScheduler = DeadlineScheduler
CommittedDeadlineScheduler = DeadlineScheduler
DeadlineScheduler.submit_deadline = DeadlineScheduler.submit
DeadlineScheduler.admit_request = DeadlineScheduler.submit
DeadlineScheduler.advance_round = DeadlineScheduler.run_round
