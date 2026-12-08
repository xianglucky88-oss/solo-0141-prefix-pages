"""Phrase-constrained command search over the target model's real prefixes.

A command is a nonempty token sequence that ends with an end-of-command token,
is no longer than a caller supplied limit, contains every required phrase as a
contiguous subsequence, and contains no forbidden phrase.  Phrases may overlap,
be prefixes of one another, and start before an earlier phrase ends; matching
state is carried inside the search frontier, so a phrase may span the boundary
between two batches of prefix evaluations.

The score of a command is the product of the target model's ordinary next-token
probabilities at each real prefix (the prompt followed by the command's own
tokens).  Local phrase constraints never renormalize those probabilities: a
forbidden token still consumes probability mass while other tokens are scored.
Ties are broken by the lexicographic order of the token sequence.

A command may also be extended past an end token: the end token is an ordinary
token in the vocabulary and can appear mid-command.

Results are produced with a best-first traversal of the prefix tree.  The score
of a prefix is an upper bound on the score of every command below it.  Each
expanded prefix costs one prefix evaluation; a candidate is published once no
unexpanded prefix other than its own ancestor prefixes can still reach or tie a
lexicographically smaller competitor.  Publication is therefore final:
published ranks and scores are never rewritten, however the caller slices the
prefix-evaluation budget.  Complete expansion and incremental expansion agree
exactly.  When the best first word can end the command immediately and that
command strictly dominates every competing word and every other continuation,
rank 1 needs only the first-word distribution plus that word's own
distribution: two evaluations.
"""

from dataclasses import dataclass
from heapq import heappop, heappush

from .eviction import CapacityError
from .softmax import weights


@dataclass(frozen=True)
class CommandResult:
    """One legal command, its raw model probability, and its final rank."""

    tokens: tuple[int, ...]
    probability: float
    rank: int


@dataclass(frozen=True)
class CommandPage:
    """Results published by one advance() call, plus the accumulated state."""

    published: tuple[CommandResult, ...]
    results: tuple[CommandResult, ...]
    exhausted: bool
    complete: bool
    evaluations: int

    def __len__(self):
        return len(self.published)

    def __iter__(self):
        return iter(self.published)

    def __getitem__(self, index):
        return self.published[index]


@dataclass(frozen=True)
class CommandResults:
    """One-shot search results."""

    results: tuple[CommandResult, ...]
    exhausted: bool
    evaluations: int

    def __len__(self):
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def __getitem__(self, index):
        return self.results[index]


def _phrase_set(phrases, vocabulary, label):
    unique = []
    for phrase in phrases:
        value = tuple(phrase)
        if not value:
            raise ValueError(f'{label} phrases must be nonempty')
        if any(type(token) is not int or not 0 <= token < vocabulary for token in value):
            raise ValueError(f'{label} phrase contains a token outside the vocabulary')
        if value not in unique:
            unique.append(value)
    return tuple(unique)


class _Automaton:
    """Aho-Corasick matching for required and forbidden phrases together."""

    def __init__(self, required, forbidden):
        self.goto = [{}]
        self.fail = [0]
        self.outputs = [()]
        self.forbidden = [False]
        for index, phrase in enumerate(required):
            self._add(phrase, index, False)
        for phrase in forbidden:
            self._add(phrase, None, True)
        self._link()
        self._steps = {}

    def _blank(self):
        self.goto.append({})
        self.fail.append(0)
        self.outputs.append(())
        self.forbidden.append(False)
        return len(self.goto) - 1

    def _add(self, phrase, required_index, forbidden):
        state = 0
        for token in phrase:
            nxt = self.goto[state].get(token)
            if nxt is None:
                nxt = self._blank()
                self.goto[state][token] = nxt
            state = nxt
        if required_index is not None and required_index not in self.outputs[state]:
            self.outputs[state] += (required_index,)
        if forbidden:
            self.forbidden[state] = True

    def _link(self):
        from collections import deque

        queue = deque()
        for state in range(1, len(self.goto)):
            self.fail[state] = 0
            queue.append(state)
        while queue:
            state = queue.popleft()
            failure = self.fail[state]
            self.outputs[state] = tuple(dict.fromkeys((*self.outputs[state], *self.outputs[failure])))
            self.forbidden[state] = self.forbidden[state] or self.forbidden[failure]
            for token, child in self.goto[state].items():
                fallback = self.fail[state]
                while fallback and token not in self.goto[fallback]:
                    fallback = self.fail[fallback]
                self.fail[child] = self.goto[fallback].get(token, 0)
                queue.append(child)

    def step(self, state, token):
        key = (state, token)
        cached = self._steps.get(key)
        if cached is not None:
            return cached
        while state and token not in self.goto[state]:
            state = self.fail[state]
        nxt = self.goto[state].get(token, 0)
        self._steps[key] = nxt
        return nxt


def _evaluate(engine, scope, tokens, use_cache):
    if use_cache:
        try:
            return engine.run(scope, tokens).logits
        except CapacityError:
            pass
    return engine.cold(scope, tokens)


def command_probability(engine, scope, prompt, tokens, *, use_cache=True):
    """Raw product of next-token probabilities at each real command prefix."""
    prompt, vocabulary = engine.check_request(scope, prompt)
    command = tuple(tokens)
    if not command or any(type(token) is not int or not 0 <= token < vocabulary for token in command):
        raise ValueError('expected a nonempty sequence of vocabulary token IDs')
    probability = 1.0
    for index, token in enumerate(command):
        context = (*prompt, *command[:index])
        probability *= weights(_evaluate(engine, scope, context, use_cache))[token]
    return probability


class CommandSearch:
    """Incremental best-first search for the highest probability legal commands.

    A frontier node is ``(-probability, order, tokens, state, matched)`` where
    ``probability`` is the score of the prefix itself and therefore an upper
    bound for every command below it.  Candidates are finished legal commands;
    their score is exact at the moment they join the candidate heap.
    """

    def __init__(self, engine, scope, prompt, *, required=(), forbidden=(), end, max_length,
                 limit=1, use_cache=True):
        self._engine = engine
        self._scope = scope
        self._prompt, vocabulary = engine.check_request(scope, prompt)
        if type(end) is not int or not 0 <= end < vocabulary:
            raise ValueError('end token must be inside the vocabulary')
        if type(max_length) is not int or max_length < 1:
            raise ValueError('maximum command length must be a positive integer')
        if type(limit) is not int or limit < 1:
            raise ValueError('result limit must be a positive integer')
        if type(use_cache) is not bool:
            raise ValueError('cache selection must be boolean')
        required, forbidden = _phrase_set(required, vocabulary, 'required'), _phrase_set(
            forbidden, vocabulary, 'forbidden')
        if any(phrase in forbidden for phrase in required):
            raise ValueError('a phrase cannot be both required and forbidden')
        self._required = required
        self._forbidden = forbidden
        self._end = end
        self._max_length = max_length
        self._limit = limit
        self._use_cache = use_cache
        self._vocabulary = vocabulary
        self._automaton = _Automaton(self._required, self._forbidden)
        self._all_required = frozenset(range(len(self._required)))
        self._completion_memo = {}
        self._order = 0
        self._frontier = []
        self._candidates = []
        self._push_root()
        self._results = []
        self._evaluations = 0
        self._complete = False
        self._exhausted = False
        self._finished = False
        if not self._completable(0, frozenset(), max_length):
            self._exhausted = True
            self._finished = True

    # ------------------------------------------------------------------ state
    @property
    def results(self):
        return tuple(self._results)

    @property
    def evaluations(self):
        return self._evaluations

    @property
    def exhausted(self):
        return self._exhausted

    @property
    def complete(self):
        return self._complete

    @property
    def done(self):
        return self._finished

    def page(self):
        """The accumulated state without spending any evaluation."""
        return CommandPage((), self.results, self._exhausted, self._complete, self._evaluations)

    # -------------------------------------------------------------- matching
    def _completable(self, state, matched, remaining):
        """Whether some completion of at most `remaining` tokens ends legally."""
        key = (state, matched, remaining)
        cached = self._completion_memo.get(key)
        if cached is not None:
            return cached
        if remaining <= 0:
            result = False
        else:
            automaton = self._automaton
            result = False
            nxt = automaton.step(state, self._end)
            if not automaton.forbidden[nxt]:
                result = matched.union(automaton.outputs[nxt]) == self._all_required
            if not result:
                for token in range(self._vocabulary):
                    nxt = automaton.step(state, token)
                    if automaton.forbidden[nxt]:
                        continue
                    after = matched.union(automaton.outputs[nxt])
                    # The end token also occurs mid-command, so it is not
                    # skipped as a continuation.
                    if self._completable(nxt, after, remaining - 1):
                        result = True
                        break
        self._completion_memo[key] = result
        return result

    # --------------------------------------------------------------- frontier
    def _push_root(self):
        self._order += 1
        heappush(self._frontier, (-1.0, self._order, (), 0, frozenset()))

    def _expand(self, probability, tokens, state, matched):
        """Create children at the current prefix; one distribution per node."""
        logits = _evaluate(self._engine, self._scope, (*self._prompt, *tokens), self._use_cache)
        self._evaluations += 1
        probabilities = weights(logits)
        automaton = self._automaton
        depth = len(tokens) + 1
        for token, conditional in enumerate(probabilities):
            child_score = probability * conditional
            child_tokens = (*tokens, token)
            nxt = automaton.step(state, token)
            if automaton.forbidden[nxt]:
                continue
            after = matched.union(automaton.outputs[nxt])
            if token == self._end and after == self._all_required:
                heappush(self._candidates, (-child_score, child_tokens))
            # The end token is an ordinary token too: it may extend a command
            # that is still allowed to grow, so both branches are kept.
            if depth < self._max_length and self._completable(
                    nxt, after, self._max_length - depth):
                self._order += 1
                heappush(self._frontier, (-child_score, self._order, child_tokens, nxt, after))

    def _next_publishable(self):
        if not self._candidates:
            return False
        if not self._frontier:
            return True
        best = -self._candidates[0][0]
        bound = -self._frontier[0][0]
        if best > bound:
            return True
        if best < bound:
            return False
        # A prefix scoring exactly the best candidate can only monopolize the
        # score if it is the candidate's own prefix: every descendant then
        # extends the candidate, so it ties at best and ranks after it.  Any
        # other equal-scoring prefix that sorts before the candidate could
        # still tie with a lexicographically smaller command, so it is
        # expanded first.  This keeps the published order globally consistent.
        candidate = self._candidates[0][1]
        for node in self._frontier:
            tokens = node[2]
            if (-node[0] == best and candidate[:len(tokens)] != tokens
                    and tokens < candidate):
                return False
        return True

    def _publish(self):
        neg, tokens = heappop(self._candidates)
        result = CommandResult(tuple(tokens), -neg, len(self._results) + 1)
        self._results.append(result)
        if len(self._results) >= self._limit:
            self._complete = True
            self._finished = True
            if not self._frontier and not self._candidates:
                self._exhausted = True
        return result

    # ---------------------------------------------------------------- advance
    def advance(self, evaluations=None):
        """Spend at most `evaluations` new prefix evaluations and publish results.

        `None` runs until the result limit is met or every legal command has
        been enumerated.  Each expanded prefix costs one evaluation: the
        distribution of next command tokens at that real model prefix.
        Published results keep their rank and score forever.
        """
        if evaluations is not None and (type(evaluations) is not int or evaluations < 0):
            raise ValueError('prefix evaluation budget must be a nonnegative integer')
        published = []
        if self._finished:
            return self.page()
        budget = evaluations
        while True:
            while self._next_publishable() and not self._finished:
                published.append(self._publish())
            if self._finished:
                break
            if not self._frontier:
                self._exhausted = True
                self._finished = True
                break
            if budget == 0:
                break
            neg, _, tokens, state, matched = heappop(self._frontier)
            if budget is not None:
                budget -= 1
            self._expand(-neg, tokens, state, matched)
        return CommandPage(tuple(published), self.results, self._exhausted,
                           self._complete, self._evaluations)

    def finish(self):
        """Run without an evaluation cap."""
        while not self._finished:
            self.advance(None)
        return self.results


def search_commands(engine, scope, prompt, *, required=(), forbidden=(), end, max_length,
                    limit=1, use_cache=True):
    """One-shot form of :class:`CommandSearch`."""
    search = CommandSearch(engine, scope, prompt, required=required, forbidden=forbidden,
                           end=end, max_length=max_length, limit=limit, use_cache=use_cache)
    search.finish()
    return CommandResults(search.results, search.exhausted, search.evaluations)
