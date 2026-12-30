"""Telepathy v1, room: models that say back to each other what they heard, and find out what they had misunderstood.

A receiver that has a stranger's verb wrong has it wrong every time: whenever that one says "reached" it hears "passed". It has no
doubt about it, and more sentences do not help. But others are in the room. Each one says each of its verbs, in a sentence. Each
of the others answers with a sentence of its own that has the verb it took it for, and everybody listens. A receiver uses nothing
but what it heard itself. It knows which answer belongs to which sentence, and which of its own verbs it said. If what it takes
for "passed" from one stranger is answered, by everyone else, with what it takes for "reached", it has the first one wrong.

`round_of` is the talk; `work_out` is what one listener makes of it: every verb of every stranger is a point, two are tied each
time the one answers the other, and the ties are settled for all of them at once, with the listener's own verbs held fixed.
"""
from __future__ import annotations

import numpy as np


def most(heard, n_verbs):
    """The verb that was heard most often."""
    return int(np.bincount(heard, minlength=n_verbs).argmax())


def onto(S):
    """One to one, the best tie first."""
    S, to = S.copy(), np.zeros(len(S), dtype=int)
    for _ in range(len(S)):
        x, y = np.unravel_index(S.argmax(), S.shape)
        to[x] = y
        S[x], S[:, y] = -np.inf, -np.inf
    return to


def round_of(heard, own, names, n_verbs, rng, each=1, dealt=False):
    """The talk. `heard[(a, b)]`: the verb b hears in every sentence that a can say; `own`: the verb that is in it. Every one says
    each verb in `each` sentences, and every other who can hear it answers. `dealt`: the answers of a listener are shuffled."""
    said = {a: [rng.choice(np.flatnonzero(own == v), each, replace=False) for v in range(n_verbs)] for a in names}
    back = {}
    for a in names:
        for b in names:
            if (a, b) in heard:
                took = [most(heard[(a, b)][s], n_verbs) for s in said[a]]
                x = [rng.choice(np.flatnonzero(own == v), each, replace=False) for v in took]
                back[(a, b)] = [x[i] for i in rng.permutation(n_verbs)] if dealt else x
    return said, back


def work_out(me, heard, own, names, said, back, n_verbs):
    """What the listener `me` should take each verb of each stranger for: {stranger: [for what it took for 0, for 1, ...]}."""
    at = {m: n_verbs * i for i, m in enumerate(names)}
    T = np.zeros((n_verbs * len(names),) * 2)

    def hears(m, s):
        return most(own[s] if m == me else heard[(m, me)][s], n_verbs)
    for (a, b), answers in back.items():
        if all(m == me or (m, me) in heard for m in (a, b)):
            for s, x in zip(said[a], answers):
                i, j = at[a] + hears(a, s), at[b] + hears(b, x)
                T[i, j] += 1
                T[j, i] += 1
    w, U = np.linalg.eigh(T)
    U = U[:, -n_verbs:] * np.sqrt(np.maximum(w[-n_verbs:], 0))
    mine = U[at[me]:at[me] + n_verbs]
    return {a: onto(U[at[a]:at[a] + n_verbs] @ mine.T) for a in names if (a, me) in heard}
