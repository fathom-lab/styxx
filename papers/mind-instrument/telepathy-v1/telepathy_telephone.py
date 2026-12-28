"""Telepathy v1, telephone: a message goes round a circle of strangers, and each tells the next what it understood.

The first one says something. The second hears it as distances, asks for the words it did not get, takes it for something, and
says that in a sentence of its own, which it has never read before. The third hears that. After six it is back with the one who
began, who can hold it against what it said. No wording goes round: each one says it as active or as passive as it likes, so the
words, their order and the states are new each time, and only what was understood can come home.

Here: who sits next to whom (`circles`), what is said (`messages`), the voice each uses (`voice`), and what one listener makes of
a batch of sentences (`Listener`), which is the reader of `telepathy_once.py`, the questions of `telepathy_what.py` and the verbs as
they were put right in `telepathy_room.py`, unchanged.
"""
from __future__ import annotations

import numpy as np

import telepathy_once as to
import telepathy_phrase as tp
import telepathy_what as tw


def circles(names, family, rng, n):
    """`n` orders of all the names round a table in which nobody hears one of its own family, nor the same neighbour twice."""
    out, used = [], set()
    for _ in range(10000):
        o = [names[i] for i in rng.permutation(len(names))]
        e = {(x, y) for x, y in zip(o, o[1:] + o[:1])}
        if not e & used and all(family[x] != family[y] for x, y in e):
            out.append(o)
            used |= e
            if len(out) == n:
                return out
    raise ValueError("no such circles")


def messages(nouns, n_verbs, n, taken, rng):
    """`n` events (who, whom, verb), no two of one pair of nouns and none of the pairs in `taken`, the verbs dealt evenly."""
    out, seen = [], {tuple(sorted(p)) for p in taken}
    while len(out) < n:
        a, b = (int(x) for x in rng.choice(nouns, 2, replace=False))
        if tuple(sorted((a, b))) not in seen:
            seen.add(tuple(sorted((a, b))))
            out.append((a, b))
    return np.column_stack([np.array(out), (np.arange(n) % n_verbs)[rng.permutation(n)]])


def voice(seed, hop, n):
    """Active or passive, for each message at one hop: the speaker's own choice."""
    return np.random.default_rng([*seed, hop]).integers(2, size=n)


class Listener:
    """One who hears one stranger. `S`: the stranger's list, `G`, `W`: products of its words, `Q`: what the listener takes the
    list to say, `label`, `order`: its dictionary for the stranger's words both ways, `verbs`: what to take each verb for."""

    def __init__(self, S, G, W, Q, n_verbs, label, order, verbs, at, rank):
        self.S, self.D = S, tp.distances(S, S)
        self.m = to.learn(tp.embed(self.D, self.D[:1], rank)[0], G, W, Q, n_verbs)
        self.label, self.order, self.verbs, self.at, self.rank = label, order, verbs, at, rank

    def hear(self, X, said, lines):
        """What it takes the sentences with the states `X` to say, for each line of doubt in `lines` that goes with it. `said`:
        the two nouns the speaker means, from which it answers a question with that one word. Gives the readings, the first
        readings, and which nouns were asked for."""
        z = tp.embed(self.D, tp.distances(X, self.S), self.rank)[1]
        word = self.label[self.at[said]]
        H = tw.Heard(self.m, z, self.order)
        got = [tw.ask(H, i, word[i], float(line)) for i, line in enumerate(lines)]
        end, first = (np.array([x[c] for x in got], dtype=int).reshape(-1, 4) for c in (0, 1))
        for x in (end, first):
            x[:, 2] = self.verbs[x[:, 2]]
        return end, first, np.array([[c in x[2] for c in (0, 1)] for x in got], dtype=bool).reshape(-1, 2)


def fate(start, heard):
    """Of messages (n, 3) heard hop after hop (hops, n, 4): whether each is as it began at every hop, up to every hop, and
    whether it is as it began in the end."""
    ok = (heard[:, :, :3] == start[None]).all(2)
    return ok, np.logical_and.accumulate(ok, 0), ok[-1]
