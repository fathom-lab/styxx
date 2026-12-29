"""Telepathy v1, nod: the listener says back what it understood, the speaker nods or does not, and what does not get through goes round.

In `telepathy_telephone.py` a message is handed on, and nobody knows whether it was understood. People check. The one who has listened
says it back in words of their own. The one who spoke hears that, holds it against what they meant, and nods, or tells it again.
And one who cannot get through to somebody asks a friend to tell them.

Here the listener hears a telling as distances and asks for a noun it did not get, as in `telepathy_what.py`. It says what it understood
in a sentence of its own. The speaker, who knows nothing of the listener but how to read it as a stranger, reads that sentence as
any other. If what it hears is what it meant, it nods. If not, it tells the message once more in the other voice, the listener hears both
tellings together and asks for both nouns, and says it back again (`hand_over`). If there is still no nod, the speaker tells
somebody else, and that one, once it has its nod, tells the listener (`go_round`). All that ever goes from the speaker to the listener
about how it did is a nod or none.

`Ear` is one who hears one stranger, `circuit` a way on which everybody speaks to everybody else once. A sentence that nobody has said
yet is asked for with `Missing`. numpy only.
"""
from __future__ import annotations

import numpy as np

import telepathy_once as to
import telepathy_phrase as tp

LINE = 8.0                                              # as in `telepathy_what.py`
FEW = 80                                                # nouns looked at for each place, for each verb and voice
TURNS = 2


class Missing(Exception):
    """Sentences that somebody has to say first: a list of (who says it, (who, whom, verb, voice))."""


def circuit(names, family, start, rng):
    """A way from `start` and back to it on which everybody speaks once to everybody else who is not of its own family."""
    out = {a: [b for b in names if family[b] != family[a]] for a in names}
    for a in names:
        rng.shuffle(out[a])
    stack, way = [start], []
    while stack:
        if out[stack[-1]]:
            stack.append(out[stack[-1]].pop())
        else:
            way.append(stack.pop())
    return way[::-1]


class Ear:
    """One who hears one stranger, in one voice or in both. The arguments are those of `telepathy_telephone.Listener`."""

    def __init__(self, S, G, W, Q, n_verbs, label, order, verbs, at, rank):
        D = tp.distances(S, S)
        m = to.learn(tp.embed(D, D[:1], rank)[0], G, W, Q, n_verbs)
        D2 = D ** 2                                     # `telepathy_phrase.embed`, with what does not hang on the message kept
        self.S, self.m2 = S, D2.mean(0)
        g = -0.5 * (D2 - self.m2[None] - self.m2[:, None] + self.m2.mean())
        w, V = np.linalg.eigh((g + g.T) / 2.0)
        keep = np.argsort(-w)[:min(rank, int((w > 1e-9 * w.max()).sum()))]
        self.V = V[:, keep] / np.sqrt(w[keep])
        self.mean, self.L = m["mean"], m["L"]
        self.F, self.B = m["first"][order].astype(np.float32), m["last"][order].astype(np.float32)
        self.R = m["rest"].reshape(2 * m["rest"].shape[0], -1).astype(np.float32)
        self.f0 = -2.0 * self.R @ self.F.T - (self.F ** 2).sum(1)
        self.b0 = -2.0 * self.R @ self.B.T - (self.B ** 2).sum(1)
        self.r0 = -(self.R ** 2).sum(1)
        self.words, self.verbs = label[at], verbs       # what it makes of each word of the stranger said by itself, and of each verb

    def place(self, x):
        M2 = tp.distances(x[None], self.S) ** 2
        b = -0.5 * (M2 - M2.mean(1, keepdims=True) - self.m2[None] + self.m2.mean())
        return ((b @ self.V - self.mean) @ self.L).astype(np.float32)[0]

    def best(self, parts, told, but=(None, None)):
        """The best reading and its score. `parts`: for each telling what every noun in the first and in the last place and every
        verb in each voice add; the second telling is in the other voice. `told`: nouns it was told, `but`: a noun that
        does not count."""
        top, out = -np.inf, None
        for h in range(len(self.R)):
            v = h % 2
            x, y, r = parts[0][0][h], parts[0][1][h], parts[0][2][h]
            if len(parts) > 1:
                x, y, r = x + parts[1][1][h ^ 1], y + parts[1][0][h ^ 1], r + parts[1][2][h ^ 1]
            two = [x, y]
            for place in (0, 1):                        # who stands first in the active, and whom in the passive
                k, u = told[place ^ v], but[place ^ v]
                if k is not None:
                    two[place] = np.full_like(two[place], -np.inf)
                    two[place][k] = (x, y)[place][k]
                elif u is not None:
                    two[place] = two[place].copy()
                    two[place][u] = -np.inf
            p, q = (np.argpartition(-t, FEW - 1)[:FEW] for t in two)
            N = self.F[p] @ self.B[q].T
            if len(parts) > 1:
                N = N + (self.F[q] @ self.B[p].T).T
            T = two[0][p][:, None] + two[1][q][None] - 2.0 * N + r
            T[p[:, None] == q[None]] = -np.inf
            i, j = np.unravel_index(T.argmax(), T.shape)
            if T[i, j] > top:
                a, b = int(p[i]), int(q[j])
                top, out = float(T[i, j]), (a, b, int(self.verbs[h // 2])) if v == 0 else (b, a, int(self.verbs[h // 2]))
        return out, top

    def hear(self, states, meant, line=LINE):
        """What it takes one telling, or both tellings, of one message to say, and which nouns it asked for. `meant`: the two nouns
        that the speaker means, from which it answers a question with that one word. `line`: how near another noun has to lie for
        it to ask; infinite, it asks for both."""
        parts = []
        for x in states:
            z = self.place(x)
            parts.append((2.0 * (self.F @ z)[None] + self.f0, 2.0 * (self.B @ z)[None] + self.b0, 2.0 * self.R @ z + self.r0))
        if line == np.inf:
            return self.best(parts, [int(self.words[k]) for k in meant])[0], [0, 1]
        told, asked = [None, None], []
        while True:
            reading, top = self.best(parts, told)
            doubt = [np.inf, np.inf]
            for k in (0, 1):
                if k not in asked:
                    but = [None, None]
                    but[k] = reading[k]
                    doubt[k] = top - self.best(parts, told, but)[1]
            k = int(np.argmin(doubt))
            if doubt[k] >= line:
                return reading, asked
            asked.append(k)
            told[k] = int(self.words[meant[k]])


def tellings(m, voice, both):
    return [(*m, voice)] + ([(*m, 1 - voice)] if both else [])


def once(hear, a, b, m, voice, both, line):
    """No nod: a tells b the message m, in one voice or in both, and b takes it for something. Gives that and the words asked for."""
    got, asked = hear(b, a, tellings(m, voice, both), line)
    return got, len(asked)


def hand_over(hear, a, b, m, voices):
    """a tells b the message m, at most `TURNS` times. `hear(listener, speaker, tellings, line)` gives a reading and the nouns asked for.
    Gives what b has in the end, whether a nodded, the words asked for on both sides, and every turn: what b said, what a heard."""
    turn, words, asked = [], 0, 0
    for t in range(TURNS):
        r, q = hear(b, a, tellings(m, voices[0], t > 0), LINE if t == 0 else np.inf)
        words, asked = words + len(q) - asked, len(q)
        twice = t > 0 and r == turn[0][0]               # it says the same again, so in the other voice, and a hears both together
        h, q = hear(a, b, tellings(r, voices[1], twice), np.inf)
        words += 0 if twice else len(q)
        turn.append((r, h))
        if h == tuple(m):
            return r, True, words, turn
    return r, False, words, turn


def go_round(hear, a, b, m, voices, friends):
    """The same, and with no nod a tells `friends` one after the other until one has nodded to and b has nodded to it. Gives what b has in
    the end, whether everybody on the way nodded, the words, and how many times somebody told somebody."""
    got, nod, words, _ = hand_over(hear, a, b, m, voices)
    told = 1
    for c in friends if not nod else ():
        x, nod, w, _ = hand_over(hear, a, c, m, voices)
        words, told = words + w, told + 1
        if nod:
            y, nod, w, _ = hand_over(hear, c, b, x, voices)
            words, told = words + w, told + 1
            if nod:
                return y, True, words, told
    return got, nod, words, told
