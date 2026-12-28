"""Telepathy v1, what: a receiver that asks for the one word it did not get.

Someone who mishears a sentence does not have it all said again. They ask "the what followed the reporter?", and get one word. For
that they have to know which word they missed. Here a receiver hears one new sentence from one stranger. For each of the two
nouns it looks at how far the next best reading lies that has another noun there (`doubts`). If that is near for one of them it
asks for that noun and gets it as a word by itself, as the place where the stranger has that word among its words. It takes
that for whatever word its own dictionary makes of it, and reads the sentence again with the noun settled (`Heard.best`). Then it
may ask for the other one.
"""
from __future__ import annotations

import numpy as np

LINE = 8.0                                              # it asks for a noun if another one there lies nearer than this
FEW = 80                                                # nouns looked at for each place, for each verb and voice


class Heard:
    """What every noun in each place, every verb and either voice add to the score of a message heard once from one stranger."""

    def __init__(self, m, z, order):
        F, B, rest = m["first"][order], m["last"][order], m["rest"].reshape(2 * m["rest"].shape[0], -1)
        z = ((z - m["mean"]) @ m["L"]).astype(np.float32)
        self.N = 2.0 * F @ B.T
        np.fill_diagonal(self.N, np.inf)
        self.first = 2.0 * (z @ F.T)[:, None] - 2.0 * (rest @ F.T)[None] - (F ** 2).sum(1)
        self.last = 2.0 * (z @ B.T)[:, None] - 2.0 * (rest @ B.T)[None] - (B ** 2).sum(1)
        self.rest = 2.0 * z @ rest.T - (rest ** 2).sum(1)[None]

    def best(self, s, told=(None, None), but=(None, None)):
        """The best reading of message s and its score, with who and whom as it was `told`, and not what stands in `but`."""
        top, out = -np.inf, None
        for h in range(self.rest.shape[1]):
            w, v = divmod(h, 2)
            x = [self.first[s, h], self.last[s, h]]
            for place in (0, 1):                        # who stands first in the active, and whom in the passive
                k, u = told[place ^ v], but[place ^ v]
                if k is not None or u is not None:
                    y = x[place].copy()
                    if u is not None:
                        y[u] = -np.inf
                    if k is not None:
                        y = np.full_like(y, -np.inf)
                        y[k] = x[place][k]
                    x[place] = y
            n = min(FEW, len(x[0]))
            p, q = (np.argpartition(-y, n - 1)[:n] for y in x)
            T = x[0][p][:, None] + x[1][q][None] - self.N[np.ix_(p, q)] + self.rest[s, h]
            i, j = np.unravel_index(T.argmax(), T.shape)
            if T[i, j] > top:
                a, b = int(p[i]), int(q[j])
                top, out = float(T[i, j]), (a, b, w, v) if v == 0 else (b, a, w, v)
        return out, top

    def doubts(self, s, reading, top, told=(None, None)):
        """For who and for whom, how far the best reading lies that has another noun there; no doubt about what it was told."""
        out = []
        for k in (0, 1):
            if told[k] is not None:
                out.append(np.inf)
                continue
            but = [None, None]
            but[k] = reading[k]
            out.append(top - self.best(s, told, but)[1])
        return out


def ask(heard, s, word, line=LINE):
    """One message: what the receiver takes it to say in the end, what it took it to say at first, which nouns it asked for, and
    whether it is sure in the end. `word`: what it makes of the stranger's word for who, and for whom, if it asks."""
    told, asked, first = [None, None], [], None
    while True:
        reading, top = heard.best(s, told)
        first = first or reading
        d = heard.doubts(s, reading, top, told)
        k = int(np.argmin(d))
        if d[k] >= line:
            return reading, first, asked, True
        asked.append(k)
        told[k] = int(word[k])


def given(heard, s, word, which):
    """The same with the nouns `which` said without being asked for."""
    return heard.best(s, [int(word[k]) if k in which else None for k in (0, 1)])[0]
