"""TELEPATHY v1, the sentence receiver: the phrase receiver (`telepathy_phrase.py`) for "who did what to whom".

The handshake is the sender's distances among its own states for the shared tellings, and for each telling which of its
anchor nouns acted, which was acted on, which verb it was and which voice. The message is one state's distances to those
states. The receiver fits how a telling's place depends on its parts, in its own terms for the nouns, weighs its errors,
and scores every (who, verb, whom, voice) it can say.

How the nouns may enter is a menu of four, `FORMS`. A noun's part of the place can depend on

  apart   what it does, separately in each voice
  roles   what it does (acts, is acted on), the same in both voices
  order   whether it is named first or last, the same in both voices
  mixed   all three at once

The runner picks one on practice models. A receiver of the form `order` cannot tell the voices' roles apart unless it
sees the voice; every form also has a part for the verb, one for the voice and one for the verb in its voice.

numpy only.
"""
from __future__ import annotations

import numpy as np

import telepathy_phrase as tp

FORMS = {"apart": (0.0, 0.0, 1.0), "roles": (1.0, 0.0, 0.0), "order": (0.0, 1.0, 0.0), "mixed": (1 / 3, 1 / 3, 1 / 3)}
RIDGE, SHRINK, FOLDS = tp.RIDGE, tp.SHRINK, tp.FOLDS
VERB, VOICE, VERB_IN_VOICE = 0.5, 0.5, 0.25     # weights of the three parts that are not nouns; a noun's part has 1


def _named(t):
    """Column of the noun named first and of the one named last: the actor first in the active, last in the passive."""
    act = t[:, 3] == 0
    return np.where(act, t[:, 0], t[:, 1]), np.where(act, t[:, 1], t[:, 0])


def kernel(G, s, t, form):
    """Likeness of tellings s and t. G: products among the receiver's unit nouns, by position in the tables."""
    roles, order, apart = FORMS[form]
    same = s[:, 3][:, None] == t[:, 3][None]
    verb = s[:, 2][:, None] == t[:, 2][None]
    N = G[np.ix_(s[:, 0], t[:, 0])] + G[np.ix_(s[:, 1], t[:, 1])]
    K = N * (roles + apart * same) + VERB * verb + VOICE * same + VERB_IN_VOICE * (verb & same)
    if order:
        (f, l), (g, m) = _named(s), _named(t)
        K = K + order * (G[np.ix_(f, g)] + G[np.ix_(l, m)])
    return K


def learn(Y, own, tellings, form, n_verbs, ridge=RIDGE, shrink=SHRINK, folds=None):
    """Y: places of the shared tellings; own: the receiver's unit anchor nouns in the SENDER's order; tellings: rows
    (who, whom, verb, voice) with noun positions in `own`."""
    G = own @ own.T
    K = kernel(G, tellings, tellings, form)
    f = (tp.word_folds(len(own)) if folds is None else folds)[tellings[:, :2]]
    E = np.zeros_like(Y)
    for g in range(int(f.max()) + 1):
        out = (f == g).any(1)
        k, mu = ~out, Y[~out].mean(0)
        E[out] = Y[out] - mu - K[np.ix_(out, k)] @ tp._solve(K[np.ix_(k, k)], Y[k] - mu, ridge)
    S = E.T @ E / len(E)
    S += shrink * np.trace(S) / len(S) * np.eye(len(S))
    L = np.linalg.cholesky(np.linalg.inv(S))
    mu = Y.mean(0)
    C = tp._solve(K, Y - mu, ridge) @ L
    roles, order, apart = FORMS[form]
    first, last = _named(tellings)
    slot = {}
    for v in (0, 1):
        here = (tellings[:, 3] == v).astype(float)[:, None]
        for i, role in ((0, "who"), (1, "whom")):
            named = first if (i == 0) == (v == 0) else last
            slot[role, v] = (own[tellings[:, i]].T @ (C * (roles + apart * here))) + order * own[named].T @ C
    rest = np.empty((n_verbs, 2, Y.shape[1]))
    for w in range(n_verbs):
        for v in (0, 1):
            a, b = tellings[:, 2] == w, tellings[:, 3] == v
            rest[w, v] = (VERB * a + VOICE * b + VERB_IN_VOICE * (a & b)) @ C
    return {"mean": mu, "L": L, "slot": slot, "rest": rest,
            "explained_left_out": float(1.0 - (E ** 2).sum() / ((Y - mu) ** 2).sum())}


def read(models, places, words, voices=(0, 1), chunk=48):
    """The best (who, whom, verb, voice) for each message, over one sender or several heard together. `models` and
    `places` are lists, one entry a sender. A noun never does anything to itself."""
    n, i = len(words), np.arange(len(words))
    parts = []
    for m, z in zip(models, places):
        z = (z - m["mean"]) @ m["L"]
        z, rest = z.astype(np.float32), m["rest"].astype(np.float32)
        P = {k: (words @ m["slot"][k]).astype(np.float32) for k in m["slot"]}
        parts.append((rest, z, P, {v: (P["who", v] ** 2).sum(1)[:, None] + (P["whom", v] ** 2).sum(1)[None]
                                + 2.0 * P["who", v] @ P["whom", v].T for v in voices}))
    out = np.zeros((len(places[0]), 4), dtype=int)
    for lo in range(0, len(out), chunk):
        s = slice(lo, lo + chunk)
        top = np.full(len(out[s]), -np.inf)
        for v in voices:
            for w in range(parts[0][0].shape[0]):
                T = 0.0
                for rest, z, P, N in parts:
                    t = z[s] - rest[w, v]
                    T = T + ((2.0 * t @ P["who", v].T - (t ** 2).sum(1)[:, None])[:, :, None]
                             + (2.0 * t @ P["whom", v].T)[:, None, :] - N[v][None])
                T[:, i, i] = -np.inf
                k = T.reshape(len(T), -1).argmax(1)
                val = T.reshape(len(T), -1)[np.arange(len(T)), k]
                up = val > top
                top[up] = val[up]
                out[s][up] = np.stack([k // n, k % n, np.full(len(k), w), np.full(len(k), v)], 1)[up]
    return out


def marks(got, sent):
    """Shares of messages: who right, whom right, both (the event's two sides), both nouns named but the wrong way
    round, the verb, the voice, and everything said right."""
    a, b = got[:, 0] == sent[:, 0], got[:, 1] == sent[:, 1]
    turned = (got[:, 0] == sent[:, 1]) & (got[:, 1] == sent[:, 0])
    v = got[:, 2] == sent[:, 2]
    return {"who": float(a.mean()), "whom": float(b.mean()), "both": float((a & b).mean()), "turned": float(turned.mean()),
            "verb": float(v.mean()), "voice": float((got[:, 3] == sent[:, 3]).mean()), "all": float((a & b & v).mean())}
