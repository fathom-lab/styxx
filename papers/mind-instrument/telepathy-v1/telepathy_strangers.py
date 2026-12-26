"""TELEPATHY v1, two strangers: the models have no sentence in common, and nobody explains any.

In `telepathy_unexplained.py` the receiver finds out which of the sender's sentences it has read too, and goes on from
there. Here it has read none of them, so there is nothing to find. What it has is its own way of reading. It

1. **reads the stranger as if it were itself** (`own_way`): from its own list it learns where a sentence lies among the
   anchor words given what the sentence says, and asks that of the sender's sentences. That finds about a third of the last
   nouns, and little else;
2. **looks for the voice inside the sender** (`two_heaps`): the one direction in which the sender's sentences fall most
   evenly into two heaps. It turns out to be active against passive. Which heap is which it settles by three things it
   knows of its own list: its reading, how far each voice lies from plain words, and that the verb weighs more in one;
3. **pairs the two tellings of an event** (`pairs`): each list tells every event in both voices, and the two tellings lie
   close together. The first noun of one is the last noun of the other;
4. **lets every part help the others** (`understand`): who, whom, verb and voice are kept as odds, not as answers, and
   each is read again with the others taken away, by a reader of the sender fitted on the odds so far and by its own way of
   reading, held out by fours. Sentences with one verb are gathered into heaps, and the heaps are named by its own reading and
   by how far verbs lie from each other in itself.

What comes out are odds for every sentence of the sender's list. `learn` turns them into a reader of the sender for
`telepathy_swap.read`, which then reads sentences about words that are in nobody's list.

numpy only.
"""
from __future__ import annotations

import numpy as np

import telepathy_phrase as tp
import telepathy_swap as sw
import telepathy_unexplained as tu

PARTS = ("last", "verb", "voice", "first")
VERB, VOICE = 0.5, 0.25                                 # weights of a shared verb and of a shared voice beside a shared noun
OWN_WAY, TWO_HEAPS, HEAPS_IN, VERB_MAP, SHARES = 150, 30, 40, 200, 150      # directions looked at by each step
BEFORE, AFTER = 14, 26                                  # rounds before the first noun is looked for, and after
GATHER = (7, 12, 18)                                    # rounds in which the verbs are gathered into heaps
MOST = 500                                              # directions the reader of the sender may use in the end


def _unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _even(S):
    """Scores with every sentence's and every name's mean taken away, in units of their spread."""
    S = S - S.mean(1, keepdims=True)
    S = S - S.mean(0)
    return S / S.std()


def _log(P):
    return np.log(P + 1e-2 / P.shape[1])


def odds(S, rounds=60):
    """Scores (sentences by names) as odds in which every name is used equally often, as on the receiver's own list."""
    n, m = S.shape
    S = S - S.max(1, keepdims=True)

    def total(X, axis):
        t = X.max(axis, keepdims=True)
        return np.squeeze(t, axis) + np.log(np.exp(X - t).sum(axis))
    v = np.zeros(m)
    for _ in range(rounds):
        u = -total(S + v, 1)
        v = np.log(n / m) - total(S + u[:, None], 0)
    return np.exp(S - total(S + v, 1)[:, None] + v)


def kernels(G, n_verbs):
    return {"last": G, "first": G, "verb": VERB * np.eye(n_verbs), "voice": VOICE * np.eye(2)}


def fit(Y, Q, H, ridge=tp.RIDGE, shrink=tp.SHRINK, folds=6):
    """Every name's part of a place, from odds `Q[part]` (sentences by names) and products among the names `H[part]`."""
    n = len(Y)
    F = {c: Q[c] @ H[c] for c in Q}
    K = sum(F[c] @ Q[c].T for c in Q)
    fold, E = np.arange(n) % folds, np.zeros_like(Y)
    for g in range(folds):
        o, k = fold == g, fold != g
        mu = Y[k].mean(0)
        E[o] = Y[o] - mu - K[np.ix_(o, k)] @ tp._solve(K[np.ix_(k, k)], Y[k] - mu, ridge)
    S = E.T @ E / n
    S += shrink * np.trace(S) / len(S) * np.eye(len(S))
    L = np.linalg.cholesky(np.linalg.inv(S))
    mu = Y.mean(0)
    C = tp._solve(K, Y - mu, ridge) @ L
    return {"mean": mu, "L": L, "parts": {c: F[c].T @ C for c in Q},
            "explained": float(1.0 - (E ** 2).sum() / ((Y - mu) ** 2).sum())}


def rest_of(m, Y, Q, without):
    """The places in the trusted directions, with what every part but `without` is expected to add taken away."""
    Z = (Y - m["mean"]) @ m["L"]
    for c in m["parts"]:
        if c != without:
            Z = Z - (Q[c] - Q[c].mean(0)) @ m["parts"][c]
    return Z


def scores(m, Y, Q, part):
    P = m["parts"][part]
    return rest_of(m, Y, Q, part) @ P.T - (P ** 2).sum(1) / 2


def two_heaps(A, k=TWO_HEAPS, tries=24, steps=150, seed=0):
    """Where every sentence lies along the direction in which they fall most evenly into two heaps (least kurtosis), searched
    from each of the main directions and from some at random."""
    X = A[:, :k] - A[:, :k].mean(0)
    s, V = np.linalg.svd(X, full_matrices=False)[1:]
    W = X @ V.T / s * np.sqrt(len(X))
    w = np.concatenate([np.eye(W.shape[1]), np.random.default_rng(seed).standard_normal((W.shape[1], tries))], axis=1)
    w /= np.linalg.norm(w, axis=0)
    q, step = ((W @ w) ** 4).mean(0), np.full(w.shape[1], 0.3)
    for _ in range(steps):
        t = w - step * (W.T @ (W @ w) ** 3 / len(W))
        t /= np.linalg.norm(t, axis=0)
        r = ((W @ t) ** 4).mean(0)
        ok = r < q
        w, q, step = np.where(ok, t, w), np.where(ok, r, q), np.where(ok, step * 1.2, step * 0.5)
    y = W @ w[:, q.argmin()]
    return y / y.std()


def gather(R, k, rng, starts=24, steps=40):
    """k-means from several starts."""
    best = (np.inf, None)
    sq = (R ** 2).sum(1)
    for _ in range(starts):
        c = [R[rng.integers(len(R))]]
        near = ((R - c[0]) ** 2).sum(1)
        for _ in range(k - 1):
            c.append(R[rng.choice(len(R), p=near / near.sum())])
            near = np.minimum(near, ((R - c[-1]) ** 2).sum(1))
        c = np.array(c)
        for _ in range(steps):
            lab = (sq[:, None] - 2.0 * R @ c.T + (c ** 2).sum(1)).argmin(1)
            new = np.array([R[lab == j].mean(0) if (lab == j).any() else R[rng.integers(len(R))] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        e = float(((R - c[lab]) ** 2).sum())
        if e < best[0]:
            best = (e, lab)
    return best[1]


def apart(m):
    """How far the verbs' parts of a place lie from each other, in the model's own measure."""
    p = m["parts"]["verb"] @ np.linalg.inv(m["L"])
    p = p - p.mean(0)
    return tp.distances(p, p)


def name_heaps(M, Dh, Dv, rng, tries=40):
    """Which verb each heap is. `M`: the receiver's own reading of the heaps' sentences; `Dh`, `Dv`: distances among the
    heaps in the sender and among the verbs in the receiver. Two names are swapped until no swap helps, from many starts."""
    n = len(M)
    iu, I, M = np.triu_indices(n, 1), np.arange(n), (M - M.mean()) / M.std()

    def worth(p):
        return M[I, p].sum() / np.sqrt(n) + np.sqrt(len(iu[0])) / 2 * np.corrcoef(Dh[iu], Dv[np.ix_(p, p)][iu])[0, 1]
    best = (-np.inf, None)
    for t in range(tries):
        p = I.copy() if t == 0 else tu.one_to_one(M + 0.03 * t * rng.standard_normal(M.shape))
        s, better = worth(p), True
        while better:
            better = False
            for i in range(n):
                for j in range(i):
                    q = p.copy()
                    q[i], q[j] = q[j], q[i]
                    r = worth(q)
                    if r > s + 1e-9:
                        p, s, better = q, r, True
        if s > best[0]:
            best = (s, p)
    return best[1]


def _verb_share(A, Q, voice, H):
    """The log of how much more of the spread the verb carries among the sentences of voice 0 than among those of voice 1."""
    out = []
    for h in (0, 1):
        j = voice == h
        q = {c: Q[c][j] for c in ("last", "verb")}
        Y = A[j][:, :SHARES]
        m = fit(Y, q, {c: H[c] for c in q})
        out.append(float(((q["verb"] - q["verb"].mean(0)) @ m["parts"]["verb"] @ np.linalg.inv(m["L"])).var(0).sum() / Y.var(0).sum()))
    return float(np.log(out[0] / out[1]))


def _nearer(far, voice):
    """How far the two voices lie from each anchor, one less the other."""
    return (far[voice == 0].mean(0) - far[voice == 1].mean(0)) / far.std(0).mean()


def known(tell, n_nouns, n_verbs):
    """Labels (who, whom, verb, voice) as odds that are certain."""
    v = tell[:, 3]
    first, last = np.where(v == 0, tell[:, 0], tell[:, 1]), np.where(v == 0, tell[:, 1], tell[:, 0])
    return {"last": np.eye(n_nouns)[last], "verb": np.eye(n_verbs)[tell[:, 2]], "voice": np.eye(2)[v], "first": np.eye(n_nouns)[first]}


def labels(Q):
    """The likeliest (who, whom, verb, voice) of every sentence."""
    v, first, last = Q["voice"].argmax(1), Q["first"].argmax(1), Q["last"].argmax(1)
    return np.column_stack([np.where(v == 0, first, last), np.where(v == 0, last, first), Q["verb"].argmax(1), v])


def understand(sender, receiver, G, tell, n_verbs, seed, before=BEFORE, after=AFTER):
    """`sender`, `receiver`: (places of the sentences, their places among the anchors, their distances to the anchors), the
    anchors of both in the sender's order. `G`: products among the sender's anchor nouns. `tell`: what the receiver's own
    sentences say, in the sender's anchors. Returns odds for each part of every sentence of the sender, and what the choice
    of the voice rested on."""
    (A, Pa, far_a), (B, Pb, far_b) = sender, receiver
    n, H, rng = len(A), kernels(G, n_verbs), np.random.default_rng(seed)
    mine = known(tell, len(G), n_verbs)
    V = np.linalg.svd(Pb, full_matrices=False)[2][:OWN_WAY].T
    X, own_way = Pa @ V, fit(Pb @ V, mine, H)
    verbs_apart = apart(fit(B[:, :VERB_MAP], mine, H))
    y = two_heaps(A)
    heap = (y > 0).astype(int)
    side = np.eye(2)[heap] * 0.98 + 0.01                    # which heap; which voice that is comes later
    Q = {c: np.full((n, len(H[c])), 1.0 / len(H[c])) for c in PARTS}
    for c in ("last", "verb"):
        Q[c] = odds(1.5 * _even(scores(own_way, X, Q, c)))
    i0, i1 = np.flatnonzero(heap == 0), np.flatnonzero(heap == 1)
    close = tu.against(_unit(A[i0]) @ _unit(A[i1]).T)

    def pairs(w):
        """The odds that two sentences are two tellings of one event."""
        s = 1.5 * close + w * (_log(Q["verb"] @ Q["verb"].T) + _log(Q["last"] @ Q["first"].T) + _log(Q["first"] @ Q["last"].T))[np.ix_(i0, i1)]
        p, P = odds(s), np.zeros((n, n))
        P[np.ix_(i0, i1)], P[np.ix_(i1, i0)] = p, (p / p.sum(0)).T
        return P
    P, about = pairs(0.3), {}
    for it in range(before + after):
        late = it - before
        k = min(40 + 8 * it, 200) if late < 0 else min(120 + 25 * late, MOST)
        fold = rng.integers(4, size=n)
        q = {**Q, "voice": side}
        fits = [fit(A[fold != g][:, :k], {c: q[c][fold != g] for c in PARTS}, H) for g in range(4)]
        for c in ("last", "verb", "first"):
            if c == "first" and late < 0:
                continue
            q = {**Q, "voice": side}
            S = np.zeros_like(Q[c])
            for g in range(4):                              # no sentence is read by a fit that used it
                h = fold == g
                S[h] = scores(fits[g], A[h][:, :k], {x: q[x][h] for x in PARTS}, c)
            S0 = _even(scores(own_way, X, Q, c))
            told_twice = _log(P @ Q[{"last": "first", "first": "last", "verb": "verb"}[c]])
            sharp = 1.5 * (1 + 0.08 * (late if c == "first" else it))
            if c == "verb" and it in GATHER:
                q = {c_: q[c_] for c_ in (("last", "voice", "first") if late > 2 else ("last", "voice"))}
                R = rest_of(fit(A[:, :HEAPS_IN], q, H), A[:, :HEAPS_IN], q, None)
                g = np.eye(n_verbs)[gather((R + P @ R) / 2, n_verbs, rng)] * 0.9 + 0.1 / n_verbs
                m = fit(A[:, :VERB_MAP], {"last": Q["last"], "verb": g, "voice": side}, H)
                p = name_heaps(g.T @ S0 / g.sum(0)[:, None], apart(m), verbs_apart, rng)
                Q["verb"] = g[:, np.argsort(p)]
            elif c == "verb":
                Q[c] = odds((_even(S) + (1.0 if it < min(GATHER) else 0.3) * S0) * sharp + told_twice)
            elif c == "first":
                Q[c] = odds(((_even(S) if late >= 2 else 0.0) + 0.3 * S0) * sharp + told_twice)
            else:
                Q[c] = odds((_even(S) + S0) * sharp + (min(1.0, late / 12) * told_twice if late > 0 else 0.0))
        P = pairs(0.5)
        if late == -1:                                      # now it says which heap is the active voice
            s = scores(own_way, X, Q, "voice")
            a, b = _nearer(far_a, heap), _nearer(far_b, tell[:, 3])
            clue = {"own_way": float(np.corrcoef(s[:, 1] - s[:, 0], y)[0, 1]),
                    "nearer": float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)),
                    "verb_share": float(np.clip(_verb_share(A, Q, heap, H), -0.3, 0.3) * np.sign(_verb_share(B, mine, tell[:, 3], H)))}
            about = {**clue, "sum": 4 * clue["own_way"] + clue["nearer"] + 4 * clue["verb_share"]}
            Q["voice"] = side = side if about["sum"] > 0 else side[:, ::-1]
    return Q, about


def together(readings):
    """The mean of the odds of several readings of one list."""
    return {c: sum(Q[c] for Q in readings) / len(readings) for c in PARTS}


def learn(Y, G, W, Q, n_verbs, ridge=tp.RIDGE, shrink=tp.SHRINK):
    """`telepathy_swap.learn` from odds in place of labels: every product of two sentences is the expected one."""
    q = {c: np.asarray(Q[c], dtype=np.float64) for c in PARTS}
    first, last, verb, voice = q["first"], q["last"], q["verb"], q["voice"]
    vv, oo = verb @ verb.T, voice @ voice.T
    K = first @ G @ first.T + last @ G @ last.T + sw.VERB * vv + sw.VOICE * oo + sw.VERB_IN_VOICE * vv * oo
    fold = tp.word_folds(len(G))[np.column_stack([first.argmax(1), last.argmax(1)])]
    E = np.zeros_like(Y)
    for g in range(tp.FOLDS):
        out = (fold == g).any(1)
        k, mu = ~out, Y[~out].mean(0)
        E[out] = Y[out] - mu - K[np.ix_(out, k)] @ tp._solve(K[np.ix_(k, k)], Y[k] - mu, ridge)
    S = E.T @ E / len(E)
    S += shrink * np.trace(S) / len(S) * np.eye(len(S))
    L = np.linalg.cholesky(np.linalg.inv(S))
    mu = Y.mean(0)
    C = tp._solve(K, Y - mu, ridge) @ L
    rest = np.stack([np.stack([(sw.VERB * verb[:, w] + sw.VOICE * voice[:, v] + sw.VERB_IN_VOICE * verb[:, w] * voice[:, v]) @ C
                               for v in (0, 1)]) for w in range(n_verbs)])
    return {"mean": mu, "L": L, "first": (W @ (first.T @ C)).astype(np.float32), "last": (W @ (last.T @ C)).astype(np.float32),
            "rest": rest.astype(np.float32)}
