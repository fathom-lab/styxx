"""TELEPATHY v1, a receiver that knows when it has understood: scenes of three nouns, nothing explained, several attempts.

`telepathy_unexplained.py` makes one attempt at working out what the sender's sentences say. When that attempt locks on to
the wrong thing, nothing in it says so. Here the receiver makes up to `ATTEMPTS`, each with settings of its own, and looks
at two things it can see without being told anything:

- **does the reading hang together?** For its surest guesses it asks how much of the sender's states the guessed nouns
  explain on sentences whose nouns were left out of the fit (`sense`). The attempt with the most sense is kept.
- **do two attempts say the same?** If its two best attempts pair the sentences alike, it takes it that it has understood
  (`AGREE`). If no two do, it says that it has not, and reads nothing.

An attempt is the match of `telepathy_unexplained.py`, for scenes: the sender's own words are fitted by `telepathy_scene.py`.
After an attempt that is understood the receiver teaches itself on, as there, and so labels scenes it has never read.

numpy only.
"""
from __future__ import annotations

import numpy as np

import telepathy_scene as tc
import telepathy_unexplained as tu

ATTEMPTS, AT_LEAST, AGREE, SUREST = 12, 3, 0.6, 300
ROUNDS, NEAR_MISS = 5, 0.02
SLOTS = tc.SLOTS


def settings(n=ATTEMPTS):
    """How each attempt evens out the anchors, how much the sender's own words weigh, and how few guesses it goes on from."""
    r = np.random.default_rng([77, 0])
    return [(float(10 ** r.uniform(-2, 0)), float(r.uniform(0.15, 0.7)), int(r.choice([60, 80, 120, 150, 200])))
            for _ in range(n)]


def spots(m, tell):
    """Where a reader expects a scene with these labels: who, whom, near what, verb, opening."""
    return sum(m["parts"][j][tell[:, j]] for j in range(SLOTS)) + m["verb"][tell[:, 3]] + m["opening"][tell[:, 4]]


def match(Pa, Pb, A, B, G, tell, n_verbs, rng, weight, floor):
    """`telepathy_unexplained.match` for scenes, with the weight and the floor of one attempt."""
    n, I = len(A), np.arange(len(A))
    C = tu.against(tu._unit(Pa) @ tu._unit(Pb).T)
    for it in range(tu.STEPS):
        pi, back = C.argmax(1), C.argmax(0)
        mu = np.flatnonzero(back[pi] == I)
        if it >= tu.SURE_FROM and len(mu) > floor:
            s = C[mu, pi[mu]]
            mu = mu[s >= min(tu.split(s), np.sort(s)[-floor])]
        if len(mu) < floor:
            mu = np.argsort(-C.max(1))[:floor]
        k = min(tu.TURN, 20 + 6 * it, max(20, len(mu) // 2), A.shape[1], B.shape[1])
        fold = rng.integers(tu.FOLDS, size=n)
        turned, own = np.zeros((n, k)), np.zeros((n, len(B)))
        for g in range(tu.FOLDS):
            i, h = mu[fold[mu] != g], fold == g
            U, _, V = np.linalg.svd(A[i, :k].T @ B[pi[i], :k])
            turned[h] = A[h, :k] @ (U @ V)
            if it >= tu.OWN_FROM:
                m = tc.learn(A[i, :tu.FIT], G, G, tell[pi[i]], n_verbs)
                T = spots(m, tell)
                own[h] = 2.0 * ((A[h, :tu.FIT] - m["mean"]) @ m["L"]) @ T.T - (T ** 2).sum(1)
        C = tu.against(tu._unit(turned) @ tu._unit(B[:, :k]).T)
        if it >= tu.OWN_FROM:
            C = tu.against(C + weight * tu.against(own - own.mean(1, keepdims=True)))
    pi, back = C.argmax(1), C.argmax(0)
    return pi, np.where(back[pi] == I, C[I, pi], -9.0), mu


def sense(A, G, guess, sure, n_verbs):
    """How much of the sender's states the guessed nouns explain where the fit has not seen them, on the surest guesses."""
    top = np.argsort(-sure)[:SUREST]
    return float(tc.learn(A[top, :tu.FIT], G, G, guess[top], n_verbs)["explained_left_out"])


def agree(a, b):
    """Of the sentences that both attempts pair mutually, the share they pair alike."""
    both = (a["sure"] > -9) & (b["sure"] > -9)
    return float((a["to"] == b["to"])[both].mean()) if both.any() else 0.0


def attempts(sender, receiver, A, B, G, tell, n_verbs, seed):
    """`sender`, `receiver`: (distances among the sentences, among the anchors, from the sentences to the anchors), the
    receiver's anchors in the sender's order. Tries until its two best attempts agree. Returns the best, how far the two
    best agree, whether that counts as understood, and every attempt."""
    tried = []
    for i, (even, weight, floor) in enumerate(settings()):
        to, sure, seeds = match(tu.towards(*sender, even), tu.towards(*receiver, even), A, B, G, tell, n_verbs,
                                np.random.default_rng([seed, i]), weight, floor)
        tried.append({"to": to, "sure": sure, "seeds": seeds, "sense": sense(A, G, tell[to], sure, n_verbs)})
        best = sorted(tried, key=lambda x: -x["sense"])[:2]
        if len(tried) >= AT_LEAST and agree(*best) >= AGREE:
            break
    a = agree(*best)
    return best[0], a, a >= AGREE, tried


def read(m, Y, rounds=6):
    """The likeliest label for each place among all the anchor nouns, verbs and openings, and how far the place is from it.
    From every verb in turn each of the five choices is made again, the others held, until the rounds are over."""
    Z = (Y - m["mean"]) @ m["L"]
    P = [np.asarray(p, dtype=np.float64) for p in m["parts"]] + [np.asarray(m[k], dtype=np.float64) for k in ("verb", "opening")]
    n, I = len(Z), np.arange(len(Z))
    top, out = np.full(n, -np.inf), np.zeros((n, 5), dtype=int)
    lone = [2.0 * Z @ p.T - (p ** 2).sum(1) for p in P]
    cross = {(i, j): 2.0 * P[i] @ P[j].T for i in range(5) for j in range(5) if i != j}
    for v in range(len(P[3])):
        x = np.full((n, 5), -1)
        x[:, 3] = v
        for r in range(rounds):
            for j in (2, 1, 0, 4, 3):                       # the last noun carries most, so it is chosen first
                if r == 0 and j == 3:
                    continue
                s = lone[j].copy()
                for i in range(5):
                    if i != j and (x[:, i] >= 0).all():
                        s -= cross[(j, i)][:, x[:, i]].T
                        if i < SLOTS and j < SLOTS:
                            s[I, x[:, i]] = -np.inf         # three different nouns
                x[:, j] = s.argmax(1)
        t = sum(P[j][x[:, j]] for j in range(5))
        s = 2.0 * (Z * t).sum(1) - (t ** 2).sum(1)
        w = s > top
        top[w], out[w] = s[w], x[w]
    return out, (Z ** 2).sum(1) - top


def near_misses(B, to):
    """For each sentence, the receiver's own scene that lies nearest to the one it was taken for."""
    U = tu._unit(B)
    N = U @ U.T
    np.fill_diagonal(N, -np.inf)
    return N[to].argmax(1)


def teach(A, B, G, tell, to, sure, seeds, n_verbs, seed, rounds=ROUNDS, folds=4):
    """`telepathy_unexplained.teach` for scenes, `to` the receiver's scene each was taken for. A guess is also kept where it
    explains the scene as well as only `NEAR_MISS` of the near misses do: when all scenes are on both lists there are no two
    groups to part, and the parting alone would throw good guesses away."""
    guess, miss = tell[to], tell[near_misses(B, to)]
    n, A, rng = len(A), A[:, :tu.TEACH], np.random.default_rng([seed, 99])
    use, label, mutual = seeds, guess.copy(), sure > -9
    for it in range(rounds):
        fold = rng.integers(folds, size=n)
        got, worse, missed = np.empty((n, 5), dtype=int), np.empty(n), np.empty(n)
        for g in range(folds):
            j, h = use[fold[use] != g], fold == g
            m = tc.learn(A[j], G, G, label[j], n_verbs)
            got[h], best = read(m, A[h])
            Z = (A[h] - m["mean"]) @ m["L"]
            worse[h] = ((Z - spots(m, guess[h])) ** 2).sum(1) - best
            missed[h] = ((Z - spots(m, miss[h])) ** 2).sum(1) - best
        worse, missed = (np.sqrt(np.maximum(x, 0.0)) for x in (worse, missed))
        keep = mutual & (worse <= max(tu.split(worse[mutual]), np.quantile(missed[mutual], NEAR_MISS)))
        label = np.where(keep[:, None], guess, got)
        use = np.flatnonzero(keep) if it == 0 else np.arange(n)
    return label, keep
