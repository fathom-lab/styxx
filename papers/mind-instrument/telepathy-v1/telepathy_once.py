"""TELEPATHY v1, told once: two strangers as in `telepathy_strangers.py`, and every event is told only once.

There each list told every event in both voices, and the first noun of a sentence was found as the last noun of its other
telling. Here there is no other telling. Without it that method still finds the last noun, the verb and the voice, and
loses the first noun. Three things bring it back:

1. **The first noun leaves a mark like the last one's** (`ALIKE`). Inside a model, what a noun adds to the place of a
   sentence when it stands first is much like what it adds when it stands last, only fainter. So the two parts are fitted
   as one family (`fit`), and what has been learned of the last nouns is a first guess at the first ones.
2. **One thing after the other, and from the mean of many readings** (`STAGES`). Each reading has half of the anchors. All of
   them first look for the last noun, the verb and the voice (`begin`), and what is a verb and what a voice is named once, by
   all of them (`settle`); then, from their mean, they look for the first noun; then, five times and each time from the mean,
   for all of it again (`go_on`).
3. **The receiver leans on its own way of reading less and less** (`FADE`), and its odds grow sharper as it goes on. The
   method before kept leaning, and its odds stayed so soft that it walked away even from the right answer.

`learn` is `telepathy_strangers.learn` with the same family of parts. numpy only.
"""
from __future__ import annotations

import numpy as np

import telepathy_phrase as tp
import telepathy_strangers as st
import telepathy_swap as sw
import telepathy_unexplained as tu

PARTS = st.PARTS
ALIKE = 0.5                                             # how alike a noun's part as the first and as the last noun are taken to be
FIRST_ROUNDS = 34                                       # of `begin`
SOFT, RISE = 1.5, 0.08                                  # its odds: how sharp at first, and how much sharper each round
FADE = 0.95                                             # what is left, each round, of the weight of its own way of reading
OWN, OWN_FIRST = 0.3, 0.1                               # that weight in `go_on`, and for the first noun once it has been looked for
CAP = 0.65                                              # directions looked at, at most, as a share of the sentences
# rounds, what is read, how sharp the odds are at the start and at the end
STAGES = ((16, ("first",), 1.5, 3.0), (8, ("last", "verb", "first"), 3.0, 4.0), (8, ("last", "verb", "first"), 4.0, 6.0),
          *[(8, ("last", "verb", "first"), 6.0, 6.0)] * 3)


def _tied(F, alike):
    return {**F, "first": F["first"] + alike * F["last"], "last": F["last"] + alike * F["first"]}


def fit(Y, Q, H, alike=ALIKE, ridge=tp.RIDGE, shrink=tp.SHRINK, folds=6):
    """`telepathy_strangers.fit`, with a noun's part as the first and as the last noun taken to be alike."""
    n = len(Y)
    F = _tied({c: Q[c] @ H[c] for c in Q}, alike)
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
    return {"mean": mu, "L": L, "parts": {c: F[c].T @ C for c in Q}}


def _held_out(A, Q, H, k, rng):
    """Every sentence's scores for every part, by a fit that did not use it; a function of the odds as they are when asked."""
    n = len(A)
    fold = rng.permutation(n) % 4
    fits = [fit(A[fold != g][:, :k], {c: Q[c][fold != g] for c in PARTS}, H) for g in range(4)]

    def of(c, Q):
        S = np.zeros_like(Q[c])
        for g in range(4):
            h = fold == g
            S[h] = st.scores(fits[g], A[h][:, :k], {x: Q[x][h] for x in PARTS}, c)
        return st._even(S)
    return of


def _own_way(Pa, Pb, mine, H):
    V = np.linalg.svd(Pb, full_matrices=False)[2][:st.OWN_WAY].T
    X, m = Pa @ V, st.fit(Pb @ V, mine, H)
    return lambda c, Q: st.scores(m, X, Q, c)


def begin(sender, receiver, G, tell, n_verbs, seed):
    """The last noun, the verb and the voice of every sentence, as in `telepathy_strangers.understand` but for the pairs."""
    (A, Pa, far_a), (B, Pb, far_b) = sender, receiver
    n, H, rng = len(A), st.kernels(G, n_verbs), np.random.default_rng(seed)
    mine = st.known(tell, len(G), n_verbs)
    own, top = _own_way(Pa, Pb, mine, H), int(CAP * n)
    verbs_apart = st.apart(st.fit(B[:, :min(st.VERB_MAP, int(CAP * len(B)))], mine, H))
    y = st.two_heaps(A)
    heap = (y > 0).astype(int)
    Q = {c: np.full((n, len(H[c])), 1.0 / len(H[c])) for c in PARTS}
    for c in ("last", "verb"):
        Q[c] = st.odds(1.5 * st._even(own(c, Q)))
    Q["voice"] = np.eye(2)[heap] * 0.98 + 0.01              # which heap; which voice that is, `settle` says
    for it in range(FIRST_ROUNDS):
        read, sharp = _held_out(A, Q, H, min(40 + 8 * it, 200, top), rng), SOFT * (1 + RISE * it)
        for c in ("last", "verb"):
            S0 = st._even(own(c, Q))
            if c == "verb" and it in st.GATHER:
                q = {x: Q[x] for x in ("last", "voice")}
                R = st.rest_of(st.fit(A[:, :st.HEAPS_IN], q, H), A[:, :st.HEAPS_IN], q, None)
                Q[c] = named(A, Q, np.eye(n_verbs)[st.gather(R, n_verbs, rng)] * 0.9 + 0.1 / n_verbs, S0, H, verbs_apart, top, rng)
            else:
                w = FADE ** it * (0.3 if c == "verb" and it >= min(st.GATHER) else 1.0)
                Q[c] = st.odds((read(c, Q) + w * S0) * sharp)
    s = own("voice", {**Q, "voice": np.full((n, 2), 0.5)})
    a, b = st._nearer(far_a, heap), st._nearer(far_b, tell[:, 3])
    # how much more the verb weighs in one voice than in the other, in the sender and in itself, where it may hardly differ
    theirs, its = (float(np.clip(x, -0.3, 0.3)) for x in (st._verb_share(A, Q, heap, H), st._verb_share(B, mine, tell[:, 3], H)))
    clue = {"own_way": float(np.corrcoef(s[:, 1] - s[:, 0], y)[0, 1]),
            "nearer": float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), "verb_share": theirs * its / 0.2}
    about = {**clue, "sum": 6 * clue["own_way"] + clue["nearer"] + 4 * clue["verb_share"]}
    return Q, about


def named(A, Q, heaps, S0, H, verbs_apart, top, rng):
    """Heaps of sentences with one verb, in the order of the verbs they are taken to be."""
    k = min(st.VERB_MAP, top)
    m = st.fit(A[:, :k], {"last": Q["last"], "verb": heaps, "voice": Q["voice"]}, {c: H[c] for c in ("last", "verb", "voice")})
    return heaps[:, np.argsort(st.name_heaps(heaps.T @ S0 / heaps.sum(0)[:, None], st.apart(m), verbs_apart, rng))]


def settle(sender, receiver, G, tell, n_verbs, seed, got):
    """The mean of what `begin` found in several readings. They differ in what they call the verbs, not much in which
    sentences go together, and each has its own guess at the voice. So their heaps are laid on each other first, and then both
    are named once, by all of them: the voice by the sum of the clues, the verbs with all the anchors."""
    (A, Pa, _), (B, Pb, _) = sender, receiver
    H, rng, top = st.kernels(G, n_verbs), np.random.default_rng(seed), int(CAP * len(A))
    mine = st.known(tell, len(G), n_verbs)
    Q = st.together([q for q, _ in got])
    Q = {c: np.asarray(Q[c], dtype=np.float64) for c in PARTS}
    if sum(about["sum"] for _, about in got) <= 0:
        Q["voice"] = Q["voice"][:, ::-1]
    V = [np.asarray(q["verb"], dtype=np.float64) for q, _ in got]
    alike = [[v.T @ w for w in V] for v in V]
    turn = [[tu.one_to_one(M) for M in row] for row in alike]       # which heap of the other reading is which of this one
    k = int(np.argmax([sum(M[np.arange(n_verbs), t].sum() for M, t in zip(r, u)) for r, u in zip(alike, turn)]))
    heaps = sum(v[:, t] for v, t in zip(V, turn[k])) / len(V)
    Q["verb"] = np.full_like(heaps, 1.0 / n_verbs)
    S0 = st._even(_own_way(Pa, Pb, mine, H)("verb", Q))
    verbs_apart = st.apart(st.fit(B[:, :min(st.VERB_MAP, int(CAP * len(B)))], mine, H))
    Q["verb"] = named(A, Q, heaps, S0, H, verbs_apart, top, rng)
    return Q


def go_on(sender, receiver, G, tell, n_verbs, seed, start, stage):
    """The rounds of `STAGES[stage]`, from the odds `start`. In the first stage the first noun has not been looked for yet."""
    (A, Pa, _), (B, Pb, _) = sender, receiver
    n, H, rng = len(A), st.kernels(G, n_verbs), np.random.default_rng(seed)
    mine = st.known(tell, len(G), n_verbs)
    own, top = _own_way(Pa, Pb, mine, H), int(CAP * n)
    Q = {c: np.asarray(start[c], dtype=np.float64) for c in PARTS}
    rounds, parts, soft, sharp = STAGES[stage]
    if stage == 0:
        Q["first"] = np.full_like(Q["first"], 1.0 / len(G))
    for it in range(rounds):
        f = it / (rounds - 1)
        read = _held_out(A, Q, H, int(200 + (top - 200) * f) if stage == 0 else top, rng)
        for c in parts:
            w = OWN_FIRST if c == "first" and stage else OWN
            S = (read(c, Q) + w * st._even(own(c, Q))) * (soft + (sharp - soft) * f)
            if c != "verb":                                 # the two nouns of a sentence are not the same
                S = S + 3 * np.log(1.02 - Q[{"last": "first", "first": "last"}[c]])
            Q[c] = st.odds(S)
    return Q


def learn(Y, G, W, Q, n_verbs, alike=ALIKE, ridge=tp.RIDGE, shrink=tp.SHRINK):
    """`telepathy_strangers.learn`, with a noun's part as the first and as the last noun taken to be alike."""
    q = {c: np.asarray(Q[c], dtype=np.float64) for c in PARTS}
    first, last, verb, voice = q["first"], q["last"], q["verb"], q["voice"]
    vv, oo, both = verb @ verb.T, voice @ voice.T, first @ G @ last.T
    K = (first @ G @ first.T + last @ G @ last.T + alike * (both + both.T)
         + sw.VERB * vv + sw.VOICE * oo + sw.VERB_IN_VOICE * vv * oo)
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
    f, l = first.T @ C, last.T @ C
    rest = np.stack([np.stack([(sw.VERB * verb[:, w] + sw.VOICE * voice[:, v] + sw.VERB_IN_VOICE * verb[:, w] * voice[:, v]) @ C
                               for v in (0, 1)]) for w in range(n_verbs)])
    return {"mean": mu, "L": L, "first": (W @ (f + alike * l)).astype(np.float32), "last": (W @ (l + alike * f)).astype(np.float32),
            "rest": rest.astype(np.float32)}
