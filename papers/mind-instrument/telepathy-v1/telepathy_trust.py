"""Telepathy v1, trust: a receiver that says what it has understood, and can be believed.

`telepathy_once.py` works out what a stranger's sentences say, and says that it has understood when two halves of the anchors
name the last nouns alike. In its sealed run one receiver said so and had who and whom backwards, and many said so with hardly
any first noun right. Nothing in that sign speaks of either. Here every part has to speak for itself.

1. **Which heap is the active one** (`lean`). Three things are asked of the sender's sentences: whether the verb weighs more in
   one heap than in the other, whether one heap lies nearer to the words, and what the receiver's own way of reading says. On
   the older models an active sentence carries its verb more strongly than a passive one, in every model. How sure each of the
   three is counts, as a t statistic over the sentences, and a list that does not lean far enough is not claimed.
2. **Whether the first nouns are there** (`alone`). Two readings go through all the steps with one half of the anchors each, and
   never see each other. Where there is nothing to hold on to they settle on different nouns.
3. **Which sentences to vouch for**: those that both of them and the main reading take to say the same.
4. **Which new messages to vouch for** (`read_sure`): those where several strangers together leave no other pair of nouns near,
   and at least one of them says the same alone.
"""
from __future__ import annotations

import numpy as np

import telepathy_once as to
import telepathy_strangers as st

PARTS = st.PARTS
CLIP = 4.0                                              # no one of the three signs counts for more than this
VERB_IN = 150                                           # directions in which the verb's weight is looked at
NOUNS = ("last", "first", "verb")                       # what two readings are asked to have alike


def _t(z, w):
    """How much larger `z` is where the odds `w[:, 0]` are high than where `w[:, 1]` are, in units of its standard error."""
    mean, var = [], []
    for u in w.T:
        m = u @ z / u.sum()
        mean.append(m)
        var.append(u @ (z - m) ** 2 / u.sum() * (u ** 2).sum() / u.sum() ** 2)
    return float((mean[0] - mean[1]) / np.sqrt(sum(var)))


def strength(A, Q, H, seed):
    """How strongly every sentence carries its verb: how far it lies along the verb's part, by a fit that did not use it."""
    n = len(A)
    X, fold, out = A[:, :min(VERB_IN, int(0.4 * n))], np.random.default_rng(seed).permutation(n) % 4, np.zeros(n)
    for g in range(4):
        h = fold == g
        m = to.fit(X[~h], {c: Q[c][~h] for c in PARTS}, H)
        p = Q["verb"][h] @ m["parts"]["verb"] - m["parts"]["verb"].mean(0)
        rest = st.rest_of(m, X[h], {c: Q[c][h] for c in PARTS}, None)
        out[h] = (p * (rest + p)).sum(1) / (p * p).sum(1).mean()
    return out


def lean(sender, receiver, G, tell, n_verbs, Q, seed):
    """How surely the first voice of `Q` is the active one: `sum` is above nought if it is, and below if it is the other."""
    (A, Pa, far_a), (B, Pb, far_b) = sender, receiver
    H, mine = st.kernels(G, n_verbs), st.known(tell, len(G), n_verbs)
    Q = {c: np.asarray(Q[c], dtype=np.float64) for c in PARTS}
    s = to._own_way(Pa, Pb, mine, H)("voice", {**Q, "voice": np.full((len(A), 2), 0.5)})
    verb, near, itself, own = (float(np.clip(x, -CLIP, CLIP)) for x in (
        _t(strength(A, Q, H, seed), Q["voice"]), _t(-far_a.mean(1), Q["voice"]),
        _t(-far_b.mean(1), mine["voice"]), _t(s[:, 0] - s[:, 1], Q["voice"])))
    return {"verb": verb, "near": near * itself / CLIP, "own_way": own, "sum": verb + near * itself / CLIP + own}


def turned(Q, about):
    """`Q` with the voices the way it leans."""
    return Q if about["sum"] > 0 else {**Q, "voice": Q["voice"][:, ::-1]}


def alone(sender, receiver, G, tell, n_verbs, seed):
    """One reading through all the steps, from the anchors it is given and from nothing else."""
    given = (sender, receiver, G, tell, n_verbs)
    Q = to.settle(*given, [*seed, 0], [to.begin(*given, [*seed, 1])])
    for s in range(len(to.STAGES)):
        Q = to.go_on(*given, [*seed, 2 + s], Q, s)
    return Q


def same(*readings):
    """Which sentences the readings take to say the same, part by part, whatever they make of the voice."""
    lab = [np.column_stack([Q[c].argmax(1) for c in NOUNS]) for Q in readings]
    return np.all([x == lab[0] for x in lab[1:]], axis=0)


def read_sure(models, places, orders, few=60, many=300):
    """`telepathy_swap.read`, and for each message how far the best reading lies from the next best one."""
    N = first = last = both = 0.0
    n_verbs = models[0]["rest"].shape[0]
    for m, z, o in zip(models, places, orders):
        F, B, rest = m["first"][o], m["last"][o], m["rest"].reshape(2 * n_verbs, -1)
        z = ((z - m["mean"]) @ m["L"]).astype(np.float32)
        N = N + 2.0 * F @ B.T
        first = first + 2.0 * (z @ F.T)[:, None] - 2.0 * (rest @ F.T)[None] - (F ** 2).sum(1)
        last = last + 2.0 * (z @ B.T)[:, None] - 2.0 * (rest @ B.T)[None] - (B ** 2).sum(1)
        both = both + (z ** 2).sum(1)[:, None] - 2.0 * z @ rest.T + (rest ** 2).sum(1)[None]
    np.fill_diagonal(N, np.inf)

    def pairs(s, h, k):
        p, q = (np.argpartition(-x[s, h], k - 1)[:k] for x in (first, last))
        return p, q, first[s, h][p][:, None] + last[s, h][q][None] - N[np.ix_(p, q)] - both[s, h]
    out, clear = np.zeros((len(places[0]), 4), dtype=int), np.zeros(len(places[0]))
    for s in range(len(out)):
        by = np.array([pairs(s, h, few)[2].max() for h in range(2 * n_verbs)])
        h = int(by.argmax())
        p, q, T = pairs(s, h, min(many, len(N)))
        i, j = np.unravel_index(T.argmax(), T.shape)
        clear[s] = T[i, j] - max(np.partition(T.ravel(), -2)[-2], np.delete(by, h).max())
        w, v = divmod(h, 2)
        out[s] = (p[i], q[j], w, v) if v == 0 else (q[j], p[i], w, v)
    return out, clear
