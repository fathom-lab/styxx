"""TELEPATHY v1, the tuned receiver: everything it uses to take a message apart is learned in the handshake.

A handshake leaves the receiver with three things: the sender's anchor table (distances among the sender's
anchors), a dictionary from the sender's anchors to its own, and its own states. The earlier receiver
(`run_blend.py`) used them to rebuild a point in its own space and peeled that point greedily. This one uses
the same three things four times over:

1. **The same lens on both sides.** A rebuilt point is a blurred one: it is what a mix of anchors can say.
   The receiver passes its OWN words through the same blur (its own anchor table in place of the sender's)
   and compares like with like.
2. **Its own error, measured.** Every anchor is left out once and rebuilt from the sender's row for it, and
   once from the receiver's own row. The difference is the crossing's error, one sample an anchor. The
   receiver weighs directions down where that error is large.
3. **The message's form.** A blend is an equal mix, so a set of k words is scored by how close the direction
   of its plain sum is, and the greedy set is improved by exchanging one word at a time until nothing helps.
4. **A count rule from practice.** The receiver makes practice messages for itself out of anchor rows, whose
   answers it knows, and picks the one number that says when another word stops paying. No message is needed
   for it, and no word outside the anchors.

numpy only. No test word, no label and no other model's states are read by `tune` or `count_rule`: they see
the sender's anchor table, the dictionary and the receiver's own arrays.
"""
from __future__ import annotations

import numpy as np

RIDGE = 0.3                 # of both rebuildings (cosines; the diagonal of an anchor table is 1)
TAU = 1.0                   # share of the mean error added to every direction of the error table
KMAX = 8                    # the longest message the receiver considers when it is not told
BETAS = np.linspace(0.0, 1.2, 121)


def norm(X):
    X = np.asarray(X, dtype=np.float64)
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


def _krr(G, X):
    """Weights that rebuild a point from its cosines to the anchors, and every anchor rebuilt without itself."""
    inv = np.linalg.inv(G + RIDGE * np.eye(len(G)))
    C = inv @ X
    return C, X - C / np.diag(inv)[:, None]


def _whiten(E):
    S = E.T @ E / len(E)
    S += TAU * np.trace(S) / len(S) * np.eye(len(S))
    w, Q = np.linalg.eigh(S)
    return (Q / np.sqrt(w)) @ Q.T


def tune(table, own, words, pi):
    """One pair's receiver. `table`: the sender's anchor cosines (n x n); `own`: the receiver's unit anchors
    in its own order; `words`: its unit vocabulary; `pi`: sender's anchor -> receiver's anchor.
    Everything comes back in the receiver's own coordinates, so receivers of several senders can be added."""
    _, _, Vt = np.linalg.svd(own, full_matrices=False)
    V = Vt[:len(own) - 1].T if own.shape[1] >= len(own) else Vt.T
    X, W = (own @ V)[pi], words @ V
    CA, la = _krr(table, X)
    CB, lb = _krr(X @ X.T, X)
    E = la - lb
    L = _whiten(E)
    half = np.arange(len(E)) % 2
    Lh = [_whiten(E[half != h]) for h in (0, 1)]        # practice on one half, errors measured on the other

    def order(Y):
        """Rows by the receiver's own anchors. An anchor the dictionary never reaches keeps a row of zeros."""
        Z = np.zeros_like(Y)
        Z[pi] = Y
        return Z
    return {"read": CA @ L, "atoms": norm((W @ X.T) @ CB @ L),
            "practice": [(order(norm(la @ M)), order(norm(lb @ M))) for M in Lh], "half": order(half[:, None])[:, 0],
            "reached": np.bincount(pi, minlength=len(pi)) > 0}


def exchange(c, G, start):
    """Improve a set of atoms by single exchanges. c: atoms' cosines to the message; G: atoms' own cosines."""
    s = list(start)
    cur = c[s].sum() / np.sqrt(G[np.ix_(s, s)].sum())
    diag = np.diag(G)
    for _ in range(50):
        best, move = cur + 1e-9, None
        for i in range(len(s)):
            r = s[:i] + s[i + 1:]
            v = (c[r].sum() + c) / np.sqrt(np.maximum(G[np.ix_(r, r)].sum() + 2 * G[:, r].sum(1) + diag, 1e-9))
            v[r] = -np.inf
            j = int(v.argmax())
            if v[j] > best:
                best, move = v[j], (i, j)
        if move is None:
            break
        s[move[0]], cur = move[1], best
    return s, float(cur)


def path(z, W, G, kmax):
    """The best set of each size 1..kmax for one message, each grown from the last, and its cosine."""
    c, diag = W @ z, np.diag(G)
    s, sets, cos = [], [], []
    for _ in range(kmax):
        v = (c[s].sum() + c) / np.sqrt(np.maximum(G[np.ix_(s, s)].sum() + 2 * G[:, s].sum(1) + diag, 1e-9))
        v[s] = -np.inf
        s, cur = exchange(c, G, s + [int(v.argmax())])
        sets.append(list(s))
        cos.append(cur)
    return sets, np.array(cos)


def count(cos, beta):
    """How many words: the size where what is left over, on a log scale, stops falling by beta a word."""
    return int(np.argmin(np.log(np.maximum(1.0 - np.asarray(cos) ** 2, 1e-6)) + beta * np.arange(1, len(cos) + 1))) + 1


def count_rule(tuned, rng, n=120, kpractice=6):
    """The count rule of one receiver for one sender, or for several heard together: practice messages made
    of anchor rows (each rebuilt without itself), and the beta that counts most of them right."""
    rows = []
    reached = np.all([t["reached"] for t in tuned], axis=0)
    for h in (0, 1):
        W = norm(sum(t["practice"][h][1] for t in tuned))
        G = W @ W.T
        pool = np.flatnonzero(reached & (tuned[0]["half"] == h))
        for i in range(n // 2):
            k = 1 + i % kpractice
            s = rng.permutation(pool)[:k]
            z = norm(sum(norm(t["practice"][h][0][s].sum(0)) for t in tuned))
            rows.append((k, path(z, W, G, KMAX)[1]))
    acc = np.array([np.mean([count(c, b) == k for k, c in rows]) for b in BETAS])
    return float(BETAS[acc >= acc.max() - 1e-9].mean()), float(acc.max())


def hear(tuned, messages):
    """One point a message from every sender's copy of it: messages[i] are cosines to sender i's anchors."""
    z = norm(sum(norm(M @ t["read"]) for t, M in zip(tuned, messages)))
    W = norm(sum(t["atoms"] for t in tuned))
    return z, W, W @ W.T
