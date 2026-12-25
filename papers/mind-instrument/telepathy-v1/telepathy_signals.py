"""TELEPATHY v1, signals of their own: two models that share no code work one out, told only right or wrong.

**The game.** Both players see the same line-up of 32 words. The sender knows which one is meant and sends a string of
symbols. The receiver picks a word. Both are told whether it was right, and nothing else. Nobody designs the code, gives
a dictionary, or shows either player anything of the other's. Each player is a small linear layer that reads one model's
states for words; the model itself is not touched. Both layers start at random and learn by REINFORCE: whatever was just
done becomes likelier when the answer was right.

**What is measured afterwards**, with both layers frozen: words that never came up in the game.

**The third model** takes no part. `taught` reads the code after being shown some words with their strings. `cold` is
shown strings alone. It is told which 96 words they are about, in no order, and nothing else: it lines up how alike the
strings are to each other with how alike its own states of the words are to each other (the forward test's search), and
of several tries keeps the one whose two tables agree best, which it can see for itself.

numpy only.
"""
from __future__ import annotations

import numpy as np

import run_forward as rf
import telepathy_phrase as tp

DIM = 48                        # directions of a model's word space a player reads
LINEUP, BATCH, ROUNDS, RATE, SPREAD = 32, 256, 1500, 0.02, 0.01
TRIES = 6
TEACH_RIDGE = 0.3


def features(X, play):
    """A model's words for its player: unit states, centred and turned by what the PLAYED words show, 48 numbers."""
    X = np.asarray(X, dtype=np.float64)
    X = X - X[play].mean(0)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    X = X - X[play].mean(0)
    Z = X @ np.linalg.svd(X[play], full_matrices=False)[2][:DIM].T
    return (Z / Z[play].std(0).mean()).astype(np.float32)


def _soft(L):
    E = np.exp(L - L.max(-1, keepdims=True))
    return E / E.sum(-1, keepdims=True)


class _Adam:
    def __init__(self, p):
        self.p, self.m, self.v, self.t = p, np.zeros_like(p), np.zeros_like(p), 0

    def up(self, g):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        self.p += RATE * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)


def play(A, B, words, n_symbols, alphabet, seed, rounds=ROUNDS):
    """Play the game on `words` (rows of the two players' features). Returns the two layers and the share right in the
    first and the last tenth of the game."""
    r = np.random.default_rng(seed)
    d, K, V, I = A.shape[1], n_symbols, alphabet, np.arange(BATCH)
    S = (0.05 * r.standard_normal((d, K * V))).astype(np.float32)
    H = (0.05 * r.standard_normal((K, V, d))).astype(np.float32)
    up_s, up_h, base, log = _Adam(S), _Adam(H), 1.0 / LINEUP, []
    pos = np.broadcast_to(np.arange(K), (BATCH, K))
    for _ in range(rounds):
        c = words[r.integers(len(words), size=(BATCH, LINEUP))]         # the word meant stands first; nobody is told
        same = c[:, 1:] == c[:, :1]
        x = A[c[:, 0]]
        p = _soft((x @ S).reshape(BATCH, K, V))
        s = np.minimum((p.cumsum(-1) < r.random((BATCH, K, 1), dtype=np.float32)).sum(-1), V - 1)
        Y = B[c]
        L = np.einsum("bd,bcd->bc", H[pos, s].sum(1), Y)
        L[:, 1:][same] = -1e9
        q = _soft(L)
        g = np.minimum((q.cumsum(-1) < r.random((BATCH, 1), dtype=np.float32)).sum(-1), LINEUP - 1)
        right = (g == 0).astype(np.float32)
        log.append(float(right.mean()))
        gain = ((right - base) / BATCH).astype(np.float32)
        base = 0.95 * base + 0.05 * log[-1]
        G = np.zeros_like(H)
        np.add.at(G, (pos, s), ((Y[I, g] - np.einsum("bc,bcd->bd", q, Y)) * gain[:, None])[:, None])
        up_h.up(G)
        lp = np.log(p + 1e-9)
        T = -p * gain[:, None, None] - SPREAD * p * (lp - (p * lp).sum(-1, keepdims=True)) / BATCH
        T[I[:, None], pos, s] += gain[:, None]
        up_s.up(x.T @ T.reshape(BATCH, K * V))
    n = max(1, rounds // 10)
    return S, H, float(np.mean(log[:n])), float(np.mean(log[-n:]))


def say(S, A, n_symbols):
    """The string for every row of A: the likeliest symbol at each place."""
    return (A @ S).reshape(len(A), n_symbols, -1).argmax(-1)


def name(H, strings, B):
    """For each string the best of the words in B, as the receiver scores them."""
    return (H[np.arange(strings.shape[1])[None], strings].sum(1) @ B.T).argmax(1)


def disturb(strings, alphabet, share, rng):
    """Each symbol is replaced, with chance `share`, by one drawn at random."""
    return np.where(rng.random(strings.shape) < share, rng.integers(alphabet, size=strings.shape), strings)


def _hot(strings, alphabet):
    return np.eye(alphabet)[strings].reshape(len(strings), -1)


def taught(C_shown, shown, C_words, strings, alphabet):
    """A third model reads `strings` after seeing `shown`, the strings of the words in rows C_shown."""
    C_shown, C_words = (np.asarray(x, dtype=np.float64) for x in (C_shown, C_words))
    o = _hot(shown, alphabet)
    G, m = C_shown @ C_shown.T, o.mean(0)
    P = m + C_words @ C_shown.T @ np.linalg.solve(G + TEACH_RIDGE * np.trace(G) / len(G) * np.eye(len(G)), o - m)
    return (_hot(strings, alphabet) @ P.T - 0.5 * (P ** 2).sum(1)[None]).argmax(1)


def cold(C, strings, seed, tries=TRIES):
    """A third model lines up 96 strings with 96 words. Returns the word it gives each string, and how well the two
    tables agree under that answer."""
    n = len(strings)
    r = np.random.default_rng(seed)
    H = np.sqrt((strings[:, None] != strings[None]).mean(-1)) + 1e-6 * r.random((n, n))
    H = (H + H.T) / 2
    np.fill_diagonal(H, 0.0)
    X = np.asarray(C, dtype=np.float64)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    D = tp.distances(X, X)
    np.fill_diagonal(D, 0.0)
    iu, best = np.triu_indices(n, 1), None
    for i in range(tries):
        pi = rf._hidden(H, D, [*seed, i], i % 2 == 0)
        q = float(np.corrcoef(H[iu], D[np.ix_(pi, pi)][iu])[0, 1])
        if best is None or q > best[1]:
            best = (pi, q)
    return best
