# -*- coding: utf-8 -*-
"""
styxx.matched_meaning: do two models agree on which words are close, once the cheap ways to agree are taken away?

`styxx.meaning_agreement` compares two whole distance tables. Two models can score high there without sharing any
meaning, because words with as many tokens lie together in both. It gave DistilGPT-2 and GPT-2 0.978, and still 0.96
with the words of one model shuffled among words of equal token count. Length, spelling and frequency could do the
same, so this test takes them away too.

`matched_agreement` asks a narrower question. Every word gets a pool: the 50 words nearest to it in length (and in
frequency, when `frequency` is given) that share no three letters in a row with it (a start or an end of two letters
counts as three). Each model picks the five words of the pool that it puts nearest. The score is the share of picks the
two models have in common. Guessing gives picks / pool. Nearest is not equal: in a short list some words of a pool are
much rarer or more common than the word itself.

Simple baselines take the same test. They see only the letters, only how a word starts and ends, or only length and
frequency; one more is model A with its words shuffled inside `groups`. The answer names the best of them. The score
counts only as far as it stands above that one.

How to read a score: after "The word is", DistilGPT-2 and GPT-2 share 0.76 of their picks, two Pythia models 0.57, the
13 pairs from different model families 0.47 to 0.55, and the best baselines 0.13 to 0.16. By default every dimension is
brought to the same spread before that; without it (`standardize=False`) DistilGPT-2 and GPT-2 share 0.48. The numbers
come from papers/ai-human-alignment/en/meaning_diff_control.py.

What it does not show: that the models understand anything, or that they agree for the same reason. Two models trained
on the same text can agree because the text says so. Numpy only, no network, no model is loaded.
"""
import numpy as np

from ._group_shuffle import orders_inside

__all__ = ["matched_agreement"]


def _near(X, standardize=True):
    """cosine between rows, after every dimension is brought to the same spread"""
    X = np.asarray(X, dtype=float)
    if standardize:
        X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-9)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X @ X.T


def _counts(items):
    """one row of counts per word"""
    names = {u: j for j, u in enumerate(sorted({u for row in items for u in row}))}
    X = np.zeros((len(items), len(names)))
    for i, row in enumerate(items):
        for u in row:
            X[i, names[u]] += 1
    return X


def _clash(words):
    """True where two words share three letters in a row, or the two at their start or end. A word clashes with itself"""
    M = _counts([sorted({f" {w} "[i:i + 3] for i in range(len(w))}) for w in words])
    return M @ M.T > 0


def _pools(clash, columns, size, ties):
    """for every word the `size` words nearest in `columns` that do not clash with it; `ties` settles equal distances"""
    C = np.column_stack([c / max(c.std(), 1e-9) for c in columns])
    gap = np.abs(C[:, None] - C[None]).sum(2) + 1e-6 * ties
    gap[clash] = np.inf
    keep = np.flatnonzero(np.isfinite(gap).sum(1) >= size)
    return keep, np.argsort(gap[keep], 1)[:, :size]


def matched_agreement(embeddings_a, embeddings_b, words, frequency=None, groups=None, pool=50, picks=5,
                      standardize=True, rounds=100, seed=0):
    """Share of nearest-word picks that two models have in common, inside matched pools, beside simple baselines.

    embeddings_a, embeddings_b   one row per word, same words, same order
    words                        compared without capitals and without spaces around them
    frequency                    optional, one log frequency per word; without it the pools match length only
    groups                       optional, one label per word (its token count, say): the shuffle stays inside groups;
                                 fewer than four words per group on average are refused, because too many would stay
    rounds                       for the 95% interval: so many times a random tenth of the words is left out, as targets
                                 and as candidates. Drawing only the targets again would give too narrow an interval,
                                 because every word sits in many pools. This one is cautious: on made-up data it came
                                 out wider than needed. It is None when too few words are left. Most of the time goes
                                 into these rounds, and it grows with the square of the number of words
    """
    words = [str(w).strip().lower() for w in words]
    n = len(words)
    A, B = np.asarray(embeddings_a, dtype=float), np.asarray(embeddings_b, dtype=float)
    for name, X in (("embeddings_a", A), ("embeddings_b", B)):
        if X.ndim != 2 or len(X) != n:
            raise ValueError(f"{name} must have one row for each of the {n} words")
        if not np.isfinite(X).all():
            raise ValueError(f"{name} holds a value that is not a finite number")
    if "" in words:
        raise ValueError("a word is empty")
    twice = sorted({w for w in words if words.count(w) > 1}) if len(set(words)) != n else []
    if twice:
        raise ValueError(f"listed twice (capitals do not count): {', '.join(twice[:5])}")
    if not 0 < picks < pool:
        raise ValueError("picks must be at least 1 and smaller than pool")
    columns = [np.array([float(len(w)) for w in words])]
    if frequency is not None:
        columns.append(np.asarray(frequency, dtype=float))
        if columns[1].shape != (n,) or not np.isfinite(columns[1]).all():
            raise ValueError("frequency must be one finite number per word")
    order = orders_inside([0] * n if groups is None else groups, n, 1, seed)[0]

    rng = np.random.default_rng(seed)
    clash, ties = _clash(words), rng.random((n, n))                # drawn once: new ones in every round would count as
    keep, pools = _pools(clash, columns, pool, ties)               # uncertainty about the words
    if len(keep) < 30:
        raise ValueError(f"only {len(keep)} of {n} words have a pool of {pool}: use more words or a smaller pool")

    def choose(S, keep=keep, pools=pools):
        s = np.take_along_axis(S[keep], pools, 1)
        s = s + 1e-9 * rng.random(s.shape)                      # equal scores are settled at random, not by place
        P = np.zeros(s.shape, dtype=bool)
        np.put_along_axis(P, np.argpartition(-s, picks - 1, 1)[:, :picks], True, 1)
        return P

    share = lambda P, Q: (P & Q).sum(1) / picks
    SA, SB = _near(A, standardize), _near(B, standardize)
    a, b = choose(SA), choose(SB)
    per_word = share(a, b)

    ends = [[w[0] + "_", "_" + w[-1]] for w in words]
    C = np.column_stack([c / max(c.std(), 1e-9) for c in columns])
    simple = {"the letters": choose(_near(_counts([list(w) for w in words]), False)),
              "pairs of letters": choose(_near(_counts([[w[i:i + 2] for i in range(len(w) - 1)] for w in words]), False)),
              "starts and ends": choose(_near(_counts(ends), False)),
              "length" + (" and frequency" if frequency is not None else ""):
                  choose(-np.abs(C[:, None] - C[None]).sum(2))}
    baselines = {k: max(float(share(p, a).mean()), float(share(p, b).mean())) for k, p in simple.items()}
    baselines["model A, words shuffled"] = float(share(choose(SA[np.ix_(order, order)]), b).mean())
    best = max(baselines, key=baselines.get)

    out, again = max(1, n // 10), []
    for _ in range(rounds):
        i = np.sort(rng.permutation(n)[out:])
        g = np.ix_(i, i)
        k, p = _pools(clash[g], [c[i] for c in columns], pool, ties[g])
        if len(k):
            again.append(share(choose(SA[g], k, p), choose(SB[g], k, p)).mean())
    value = float(per_word.mean())
    half = 1.96 * float(np.sqrt((n - out) / out * np.var(again))) if len(again) > 1 else None
    return {"agreement": round(value, 4),
            "interval95": None if half is None else [round(value - half, 4), round(value + half, 4)],
            "chance": round(picks / pool, 4),
            "baselines": {k: round(v, 4) for k, v in baselines.items()},
            "best_baseline": best,
            "above_best_baseline": round(value - baselines[best], 4),
            "words_used": len(keep)}
