"""Checks run after the sealed first-contact run. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_signals.py      -> checks_after_signals.json

1. The game played again with other random numbers by a player written a second time, plainly and in double precision,
   one game a sender on the fresh models, with another listener reading cold. The sealed run played each pair once.
2. A listener's own number: does the agreement it can see tell a cold reading that worked from one that did not, and from
   a sender whose states belong to other words?
3. A cold reading when the listener is given the wrong 96 words.
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_signals as rg            # noqa: E402
import telepathy_signals as sg      # noqa: E402

SEED = 771
_G = {}


def space(X, game):
    """48 numbers a word, from the covariance of the played words."""
    X = X - X[game].mean(0)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    X = X - X[game].mean(0)
    w, V = np.linalg.eigh(X[game].T @ X[game])
    Z = X @ V[:, np.argsort(-w)[:48]]
    return Z / Z[game].std(0).mean()


def play(A, B, game, r, rounds=1500, K=64, V=16, n=256, lineup=32, rate=0.02):
    """Sender: a table d x K x V. Receiver: a vector for every symbol at every place."""
    S, H = 0.05 * r.standard_normal((48, K, V)), 0.05 * r.standard_normal((K, V, 48))
    mom = [np.zeros_like(S), np.zeros_like(S), np.zeros_like(H), np.zeros_like(H)]
    usual = 1 / lineup
    place = np.arange(K)
    for t in range(1, rounds + 1):
        words = r.choice(game, size=(n, lineup))
        meant = words[:, 0]
        logit = np.einsum("nd,dkv->nkv", A[meant], S)
        drawn = (logit + r.gumbel(size=logit.shape)).argmax(2)              # a draw from the sender's odds
        heard = np.stack([H[place, s].sum(0) for s in drawn])
        score = np.einsum("nd,nld->nl", heard, B[words])
        score[:, 1:][words[:, 1:] == meant[:, None]] = -np.inf
        pick = (score + r.gumbel(size=score.shape)).argmax(1)
        won = (pick == 0) - usual
        usual += 0.05 * ((pick == 0).mean() - usual)
        q = np.exp(score - score.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        push = (B[words[np.arange(n), pick]] - np.einsum("nl,nld->nd", q, B[words])) * won[:, None] / n
        gH = np.zeros_like(H)
        for k in range(K):
            np.add.at(gH[k], drawn[:, k], push)
        p = np.exp(logit - logit.max(2, keepdims=True))
        p /= p.sum(2, keepdims=True)
        up = (np.eye(V)[drawn] - p) * won[:, None, None] / n
        lp = np.log(p + 1e-12)
        up -= 0.01 * p * (lp - (p * lp).sum(2, keepdims=True)) / n
        gS = np.einsum("nd,nkv->dkv", A[meant], up)
        for P, g, i in ((S, gS, 0), (H, gH, 2)):
            mom[i] = 0.9 * mom[i] + 0.1 * g
            mom[i + 1] = 0.999 * mom[i + 1] + 0.001 * g ** 2
            P += rate * mom[i] / (1 - 0.9 ** t) / (np.sqrt(mom[i + 1] / (1 - 0.999 ** t)) + 1e-8)
    return S, H


def again(arg):
    a, b, c, idx = arg
    X, (game, new) = _G["X"], _G["split"]
    r = np.random.default_rng([SEED, idx])
    A, B, C = (space(X[m], game) for m in (a, b, c))
    S, H = play(A, B, game, r)
    s = np.einsum("nd,dkv->nkv", A, S).argmax(2)
    heard = np.stack([H[np.arange(64), x].sum(0) for x in s[new]])
    cw = new[:96]
    pi, q = sg.cold(C[cw], s[cw], [SEED, idx])
    other = new[96:]                                                        # strings about one set, words of the other
    _, wrong = sg.cold(C[other], s[cw], [SEED, idx, 1])
    return {"a": a, "b": b, "c": c, "new": float(((heard @ B[new].T).argmax(1) == np.arange(len(new))).mean()),
            "cold": float((pi == np.arange(96)).mean()), "agreement": q, "agreement_with_the_wrong_words": wrong}


def main() -> int:
    rec = json.loads((HERE / "receipt_signals.json").read_text(encoding="utf-8"))["result"]
    names, group, X, _, _ = rg.load()
    fresh = [m for m in names if group[m] == "fresh"]
    _G.update({"X": X, "split": rg.split()})
    n = len(fresh)
    jobs = [(fresh[i], fresh[(i + 2) % n], fresh[(i + 5) % n], i) for i in range(n)]
    with Pool(4) as pool:
        rows = pool.map(again, jobs, chunksize=1)
    true = [r for r in rec["rows"] if not r["scrambled"]]
    worked = [r["cold_agreement"] for r in true if r["cold"] >= 0.5]
    failed = [r["cold_agreement"] for r in true if r["cold"] < 0.5]
    out = {"games_again": {k: round(float(np.mean([r[k] for r in rows])), 4) for k in
                           ("new", "cold", "agreement", "agreement_with_the_wrong_words")},
           "games_again_min": {k: round(min(r[k] for r in rows), 4) for k in ("new", "cold")},
           "sealed": {k: rec["fresh"][k] for k in ("new", "cold")},
           "agreement_a_listener_sees": {
               "cold_reading_at_least_half_right": [len(worked), round(min(worked), 4), round(max(worked), 4)],
               "under_half": [len(failed), *([round(min(failed), 4), round(max(failed), 4)] if failed else [])],
               "scrambled_sender": sorted(r["cold_agreement"] for r in rec["rows"] if r["scrambled"])},
           "rows": rows}
    (HERE / "checks_after_signals.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
