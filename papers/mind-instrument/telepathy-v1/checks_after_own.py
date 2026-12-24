"""After the two-word study's sealed run: does the first word really come out of the state a model formed?

    python papers/mind-instrument/telepathy-v1/checks_after_own.py     -> checks_after_own.json

Not sealed and not gated. Written and run after `receipt_own.json` existed, so nothing here can move a pass
line. numpy only, from the committed arrays and the committed receipt. Every reading is on the six set-aside
models and the sealed 288 test pairs, with the reading the sealed run kept (the state after both words, and a
map fitted on the sender's own anchor pairs).

  recount         the map fitted again by another route (singular values, its strength picked on other folds
                  of words), the point rebuilt by an explicit solve and peeled by explicit projection. No
                  function of `run_own` or `run_blend` is used.
  shuffled_map    the same, with the map fitted on anchor pairs whose word means were shuffled among the
                  pairs. If the reading put words there that the state does not hold, they would come back.
  scrambled       the same messages read through a random dictionary.
  one_word_maps   a map fitted to say only the first word, and one to say only the second, each read by its
                  nearest word: how much of each word the state gives up when nothing else is asked of it.
  by_word         the first words of a hand-written kind and the drawn ones, apart.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import own_pairs as op              # noqa: E402
import run_forward as rf            # noqa: E402
import run_interpreter as ri        # noqa: E402
import run_nolist as nl             # noqa: E402

SEED = 20270110
FOLDS = 6
STRENGTHS = (1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)


def r(x, nd=4):
    return round(float(x), nd)


def rows_unit(X):
    return X / np.sqrt((X ** 2).sum(1))[:, None]


class Map:
    """States to points: a ridge map written with singular values. The strength is relative to the mean
    squared singular value and is picked by leaving anchor words out, on this file's own folds."""

    def __init__(self, S, T, pairs, rng):
        w = np.unique(pairs)
        lab = np.empty(w.max() + 1, dtype=int)
        lab[rng.permutation(w)] = np.arange(len(w)) % FOLDS
        f = lab[pairs]
        got = np.zeros(len(STRENGTHS))
        for g in range(FOLDS):
            out = (f == g).any(1)
            for j, P in enumerate(self._fit(S[~out], T[~out], STRENGTHS, S[out])):
                got[j] += (rows_unit(P) * rows_unit(T[out])).sum()
        self.strength = STRENGTHS[int(got.argmax())]
        self.S, self.T = S, T

    @staticmethod
    def _fit(S, T, strengths, Q):
        ms, mt = S.mean(0), T.mean(0)
        u, s, vt = np.linalg.svd(S - ms, full_matrices=False)
        right, q = u.T @ (T - mt), (Q - ms) @ vt.T
        return [(q * (s / (s ** 2 + k * (s ** 2).mean()))) @ right + mt for k in strengths]

    def __call__(self, Q):
        return rows_unit(self._fit(self.S, self.T, [self.strength], Q)[0])


def main() -> int:
    receipt = json.loads((HERE / "receipt_own.json").read_text(encoding="utf-8"))
    res = receipt["result"]
    held = res["held_out_models"]
    assert res["chosen_on_practice_models"] == "after/fitted"
    names, R, anchors, words, kinds, dict_of, _ = nl.fresh_world(False)
    z = np.load(HERE / "pairs_own_after.npz")
    cal, test = op.pairs()
    at = {int(i): n for n, i in enumerate(words)}
    sets = np.array([[at[int(x)], at[int(y)]] for x, y in test])
    rng = np.random.default_rng(SEED)
    fr, pts, strengths = {}, {}, {}
    for m in held:
        X = np.asarray(R[m], dtype=np.float64)
        U = rows_unit(X - X[anchors].mean(0))
        own = z[f"{m}|q"].astype(np.float64) * z[f"{m}|step"].astype(np.float64) + z[f"{m}|lo"].astype(np.float64)
        C, Q = own[:len(cal)], own[len(cal):]
        T = (U[cal[:, 0]] + U[cal[:, 1]]) / 2.0
        real = Map(C, T, cal, rng)
        strengths[m] = real.strength
        fr[m] = U[anchors], U[words]
        pts[m] = {"both": real(Q), "shuffled": Map(C, T[rng.permutation(len(T))], cal, rng)(Q),
                  "first_only": Map(C, U[cal[:, 0]], cal, rng)(Q), "second_only": Map(C, U[cal[:, 1]], cal, rng)(Q)}

    def peel_two(P, W):
        out = []
        for p in P:
            i = int((W @ p).argmax())
            sc = W @ (p - (W[i] @ p) * W[i])
            sc[i] = -np.inf
            out.append((i, int(sc.argmax())))
        return np.array(out)

    def cross(Z, a, b, perm):
        Aa, (Ab, _) = fr[a][0], fr[b]
        G, mine = Aa @ Aa.T, Ab[perm]
        lam = ri.pick_ridge(G, mine)                 # the receiver's one setting, picked as the runner does
        return rows_unit(np.linalg.solve(G + lam * np.eye(len(G)), Aa @ Z.T).T @ mine)

    def read(picks):
        f, s = (picks == sets[:, :1]).any(1), (picks == sets[:, 1:]).any(1)
        return f, s, f & s

    kd = kinds[sets[:, 0]]
    tally = {k: [] for k in ("both", "shuffled", "scrambled")}
    one, firsts = {"first_only": [], "second_only": []}, []
    pairs = [(a, b) for a in held for b in held if rf.FAMILY[a] != rf.FAMILY[b]]
    for a, b in pairs:
        pi, W = dict_of(0, a, b), fr[b][1]
        for key in ("both", "shuffled"):
            hit = read(peel_two(cross(pts[a][key], a, b, pi), W))
            tally[key].append([h.mean() for h in hit])
            if key == "both":
                firsts.append(hit[0])
        tally["scrambled"].append([h.mean() for h in read(peel_two(cross(pts[a]["both"], a, b, rng.permutation(288)), W))])
        for col, key in enumerate(one):
            one[key].append(((cross(pts[a][key], a, b, pi) @ W.T).argmax(1) == sets[:, col]).mean())
    home = {k: np.mean([[h.mean() for h in read(peel_two(pts[m][k], fr[m][1]))] for m in held], axis=0)
            for k in ("both", "shuffled")}
    home_one = {k: np.mean([((pts[m][k] @ fr[m][1].T).argmax(1) == sets[:, c]).mean() for m in held])
                for c, k in enumerate(one)}

    def three(v):
        return {"first": r(v[0]), "second": r(v[1]), "whole": r(v[2])}
    mean = {k: np.mean(v, axis=0) for k, v in tally.items()}
    F, S = np.array(firsts), res["held_out"]
    out = {"note": "run after the sealed receipt existed; nothing here is a pass line", "seed": SEED,
           "pairs": len(pairs), "phrases": len(sets), "map_strengths": strengths,
           "recount": {"across": three(mean["both"]), "lowest_pair_first": r(np.array(tally["both"])[:, 0].min()),
                       "at_home": three(home["both"]),
                       "receipt_across": {k: S[k] for k in ("first", "second", "whole")},
                       "receipt_at_home": {k: res["same_model"][k] for k in ("first", "second", "whole")}},
           "shuffled_map": {"across": three(mean["shuffled"]), "at_home": three(home["shuffled"]), "chance": r(2 / 288)},
           "scrambled": {"through_a_random_dictionary": three(mean["scrambled"]), "chance": r(2 / 288)},
           "one_word_maps": {"chance": r(1 / 288), "first_word_named_at_home": r(home_one["first_only"]),
                             "second_word_named_at_home": r(home_one["second_only"]),
                             "first_word_named_across": r(np.mean(one["first_only"])),
                             "second_word_named_across": r(np.mean(one["second_only"]))},
           "by_word": {"first_word_of_a_hand_written_kind": r(F[:, kd >= 0].mean()), "n_kind": int((kd >= 0).sum()),
                       "first_word_drawn": r(F[:, kd < 0].mean()), "n_drawn": int((kd < 0).sum())}}
    (HERE / "checks_after_own.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
