"""Two checks made after the search's sealed run, outside its plan. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_run.py      -> checks_after_run.json

1. Scoring cannot see through a relabelling: one real cross-family pair is searched in new hidden orders and
   its dictionary is scored twice, once with the right unscrambling and once with a wrong one.
2. A high agreement score does not certify a dictionary: the same sender is searched against a made-up
   receiver that shares nothing with it but the design of 8 groups of 12.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import telepathy_lib as lib         # noqa: E402
import telepathy_search as ts       # noqa: E402


def main() -> int:
    z = np.load(HERE.parent / "telepathy_reps.npz")
    x, y = "Llama-3.2-3B", "gemma-2-2b"
    pre = {m: lib.profiles(z[m]) for m in (x, y)}
    rng = np.random.default_rng(99)
    ident = np.arange(lib.NB)
    sa, sb = rng.permutation(lib.NB), rng.permutation(lib.NB)
    DA, DB = pre[x][0][sa][:, sa], pre[y][0][sb][:, sb]
    out = ts.search(DA, DB, [1, 2, 3])
    right = np.empty(lib.NB, dtype=np.int64)
    right[sa] = sb[out["pi"]]
    wrong_order = rng.permutation(lib.NB)
    wrong = np.empty(lib.NB, dtype=np.int64)
    wrong[sa] = wrong_order[out["pi"]]
    R = np.repeat(rng.standard_normal((8, 30)), 12, 0) + 0.5 * rng.standard_normal((96, 30))
    R = R[rng.permutation(96)]
    R = R - R.mean(0)
    R = R / np.linalg.norm(R, axis=1, keepdims=True)
    DR = np.sqrt(np.maximum(0, ((R[:, None] - R[None]) ** 2).sum(-1)))
    o2 = ts.search(DA, DR, [4, 5, 6])
    res = {"pair": [x, y],
           "dictionary_accuracy_right_unscrambling": round(float((right == ident).mean()), 4),
           "dictionary_accuracy_wrong_unscrambling": round(float((wrong == ident).mean()), 4),
           "chance": round(1 / lib.NB, 4),
           "agreement_real_pair": round(out["agreement"], 4),
           "agreement_unrelated_made_up_receiver": round(o2["agreement"], 4)}
    (HERE / "checks_after_run.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
