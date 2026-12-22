"""After the forward test's sealed run: is the drawn-word reading (every dictionary fully right) real?

    python papers/mind-instrument/telepathy-v1/checks_after_forward.py     -> checks_after_forward.json

Not sealed and not gated. The sealed run read every one of the 200 drawn-word dictionaries as fully right,
which is clean enough to be a bug. This redoes six drawn-word handshakes outside the runner: fresh hidden
orders and seeds of this file's own, the search called directly, and for each pair the reading through a
random dictionary beside it. If the hidden orders were not doing their work in the runner, these would
differ from it. numpy only, from the committed `reps_fresh.npz`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import fresh_words as fw            # noqa: E402
import run_landmarks as rl          # noqa: E402
import telepathy_landmarks as lm    # noqa: E402
import telepathy_lib as lib         # noqa: E402

SEED = 20261228
PAIRS = [("gpt2", "mamba-790m"), ("mamba-790m", "Qwen2.5-3B"), ("TinyLlama-1.1B", "pythia-410m"),
         ("Phi-3.5-mini", "Qwen2.5-0.5B"), ("granite-3.1-2b", "gemma-2-2b"), ("OLMo-2-1B", "SmolLM2-1.7B")]
NEIGHBOURS_OF = ("colleague", "diagnosed", "drought", "tough", "concert")


def main() -> int:
    z = np.load(HERE / "reps_fresh.npz")
    words = fw.word_sets()["R"]
    rng = np.random.default_rng(SEED)
    rows = []
    for i, (a, b) in enumerate(PAIRS):
        DA, MA = lib.profiles(z[f"R|{a}"].astype(np.float64))
        DB, MB = lib.profiles(z[f"R|{b}"].astype(np.float64))
        ha, hb = rng.permutation(lib.NB), rng.permutation(lib.NB)
        out = lm.search(DA[ha][:, ha], DB[hb][:, hb], [SEED, i])
        pi = np.empty(lib.NB, dtype=np.int64)
        pi[ha] = hb[out["pi"]]
        rows.append({"sender": a, "receiver": b,
                     "dictionary_right": round(float((pi == np.arange(lib.NB)).mean()), 4),
                     "top1": round(rl.top_k(lib.decode_scores(MA, MB, pi))["top1"], 4),
                     "top1_true_dictionary": round(rl.top_k(lib.decode_scores(MA, MB, np.arange(lib.NB)))["top1"], 4),
                     "top1_random_dictionary": round(float(np.mean(
                         [rl.top_k(lib.decode_scores(MA, MB, rng.permutation(lib.NB)))["top1"] for _ in range(20)])), 4)})
    # what sits next to what, in three models of different makers: is the shared shape about meaning?
    near = {}
    for m in ("mamba-790m", "gpt2", "Qwen2.5-3B"):
        X = z[f"R|{m}"].astype(np.float64)
        X = X - X.mean(0)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        C = X @ X.T
        np.fill_diagonal(C, -9.0)
        near[m] = {w: [words[j] for j in np.argsort(-C[words.index(w)])[:3]] for w in NEIGHBOURS_OF}
    out = {"what": "six drawn-word handshakes redone outside the sealed runner, with other hidden orders and seeds",
           "arrays_sha256": rl._sha(HERE / "reps_fresh.npz"), "seed": SEED, "rows": rows,
           "all_dictionaries_fully_right": int(all(r["dictionary_right"] == 1.0 for r in rows)),
           "nearest_three_drawn_words": near}
    (HERE / "checks_after_forward.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
