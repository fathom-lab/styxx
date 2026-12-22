"""Made-up data only: how the blind interpreter of `run_interpreter.py` was chosen. Not a result.

    python papers/mind-instrument/telepathy-v1/made_up_interpreter.py > made_up_interpreter.txt

Run before the plan was sealed, on the made-up worlds the runner's --smoke uses, with the TRUE dictionaries
(no search), first split, 24 sender-interpreter-receiver triples per world. It compares, for an interpreter
that does not hold the candidate words:

  likeness   score the message against its own next-list words and forward the scores (the first idea);
  rebuild    write the word as a mix of the sender's anchors, make the same mix of its own copies of those
             words, forward that point's distances to its next list; at each fixed ridge, and at the ridge
             the interpreter picks by leaving out the sender's anchors one at a time;

against the relay, an interpreter that holds the candidate words. The rebuild read higher on both made-up
worlds, so it is the arm the plan gates; the likeness arm stays in the runner and is reported.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run as v1                    # noqa: E402
import run_interpreter as ri        # noqa: E402
import run_landmarks as rl          # noqa: E402
import telepathy_lib as lib         # noqa: E402


def rebuild_at(w, c, s_in, s_out, table, msg, lam):
    b = ri._own(w, c, s_in)
    G = ri._cos(table)
    z = np.linalg.solve(G + lam * np.eye(len(G)), ri._cos(msg).T).T @ b
    z /= (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (z @ ri._own(w, c, s_in, s_out).T)))


def main() -> int:
    W = ri.worlds(True)
    ri._init(W)
    print("made-up worlds, true dictionaries, first split; mean top-1 over 24 triples. Not a result.\n")
    for arena, minds in (("J", list(v1.MINDS)), ("A", list(rl.A_MINDS))):
        w = W[arena]
        L = [w["anchors"][s] for s in ri.lists_for(arena, 2, 0, w)]
        ident = [np.arange(len(L[0])), np.arange(len(L[1]))]
        truth = np.arange(len(w["probes"]))
        res = {"likeness": [], "relay": [], "rebuild, picked ridge": []}
        for lam in ri.RIDGES:
            res[f"rebuild, ridge {lam}"] = []
        trip = [(x, c, y) for x in minds[:4] for c in minds[:5] for y in minds[:4] if len({x, c, y}) == 3][:24]
        for x, c, y in trip:
            table = rl.profiles_split(w["reps"][x], L[0], L[0][:1])[0]
            msg = ri._msg(w, x, L[0], w["probes"])
            MY = ri._msg(w, y, L[1], w["probes"])
            res["likeness"].append(ri._top1(ri.likeness_route(w, [x, c, y], L, ident)))
            res["relay"].append(float((ri.relay_route(w, [x, c, y], L, ident) == truth).mean()))
            res["rebuild, picked ridge"].append(ri._top1(ri.blind_route(w, [x, c, y], L, ident)))
            for lam in ri.RIDGES:
                out = rebuild_at(w, c, L[0], L[1], table, msg, lam)
                res[f"rebuild, ridge {lam}"].append(ri._top1(lib.decode_scores(out, MY, ident[1])))
        print(f"world {arena}: {len(L[0])} anchors a list, {len(truth)} candidate words, chance {1 / len(truth):.4f}")
        for k, v in res.items():
            print(f"  {k:24s} {np.mean(v):.3f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
