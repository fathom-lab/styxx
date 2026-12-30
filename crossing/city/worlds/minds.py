"""minds.py: two real models' own tables, made small enough for a page.   python3 worlds/minds.py OUT [LAB] [EXTRA]

From the lab's whole-vocabulary study (papers/mind-instrument/telepathy-v1, on main): for each of 5,463 words, how far a model's
state for it is from its states for 288 shared words. Nothing is read from a model here. A distance is kept as one of 64
steps, and as one of 4,096 among the shared words themselves. EXTRA is what read_words.py wrote, the same tables for more of the city's words.
The page's own table is made with
line_words.npz as EXTRA: 694 words of the city's, read by the lab's laptop on December 30, 2026.
The page works out the rest."""
import json, sys
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parents[3] / "papers/mind-instrument/telepathy-v1"
if len(sys.argv) > 2 and sys.argv[2] != "-": LAB = Path(sys.argv[2])
sys.path.insert(0, str(LAB))
import extract_vocab as xv, vocab_set as vs  # noqa: E402
ABC = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"))
W, A, O = vs.words(), np.asarray(vs.anchors()), np.asarray(vs.others())
per = np.random.default_rng(3).permutation(len(A))      # the order in which they come to share words
more = np.load(sys.argv[3]) if len(sys.argv) > 3 else None; have = {w.lower() for w in W}; new = [] if more is None else [i for i, w in enumerate(more["words"]) if w not in have]
out = {"words": [W[i].lower() for i in A[per]] + [W[i].lower() for i in O] + [str(more["words"][i]) for i in new], "shared": len(A), "minds": []}
for name, short in (("Mamba", "mamba-1.4b"), ("Gemma", "gemma-3-1b")):
    with np.load(LAB / f"vocab_{short}.npz") as z: n = xv.unpack(z["near"]).astype(float)[:, per]
    far = n[O] if more is None else np.vstack([n[O], xv.unpack(more[short.replace("-", "_").replace(".", "_")])[new][:, per]])
    lo, hi = float(n[n > 0.02].min()), float(n.max())
    f = lambda x, N: np.rint((x - lo) / (hi - lo) * N).clip(0, N).astype(int)
    t = f(n[A[per]], 4095)
    out["minds"].append({"name": name, "model": short, "lo": round(lo, 5), "hi": round(hi, 5), "among": "".join(np.stack([ABC[t >> 6], ABC[t & 63]], 2).ravel()), "to": "".join(ABC[f(far, 63)].ravel())})
s = json.dumps(out, separators=(",", ":")); Path(sys.argv[1]).write_text(s); print(len(s), "letters")
