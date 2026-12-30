"""read_words.py: the two models read on the words the line has and the lab's list hasn't.

    python crossing/city/worlds/read_words.py --check           opens both models, writes nothing
    python crossing/city/worlds/read_words.py --out FILE.npz    reads them, under a minute or two on a GPU

Mamba 1.4b and Gemma 3 1b, the same revisions, templates, layer and code as the lab's whole-vocabulary study
(papers/mind-instrument/telepathy-v1/extract_vocab.py, which this imports). Nothing is downloaded: both have to be in the
machine's cache already. It reads the 288 shared words again as well, and says NOT OK if their distances aren't the ones
the study committed. FILE holds distances only, not states. This is for the city's page and is no part of the study."""
import argparse, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2] / "papers/mind-instrument/telepathy-v1"
sys.path.insert(0, str(LAB))
import extract_vocab as xv, vocab_set as vs  # noqa: E402
MODELS, CLOSE = ("mamba-1.4b", "gemma-3-1b"), 0.02
def words(): return (HERE / "line_words.txt").read_text(encoding="utf-8").split()
def distances(encode, read, wl):
    """Each word's distance to each of the 288, the way extract_vocab.near has it, and the 288 among themselves."""
    all_, A = vs.words(), vs.anchors(); X = xv.read_words(encode, read, [all_[i] for i in A] + list(wl)); m = len(A)
    if not np.isfinite(X).all(): raise ValueError("states are not finite")
    U = xv.unit(np.asarray(X, float) - X[:m].mean(0)); D = np.sqrt(np.maximum(0.0, 2 - 2 * U @ U[:m].T)); return D[:m], D[m:]
def off(short, among):
    with np.load(LAB / f"vocab_{short}.npz") as z: old = xv.unpack(z["near"])[vs.anchors()]
    d = np.abs(old - among); np.fill_diagonal(d, 0); return float(d.max())
def run(out, opener=xv.open_model, off=off):
    wl, keep, bad = words(), {}, 0
    for name, repo, rev, dtype, _ in [m for m in xv.models() if m[0] in MODELS]:
        t0 = time.time(); encode, read, info, close = opener(repo, rev, dtype)
        try: among, new = distances(encode, read, wl)
        finally: close()
        far = off(name, among); ok = far <= CLOSE; bad += not ok; keep[name] = xv.pack(new)
        print(f"[{name}] layer {info['layer']}  {len(wl)} words  furthest from the study's own numbers {far:.4f}  {'ok' if ok else 'NOT OK'}  {time.time() - t0:.0f} s", flush=True)
    if bad: print("not written"); return 3
    np.savez(out, words=np.array(wl), **{k.replace("-", "_").replace(".", "_"): v for k, v in keep.items()}); print("->", out); return 0
def check():
    for name, repo, rev, dtype, _ in [m for m in xv.models() if m[0] in MODELS]:
        encode, read, info, close = xv.open_model(repo, rev, dtype)
        try: ok = np.isfinite(read([encode("look at that zucchini")] * 4)).all()
        finally: close()
        print(f"[{name}] {'ok' if ok else 'NOT OK'}  layer {info['layer']} of {info['n_layers']}", flush=True)
    print(len(words()), "words to read"); return 0
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--out"); a.add_argument("--check", action="store_true"); a = a.parse_args()
    if not a.check and not a.out: sys.exit("--check, or --out FILE.npz")
    sys.exit(check() if a.check else run(a.out))
