"""TELEPATHY v1, a whole vocabulary: read twelve models on 5,463 words.

NOT RUN BY ITS AUTHOR against any model: the machine this was written on has no torch, no transformers and no access to
the model hub. Everything but `open_model` was run there with made-up models (tests/test_telepathy_v1.py).

    python papers/mind-instrument/telepathy-v1/extract_vocab.py --check        writes nothing
    python papers/mind-instrument/telepathy-v1/extract_vocab.py --out DIR      every model

The models are the six in `extract_sentences.FRESH` and the six the earlier studies set aside, at the same revisions.
**Nothing is downloaded**: a file that is not in the machine's cache is a failure and not a download.

Per model, one load. Every word of `vocab_set.words()` is read in the seven templates of the earlier extractions, at the
same layer rule (0.66 of the depth), the last token's state made unit length and averaged. Texts of the same number of
tokens go through together, so nothing is padded. Two controls, 24 words each: the states read together against the same
texts read one at a time, every model; and, for the six older models, against the committed arrays (cosine at least
0.999 for both).

**What is saved is not the states.** They are centred on the mean of the 288 anchors and made unit length, and each
model's file holds every word's distance to each of the 288 anchors, in 16 bits: exactly what a sender sends and all a
receiver uses. DIR/vocab_<model>.npz, about 3 MB each, and DIR/extract_vocab_meta.json. A finished model is not read
again when the same --out is given, so an interrupted run goes on where it stopped. If a model fails, the record says so
and the others stand; none is substituted.

`--check` opens every model, reads one word that is in no list, and prints the layer and the projected time. Needs torch,
transformers and a CUDA GPU.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract_pairs_own as xo      # noqa: E402
import extract_reps_clean as ext    # noqa: E402
import extract_sentences as xs      # noqa: E402
import own_pairs as op              # noqa: E402
import vocab_set as vs              # noqa: E402

SET_ASIDE = ("gemma-2-2b", "gpt2", "gpt2-large", "pythia-410m", "SmolLM2-1.7B", "TinyLlama-1.1B")
BATCH = 64
META = "extract_vocab_meta.json"
CHECK_WORD = "zucchini"
STEP = 2.0 / 65535                  # distances between unit vectors run from 0 to 2


def models() -> list:
    """(name, repository, revision, dtype, recorded layer or None for a fresh model)."""
    old = {n: (repo, rev, layer) for n, repo, rev, layer in xo.models()}
    return [(n, repo, rev, dt, None) for n, repo, rev, dt in xs.FRESH] + [
        (n, old[n][0], old[n][1], "float16", old[n][2]) for n in SET_ASIDE]


def open_model(repo: str, revision: str, dtype: str):
    """(encode: text -> token ids, read: token id lists of one length -> last states (n, d), info, close)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("extract_vocab.py: no CUDA GPU")
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
    box = {"m": AutoModelForCausalLM.from_pretrained(repo, revision=revision, local_files_only=True,
                                                     torch_dtype=getattr(torch, dtype)).to("cuda").eval()}
    n = int(box["m"].config.num_hidden_layers)
    fl = max(1, int(0.66 * n))

    def encode(text):
        return [int(i) for i in tok(text).input_ids]

    def read(batch):
        with torch.no_grad():
            h = box["m"](input_ids=torch.tensor(batch, device="cuda"), output_hidden_states=True,
                         use_cache=False).hidden_states[fl][:, -1]
        return h.float().cpu().numpy()

    def close():
        box.clear()
        gc.collect()
        torch.cuda.empty_cache()
    return encode, read, {"repo": repo, "revision": revision, "layer": fl, "n_layers": n, "dtype": dtype,
                          "device": "cuda"}, close


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def read_words(encode, read, wl: list, batch: int = BATCH) -> np.ndarray:
    """The mean of a word's seven unit states, one row a word."""
    jobs = {}
    for i, w in enumerate(wl):
        for t in ext.TEMPLATES[1:]:
            ids = encode(t.format(w=w))
            jobs.setdefault(len(ids), []).append((i, ids))
    out = None
    for n in sorted(jobs):
        for k in range(0, len(jobs[n]), batch):
            part = jobs[n][k:k + batch]
            H = unit(np.asarray(read([ids for _, ids in part]), dtype=np.float64))
            if out is None:
                out = np.zeros((len(wl), H.shape[1]))
            np.add.at(out, [i for i, _ in part], H)
    return out / (len(ext.TEMPLATES) - 1)


def near(X) -> np.ndarray:
    """Every word's distance to each of the 288 anchors, both centred on the anchors' mean and made unit length."""
    A = vs.anchors()
    U = unit(np.asarray(X, dtype=np.float64) - X[A].mean(0))
    return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * U @ U[A].T))


def pack(D) -> np.ndarray:
    return np.round(np.clip(D, 0, 2) / STEP).astype(np.uint16)


def unpack(q) -> np.ndarray:
    return q.astype(np.float64) * STEP


def cosines(X, Y) -> dict:
    c = (unit(X) * unit(Y)).sum(1)
    return {"min_cos": round(float(c.min()), 6), "n_words": len(c), "ok": bool(c.min() >= xo.CONTROL_MIN_COS)}


def run(out: Path, opener=open_model, stored=xo.stored_singles, todo=None, wl=None) -> dict:
    """Read every model that is not in `out` yet. `opener` and `stored` are stand-ins in the tests."""
    wl = vs.words() if wl is None else wl
    out.mkdir(parents=True, exist_ok=True)
    meta = {"set_sha256": vs.sha(), "n_words": len(wl), "models": {}, "failed": {}}
    for name, repo, revision, dtype, layer in (models() if todo is None else todo):
        pn, pj = out / f"vocab_{name}.npz", out / f"part_{name}.json"
        if not (pn.exists() and pj.exists() and json.loads(pj.read_text(encoding="utf-8"))["set_sha256"] == vs.sha()):
            t0 = time.time()
            try:
                encode, read, info, close = opener(repo, revision, dtype)
                try:
                    if layer is not None and info["layer"] != layer:
                        raise ValueError(f"layer {info['layer']}, the earlier extraction read {layer}")
                    X = read_words(encode, read, wl)
                    if not np.isfinite(X).all():
                        raise ValueError("states are not finite")
                    alone = read_words(encode, read, [wl[i] for i in op.SINGLES], batch=1)
                finally:
                    close()
            except Exception as e:                          # recorded; nothing is substituted
                meta["failed"][name] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
                print(f"[{name}] FAILED {meta['failed'][name]}", flush=True)
                continue
            rec = {"together_against_alone": cosines(X[list(op.SINGLES)], alone)}
            if layer is not None:
                rec["against_stored_words"] = cosines(X[list(op.SINGLES)], stored(name))
            np.savez(pn, near=pack(near(X)))
            pj.write_text(json.dumps({"set_sha256": vs.sha(), "fresh": layer is None, **info, **rec,
                                      "seconds": round(time.time() - t0, 1)}), encoding="utf-8")     # written last
        info = json.loads(pj.read_text(encoding="utf-8"))
        info.pop("set_sha256")
        meta["models"][name] = info
        ok = all(info[k]["ok"] for k in ("together_against_alone", "against_stored_words") if k in info)
        print(f"[{name}] layer {info['layer']}  controls {'ok' if ok else 'NOT OK'}  {info['seconds']} s", flush=True)
    return meta


def check() -> int:
    """Open every model, read one word that is in no list, and say how long the run would take."""
    import torch
    bad, total = 0, 0.0
    if CHECK_WORD in vs.words():
        raise SystemExit("extract_vocab.py: the check word is in the list")
    for name, repo, revision, dtype, layer in models():
        try:
            t0 = time.time()
            encode, read, info, close = open_model(repo, revision, dtype)
            load = time.time() - t0
            try:
                ids = encode(f"look at that {CHECK_WORD}")
                for _ in range(2):                          # the first round warms the GPU up
                    t0 = time.time()
                    H = read([ids] * BATCH)
                    each = time.time() - t0
            finally:
                close()
            ok = bool(np.isfinite(H).all()) and layer in (None, info["layer"])
            bad += int(not ok)
            total += load + each * (len(vs.words()) * 7 / BATCH + 10) + 168 * each
            print(f"[{name}] {'ok' if ok else 'NOT OK'}  layer {info['layer']} of {info['n_layers']}  "
                  f"{1000 * each:.0f} ms a batch of {BATCH}", flush=True)
        except Exception as e:
            bad += 1
            print(f"[{name}] FAILED  {repo}@{revision[:8]}  {type(e).__name__}: "
                  f"{str(e).splitlines()[0][:300] if str(e) else ''}", flush=True)
    print(f"{len(models()) - bad} of {len(models())} models open. Projected run: {total / 60:.0f} minutes. "
          f"GPU {torch.cuda.get_device_name(0)}. Free disk here {shutil.disk_usage('.').free / 2**30:.1f} GiB; "
          f"the run writes about 0.04 GiB.")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true", help="open each model and read one neutral word; writes nothing")
    a = ap.parse_args()
    if a.check:
        return check()
    if not a.out:
        ap.error("--out DIR is needed")
    out = Path(a.out)
    meta = run(out)
    import torch
    import transformers
    meta["versions"] = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                        "transformers": transformers.__version__, "platform": platform.platform()}
    (out / META).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"models {len(meta['models'])} of {len(models())}  failed {sorted(meta['failed'])}  -> {out}")
    return 0 if not meta["failed"] else 3


if __name__ == "__main__":
    sys.exit(main())
