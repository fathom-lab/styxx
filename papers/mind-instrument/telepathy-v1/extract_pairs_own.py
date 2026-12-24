"""TELEPATHY v1, a model's own state for two words: read fifteen models on two-word phrases.

NOT RUN BY ITS AUTHOR against any model: the machine this was written on has no torch, no transformers and
no access to the model hub. Everything but `open_model` was run there with a made-up model
(tests/test_telepathy_v1.py).

    python papers/mind-instrument/telepathy-v1/extract_pairs_own.py --check        writes nothing
    python papers/mind-instrument/telepathy-v1/extract_pairs_own.py --out DIR      all fifteen models

The models are the fifteen in `extract_fresh_meta.json`, each at the revision recorded there. **Nothing is
downloaded**: weights, configs and tokenizers are opened with `local_files_only=True`, so a file that is not
in the machine's cache is a failure and not a download. (With the library version of the last extraction some
tokenizers still ask the hub for their repository's record while loading, so the machine has to be online.)

Per model, one load and three things:

- 864 pairs (`own_pairs.py`) in 7 frames: one pass over "a X and a Y together" and its like, and two states
  read from it at the layer rule of the earlier extractions (0.66 of the depth): on the last token of the
  second word, and on the last token of the tail " together", which is neither word. Each state is made
  unit length and averaged over the seven frames, as the single-word states were.
- 24 single words of the earlier word sets, read as the earlier extraction read them, and held against the
  committed arrays row by row (cosine at least 0.999). This is the control that the model, the layer and the
  numerics are the ones the word states came from.
- a record of how the text was cut into tokens. If the tokens of the text up to the second word are not a
  prefix of the whole text's tokens, that state is read in a pass of its own, and counted.

`--check` opens every model, reads one pair of words that are in no set ("river", "window"), and prints the
layer, the time per pass and the projected time of the whole run on this machine, the free disk space and
the GPU. It looks at no word of the study.

Writes DIR/pairs_own_word.npz and DIR/pairs_own_after.npz (one byte a value, about 25 MB each) and
DIR/extract_pairs_own_meta.json. A finished model is kept in DIR/parts, so an interrupted run started again
with the same --out goes on where it stopped. If a model fails, no final file is written: start it again with the
same --out to retry only what is missing, or add --accept-missing to write the files without it (the plan
says how many models must be there; none is substituted). Needs torch, transformers and a CUDA GPU (the earlier states were read in float16 on one).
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

import extract_reps_clean as ext    # noqa: E402
import own_pairs as op              # noqa: E402

FRESH_META = HERE / "extract_fresh_meta.json"
CONTROL_MIN_COS = 0.999
OUT_FILES = ("pairs_own_word.npz", "pairs_own_after.npz", "extract_pairs_own_meta.json")


def models() -> list:
    """(name, repository, revision, layer) of the fifteen models, in the earlier extraction's order."""
    m = json.loads(FRESH_META.read_text(encoding="utf-8"))["models"]
    return [(n, v["repo"], v["revision"], int(v["layer"])) for n, v in m.items()]


def open_model(repo: str, revision: str):
    """(encode: text -> token ids, read: token ids -> states (tokens, d) at the layer rule, info, close)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("extract_pairs_own.py: no CUDA GPU; the earlier states were read in float16 on one")
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(repo, revision=revision, local_files_only=True,
                                               torch_dtype=torch.float16).to("cuda").eval()
    fl = max(1, int(0.66 * mdl.config.num_hidden_layers))
    box = {"m": mdl}
    del mdl

    def encode(text):
        return [int(i) for i in tok(text).input_ids]

    def read(ids):
        with torch.no_grad():
            h = box["m"](input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True,
                         use_cache=False).hidden_states[fl][0]
        return h.float().cpu().numpy()

    def close():
        box.clear()
        gc.collect()
        torch.cuda.empty_cache()
    info = {"repo": repo, "revision": revision, "layer": fl, "n_layers": int(box["m"].config.num_hidden_layers),
            "dtype": "float16", "device": "cuda"}
    return encode, read, info, close


def _unit(h):
    h = np.asarray(h, dtype=np.float64)
    return h / (np.linalg.norm(h, axis=-1, keepdims=True) + 1e-9)


def read_pair(encode, read, x: str, y: str, count: dict) -> tuple:
    """One pair through the seven frames: (state on the second word, state on the tail), means of unit states."""
    A, B = [], []
    for head, whole in op.texts(x, y):
        ih, iw = encode(head), encode(whole)
        h = read(iw)
        if len(iw) > len(ih) and iw[:len(ih)] == ih:
            A.append(_unit(h[len(ih) - 1]))
        else:                                               # the tail changed how the head is cut
            count["head_read_alone"] += 1
            A.append(_unit(read(ih)[-1]))
        B.append(_unit(h[-1]))
        count["texts"] += 1
    return np.mean(A, 0), np.mean(B, 0)


def read_model(encode, read, wl: list, stored: np.ndarray) -> tuple:
    """Everything read from one open model: (states on the second word, states on the tail, record)."""
    count = {"texts": 0, "head_read_alone": 0}
    S1 = np.stack([np.mean([_unit(read(encode(t.format(w=wl[i])))[-1]) for t in ext.TEMPLATES[1:]], 0)
                   for i in op.SINGLES])
    cos = (_unit(S1) * _unit(stored)).sum(1)
    ctrl = {"min_cos": round(float(cos.min()), 6), "median_cos": round(float(np.median(cos)), 6),
            "n_words": len(op.SINGLES), "bar": CONTROL_MIN_COS, "ok": bool(cos.min() >= CONTROL_MIN_COS)}
    cal, test = op.pairs()
    A, B = zip(*[read_pair(encode, read, wl[i], wl[j], count) for i, j in np.concatenate([cal, test])])
    A, B = np.stack(A), np.stack(B)
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise ValueError("states are not finite")
    return A, B, {"control_against_stored_words": ctrl, **count}


def stored_singles(name: str) -> np.ndarray:
    """The committed states of the 24 control words for one model."""
    clean, fresh = np.load(HERE / "reps_clean.npz"), np.load(HERE / "reps_fresh.npz")
    J = clean[name] if name in clean.files else fresh[f"J|{name}"]
    X = np.concatenate([np.asarray(J, dtype=np.float64)] + [fresh[f"{s}|{name}"].astype(np.float64) for s in "NR"])
    return X[list(op.SINGLES)]


def run(out: Path, opener=open_model, stored=stored_singles, todo=None, accept_missing=False) -> dict:
    """Read every model into DIR/parts, then write the two array files. `opener` is a stand-in in the tests."""
    wl = op.words()
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    meta = {"pairs_sha256": op.sha(), "n_calibration": op.N_CAL, "n_test": op.N_TEST, "models": {}, "failed": {}}
    todo = models() if todo is None else todo
    word, after = {}, {}
    for name, repo, revision, layer in todo:
        pn, pj = parts / f"{name}.npz", parts / f"{name}.json"
        if not (pj.exists() and json.loads(pj.read_text(encoding="utf-8"))["pairs_sha256"] == op.sha()):
            t0 = time.time()
            try:
                encode, read, info, close = opener(repo, revision)
                try:
                    if info["layer"] != layer:
                        raise ValueError(f"layer {info['layer']}, the earlier extraction read {layer}")
                    A, B, rec = read_model(encode, read, wl, stored(name))
                finally:
                    close()
            except Exception as e:                          # recorded; nothing is substituted
                meta["failed"][name] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
                print(f"[{name}] FAILED {meta['failed'][name]}", flush=True)
                continue
            z = {}
            for tag, X in (("word", A), ("after", B)):
                z[f"{tag}|q"], z[f"{tag}|lo"], z[f"{tag}|step"] = op.pack(X)
            np.savez(pn, **z)
            pj.write_text(json.dumps({"pairs_sha256": op.sha(), **info, **rec, "seconds": round(time.time() - t0, 1)}),
                          encoding="utf-8")                 # written last: its presence says the part is whole
        info = json.loads(pj.read_text(encoding="utf-8"))
        info.pop("pairs_sha256")
        z = np.load(pn)
        for tag, box in (("word", word), ("after", after)):
            for k in ("q", "lo", "step"):
                box[f"{name}|{k}"] = z[f"{tag}|{k}"]
        meta["models"][name] = info
        print(f"[{name}] layer {info['layer']}  control min cos {info['control_against_stored_words']['min_cos']}  "
              f"read alone {info['head_read_alone']} of {info['texts']}  {info['seconds']} s", flush=True)
    meta["control_ok"] = bool(meta["models"]) and all(v["control_against_stored_words"]["ok"]
                                                      for v in meta["models"].values())
    meta["written"] = bool(meta["models"]) and (accept_missing or not meta["failed"])
    if meta["written"]:
        np.savez(out / OUT_FILES[0], **word)
        np.savez(out / OUT_FILES[1], **after)
    return meta


def check() -> int:
    """Open every model, read one pair of words that are in no set, and say how long the run would take."""
    import torch
    per_model = (op.N_CAL + op.N_TEST) * len(op.FRAMES) + len(op.SINGLES) * 7
    bad, total = 0, 0.0
    for name, repo, revision, layer in models():
        try:
            t0 = time.time()
            encode, read, info, close = open_model(repo, revision)
            load = time.time() - t0
            count = {"texts": 0, "head_read_alone": 0}
            try:
                read_pair(encode, read, *op.CHECK_WORDS, count)          # warms the GPU up
                t0 = time.time()
                a, b = read_pair(encode, read, *op.CHECK_WORDS, count)
                each = (time.time() - t0) / len(op.FRAMES)
            finally:
                close()
            ok = bool(np.isfinite(a).all() and np.isfinite(b).all()) and info["layer"] == layer
            bad += int(not ok)
            total += load + each * per_model
            print(f"[{name}] {'ok' if ok else 'NOT OK'}  layer {info['layer']} of {info['n_layers']} (want {layer})  "
                  f"{1000 * each:.0f} ms a pass  read alone {count['head_read_alone']} of {count['texts']}", flush=True)
        except Exception as e:
            bad += 1
            print(f"[{name}] FAILED  {repo}@{revision[:8]}  {type(e).__name__}: "
                  f"{str(e).splitlines()[0][:300] if str(e) else ''}", flush=True)
    n = len(models())
    print(f"{n - bad} of {n} models open. Projected run: {total / 60:.0f} minutes for {per_model} passes a model. "
          f"GPU {torch.cuda.get_device_name(0)}. Free disk here {shutil.disk_usage('.').free / 2**30:.1f} GiB; "
          f"the run writes about 0.1 GiB.")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true", help="open each model and read one neutral pair; writes nothing")
    ap.add_argument("--accept-missing", action="store_true", help="write the files although a model failed")
    a = ap.parse_args()
    if a.check:
        return check()
    if not a.out:
        ap.error("--out DIR is needed")
    out = Path(a.out)
    for f in OUT_FILES:
        if (out / f).exists():
            print(f"extract_pairs_own.py: {out / f} exists; give --out a directory that does not hold one",
                  file=sys.stderr)
            return 2
    meta = run(out, accept_missing=a.accept_missing)
    if not meta.pop("written"):
        print(f"failed: {meta['failed']}\nNo final file was written. Start again with the same --out to retry these "
              f"only, or add --accept-missing.", file=sys.stderr)
        return 3
    import torch
    import transformers
    meta["versions"] = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                        "transformers": transformers.__version__, "platform": platform.platform()}
    (out / OUT_FILES[2]).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"control_ok {meta['control_ok']}  models {len(meta['models'])} of {len(models())}  "
          f"failed {sorted(meta['failed'])}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
