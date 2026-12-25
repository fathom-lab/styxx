"""TELEPATHY v1, sentences: read models on who did what to whom.

NOT RUN BY ITS AUTHOR against any model: the machine this was written on has no torch, no transformers and no access to
the model hub. Opening a model is `extract_pairs_own.open_model`, which ran on the lab's laptop on 2026-12-24 (one model
is opened the same way in float32, see `FRESH`); everything else was run there with a made-up model
(tests/test_telepathy_v1.py).

    python papers/mind-instrument/telepathy-v1/extract_sentences.py --check        writes nothing
    python papers/mind-instrument/telepathy-v1/extract_sentences.py --out DIR      every model

The models are the fifteen in `extract_fresh_meta.json`, each at the revision recorded there, and the six in `FRESH`
below, which no telepathy study has read. **Nothing is downloaded**: a file that is not in the machine's cache is a failure and not a download.

Per model, one load and three things, at the layer rule of every extraction here (0.66 of the depth):

- 1,920 tellings (`sentence_set.py`: 960 events in both voices), each in 4 wordings: the state on the last word,
  " today", made unit length and averaged over the wordings. For the 384 tellings of test events the first wording's
  state is also kept by itself: one pass, one state.
- the 96 new nouns as single words, read in the seven templates the earlier extractions used. For a model in `FRESH`,
  the 576 earlier words too.
- 24 single words of the earlier sets, held against the committed arrays (cosine at least 0.999); not for `FRESH`.

`--check` opens every model, reads one event whose nouns are in no word set, and prints the layer, the time per pass and
the projected time. It looks at no noun of the study.

Writes to DIR: sentence_shared.npz (about 55 MB), sentence_test.npz (about 27 MB), sentence_words.npz (about 7 MB), one
byte a value, and extract_sentences_meta.json. A finished model is kept in DIR/parts, so an interrupted run started
again with the same --out goes on where it stopped. If a model fails, no final file is written: start it again with the
same --out to retry only what is missing, or add --accept-missing (the plan says how many must be there; none is
substituted). Needs torch, transformers and a CUDA GPU.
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
import own_pairs as op              # noqa: E402
import sentence_set as ss           # noqa: E402

# Models no telepathy study has read, picked from a list of what the laptop holds, by name and family only:
# (name, repository, revision, dtype). gemma-3 is known to overflow in float16, so it is read in float32.
FRESH = [("gpt2-medium", "gpt2-medium", "6dcaa7a952f72f9298047fd5137cd6e4f05f41da", "float16"),
         ("pythia-1.4b", "EleutherAI/pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79", "float16"),
         ("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "float16"),
         ("bloom-560m", "bigscience/bloom-560m", "ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971", "float16"),
         ("gemma-3-1b", "google/gemma-3-1b-pt", "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29", "float32"),
         ("mamba-1.4b", "state-spaces/mamba-1.4b-hf", "6e46eae61c27280517feef46f536d16b91076f08", "float16")]
OUT_FILES = ("sentence_shared.npz", "sentence_test.npz", "sentence_words.npz", "extract_sentences_meta.json")
_unit = xo._unit


def models() -> list:
    """(name, repository, revision, recorded layer or None for a fresh model)."""
    return xo.models() + [(n, repo, rev, None) for n, repo, rev, _ in FRESH]


def open_model(repo: str, revision: str):
    """`extract_pairs_own.open_model`, or the same in float32 for a model `FRESH` lists so."""
    if (repo, revision, "float32") not in [f[1:] for f in FRESH]:
        return xo.open_model(repo, revision)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("extract_sentences.py: no CUDA GPU")
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
    box = {"m": AutoModelForCausalLM.from_pretrained(repo, revision=revision, local_files_only=True,
                                                     torch_dtype=torch.float32).to("cuda").eval()}
    n = int(box["m"].config.num_hidden_layers)
    fl = max(1, int(0.66 * n))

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
    return encode, read, {"repo": repo, "revision": revision, "layer": fl, "n_layers": n, "dtype": "float32",
                          "device": "cuda"}, close


def read_word(encode, read, w: str) -> np.ndarray:
    return np.mean([_unit(read(encode(t.format(w=w)))[-1]) for t in ext.TEMPLATES[1:]], 0)


def read_telling(encode, read, wl: list, t) -> np.ndarray:
    """The unit states on the last word of one telling, one row a wording."""
    a, b, v, voice = (int(i) for i in t)
    return np.stack([_unit(read(encode(x))[-1]) for x in ss.texts(wl[a], ss.VERBS[v], wl[b], voice)])


def read_model(encode, read, wl: list, stored) -> tuple:
    """Everything read from one open model: ({array name: states}, record). `stored` is None for a fresh model."""
    rec = {}
    if stored is not None:
        S = np.stack([read_word(encode, read, wl[i]) for i in op.SINGLES])
        cos = (_unit(S) * _unit(stored)).sum(1)
        rec["control_against_stored_words"] = {
            "min_cos": round(float(cos.min()), 6), "median_cos": round(float(np.median(cos)), 6),
            "n_words": len(op.SINGLES), "bar": xo.CONTROL_MIN_COS, "ok": bool(cos.min() >= xo.CONTROL_MIN_COS)}
    first = 0 if stored is None else ss.N_OLD
    shared, test = (ss.tellings(e) for e in ss.events())
    T = [read_telling(encode, read, wl, t) for t in test]
    out = {"shared": np.stack([read_telling(encode, read, wl, t).mean(0) for t in shared]),
           "test": np.stack([h.mean(0) for h in T]), "one": np.stack([h[0] for h in T]),
           "words": np.stack([read_word(encode, read, w) for w in wl[first:]])}
    if not all(np.isfinite(X).all() for X in out.values()):
        raise ValueError("states are not finite")
    rec["tellings"], rec["words_read"] = len(shared) + len(test), len(wl) - first
    return out, rec


def run(out: Path, opener=open_model, stored=xo.stored_singles, todo=None, accept_missing=False) -> dict:
    """Read every model into DIR/parts, then write the array files. `opener` is a stand-in in the tests."""
    wl = ss.words()
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    meta = {"set_sha256": ss.sha(), "n_shared": ss.N_SHARED, "n_test": ss.N_TEST, "models": {}, "failed": {}}
    boxes = {"shared": {}, "test": {}, "one": {}, "words": {}}
    for name, repo, revision, layer in (models() if todo is None else todo):
        pn, pj = parts / f"{name}.npz", parts / f"{name}.json"
        if not (pj.exists() and json.loads(pj.read_text(encoding="utf-8"))["set_sha256"] == ss.sha()):
            t0 = time.time()
            try:
                encode, read, info, close = opener(repo, revision)
                try:
                    if layer is not None and info["layer"] != layer:
                        raise ValueError(f"layer {info['layer']}, the earlier extraction read {layer}")
                    arrays, rec = read_model(encode, read, wl, None if layer is None else stored(name))
                finally:
                    close()
            except Exception as e:                          # recorded; nothing is substituted
                meta["failed"][name] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
                print(f"[{name}] FAILED {meta['failed'][name]}", flush=True)
                continue
            z = {}
            for tag, X in arrays.items():
                z[f"{tag}|q"], z[f"{tag}|lo"], z[f"{tag}|step"] = op.pack(X)
            np.savez(pn, **z)
            pj.write_text(json.dumps({"set_sha256": ss.sha(), "fresh": layer is None, **info, **rec,
                                      "seconds": round(time.time() - t0, 1)}), encoding="utf-8")     # written last
        info = json.loads(pj.read_text(encoding="utf-8"))
        info.pop("set_sha256")
        with np.load(pn) as z:
            for tag, box in boxes.items():
                for k in ("q", "lo", "step"):
                    box[f"{name}|{k}"] = z[f"{tag}|{k}"]
        meta["models"][name] = info
        c = info.get("control_against_stored_words")
        print(f"[{name}] layer {info['layer']}  {'fresh' if c is None else 'control ' + ('ok' if c['ok'] else 'NOT OK')}  "
              f"{info['seconds']} s", flush=True)
    c = [v["control_against_stored_words"]["ok"] for v in meta["models"].values() if not v["fresh"]]
    meta["control_ok"] = bool(c) and all(c)
    meta["written"] = bool(meta["models"]) and (accept_missing or not meta["failed"])
    if meta["written"]:
        np.savez(out / OUT_FILES[0], **boxes["shared"])
        np.savez(out / OUT_FILES[1], **{f"{t}|{k}": v for t in ("test", "one") for k, v in boxes[t].items()})
        np.savez(out / OUT_FILES[2], **boxes["words"])
    return meta


def check() -> int:
    """Open every model, read one event of nouns that are in no set, and say how long the run would take."""
    import torch
    bad, total, passes = 0, 0.0, 0
    for name, repo, revision, layer in models():
        n = (ss.N_SHARED + ss.N_TEST) * 2 * len(ss.FRONTS) + 7 * (len(ss.words()) if layer is None
                                                                  else len(ss.new_nouns()) + len(op.SINGLES))
        try:
            t0 = time.time()
            encode, read, info, close = open_model(repo, revision)
            load = time.time() - t0
            a, v, b = ss.CHECK_EVENT
            try:
                for i in (0, 1):                            # the first round warms the GPU up
                    t0 = time.time()
                    h = [read(encode(x))[-1] for voice in (0, 1) for x in ss.texts(a, v, b, voice)]
                    each = (time.time() - t0) / len(h)
            finally:
                close()
            ok = bool(np.isfinite(np.stack(h)).all()) and layer in (None, info["layer"])
            bad += int(not ok)
            total += load + each * n
            passes += n
            print(f"[{name}] {'ok' if ok else 'NOT OK'}  layer {info['layer']} of {info['n_layers']} "
                  f"(want {'the rule' if layer is None else layer})  {1000 * each:.0f} ms a pass", flush=True)
        except Exception as e:
            bad += 1
            print(f"[{name}] FAILED  {repo}@{revision[:8]}  {type(e).__name__}: "
                  f"{str(e).splitlines()[0][:300] if str(e) else ''}", flush=True)
    n = len(models())
    print(f"{n - bad} of {n} models open. Projected run: {total / 60:.0f} minutes for {passes} passes. "
          f"GPU {torch.cuda.get_device_name(0)}. Free disk here {shutil.disk_usage('.').free / 2**30:.1f} GiB; "
          f"the run writes about 0.2 GiB.")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true", help="open each model and read one neutral event; writes nothing")
    ap.add_argument("--accept-missing", action="store_true", help="write the files although a model failed")
    a = ap.parse_args()
    if a.check:
        return check()
    if not a.out:
        ap.error("--out DIR is needed")
    out = Path(a.out)
    for f in OUT_FILES:
        if (out / f).exists():
            print(f"extract_sentences.py: {out / f} exists; give --out a directory that does not hold one", file=sys.stderr)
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
    (out / OUT_FILES[3]).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"control_ok {meta['control_ok']}  models {len(meta['models'])} of {len(models())}  "
          f"failed {sorted(meta['failed'])}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
