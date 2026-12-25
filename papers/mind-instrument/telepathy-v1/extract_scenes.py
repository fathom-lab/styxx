"""TELEPATHY v1, new sentences and scenes: read twelve models on `scene_set.py`.

NOT RUN BY ITS AUTHOR against any model: the machine this was written on has no torch, no transformers and no access to
the model hub. Opening a model and reading a text are `extract_sentences.py`'s, which ran on the lab's laptop on
2026-12-25; the rest was run there with a made-up model (tests/test_telepathy_v1.py).

    python papers/mind-instrument/telepathy-v1/extract_scenes.py --check        writes nothing
    python papers/mind-instrument/telepathy-v1/extract_scenes.py --out DIR      every model

The models are the six fresh ones of the sentence study and the six set aside by the earlier studies, each at the revision
recorded in `extract_sentences_meta.json`. **Nothing is downloaded**: a file that is not in the machine's cache is a
failure and not a download.

Per model, one load, at the layer of the sentence study, the unit state on the last word, " today":

- 24 of the sentence study's shared tellings, read again and held against the committed states (cosine at least 0.999);
- the 384 tellings of the 192 new events, each in 4 wordings: their mean, and the first wording by itself;
- the 3,072 shared scenes, one wording each;
- the 192 test scenes, each in 4 wordings: their mean, and the first by itself.

5,472 short passes a model, seven tenths of what the sentence study took. Writes scene_shared.npz (about 45 MB),
scene_test.npz (about 17 MB) and extract_scenes_meta.json to DIR. A finished model is kept in DIR/parts, so an interrupted
run started again with the same --out goes on where it stopped. If a model fails, no final file is written: start it again
with the same --out to retry only what is missing, or add --accept-missing. Needs torch, transformers and a CUDA GPU.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract_sentences as xs      # noqa: E402
import extract_vocab as xv          # noqa: E402
import own_pairs as op              # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402

OUT_FILES = ("scene_shared.npz", "scene_test.npz", "extract_scenes_meta.json")
OLD = "sentence_shared.npz", "extract_sentences_meta.json"
MIN_COS = 0.999
CHECKED = np.arange(0, 2 * ss.N_SHARED, 64)                     # 24 of the 1,536 shared tellings
CHECK_SCENE = ("river", "touched", "road", "hill")            # nouns of no set here
_unit = xs._unit


def models() -> list:
    """(name, repository, revision, layer), from the record of the sentence study's extraction."""
    rec = json.loads((HERE / OLD[1]).read_text(encoding="utf-8"))["models"]
    return [(m, rec[m]["repo"], rec[m]["revision"], rec[m]["layer"]) for m in [*(f[0] for f in xs.FRESH), *xv.SET_ASIDE]]


def stored(name: str) -> np.ndarray:
    with np.load(HERE / OLD[0]) as z:
        return op.unpack(z[f"{name}|q"], z[f"{name}|lo"], z[f"{name}|step"])[CHECKED]


def last(encode, read, text: str) -> np.ndarray:
    return _unit(read(encode(text))[-1])


def read_model(encode, read, old) -> tuple:
    """Everything read from one open model: ({array name: states}, record)."""
    wl, tellings = ss.words(), ss.tellings(ss.events()[0])[CHECKED]
    A = np.stack([xs.read_telling(encode, read, wl, t).mean(0) for t in tellings])
    cos = (_unit(A) * _unit(old)).sum(1)
    rec = {"control_against_the_sentence_study": {"min_cos": round(float(cos.min()), 6), "n": len(cos), "bar": MIN_COS,
                                                  "ok": bool(cos.min() >= MIN_COS)}}
    N, own = sc.NOUNS, [wl[i] for i in ss.shared_nouns()]
    new = [np.stack([last(encode, read, x) for x in ss.texts(N[a], ss.VERBS[v], N[b], voice)])
           for a, b, v, voice in ss.tellings(sc.events()).tolist()]
    shared, test = sc.scenes()
    scenes = [np.stack([last(encode, read, sc.scene_text(N[a], ss.VERBS[v], N[b], N[c], o)) for o in range(4)])
              for a, b, c, v, _ in test.tolist()]
    out = {"shared": np.stack([last(encode, read, sc.scene_text(own[a], ss.VERBS[v], own[b], own[c], o))
                               for a, b, c, v, o in shared.tolist()]),
           "new": np.stack([h.mean(0) for h in new]), "new_one": np.stack([h[0] for h in new]),
           "scene": np.stack([h.mean(0) for h in scenes]), "scene_one": np.stack([h[0] for h in scenes])}
    if not all(np.isfinite(X).all() for X in out.values()):
        raise ValueError("states are not finite")
    return out, rec


def run(out: Path, opener=xs.open_model, old=stored, todo=None, accept_missing=False) -> dict:
    """Read every model into DIR/parts, then write the array files. `opener` and `old` are stand-ins in the tests."""
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    meta = {"set_sha256": sc.sha(), "models": {}, "failed": {}}
    shared, test = {}, {}
    for name, repo, revision, layer in (models() if todo is None else todo):
        pn, pj = parts / f"{name}.npz", parts / f"{name}.json"
        if not (pj.exists() and json.loads(pj.read_text(encoding="utf-8"))["set_sha256"] == sc.sha()):
            t0 = time.time()
            try:
                encode, read, info, close = opener(repo, revision)
                try:
                    if info["layer"] != layer:
                        raise ValueError(f"layer {info['layer']}, the sentence study read {layer}")
                    arrays, rec = read_model(encode, read, old(name))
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
            pj.write_text(json.dumps({"set_sha256": sc.sha(), **info, **rec, "seconds": round(time.time() - t0, 1)}),
                          encoding="utf-8")                 # written last
        info = json.loads(pj.read_text(encoding="utf-8"))
        info.pop("set_sha256")
        with np.load(pn) as z:
            for k in ("q", "lo", "step"):
                shared[f"{name}|{k}"] = z[f"shared|{k}"]
                for tag in ("new", "new_one", "scene", "scene_one"):
                    test[f"{tag}|{name}|{k}"] = z[f"{tag}|{k}"]
        meta["models"][name] = info
        c = info["control_against_the_sentence_study"]
        print(f"[{name}] layer {info['layer']}  control {'ok' if c['ok'] else 'NOT OK'}  {info['seconds']} s", flush=True)
    c = [v["control_against_the_sentence_study"]["ok"] for v in meta["models"].values()]
    meta["control_ok"] = bool(c) and all(c)
    meta["written"] = bool(meta["models"]) and (accept_missing or not meta["failed"])
    if meta["written"]:
        np.savez(out / OUT_FILES[0], **shared)
        np.savez(out / OUT_FILES[1], **test)
    return meta


def check() -> int:
    """Open every model, read one scene of nouns that are in no set, and say how long the run would take."""
    import torch
    bad, total = 0, 0.0
    n = 4 * len(CHECKED) + 4 * 2 * len(sc.events()) + sc.N_SHARED + 4 * sc.N_TEST
    for name, repo, revision, layer in models():
        try:
            t0 = time.time()
            encode, read, info, close = xs.open_model(repo, revision)
            load = time.time() - t0
            a, v, b, c = CHECK_SCENE
            try:
                for _ in (0, 1):                            # the first round warms the GPU up
                    t0 = time.time()
                    h = [last(encode, read, sc.scene_text(a, v, b, c, o)) for o in range(4)]
                    each = (time.time() - t0) / len(h)
            finally:
                close()
            ok = bool(np.isfinite(np.stack(h)).all()) and info["layer"] == layer
            bad += int(not ok)
            total += load + each * n
            print(f"[{name}] {'ok' if ok else 'NOT OK'}  layer {info['layer']} (want {layer})  {1000 * each:.0f} ms a pass",
                  flush=True)
        except Exception as e:
            bad += 1
            print(f"[{name}] FAILED  {repo}@{revision[:8]}  {type(e).__name__}: "
                  f"{str(e).splitlines()[0][:300] if str(e) else ''}", flush=True)
    m = len(models())
    print(f"{m - bad} of {m} models open. Projected run: {total / 60:.0f} minutes for {n * m} passes. "
          f"GPU {torch.cuda.get_device_name(0)}. Free disk here {shutil.disk_usage('.').free / 2**30:.1f} GiB; "
          f"the run writes about 0.2 GiB.")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true", help="open each model and read one neutral scene; writes nothing")
    ap.add_argument("--accept-missing", action="store_true", help="write the files although a model failed")
    a = ap.parse_args()
    if a.check:
        return check()
    if not a.out:
        ap.error("--out DIR is needed")
    out = Path(a.out)
    for f in OUT_FILES:
        if (out / f).exists():
            print(f"extract_scenes.py: {out / f} exists; give --out a directory that does not hold one", file=sys.stderr)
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
