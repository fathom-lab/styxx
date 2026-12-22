"""TELEPATHY v1, the forward test: extract the arrays for six models and two word sets nobody has read.

NOT RUN BY ITS AUTHOR against any model. The machine this was written on has no torch, no transformers and
no access to the model hub, so the six new repositories below were named from memory and have not been
checked to exist, to be open, or to load. `--check` is the first step on the run machine for that reason.
Everything except the model loop was run there on made-up states (tests/test_telepathy_v1.py).

The model loop is the locked `extract_reps_clean.extract`, imported and called unchanged: the same eight
templates, the same layer rule (0.66 of the depth), the last token's state, unit-normalised, and the mean
of templates 1 to 7 (the bare-word template is dropped, as in the clean re-extraction).

    python papers/mind-instrument/telepathy-v1/extract_reps_fresh.py --check            do the six new models load?
    python papers/mind-instrument/telepathy-v1/extract_reps_fresh.py --out DIR          all sixteen models

Sixteen models: the ten of June's study and six of families that study never held. Three word sets of 96
anchors and 96 probes (`fresh_words.py`): J, June's words; N, new kinds; R, words drawn by seed from the
lab's recorded pool. Per model one load and 576 words times 8 templates.

Writes DIR/reps_fresh.npz and DIR/extract_fresh_meta.json:

- `N|model`, `R|model` for all sixteen and `J|model` for the six new ones: 192 x d, float16.
- `P|J|model` for the ten old ones: the two distance tables (2 x 96 x 96, float32) the scoring reads, from
  this extraction of June's words. The scoring uses the committed `reps_clean.npz` for those ten on June's
  words and holds these tables against it as the control that this extraction is that one again.
- the meta file: per model the repository revision, layer, tokenizer record and, for the ten old ones, the
  row-by-row cosine against `reps_clean.npz`; the models that failed to load, with the error's first line.

A new model that does not load, or whose states are not finite, is recorded and left out. The plan
(`PREREG_telepathy_v1_forward_2026_12_22.md`) says how many must remain. No model is substituted.

Needs: torch, transformers, the ten models of the clean re-extraction (already on the run machine) and the
six new ones (about 25 GB of downloads in all, by the author's estimate), a GPU for speed. `trust_remote_code`
is never passed.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract_reps_clean as ext    # noqa: E402  the locked extractor; its model loop is used as it is
import fresh_words as fw            # noqa: E402
import telepathy_lib as lib         # noqa: E402

CLEAN = HERE / "reps_clean.npz"
# name, repository, family. Named from memory; see the note at the top.
NEW = [
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B", "smollm"),
    ("TinyLlama-1.1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "tinyllama"),
    ("OLMo-2-1B", "allenai/OLMo-2-0425-1B", "olmo"),
    ("granite-3.1-2b", "ibm-granite/granite-3.1-2b-instruct", "granite"),
    ("mamba-790m", "state-spaces/mamba-790m-hf", "mamba"),          # a state-space model, not a transformer
    ("deepseek-coder-1.3b", "deepseek-ai/deepseek-coder-1.3b-base", "deepseek"),
]
OLD = list(ext.MINDS)
NEW_FAMILY = {n: f for n, _, f in NEW}
CONTROL_MIN_COS = 0.999
SETS = ("J", "N", "R")
N_WORDS = 192


def row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return (a * b).sum(1)


def build(extract_fn, clean: dict, only=None) -> tuple:
    """Run `extract_fn(repo, words, trust_remote_code)` over the sixteen models. Returns (arrays, meta).

    `extract_fn` is `extract_reps_clean.extract` on the run machine and a stand-in in the tests.
    """
    sets = fw.word_sets()
    if [len(sets[s]) for s in SETS] != [N_WORDS] * 3:
        raise SystemExit("extract_reps_fresh.py: a word set is not 192 words")
    wl = [w for s in SETS for w in sets[s]]
    arrays = {}
    meta = {"models": {}, "failed": {}, "templates": ext.TEMPLATES,
            "words_sha256": {s: fw.sha(sets[s]) for s in SETS},
            "new_models": [n for n, _, _ in NEW], "old_models": [n for n, _ in OLD]}
    todo = [(n, r, False) for n, r in OLD] + [(n, r, True) for n, r, _ in NEW]
    for name, repo, is_new in todo:
        if only is not None and name not in only:
            continue
        try:
            states, info = extract_fn(repo, wl, False)
            _, reps7 = ext.combine(np.asarray(states))
            if reps7.shape[0] != len(wl) or not np.isfinite(reps7).all():
                raise ValueError("states are not finite, or not one row per word")
        except Exception as e:                                   # recorded and left out; nothing is substituted
            meta["failed"][name] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
            print(f"[{name}] FAILED {meta['failed'][name]}", flush=True)
            continue
        part = {s: reps7[i * N_WORDS:(i + 1) * N_WORDS] for i, s in enumerate(SETS)}
        info = dict(info)
        info["new"] = bool(is_new)
        info["exposure_free"] = bool(info.get("one_token_inputs_templates_1_to_7") == 0
                                     or info.get("start_token_on_every_input"))
        if is_new:
            info["family"] = NEW_FAMILY[name]
            arrays[f"J|{name}"] = part["J"].astype(np.float16)
        else:
            cos = row_cos(part["J"].astype(np.float64), np.asarray(clean[name], dtype=np.float64))
            info["control_against_clean_array"] = {"min_cos": round(float(cos.min()), 6),
                                                   "median_cos": round(float(np.median(cos)), 6),
                                                   "bar": CONTROL_MIN_COS,
                                                   "ok": bool(cos.min() >= CONTROL_MIN_COS)}
            arrays[f"P|J|{name}"] = np.stack(lib.profiles(part["J"].astype(np.float32))).astype(np.float32)
        arrays[f"N|{name}"] = part["N"].astype(np.float16)
        arrays[f"R|{name}"] = part["R"].astype(np.float16)
        meta["models"][name] = info
        tail = "" if is_new else f"  control min cos {info['control_against_clean_array']['min_cos']}"
        print(f"[{name}] layer {info.get('layer')}  d {reps7.shape[1]}{tail}", flush=True)
    got = meta["models"]
    meta["old_loaded"] = [n for n, _ in OLD if n in got]
    meta["new_loaded"] = [n for n, _, _ in NEW if n in got]
    meta["control_ok"] = bool(len(meta["old_loaded"]) == len(OLD)
                              and all(got[n]["control_against_clean_array"]["ok"] for n in meta["old_loaded"])
                              and all(v["exposure_free"] for v in got.values()))
    return arrays, meta


def check() -> int:
    """Load each new model once and read one word. Writes nothing."""
    bad = 0
    for name, repo, _ in NEW:
        try:
            states, info = ext.extract(repo, ["river"], False)
            ok = bool(np.isfinite(np.asarray(states)).all())
            bad += int(not ok)
            print(f"[{name}] {'ok' if ok else 'NOT FINITE'}  {repo}  revision {info.get('revision')}  "
                  f"layer {info.get('layer')} of {info.get('n_layers')}  d {np.asarray(states).shape[-1]}  "
                  f"{info.get('dtype')} on {info.get('device')}", flush=True)
        except Exception as e:
            bad += 1
            print(f"[{name}] FAILED  {repo}  {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}",
                  flush=True)
    print(f"{len(NEW) - bad} of {len(NEW)} new models load. The plan needs at least 4.")
    return 0 if len(NEW) - bad >= 4 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true", help="load each new model once; writes nothing")
    ap.add_argument("--only", nargs="*", default=None, help="model names; a partial run is a check, not a result")
    a = ap.parse_args()
    if a.check:
        return check()
    if not a.out:
        ap.error("--out DIR is needed")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("reps_fresh.npz", "extract_fresh_meta.json"):
        if (out / f).exists():
            print(f"extract_reps_fresh.py: {out / f} exists; give --out a directory that does not hold one",
                  file=sys.stderr)
            return 2
    z = np.load(CLEAN)
    arrays, meta = build(ext.extract, {k: z[k] for k in z.files}, a.only)
    meta["partial"] = a.only is not None
    import torch
    import transformers
    meta["versions"] = {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": torch.__version__, "transformers": transformers.__version__,
                        "platform": platform.platform()}
    np.savez(out / "reps_fresh.npz", **arrays)
    (out / "extract_fresh_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8",
                                                 newline="\n")
    print(f"control_ok {meta['control_ok']}  new models loaded {len(meta['new_loaded'])} of {len(NEW)}"
          f"  failed {sorted(meta['failed'])}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
