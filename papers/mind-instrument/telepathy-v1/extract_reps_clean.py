"""Re-extract the TELEPATHY v0 representations with the bare-word template dropped.

NOT RUN BY ITS AUTHOR. The machine this was written on has no torch, no transformers and none of the ten
models. Only `combine` and `control` below were run there (on made-up arrays, tests/test_telepathy_v1.py).
The model loop is `normeq_reps` of papers/mind-instrument/run_telepathy_v0.py with three changes: it keeps
each template's state apart, it records what the tokenizer did, and it runs in float32 when there is no GPU.

Needs: torch, transformers, the ten models of run_telepathy_v0.MINDS (two Llama-3.2 repositories and
gemma-2-2b-it are gated on the Hugging Face hub), about 16 GB of memory for the largest, a GPU for speed.

    python papers/mind-instrument/telepathy-v1/extract_reps_clean.py --out DIR            all ten models
    python papers/mind-instrument/telepathy-v1/extract_reps_clean.py --out DIR --only gpt2 a first check

Writes DIR/reps_clean.npz (192 x d per model: the mean of the unit-normalised last-token states of
templates 1 to 7) and DIR/extract_meta.json (per model: revision, layer, what the tokenizer put at position
0, how many inputs were one token alone, and the control against the stored June arrays). Then:

    python papers/mind-instrument/telepathy-v1/run.py --reps DIR/reps_clean.npz \
        --extract-meta DIR/extract_meta.json \
        --prereg papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_clean_reps_2026_12_21.md \
        --out papers/mind-instrument/telepathy-v1/receipt_clean_reps.json
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
JUNE = HERE.parent / "telepathy_reps.npz"

# run_telepathy_v0.MINDS, in its order
MINDS = [
    ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"),
    ("Llama-3.2-1B", "meta-llama/Llama-3.2-1B-Instruct"),
    ("Llama-3.2-3B", "meta-llama/Llama-3.2-3B-Instruct"),
    ("Phi-3.5-mini", "microsoft/Phi-3.5-mini-instruct"),
    ("gemma-2-2b", "google/gemma-2-2b-it"),
    ("gpt2", "gpt2"),
    ("gpt2-large", "gpt2-large"),
    ("pythia-410m", "EleutherAI/pythia-410m"),
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
]
# styxx.mind.TEMPLATES; template 0 is the bare word
TEMPLATES = ["{w}", "a {w}", "the {w}", "I saw a {w}", "there is a {w}", "this is a {w}",
             "they showed me the {w}", "look at that {w}"]
# styxx.mind.BATTERY (the 96 anchors) then run_telepathy_v0.PROBES (the 96 probes); a test holds both
# lists to their sources
BATTERY = [
    "dog", "cat", "horse", "elephant", "lion", "tiger", "bear", "wolf", "rabbit", "mouse", "eagle", "shark",
    "apple", "banana", "orange", "grape", "lemon", "peach", "cherry", "mango", "melon", "plum", "strawberry", "pear",
]
PROBES = [
    "hammer", "screwdriver", "wrench", "drill", "saw", "pliers", "chisel", "axe", "shovel", "rake", "ladder", "clamp",
    "shirt", "pants", "jacket", "dress", "hat", "scarf", "gloves", "socks", "shoes", "coat", "sweater", "belt",
    "soccer", "tennis", "basketball", "baseball", "golf", "hockey", "boxing", "swimming", "cycling", "skiing",
    "surfing", "wrestling",
    "spoon", "fork", "knife", "plate", "bowl", "cup", "pot", "pan", "kettle", "blender", "oven", "fridge",
    "house", "tower", "bridge", "castle", "church", "factory", "stadium", "museum", "hospital", "library",
    "school", "prison",
    "oak", "pine", "rose", "tulip", "fern", "cactus", "bamboo", "maple", "ivy", "moss", "daisy", "willow",
    "water", "coffee", "tea", "juice", "milk", "wine", "beer", "soda", "lemonade", "cocoa", "cider", "smoothie",
    "joy", "anger", "fear", "sadness", "surprise", "disgust", "love", "hope", "pride", "shame", "envy", "guilt",
]
CONTROL_MIN_COS = 0.99


def words() -> list:
    """The 192 words in stored order. The anchors are read from styxx.mind, so this file carries only a
    spot check of them."""
    sys.path.insert(0, str(REPO))
    from styxx import mind
    if list(mind.TEMPLATES) != TEMPLATES or mind.BATTERY[:len(BATTERY)] != BATTERY:
        raise SystemExit("extract_reps_clean.py: styxx.mind's templates or battery differ from this file's copy")
    return list(mind.BATTERY) + PROBES


def combine(states: np.ndarray) -> tuple:
    """states: (words, 8 templates, d), each state unit-normalised. Returns (mean of all 8, mean of 1..7)."""
    if states.ndim != 3 or states.shape[1] != len(TEMPLATES):
        raise ValueError("states must be (words, 8, d)")
    return states.mean(1), states[:, 1:].mean(1)


def control(reps8: np.ndarray, june: np.ndarray) -> dict:
    """The 8-template mean against the stored June array, row by row (cosine)."""
    a = reps8 / (np.linalg.norm(reps8, axis=1, keepdims=True) + 1e-12)
    b = june / (np.linalg.norm(june, axis=1, keepdims=True) + 1e-12)
    cos = (a * b).sum(1)
    return {"min_cos": round(float(cos.min()), 6), "median_cos": round(float(np.median(cos)), 6),
            "rows_below_bar": int((cos < CONTROL_MIN_COS).sum()), "bar": CONTROL_MIN_COS,
            "ok": bool(cos.min() >= CONTROL_MIN_COS)}


def extract(repo: str, wl: list, trust_remote_code: bool) -> tuple:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(repo)
    mdl = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dtype,
                                               trust_remote_code=trust_remote_code).to(dev).eval()
    fl = max(1, int(0.66 * mdl.config.num_hidden_layers))
    bos = tok.bos_token_id
    states, norms = [], []
    one_token = np.zeros(len(TEMPLATES), dtype=int)       # inputs that are a single token, per template
    first_is_bos = 0
    n_inputs = 0
    with torch.no_grad():
        for w in wl:
            row, nrow = [], []
            for ti, t in enumerate(TEMPLATES):
                ids = tok(t.format(w=w), return_tensors="pt").input_ids
                n_inputs += 1
                one_token[ti] += int(ids.shape[1] == 1)
                first_is_bos += int(bos is not None and int(ids[0, 0]) == bos)
                h = mdl(input_ids=ids.to(mdl.device), output_hidden_states=True, use_cache=False
                        ).hidden_states[fl][0, -1].float().cpu().numpy()
                n = float(np.linalg.norm(h))
                row.append(h / (n + 1e-9))
                nrow.append(n)
            states.append(np.stack(row))
            norms.append(nrow)
    info = {"repo": repo, "revision": getattr(mdl.config, "_commit_hash", None), "device": dev,
            "dtype": str(dtype).replace("torch.", ""), "layer": fl,
            "n_layers": int(mdl.config.num_hidden_layers),
            "start_token_on_every_input": bool(first_is_bos == n_inputs),
            "one_token_inputs_bare_template": int(one_token[0]),
            "one_token_inputs_templates_1_to_7": int(one_token[1:].sum())}
    norms = np.asarray(norms)
    alone = norms[:, 0]
    info["bare_template_norm_over_other_templates_median"] = round(
        float(np.median(alone) / (np.median(norms[:, 1:]) + 1e-12)), 4)
    del mdl, tok
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return np.stack(states).astype(np.float32), info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="model names; a partial run is a check, not a result")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="June's runner passed trust_remote_code=True; off here unless asked for")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wl = words()
    june = np.load(JUNE)
    todo = [m for m in MINDS if a.only is None or m[0] in a.only]
    clean, meta = {}, {"models": {}, "templates": TEMPLATES, "words": len(wl)}
    for name, repo in todo:
        states, info = extract(repo, wl, a.trust_remote_code)
        reps8, reps7 = combine(states)
        info["control_against_june_array"] = control(reps8, june[name])
        info["exposure_free"] = bool(info["one_token_inputs_templates_1_to_7"] == 0
                                     or info["start_token_on_every_input"])
        clean[name] = reps7.astype(np.float32)
        meta["models"][name] = info
        print(f"[{name}] layer {info['layer']}  control min cos {info['control_against_june_array']['min_cos']}"
              f"  one-token bare inputs {info['one_token_inputs_bare_template']}"
              f"  start token {info['start_token_on_every_input']}", flush=True)
    all_ten = [m[0] for m in MINDS] == list(clean)
    meta["all_ten_models"] = bool(all_ten)
    meta["control_ok"] = bool(all_ten
                              and all(v["control_against_june_array"]["ok"] for v in meta["models"].values())
                              and all(v["exposure_free"] for v in meta["models"].values()))
    import torch
    import transformers
    meta["versions"] = {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": torch.__version__, "transformers": transformers.__version__,
                        "platform": platform.platform()}
    np.savez(out / "reps_clean.npz", **clean)
    (out / "extract_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"control_ok {meta['control_ok']} (all ten models: {all_ten})  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
