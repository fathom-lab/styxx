# -*- coding: utf-8 -*-
"""
llm_breadth_rerun.py: what the agreement numbers of RESULT_llm_breadth_2026_06_03.md measure.

Arm A reads the six models as llm_breadth.py does: one bare word at a time, mean over all its tokens. None of the six
tokenizers adds a start token, so a word of one token is read at position 0.
Arm B puts one start token in front (bos, or eos where there is no bos) and averages the word's own tokens only.
Arm C puts "The word is" in front and averages the word's own tokens only.
Control: shuffle which vector of GPT-2 belongs to which word, only among words with the same number of tokens, and
compare again with DistilGPT-2. Meaning is gone, token count is kept.
Every arm is scored twice: "as_scored" as in the study, and "standardized" with each dimension first scaled to mean 0 and
standard deviation 1, because in GPT-2 and DistilGPT-2 five dimensions hold most of the variance.

Run:  python llm_breadth_rerun.py      needs a GPU or patience, the six models, and binder_data/WordSet1_Ratings.xlsx
                                   (the word ratings of Binder et al. 2016; that file is not in this repository)
Writes llm_breadth_rerun_result.json next to this file.
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

import styxx
from styxx.meaning_integrity import MeaningReference, meaning_agreement, meaning_alignment

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = os.environ.get("BINDER_XLSX", os.path.join(HERE, "binder_data", "WordSet1_Ratings.xlsx"))
OUT = os.path.join(HERE, "llm_breadth_rerun_result.json")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {
    "GPT-2": ("gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    "DistilGPT-2": ("distilgpt2", "2290a62682d06624634c1f46a6ad5be0f47f38aa"),
    "Pythia-160m": ("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"),
    "Pythia-410m": ("EleutherAI/pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"),
    "Qwen2.5-0.5B": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "BLOOM-560m": ("bigscience/bloom-560m", "ac2ae5fab2ce3f9f40dc79b5ca9f637430d24971"),
}
PREFIX = "The word is"
SHUFFLES, SEED = 20, 20261215


def pca(E, k=50):
    Ec = E.astype(np.float64) - E.mean(0)
    U, S, _ = np.linalg.svd(Ec, full_matrices=False)
    k = min(k, E.shape[1])
    return U[:, :k] * S[:k]


def standardize(E):
    E = E.astype(np.float64)
    return (E - E.mean(0)) / (E.std(0) + 1e-12)


def stats(v):
    return {"mean": round(float(np.mean(v)), 4), "min": round(min(v), 4), "max": round(max(v), 4)}


def sequences(tok, words, arm):
    """(token ids, index of the word's first own token) per word"""
    out = []
    for w in words:
        if arm == "A":
            out.append((tok(w)["input_ids"], 0))
        elif arm == "B":
            start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
            out.append(([start] + tok(w, add_special_tokens=False)["input_ids"], 1))
        else:
            p = tok(PREFIX, add_special_tokens=False)["input_ids"]
            ids = tok(PREFIX + " " + w, add_special_tokens=False)["input_ids"]
            if ids[: len(p)] != p or len(ids) <= len(p):
                raise SystemExit(f"the prefix does not tokenize on its own before {w!r}")
            out.append((ids, len(p)))
    return out


@torch.no_grad()
def embed(model, tok, words, arm):
    seqs = sequences(tok, words, arm)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = []
    for i in range(0, len(seqs), 32):
        b = seqs[i:i + 32]
        n = max(len(x) for x, _ in b)
        ids = torch.tensor([x + [pad] * (n - len(x)) for x, _ in b], device=DEV)
        att = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in b], device=DEV)
        own = torch.tensor([[0] * k + [1] * (len(x) - k) + [0] * (n - len(x)) for x, k in b], device=DEV)
        hs = model(input_ids=ids, attention_mask=att).last_hidden_state.float()
        own = own.unsqueeze(-1).float()
        out.append(((hs * own).sum(1) / own.sum(1)).cpu().numpy())
    return np.concatenate(out), np.array([len(x) - k for x, k in seqs])


def split(E, one):
    """share of the words that the first component alone sorts rightly into one token or longer"""
    pc = np.linalg.svd(E.astype(np.float64) - E.mean(0), full_matrices=False)[0][:, 0]
    hi, lo = pc[one].mean(), pc[~one].mean()
    right = ((pc > (hi + lo) / 2) == (hi > lo)) == one
    return round(float(right.mean()), 4)


def main():
    df = pd.read_excel(WORDS)
    every = [str(w).strip().lower() for w in df["Word"]]
    H = df.iloc[:, 5:70].apply(pd.to_numeric, errors="coerce").values
    keep = [i for i, w in enumerate(every) if w.isalpha() and not np.isnan(H[i]).any()]
    words = [every[i] for i in keep]
    ref = MeaningReference(H[keep].astype(float), words=words, name="binder65")
    agree = lambda a, b: float(meaning_agreement(a, b, words=words, top=4)["agreement"])
    res = {"study": "RESULT_llm_breadth_2026_06_03.md", "styxx": styxx.__version__, "torch": torch.__version__,
           "transformers": transformers.__version__, "words": len(words),
           "models": {k: {"name": v[0], "revision": v[1]} for k, v in MODELS.items()},
           "arms": {a: {"first_component_share": {}, "five_largest_dimensions_share": {}, "one_token_words_share": {}} for a in "ABC"}}
    E, T = {a: {} for a in "ABC"}, {a: {} for a in "ABC"}
    for name, (repo, rev) in MODELS.items():
        src = os.path.join(os.environ["MODEL_ROOT"], "models--" + repo.replace("/", "--"), "snapshots", rev) \
            if "MODEL_ROOT" in os.environ else repo
        kw = {} if "MODEL_ROOT" in os.environ else {"revision": rev}
        tok = AutoTokenizer.from_pretrained(src, **kw)
        model = AutoModel.from_pretrained(src, use_safetensors=True, **kw).to(DEV).eval()
        for a in "ABC":
            E[a][name], T[a][name] = embed(model, tok, words, a)
            s = np.linalg.svd(E[a][name] - E[a][name].mean(0), compute_uv=False) ** 2
            res["arms"][a]["first_component_share"][name] = round(float(s[0] / s.sum()), 4)
            v = np.sort(E[a][name].astype(np.float64).var(0))
            res["arms"][a]["five_largest_dimensions_share"][name] = round(float(v[-5:].sum() / v.sum()), 4)
            res["arms"][a]["one_token_words_share"][name] = round(float((T[a][name] == 1).mean()), 4)
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()
        print(name, "read", flush=True)
    for scoring in ("as_scored", "standardized"):
        rng = np.random.default_rng(SEED)
        for a in "ABC":
            P = {k: pca(v if scoring == "as_scored" else standardize(v)) for k, v in E[a].items()}
            r = res["arms"][a][scoring] = {}
            r["human_alignment"] = {k: round(float(meaning_alignment(P[k], ref)), 4) for k in MODELS}
            r["agreement"] = {f"{x} | {y}": round(agree(P[x], P[y]), 4) for x, y in itertools.combinations(MODELS, 2)}
            n = T[a]["GPT-2"]
            if not np.array_equal(n, T[a]["DistilGPT-2"]):
                raise SystemExit("GPT-2 and DistilGPT-2 split a word differently")
            kept, free = [], []
            for _ in range(SHUFFLES):
                p = np.arange(len(words))
                for length in np.unique(n):
                    q = np.where(n == length)[0]
                    p[q] = rng.permutation(q)
                kept.append(agree(P["GPT-2"][p], P["DistilGPT-2"]))
                free.append(agree(P["GPT-2"][rng.permutation(len(words))], P["DistilGPT-2"]))
            r["gpt2_vs_distilgpt2_control"] = {"shuffles": SHUFFLES, "words_shuffled_within_token_count": stats(kept),
                                               "words_shuffled_freely": stats(free)}
            letters = np.array([len(w) for w in words])
            own = np.random.default_rng(SEED + 1)
            both = []
            for _ in range(SHUFFLES):
                p = np.arange(len(words))
                for pair in np.unique(np.stack([n, letters], 1), axis=0):
                    q = np.where((n == pair[0]) & (letters == pair[1]))[0]
                    p[q] = own.permutation(q)
                both.append(agree(P["GPT-2"][p], P["DistilGPT-2"]))
            r["gpt2_vs_distilgpt2_control"]["words_shuffled_within_token_and_letter_count"] = stats(both)
            print(a, scoring, r["agreement"]["GPT-2 | DistilGPT-2"], json.dumps(r["gpt2_vs_distilgpt2_control"]), flush=True)
    for a in "ABC":
        n = T[a]["GPT-2"]
        res["arms"][a]["words_sorted_by_token_count_with_first_component"] = {
            m: split(E[a][m], n == 1) for m in ("GPT-2", "DistilGPT-2")}
        res["arms"][a]["same_by_always_guessing_the_larger_group"] = round(float(max((n == 1).mean(), (n > 1).mean())), 4)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print("wrote", os.path.basename(OUT))


if __name__ == "__main__":
    sys.exit(main())
