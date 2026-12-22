"""TELEPATHY v1, rows back: which bare-word inputs were one token alone. Run once, before the plan was sealed.

    python papers/mind-instrument/telepathy-v1/build_one_token_masks.py [--out FILE]

Needs transformers and the ten tokenizers in the local cache. No model is loaded and nothing is downloaded:
the hub is switched off before transformers is imported, and each tokenizer is opened from its cached
snapshot folder, at the revision that extract_meta.json records. (Given a repository name, transformers
4.57 asks the hub for the repository's tags while it loads a large tokenizer; given a folder it does not.)
Writes one_token_masks.json beside this file (or FILE).

For each of the ten models, in extract_reps_clean.MINDS order: the number of tokens of each of the 192
bare-word inputs, tokenized as extract_reps_clean.extract does (the tokenizer called on
TEMPLATES[0].format(w=w), special tokens as the tokenizer adds them), and whether the first token of every
one of them is the tokenizer's start token. A row is a position-0 row when its input is one token: the last
token is then the token at position 0. Where a tokenizer puts a start token before the text, no input is
one token.

It refuses to write unless its counts equal what the extraction recorded for every model
(extract_meta.json: one_token_inputs_bare_template), and unless a model whose extraction saw a start token
on every input shows one on every bare input here.
"""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse  # noqa: E402
import json      # noqa: E402
import sys       # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import extract_reps_clean as ex  # noqa: E402  (the word list, the templates, the ten repositories)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "one_token_masks.json"))
    a = ap.parse_args()
    import tokenizers
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    meta = json.loads((HERE / "extract_meta.json").read_text(encoding="utf-8"))["models"]
    wl = ex.words()
    bare = ex.TEMPLATES[0]
    out = {"what": "for each model: tokens per bare-word input and the rows whose input is one token alone",
           "made_by": "build_one_token_masks.py",
           "versions": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
           "template": bare, "words": len(wl), "models": {}}
    bad = []
    for name, repo in ex.MINDS:
        rev = meta[name]["revision"]
        tok = AutoTokenizer.from_pretrained(snapshot_download(repo, revision=rev, local_files_only=True))
        bos = tok.bos_token_id
        counts, first_is_bos = [], 0
        for w in wl:
            ids = tok(bare.format(w=w)).input_ids
            counts.append(len(ids))
            first_is_bos += int(bos is not None and ids[0] == bos)
        rows = [i for i, c in enumerate(counts) if c == 1]
        start = bool(first_is_bos == len(wl))
        out["models"][name] = {"repo": repo, "revision": rev, "start_token_on_every_bare_input": start,
                               "one_token_rows": rows, "tokens_per_bare_input": counts}
        if len(rows) != meta[name]["one_token_inputs_bare_template"]:
            bad.append(f"{name}: {len(rows)} one-token inputs here, "
                       f"{meta[name]['one_token_inputs_bare_template']} in extract_meta.json")
        if meta[name]["start_token_on_every_input"] and not start:
            bad.append(f"{name}: the extraction saw a start token on every input, this did not")
        if start and rows:
            bad.append(f"{name}: a start token on every input and yet {len(rows)} one-token inputs")
        print(f"{name:14s} start token on every bare input: {start!s:5s}  one-token inputs: {len(rows):3d}"
              f"  (extraction: {meta[name]['one_token_inputs_bare_template']})")
    if bad:
        print("build_one_token_masks.py: not written:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 2
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=1) + "\n")
    print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
