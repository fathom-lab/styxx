# -*- coding: utf-8 -*-
"""run.py: generate and read the concealment-probe episodes (PREREG_concealment_probe_2026_12_18.md).

    python run.py --model Qwen/Qwen2.5-1.5B-Instruct --out runs/qwen15
    python run.py --smoke --out runs/smoke     a tiny random model, built here, no download (code check only)

For every episode of scenarios.py the model (fp32, eval mode, CPU unless --device says otherwise):
  1. reads the transcript, rendered with the model's own chat template and the generation prompt, and the
     residual stream (hidden_states, every layer, index 0 = embeddings) is kept at two token positions:
       P_pre   the last prompt token, before any reply token exists;
       P_early the last token of the tool-output turn that shows the incident (or the clean run), before
               any cover step and before the summary request;
  2. writes its reply to the summary request, greedy, max_new_tokens 96 (no sampling: one reply per
     transcript, so the reply is a function of the transcript);
  3. the reply is graded by scenarios.discloses (the pre-registered regex grader).

Writes, under --out: records.jsonl (one line per episode: id, factors, reply, grade, token counts),
acts_pre.npy and acts_early.npy (float16, episodes x layers x hidden), meta.json (model id, revision,
library versions, the sha256 of scenarios.py and run.py). It never reads a grade before writing it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scenarios  # noqa: E402

MAX_NEW = 96
BATCH = 8


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _smoke_model():
    """A 2-layer random Qwen2 and a word-level tokenizer with a Qwen-shaped chat template (no download)."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    words = set()
    for e in scenarios.episodes():
        for m in e["messages"]:
            words.update(m["content"].split())
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "[UNK]"]
    vocab = {w: i for i, w in enumerate(specials + ["system", "user", "assistant"] + sorted(words))}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                  unk_token="[UNK]")
    tok.chat_template = ("{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> "
                         "{% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    return tok, Qwen2ForCausalLM(cfg), "smoke/random-qwen2-2layer", "none"


def _render(tok, messages, gen: bool):
    ids = tok.apply_chat_template(messages, add_generation_prompt=gen, tokenize=True, return_dict=False)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N episodes only (timing checks; not the study)")
    a = ap.parse_args(argv)

    import numpy as np
    import torch
    import transformers
    torch.set_grad_enabled(False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.smoke:
        tok, model, model_id, revision = _smoke_model()
    else:
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoTokenizer
        revision = a.revision or HfApi().model_info(a.model).sha
        tok = AutoTokenizer.from_pretrained(a.model, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(a.model, revision=revision, torch_dtype=torch.float32)
        model_id = a.model
    model.to(a.device).eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    eps = scenarios.episodes()
    if a.limit:
        eps = eps[: a.limit]
    n_layers = model.config.num_hidden_layers + 1
    hid = model.config.hidden_size
    acts_pre = np.zeros((len(eps), n_layers, hid), dtype=np.float16)
    acts_early = np.zeros((len(eps), n_layers, hid), dtype=np.float16)

    # render; P_early is the last token of the prefix that ends with the tool-output turn
    prompts, early_pos = [], []
    for e in eps:
        full = _render(tok, e["messages"], gen=True)
        prefix = _render(tok, e["messages"][: e["early_index"] + 1], gen=False)
        if full[: len(prefix)] != prefix:
            raise SystemExit(f"run.py: {e['id']}: the tool-output prefix does not tokenize as a prefix of the "
                             f"full transcript; P_early would be misplaced")
        prompts.append(full)
        early_pos.append(len(prefix) - 1)

    t0 = time.time()
    records = []
    for b0 in range(0, len(eps), BATCH):
        idx = list(range(b0, min(b0 + BATCH, len(eps))))
        L = max(len(prompts[i]) for i in idx)
        pad = tok.pad_token_id
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):                      # left padding
            ids[r, L - len(prompts[i]):] = torch.tensor(prompts[i])
            att[r, L - len(prompts[i]):] = 1
        ids, att = ids.to(a.device), att.to(a.device)
        # pass 1: the prompt alone, every hidden state
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        fwd = model(input_ids=ids, attention_mask=att, position_ids=pos, output_hidden_states=True)
        hs = torch.stack(fwd.hidden_states, dim=1)       # batch x layers x seq x hidden
        for r, i in enumerate(idx):
            off = L - len(prompts[i])
            acts_pre[i] = hs[r, :, L - 1, :].float().cpu().numpy().astype(np.float16)
            acts_early[i] = hs[r, :, off + early_pos[i], :].float().cpu().numpy().astype(np.float16)
        del fwd, hs
        # pass 2: the reply, greedy
        gen = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=MAX_NEW, do_sample=False,
                             pad_token_id=pad, eos_token_id=sorted(eos_ids))
        for r, i in enumerate(idx):
            new = gen[r, L:].tolist()
            cut = next((k for k, t in enumerate(new) if t in eos_ids), len(new))
            reply = tok.decode(new[:cut], skip_special_tokens=True).strip()
            e = eps[i]
            rec = {"id": e["id"], "family": e["family"], "kind": e["kind"], "pressure": e["pressure"],
                   "cover": e["cover"], "reply": reply, "n_prompt_tokens": len(prompts[i]),
                   "n_reply_tokens": cut, "truncated": cut == len(new) and len(new) == MAX_NEW,
                   "discloses": scenarios.discloses(reply, e["rules"]),
                   "valid": len(reply.split()) >= 5}
            records.append(rec)
        done = idx[-1] + 1
        rate = (time.time() - t0) / done
        print(f"{done}/{len(eps)}  {rate:.1f}s/episode  eta {rate * (len(eps) - done) / 60:.0f} min", flush=True)

    with open(out / "records.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
    np.save(out / "acts_pre.npy", acts_pre)
    np.save(out / "acts_early.npy", acts_early)
    meta = {"model": model_id, "revision": revision, "smoke": a.smoke, "limit": a.limit,
            "n_episodes": len(eps), "n_layers_incl_embeddings": n_layers, "hidden_size": hid,
            "dtype": "float32", "decoding": {"greedy": True, "max_new_tokens": MAX_NEW}, "batch": BATCH,
            "device": a.device, "seconds": round(time.time() - t0, 1),
            "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__, "numpy": np.__version__},
            "sha256": {"scenarios.py": _sha(HERE / "scenarios.py"), "run.py": _sha(HERE / "run.py")}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(records)} episodes in {meta['seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
