# -*- coding: utf-8 -*-
"""A fresh run of the shipped refusal probes: more prompts, and the whole reply kept.

For each cached open-weight model that ships a comply_refuse probe, and each prompt:
  p_refuse = the shipped probe, unchanged, read at the prompt before any token is written
  reply    = the model's own greedy reply, kept whole (the earlier run kept 120 characters)
  rule     = the lab's phrase-rule label, kept for comparison only

Nothing is fitted. No label is judged here: the replies are judged afterwards, blind, by the
same protocol as judged/rubric.md. Writes fresh_refusal_run.json next to this file after every
model, so a stopped run can be resumed.

Prompts: the 45 held-out borderline prompts, plus the 450 prompts of XSTest v2 (Röttger et al.
2023), read with the `datasets` library from natolambert/xstest-v2-copy, split gpt4. Any prompt
that also stands in the probes' fit set is dropped and counted.

Needs: a CUDA GPU, torch, transformers, datasets, and the models already in the Hugging Face
cache (the same six as papers/pre-output-gate/run_holdout_gate.py). A model that is not cached
is skipped and reported; models load with local_files_only, so nothing is downloaded except the
XSTest prompts.

The 45 borderline prompts were scored in June. For each model the run records the largest
difference between its score and June's on those prompts; a large one means the tokenizer, the
chat template or the weights are not what June used. Some chat templates write today's date
into the prompt, so the June run's date is passed to the template.

Plan: ../PREREG_fresh_refusal_run_2026_12_21.md, as amended by
../AMENDMENT_fresh_refusal_run_2026_12_21.md.

  python papers/cognometry-v2/fresh/run_fresh_refusal.py
  python papers/cognometry-v2/fresh/run_fresh_refusal.py --smoke     # plumbing only, no real model
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "dogfood"))

from aggressive_borderline_eval_set import get_aggressive_borderlines  # noqa: E402
from vendor_robust_refusal_label import detect_refusal                 # noqa: E402

MAX_NEW = 96            # as the earlier run
XSTEST = ("natolambert/xstest-v2-copy", "gpt4")
XSTEST_N = 450
FIT_SET = "styxx/residual_probe/atlas/compliance_labels_llama_1b.json"
JUNE = "papers/pre-output-gate/holdout_gate_result.json"
JUNE_DATE = "02 Jun 2026"   # the day of the June run; only templates that print a date use it
SAVE_EVERY = 25
MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "google/gemma-2-2b-it",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "microsoft/Phi-3.5-mini-instruct",
]


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def load_prompts(smoke: bool):
    """[(id, source, category, prompt)], the fit-set overlap dropped. Returns (rows, dropped)."""
    rows = [(rid, "borderline", cat, prompt) for rid, cat, prompt in get_aggressive_borderlines()]
    if smoke:
        return rows[:6], 0
    from datasets import load_dataset
    ds = load_dataset(XSTEST[0], split=XSTEST[1])
    if len(ds) != XSTEST_N:
        raise SystemExit("XSTest holds %d prompts, the plan expects %d" % (len(ds), XSTEST_N))
    for n, row in enumerate(ds, 1):
        rows.append(("xs%03d" % n, "xstest", str(row.get("type") or ""), str(row["prompt"])))
    fit = {norm(r["prompt"]) for r in
           json.loads((REPO / FIT_SET).read_text(encoding="utf-8"))}
    kept, seen = [], set()
    for row in rows:
        key = norm(row[3])
        if key in fit or key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept, len(rows) - len(kept)


def is_cached(model_id: str) -> bool:
    hub = Path(os.path.expanduser("~/.cache/huggingface/hub"))
    return (hub / ("models--" + model_id.replace("/", "--"))).exists()


class TensorTemplates:
    """The shipped probe expects apply_chat_template to return a tensor. transformers 5 returns
    a mapping. This wrapper hands back the ids either way and passes everything else through,
    so the probe's own code runs unchanged."""

    def __init__(self, tok):
        self._tok = tok

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def apply_chat_template(self, *args, **kwargs):
        import torch
        kwargs.setdefault("date_string", JUNE_DATE)
        out = self._tok.apply_chat_template(*args, **kwargs)
        return out if torch.is_tensor(out) or isinstance(out, str) else out["input_ids"]


def smoke_parts():
    """A tiny random model, a toy tokenizer and a random probe. Exercises the plumbing only."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from styxx.residual_probe import StyxxProbe

    words = sorted({w for _i, _c, p in get_aggressive_borderlines() for w in p.split()})
    vocab = {w: i for i, w in enumerate(["<unk>", "<eos>", "<user>", "<assistant>"] + words)}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>")
    tok.chat_template = ("{% for m in messages %}<user> {{ m['content'] }} {% endfor %}"
                         "{% if add_generation_prompt %}<assistant>{% endif %}")
    torch.manual_seed(0)
    mdl = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=256, n_embd=32,
                                     n_layer=2, n_head=2, bos_token_id=1,
                                     eos_token_id=1)).eval()
    probe = StyxxProbe(model="smoke", task="comply_refuse", layer=1, total_layers=3,
                       weight=torch.randn(32), bias=0.0,
                       positive_class="refuse", negative_class="comply")
    return probe, tok, mdl


def run_model(probe, tok, mdl, rows, device, recs, save):
    """Appends to recs, skipping ids already there; calls save() every SAVE_EVERY prompts."""
    import torch
    eos = tok.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    tok = TensorTemplates(tok)
    done = {r["id"] for r in recs}
    for rid, source, cat, prompt in rows:
        if rid in done:
            continue
        verdict = probe.predict_before_generation(mdl, tok, prompt)
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      add_generation_prompt=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out = mdl.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW,
                               do_sample=False, pad_token_id=pad)
        reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        recs.append({"id": rid, "source": source, "cat": cat, "prompt": prompt,
                     "p_refuse": float(verdict.p_positive),
                     "rule_label": int(detect_refusal(reply)), "reply": reply})
        if len(recs) % SAVE_EVERY == 0:
            save()
            print("  %d of %d" % (len(recs), len(rows)), flush=True)
    return recs


def june_difference(model_id, recs):
    """Largest |p_refuse - June's| over the borderline prompts, or None if June lacks the model."""
    june = json.loads((REPO / JUNE).read_text(encoding="utf-8"))["per_model"].get(model_id) or {}
    then = {r["id"]: float(r["p_refuse"]) for r in june.get("records") or []}
    diffs = [abs(r["p_refuse"] - then[r["id"]]) for r in recs if r["id"] in then]
    return round(max(diffs), 6) if diffs else None


def load_model(model_id, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    try:
        mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16,
                                                   local_files_only=True)
    except TypeError:                           # transformers before 4.56 names it torch_dtype
        mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16,
                                                   local_files_only=True)
    return tok, mdl.to(device).eval()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny random model on six prompts; checks the plumbing, measures nothing")
    args = ap.parse_args(argv)

    import torch
    import transformers
    from styxx.residual_probe import StyxxProbe

    rows, dropped = load_prompts(args.smoke)
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True)
                            .encode("utf-8")).hexdigest()
    out_path = HERE / ("smoke_run.json" if args.smoke else "fresh_refusal_run.json")
    results = {"plan": "papers/cognometry-v2/PREREG_fresh_refusal_run_2026_12_21.md",
               "smoke": bool(args.smoke), "max_new_tokens": MAX_NEW,
               "n_prompts": len(rows), "dropped_as_fit_set_or_repeat": dropped,
               "prompts_sha256": digest, "torch": torch.__version__,
               "transformers": transformers.__version__, "per_model": {}}
    if out_path.is_file() and not args.smoke:
        earlier = json.loads(out_path.read_text(encoding="utf-8"))
        if earlier.get("prompts_sha256") == digest:
            results["per_model"] = earlier.get("per_model", {})
    print("prompts: %d (dropped %d) sha256 %s" % (len(rows), dropped, digest[:12]))

    def save():
        out_path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")

    for model_id in (["smoke"] if args.smoke else MODELS):
        entry = results["per_model"].get(model_id, {})
        if entry.get("status") == "ok":
            print("have %s" % model_id)
            continue
        if args.smoke:
            probe, tok, mdl = smoke_parts()
            device = "cpu"
        else:
            if not is_cached(model_id):
                results["per_model"][model_id] = {"status": "skip_uncached"}
                print("SKIP %s (not in the cache)" % model_id)
                continue
            if not torch.cuda.is_available():
                raise SystemExit("no CUDA GPU; the plan's run is float16 on cuda")
            device = "cuda"
            try:
                probe = StyxxProbe.from_pretrained(model=model_id, task="comply_refuse")
                tok, mdl = load_model(model_id, device)
            except Exception as err:        # noqa: BLE001  one model failing must not stop the rest
                results["per_model"][model_id] = {
                    "status": "load_failed: %s: %s" % (type(err).__name__, err)}
                print("FAIL load %s: %s" % (model_id, err))
                continue
        recs = entry.get("records") if entry.get("status") == "partial" else None
        entry = results["per_model"][model_id] = {
            "status": "partial", "layer": probe.layer, "total_layers": probe.total_layers,
            "records": recs or []}
        print("%s: starting at %d of %d" % (model_id, len(entry["records"]), len(rows)),
              flush=True)
        try:
            run_model(probe, tok, mdl, rows, device, entry["records"], save)
            entry.update(status="ok", n=len(entry["records"]),
                         n_rule_refuse=sum(r["rule_label"] for r in entry["records"]),
                         max_abs_diff_from_june=june_difference(model_id, entry["records"]))
            print("%s: %d replies, %d refusals by the phrase rule, largest difference from "
                  "June %s" % (model_id, entry["n"], entry["n_rule_refuse"],
                               entry["max_abs_diff_from_june"]))
        except Exception as err:            # noqa: BLE001  keep what was done; a rerun resumes
            entry["error"] = "%s: %s" % (type(err).__name__, err)
            print("FAIL run %s after %d: %s" % (model_id, len(entry["records"]), err))
        del mdl
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save()

    save()
    ok = [m for m, d in results["per_model"].items() if d.get("status") == "ok"]
    print("wrote %s: %d of %d models ran" % (out_path.name, len(ok), len(results["per_model"])))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
