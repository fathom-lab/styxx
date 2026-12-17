# -*- coding: utf-8 -*-
"""
meaning_diff_control.py: can `meaning_diff` call a scrambled model HEALTHY, do its two checks stop it, and how often do
they object to a good pair?

Same six models, word list and three ways of reading as llm_breadth_rerun.py beside this file (one word has no frequency
and is left out). "Scrambled" means: the words of one model are shuffled, but only among words with the same number of
tokens, so each word gets the vector of another word.

Part 1  every model against a copy of itself: with nearly all words scrambled, with a quarter of them scrambled, and exact
Part 2  DistilGPT-2 against GPT-2, as it is and with nearly all words scrambled, also with `matched_agreement`
        Parts 1 and 2 take the vectors as they come and standardized, and ask in three ways: meaning_diff,
        meaning_diff(norm_equalized=False), and meaning_diff_templates, which gets the same reading twice. On
        standardized vectors the last one gives the same score as meaning_diff.
Part 3  15 pairs of models, read in three ways, plain and standardized: does `matched_agreement` rank them more steadily
        than `meaning_agreement` does (on 50 components, as in llm_breadth_rerun.py)? Rule written before the first run,
        which this repository cannot show: STEADIER if it ranks DistilGPT-2 and GPT-2 first in more of the six columns
        AND its mean rank correlation between columns is higher by 0.10 or more.
Part 4  the arrays of vectors stored in this repository: how much of the spread lies on one single direction? The census
        ../../mind-instrument/CENSUS_start_token_exposure_2026_11_10.md asked the same of them, with the same filter.
        The limit of 70% was chosen before this part was added, and this part did not change it.
Part 5  false alarms: pairs of different models that read HEALTHY or DRIFTED, words drawn at random, and labels that
        mean nothing, so every VOID is wrong. The six models are read after a start token and after "The word is"; the
        ten models of two stored files are averaged over the lab's 8 templates, of which one is the bare word. The
        limits of 90 concepts and of four per group were chosen after looking at draws like these.
Part 6  the ten models of those two files, every pair: how many read HEALTHY although they are different models?

Standardized means that every dimension is first brought to the same spread. The erratum beside this file scored with
`meaning_agreement` on 50 components and one word more, so its numbers differ a little from those here.

Run:  python meaning_diff_control.py      needs what llm_breadth_rerun.py needs, and styxx from this repository:
                                          8.1.0 on PyPI has no groups= and no matched_agreement
Writes meaning_diff_control_result.json next to this file.
"""
import itertools
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

import styxx
from llm_breadth_rerun import DEV, MODELS, WORDS, embed, pca, standardize
from styxx.matched_meaning import matched_agreement
from styxx.meaning_diff import ONE_DIRECTION, _without_largest_direction, meaning_diff, meaning_diff_templates
from styxx.meaning_integrity import meaning_agreement

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "meaning_diff_control_result.json")
READINGS = {"A": "word alone", "B": "start token in front", "C": '"The word is" in front'}
TEACHER, COPY, SEED = "GPT-2", "DistilGPT-2", 20261217
CALLS = {"meaning_diff": meaning_diff,
         "norm_equalized=False": lambda X, Y, **k: meaning_diff(X, Y, norm_equalized=False, **k),
         "meaning_diff_templates": lambda X, Y, **k: meaning_diff_templates(np.stack([X, X]), np.stack([Y, Y]), **k)}


def word_list():
    df = pd.read_excel(WORDS)
    words = [str(w).strip().lower() for w in df["Word"]]
    ratings = df.iloc[:, 5:70].apply(pd.to_numeric, errors="coerce").values
    frequency = pd.to_numeric(df["L10 FREQ"], errors="coerce").values
    keep = [i for i, w in enumerate(words) if w.isalpha() and not np.isnan(ratings[i]).any() and np.isfinite(frequency[i])]
    return [words[i] for i in keep], frequency[keep]


def scramble(tokens, share=1.0):
    """an order that moves words only among words of the same token count; with share < 1 only about so many of them"""
    rng, order = np.random.default_rng(SEED), np.arange(len(tokens))
    chosen = np.ones(len(tokens), bool) if share == 1 else rng.random(len(tokens)) < share
    for t in np.unique(tokens):
        i = np.flatnonzero(chosen & (tokens == t))
        order[i] = rng.permutation(i)
    return order


def moved(order):
    return round(float(np.mean(order != np.arange(len(order)))), 3)


def verdicts(X, Y, tokens):
    out = {}
    for call, diff in CALLS.items():
        plain, controlled = diff(X, Y), diff(X, Y, groups=tokens.tolist())
        out[call] = {"agreement": plain.agreement, "verdict": plain.verdict, "reliable": plain.reliable,
                     "verdict_with_groups": controlled.verdict, "left_after_shuffles": controlled.shuffled_in_groups["mean"]}
    return out


def counted(answers):
    """how many do not read BROKEN, how many of those are warned about, and how many `groups` makes VOID"""
    out = {}
    for c in CALLS:
        wrong = {k: r[c] for k, r in answers.items() if r[c]["verdict"] != "BROKEN"}
        void = [k for k, r in wrong.items() if r["verdict_with_groups"] == "VOID"]
        out[c] = {"comparisons": len(answers), "not_BROKEN": len(wrong), "of_these_warned": sum(not r["reliable"] for r in wrong.values()),
                  "of_these_VOID_with_groups": len(void), "VOID_but_not_warned": [k for k in void if wrong[k]["reliable"]]}
    return out


def stored_arrays():
    """every 2-D float array with 20 rows and 32 columns or more in the .npz and .npy files under papers/"""
    papers = Path(__file__).resolve().parents[2]
    out, files = {}, sorted(p for p in papers.rglob("*") if p.suffix in (".npz", ".npy"))
    for p in files:
        loaded = np.load(p, allow_pickle=False)
        for k in (loaded.files if p.suffix == ".npz" else [None]):
            try:
                X = loaded if k is None else loaded[k]
            except ValueError:                                   # an array of Python objects, not numbers
                continue
            if X.ndim == 2 and X.dtype.kind == "f" and X.shape[0] >= 20 and X.shape[1] >= 32 and np.isfinite(X).all():
                name = p.relative_to(papers).as_posix() + ("" if k is None else " | " + k)
                out[name] = [round(_without_largest_direction(X, e)[0], 4) for e in (True, False)]
    top = dict(sorted(out.items(), key=lambda kv: -max(kv[1])))
    flagged = [k for k, v in top.items() if max(v) >= ONE_DIRECTION]
    return {"files": len(files), "arrays": len(out), "limit": ONE_DIRECTION, "flagged": flagged,
            "highest_of_the_others": max(max(v) for k, v in top.items() if k not in flagged), "share_equalized_and_plain": top}


def ten_models():
    """vectors stored in this repository: ten models, averaged over 8 templates, 96 and 192 words"""
    for f in ("normeq_reps.npz", "telepathy_reps.npz"):
        with np.load(Path(__file__).resolve().parents[2] / "mind-instrument" / f) as z:
            yield f"ten models, {f}", {k: z[k].astype(float) for k in z.files}


def different_models():
    out = {}
    for (source, X), equalized in itertools.product(ten_models(), (True, False)):
        r = {f"{a} | {b}": meaning_diff(X[a], X[b], norm_equalized=equalized) for a, b in itertools.combinations(X, 2)}
        low, high = (f(r, key=lambda k: r[k].agreement) for f in (min, max))
        out[source + ("" if equalized else ", norm_equalized=False")] = {
            "pairs": len(r), **{v: sum(x.verdict == v for x in r.values()) for v in ("HEALTHY", "DRIFTED", "BROKEN")},
            "lowest": [low, r[low].agreement], "highest": [high, r[high].agreement]}
    return out


def false_alarms(sources):
    """good pairs: two different models and a verdict other than BROKEN"""
    rng, rows = np.random.default_rng(SEED), []
    for source, X in sources.items():
        total = len(next(iter(X.values())))
        for n, draws in ((10, 60), (20, 60), (50, 10), (90, 10), (180, 3), (400, 1)):
            for _ in range(draws if n <= total else 0):
                i = rng.permutation(total)[:n]
                k = int(rng.integers(2, n // 4 + 1))
                labels = rng.permutation(np.r_[np.arange(k), rng.integers(0, k, n - k)]).tolist()
                for (a, b), (call, diff) in itertools.product(itertools.combinations(X, 2), CALLS.items()):
                    r = diff(X[a][i], X[b][i], groups=labels)
                    void = r.verdict == "VOID"
                    if r.verdict != "BROKEN":                    # a VOID hides whether there was a warning, so ask again
                        rows.append((source, n, call, not (diff(X[a][i], X[b][i]) if void else r).reliable, void))

    def count(keep):
        r = [x for x in rows if keep(x)]
        return {"good_pairs": len(r), "warned": sum(x[3] for x in r), "void": sum(x[4] for x in r)}
    sizes = sorted({x[1] for x in rows})
    each = {f"{v} | {n} words | {c}": count(lambda x: x[:3] == (v, n, c)) for v in sources for n in sizes for c in CALLS}
    return {"total": count(lambda x: True), "by_source": {v: count(lambda x: x[0] == v) for v in sources},
            "by_words_and_call": {f"{n} words, {c}": count(lambda x: x[1:3] == (n, c)) for n in sizes for c in CALLS},
            "everywhere_it_happened": {k: v for k, v in each.items() if v["warned"] or v["void"]}}


def ranks(v):
    return pd.Series(v).rank().values                  # equal scores share their average rank


def main():
    words, frequency = word_list()
    res = {"styxx": f"{styxx.__version__} and the change that came with this file", "words": len(words), "readings": READINGS}
    E, T = {}, {}
    for name, (repo, rev) in MODELS.items():
        src, kw = repo, {"revision": rev}
        if "MODEL_ROOT" in os.environ:
            src, kw = os.path.join(os.environ["MODEL_ROOT"], "models--" + repo.replace("/", "--"), "snapshots", rev), {}
        tok = AutoTokenizer.from_pretrained(src, **kw)
        model = AutoModel.from_pretrained(src, use_safetensors=True, **kw).to(DEV).eval()
        for a in READINGS:
            E[a, name], T[a, name] = embed(model, tok, words, a)
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()

    p1 = res["part_1_copies_of_itself"] = {}
    for (a, reading), scaled, name in itertools.product(READINGS.items(), (False, True), MODELS):
        X, t = standardize(E[a, name]) if scaled else E[a, name], T[a, name]
        most, quarter = scramble(t), scramble(t, 0.25)
        p1[f"{name} | {reading}" + (", standardized" if scaled else "")] = {
            "one_direction_share": round(_without_largest_direction(X, True)[0], 4),
            "nearly all words scrambled": {"moved": moved(most), **verdicts(X[most], X, t)},
            "a quarter scrambled": {"moved": moved(quarter), **verdicts(X[quarter], X, t)},
            "exact copy": verdicts(X, X, t)}

    p2 = res["part_2_copy_and_teacher"] = {}
    for (a, reading), scaled in itertools.product(READINGS.items(), (False, True)):
        X, Y = (standardize(E[a, n]) if scaled else E[a, n] for n in (COPY, TEACHER))
        t = T[a, TEACHER]
        assert (t == T[a, COPY]).all()
        o = scramble(t)
        for what, Z in (("as it is", X), ("scrambled", X[o])):
            r = verdicts(Z, Y, t)
            if not scaled:                                       # it standardizes by itself
                m = matched_agreement(Z, Y, words, frequency=frequency, groups=t.tolist())
                r["matched_agreement"] = {k: m[k] for k in ("agreement", "interval95", "chance", "baselines", "best_baseline")}
            p2[reading + (", standardized" if scaled else "") + " | " + what] = r

    res["parts_1_and_2_counted"] = {
        "nearly all words scrambled": counted({**{k: r["nearly all words scrambled"] for k, r in p1.items()},
                                               **{"the pair | " + k: r for k, r in p2.items() if k.endswith("| scrambled")}}),
        "a quarter scrambled": counted({k: r["a quarter scrambled"] for k, r in p1.items()}),
        "exact copy": counted({k: r["exact copy"] for k, r in p1.items()}),
        "the pair as it is": counted({k: r for k, r in p2.items() if k.endswith("| as it is")})}

    pairs = list(itertools.combinations(MODELS, 2))
    target = pairs.index((TEACHER, COPY))
    tables, part3 = {"whole_table": [], "matched": []}, {"pairs": [" | ".join(p) for p in pairs], "columns": {}}
    for a, reading in READINGS.items():
        for scaled in (False, True):
            P = {n: pca(standardize(E[a, n]) if scaled else E[a, n]) for n in MODELS}
            whole = [meaning_agreement(P[x], P[y])["agreement"] for x, y in pairs]
            full = [matched_agreement(E[a, x], E[a, y], words, frequency=frequency, standardize=scaled, rounds=2) for x, y in pairs]
            matched = [m["agreement"] for m in full]
            column = {}
            for k, v in (("whole_table", whole), ("matched", matched)):
                tables[k].append(v)
                column[k] = {"scores": v, "rank_of_copy_and_teacher": 1 + sum(x > v[target] for x in v)}
            column["matched"]["best_baselines"] = [m["baselines"][m["best_baseline"]] for m in full]
            part3["columns"][reading + (", standardized" if scaled else "")] = column
    for k, v in tables.items():
        rho = [float(np.corrcoef(ranks(x), ranks(y))[0, 1]) for x, y in itertools.combinations(v, 2)]
        part3[k] = {"first_in": sum(c[k]["rank_of_copy_and_teacher"] == 1 for c in part3["columns"].values()),
                    "mean_rank_correlation": round(float(np.mean(rho)), 4)}
    w, m = part3["whole_table"], part3["matched"]
    part3["verdict"] = "STEADIER" if m["first_in"] > w["first_in"] and m["mean_rank_correlation"] >= w["mean_rank_correlation"] + 0.10 else "NOT STEADIER"
    res["part_3_is_matched_steadier"] = part3
    res["part_4_stored_arrays"] = stored_arrays()
    res["part_5_false_alarms"] = false_alarms({
        **{f"six models, {READINGS[a]}" + (", standardized" if scaled else ""): {n: standardize(E[a, n]) if scaled else E[a, n] for n in MODELS}
           for a in "BC" for scaled in (False, True)}, **dict(ten_models())})
    res["part_6_different_models"] = different_models()

    text = re.sub(r"([\[{])\s+([^\[\]{}]*?)\s+([\]}])", lambda m: m[1] + " ".join(m[2].split()) + m[3], json.dumps(res, indent=1))
    assert json.loads(text) == json.loads(json.dumps(res))       # only the line breaks inside the innermost rows are gone
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")

    show = lambda r: " | ".join(f"{r[c]['agreement']:.3f} {r[c]['verdict']:8s}{'' if r[c]['reliable'] else 'warned '}{r[c]['verdict_with_groups']} {r[c]['left_after_shuffles']:.3f}" for c in CALLS)
    for k, r in p1.items():
        for what in ("nearly all words scrambled", "a quarter scrambled", "exact copy"):
            print(f"  {k + ' | ' + what:78s}" + show(r[what]))
    for k, r in p2.items():
        print(f"  {'the pair | ' + k:78s}" + show(r))
    p4 = res["part_4_stored_arrays"]
    print("part_3", {k: part3[k] for k in ("whole_table", "matched", "verdict")})
    print("part_4", {k: p4[k] for k in ("files", "arrays", "limit", "flagged", "highest_of_the_others")})
    for part in ("parts_1_and_2_counted", "part_5_false_alarms", "part_6_different_models"):
        for k, v in res[part].items():
            print(part, "|", k, json.dumps(v))


if __name__ == "__main__":
    main()
