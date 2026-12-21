"""Checks made after the clean-arrays run, outside its plan. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_clean_run.py   -> checks_after_clean_run.json

Written after the verdict was read. numpy and the repository's styxx package; check 4 also needs scipy and is
recorded as skipped without it. Running it rewrites checks_after_clean_run.json in place. The hashes in
check 3 are over the files' bytes, so on Windows the checkout has to keep LF line ends.

1. The differences the plan promises and the locked code does not compute: every reading of
   receipt_clean_reps.json minus its value in receipt.json (the sealed study, on June's arrays). They are this
   run's clean arrays minus June's arrays, not the effect of one cause.
2. The clean arrays against June's arrays. A June row is the mean of 8 unit vectors and a clean row the mean
   of the last 7 of them, so 8 x June - 7 x clean has to be one unit vector. That it is the bare-word state is
   what the extractor's code says (it keeps templates 1 to 7); this reading cannot tell which template it was.
   Read for every word of every model: that vector's norm, the cosine of the clean row with its June row, and
   how many of a model's removed vectors point the same way as one of them. Which rows those are is kept, and
   compared between models of one family.
3. The hashes the receipt records, against the files beside it, and two that no output of the run records:
   the extractor's and the June arrays'.
4. The two gate readings by another route, pair by pair against the receipt. Top-1 comes from June's own
   functions on the clean arrays (run_telepathy_v0.profiles and decode_acc, run_gavagai_v0.translate with
   scipy's assignment solver, June's seed and order of draws). Within-kind uses the same dictionaries, with
   June's score formula and the choice among the 12 words of the category written out here.
5. The plan's table read again from the receipt, and the sealed study's table read on the same receipt as a
   description: this plan has six gates, and K2, I1 and NET are not verdicts of this study.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MI = HERE.parent
REPO = HERE.parents[2]
PLAN = HERE / "PREREG_telepathy_v1_clean_reps_2026_12_21.md"
SEALED_STUDY_PLAN = HERE / "PREREG_telepathy_v1_2026_12_21.md"
JUNE_NUMBER, PRIOR_WINDOW = 0.1441, 0.03      # the plan's prior: within 0.03 of 0.1441
BARS = {"top1": 0.1042, "within_kind": 0.1667}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def leaves(d, path: str, out: dict) -> None:
    if isinstance(d, dict):
        for k, v in d.items():
            leaves(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[path] = d


def differences(june: dict, clean: dict) -> dict:
    jl, cl = {}, {}
    for key in ("pipe", "T1", "K1", "K2", "I1", "NET", "descriptive"):
        leaves(june["result"][key], key, jl)
        leaves(clean["result"][key], key, cl)
    assert set(jl) == set(cl), sorted(set(jl) ^ set(cl))
    rows = {p: {"june_arrays": jl[p], "clean_arrays": cl[p], "clean_minus_june": round(cl[p] - jl[p], 6)}
            for p in cl}
    jp = {(r["a"], r["b"]): r for r in june["result"]["pairs"]}
    cp = {(r["a"], r["b"]): r for r in clean["result"]["pairs"]}
    xf = [k for k in cp if cp[k]["xfam"]]
    pairs = {"cross_family_ordered_pairs": len(xf)}
    for f in ("top1", "within_kind", "dict_acc", "oracle_top1"):
        d = {"pairs_up": sum(cp[k][f] > jp[k][f] + 1e-12 for k in xf),
             "pairs_down": sum(cp[k][f] < jp[k][f] - 1e-12 for k in xf),
             "clean_min": min(cp[k][f] for k in xf), "clean_max": max(cp[k][f] for k in xf),
             "june_min": min(jp[k][f] for k in xf), "june_max": max(jp[k][f] for k in xf)}
        d["pairs_same"] = len(xf) - d["pairs_up"] - d["pairs_down"]
        if f in BARS:                   # pair values are stored to four decimals: 0.1042 is 10 of 96 words,
            d["bar"] = BARS[f]          # 0.1667 is 16 of 96, so "at" the bar is exactly ten times or twice chance
            d["pairs_at_or_above_bar_clean"] = sum(cp[k][f] >= BARS[f] for k in xf)
            d["pairs_at_or_above_bar_june"] = sum(jp[k][f] >= BARS[f] for k in xf)
            d["pairs_above_bar_clean"] = sum(cp[k][f] > BARS[f] for k in xf)
            d["pairs_above_bar_june"] = sum(jp[k][f] > BARS[f] for k in xf)
        pairs[f] = {k: (int(v) if isinstance(v, (bool, np.integer)) else v) for k, v in d.items()}
    move = sorted(xf, key=lambda k: cp[k]["top1"] - jp[k]["top1"])
    as_row = lambda k: {"sender": k[0], "receiver": k[1], "june": jp[k]["top1"], "clean": cp[k]["top1"]}  # noqa: E731
    pairs["top1_largest_falls"] = [as_row(k) for k in move[:3]]
    pairs["top1_largest_rises"] = [as_row(k) for k in move[::-1][:3]]
    start = sorted(clean["result"]["descriptive"]["start_token_basis"])
    pairs["both_start_token_pairs_top1"] = [as_row(k) for k in xf if k[0] in start and k[1] in start]
    for name, pr in (("clean", cp), ("june", jp)):
        pairs[f"criterion_{name}"] = {
            "smallest_gap_truth_minus_found": round(min(pr[k]["obj_truth"] - pr[k]["obj_found"] for k in xf), 4),
            "lowest_at_the_truth": round(min(pr[k]["obj_truth"] for k in xf), 4),
            "highest_at_a_found_dictionary": round(max(pr[k]["obj_found"] for k in xf), 4)}
    pairs["true_dictionary_outscores_found_clean"] = sum(cp[k]["obj_truth"] > cp[k]["obj_found"] for k in xf)
    pairs["refinement_from_truth_stays_clean"] = sum(cp[k]["from_truth_dict_acc"] == 1.0 for k in xf)
    t1 = clean["result"]["T1"]["top1"]
    prior = {"june_number": JUNE_NUMBER, "window": PRIOR_WINDOW, "clean_number": t1,
             "clean_minus_june_number": round(t1 - JUNE_NUMBER, 6),
             "inside_window": bool(abs(t1 - JUNE_NUMBER) <= PRIOR_WINDOW)}
    return {"readings": rows, "pairs": pairs, "prior": prior}


def arrays(clean: dict) -> dict:
    z, june = np.load(HERE / "reps_clean.npz"), np.load(MI / "telepathy_reps.npz")
    meta = clean["result"]["extraction"]["meta"]
    out = {"same_ten_models_in_june_order": list(z.files) == list(june.files) and len(z.files) == 10,
           "models": {}}
    group = {}                          # per model: the rows within a cosine of 0.99 of the row with most such rows
    for n in z.files:
        C, J = z[n].astype(np.float64), june[n].astype(np.float64)
        removed = 8.0 * J - 7.0 * C
        bare = np.linalg.norm(removed, axis=1)
        unit = removed / bare[:, None]
        close = unit @ unit.T           # cosines among the 192 removed vectors of this model
        group[n] = set(np.flatnonzero(close[int((close > 0.99).sum(1).argmax())] > 0.99).tolist())
        cos = (C * J).sum(1) / (np.linalg.norm(C, axis=1) * np.linalg.norm(J, axis=1))
        out["models"][n] = {
            "shape": list(C.shape), "finite": bool(np.all(np.isfinite(C))),
            "norm_of_8_june_minus_7_clean": {"min": round(float(bare.min()), 4),
                                             "median": round(float(np.median(bare)), 4),
                                             "max": round(float(bare.max()), 4)},
            "largest_departure_of_that_norm_from_1": float("%.0e" % float(np.abs(bare - 1.0).max())),
            "cosine_clean_row_with_june_row": {"min": round(float(cos.min()), 4),
                                               "median": round(float(np.median(cos)), 4)},
            # the largest group of removed vectors that lie within a cosine of one of them, itself included
            "removed_vectors_pointing_one_way": {"cosine_above_0.99": int((close > 0.99).sum(1).max()),
                                                 "cosine_above_0.9": int((close > 0.9).sum(1).max())},
            "one_token_inputs_bare_template": meta["models"][n]["one_token_inputs_bare_template"]}
    out["groups_of_removed_vectors_within_0.99"] = {
        "rows": {n: sorted(g) for n, g in group.items() if len(g) > 1},     # rows 0 to 95 anchors, 96 to 191 probes
        "same_rows_in_Qwen2.5-1.5B_and_Qwen2.5-0.5B": group["Qwen2.5-1.5B"] == group["Qwen2.5-0.5B"],
        "rows_in_Qwen2.5-3B_and_not_in_Qwen2.5-1.5B": sorted(group["Qwen2.5-3B"] - group["Qwen2.5-1.5B"]),
        "rows_in_Qwen2.5-1.5B_and_not_in_Qwen2.5-3B": sorted(group["Qwen2.5-1.5B"] - group["Qwen2.5-3B"]),
        "same_rows_in_gpt2_and_gpt2-large": group["gpt2"] == group["gpt2-large"]}
    measured = sorted(n for n, m in meta["models"].items() if m["start_token_on_every_input"])
    fixed = sorted(clean["result"]["descriptive"]["start_token_basis"])
    out["start_token"] = {"measured_by_the_extractor": measured, "fixed_table_in_run_py": fixed,
                          "agree": measured == fixed}
    return out


def hashes(june: dict, clean: dict) -> dict:
    locked = dict(re.findall(r"^- `([^`]+)` `([0-9a-f]{64})`", PLAN.read_text(encoding="utf-8"), flags=re.M))
    meta_bytes = (HERE / "extract_meta.json").read_bytes()
    ex = clean["result"]["extraction"]
    return {
        "lib_is_the_locked_file": clean["lib_sha256"] == locked["telepathy_lib.py"] == sha(HERE / "telepathy_lib.py"),
        "runner_is_the_locked_file": clean["runner_sha256"] == locked["run.py"] == sha(HERE / "run.py"),
        "extractor_is_the_locked_file": locked["extract_reps_clean.py"] == sha(HERE / "extract_reps_clean.py"),
        "arrays_are_the_file_beside_the_receipt": clean["reps"]["sha256"] == sha(HERE / "reps_clean.npz"),
        "meta_is_the_file_beside_the_receipt": ex["meta_sha256"] == hashlib.sha256(meta_bytes).hexdigest(),
        "meta_embedded_in_receipt_equals_file": ex["meta"] == json.loads(meta_bytes.decode("utf-8")),
        "meta_line_ends": {"crlf": meta_bytes.count(b"\r\n"),
                           "lf_alone": meta_bytes.count(b"\n") - meta_bytes.count(b"\r\n")},
        "june_arrays_are_the_file_the_sealed_study_scored":
            june["reps"]["sha256"] == sha(MI / "telepathy_reps.npz"),
        "june_runner_is_the_file_junes_receipt_names":
            json.loads((MI / "telepathy_v0_result.json").read_text(encoding="utf-8"))["runner_sha256"]
            == sha(MI / "run_telepathy_v0.py"),
        "extract_reps_clean_py_sha256": sha(HERE / "extract_reps_clean.py"),
        "june_arrays_sha256": sha(MI / "telepathy_reps.npz"),
        "reps_clean_npz_sha256": sha(HERE / "reps_clean.npz"),
        "extract_meta_json_sha256": hashlib.sha256(meta_bytes).hexdigest()}


def june_code(clean: dict) -> dict:
    sys.path.insert(0, str(MI))
    sys.path.insert(1, str(REPO))
    try:
        import run_telepathy_v0 as v0      # torch is imported only inside normeq_reps, which is not called
    except ImportError as e:               # scipy, through run_gavagai_v0
        return {"skipped": f"{type(e).__name__}: {e}"}
    z = np.load(HERE / "reps_clean.npz")
    names = [n for n, _ in v0.MINDS]
    pre = {n: v0.profiles(z[n]) for n in names}
    rng = np.random.default_rng(v0.SEED)
    nb, g, rows = v0.NB, 12, {}
    for a in names:
        for b in names:
            if a == b:
                continue
            bat_a, msg_a = pre[a]
            bat_b, prof_b = pre[b]
            perm = rng.permutation(nb)
            pi = perm[v0.translate(bat_a, bat_b[perm][:, perm])]
            top1 = v0.decode_acc(msg_a, prof_b, pi)[0]
            P = prof_b[:, pi]
            A, B = msg_a - msg_a.mean(1, keepdims=True), P - P.mean(1, keepdims=True)
            S = (A @ B.T) / (np.sqrt((A * A).sum(1))[:, None] * np.sqrt((B * B).sum(1))[None, :] + 1e-12)
            hit = sum(int((i // g) * g + int(np.argmax(S[i, (i // g) * g:(i // g) * g + g])) == i)
                      for i in range(S.shape[0]))
            rows[(a, b)] = (v0.FAMILY[a] != v0.FAMILY[b], round(top1, 4), round(hit / S.shape[0], 4))
    xf = [k for k in rows if rows[k][0]]
    rec = {(p["a"], p["b"]): p for p in clean["result"]["pairs"]}
    t1, wk = float(np.mean([rows[k][1] for k in xf])), float(np.mean([rows[k][2] for k in xf]))
    return {"ordered_pairs": len(rows), "cross_family_ordered_pairs": len(xf),
            "mean_top1": round(t1, 6), "mean_within_kind": round(wk, 6),
            "receipt_T1_top1": clean["result"]["T1"]["top1"],
            "receipt_K1_within_kind": clean["result"]["K1"]["within_kind"],
            "pairs_where_top1_differs_from_receipt": sum(abs(rec[k]["top1"] - rows[k][1]) > 1e-9 for k in rows),
            "pairs_where_within_kind_differs_from_receipt":
                sum(abs(rec[k]["within_kind"] - rows[k][2]) > 1e-9 for k in rows)}


def tables(clean: dict) -> dict:
    sys.path.insert(0, str(REPO))
    from styxx.prereg_ci import rescore
    own = rescore(PLAN.read_text(encoding="utf-8"), clean)
    other = rescore(SEALED_STUDY_PLAN.read_text(encoding="utf-8"), clean)
    return {"this_plan": {"verdict": own["verdict"], "gates": own["gates"],
                          "verdict_equals_receipt": own["verdict"] == clean["verdict"],
                          "gates_sha256_equals_receipt": own["gates_sha256"] == clean["gates_sha256"]},
            "sealed_study_table_on_this_receipt": {
                "note": "a description, not a verdict of this study; G_recon is true by construction here, "
                        "because run.py skips the reconciliation when it is given other arrays",
                "row": other["verdict"], "gates": other["gates"]}}


def main() -> int:
    june = json.loads((HERE / "receipt.json").read_text(encoding="utf-8"))
    clean = json.loads((HERE / "receipt_clean_reps.json").read_text(encoding="utf-8"))
    res = {"what": "checks made after the clean-arrays run, outside its plan; they gate nothing",
           "differences_clean_arrays_minus_june_arrays": differences(june, clean),
           "clean_arrays_against_june_arrays": arrays(clean),
           "hashes": hashes(june, clean),
           "gate_readings_by_junes_own_code": june_code(clean),
           "tables": tables(clean)}
    text = json.dumps(res, indent=1) + "\n"
    with open(HERE / "checks_after_clean_run.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)                      # LF on every platform
    short = {k: res[k] for k in ("hashes", "gate_readings_by_junes_own_code", "tables")}
    short["prior"] = res["differences_clean_arrays_minus_june_arrays"]["prior"]
    print(json.dumps(short, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
