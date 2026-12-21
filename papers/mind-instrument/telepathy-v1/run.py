"""TELEPATHY v1: what crosses between two models, and what holds the channel back.

Runs on stored word representations only (by default the committed June arrays,
papers/mind-instrument/telepathy_reps.npz). numpy only: no model, tokenizer, scipy or torch.

    python papers/mind-instrument/telepathy-v1/run.py --prefreeze   the two checks allowed before the seal
    python papers/mind-instrument/telepathy-v1/run.py               the sealed run -> receipt.json
    python papers/mind-instrument/telepathy-v1/run.py --smoke       a made-up world, code check only
    python papers/mind-instrument/telepathy-v1/run.py --reps reps_clean.npz --extract-meta extract_meta.json \
        --prereg papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_clean_reps_2026_12_21.md \
        --out papers/mind-instrument/telepathy-v1/receipt_clean_reps.json

What it reads and how each number is defined is in PREREG_telepathy_v1_2026_12_21.md, section "the run".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import telepathy_lib as lib  # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_2026_12_21.md"
REPS = HERE.parent / "telepathy_reps.npz"
V0_RECEIPT = HERE.parent / "telepathy_v0_result.json"
SEED = 20261221
V0_SEED = 0                 # run_telepathy_v0.SEED; its stream is replayed draw for draw
N_NULL = 1000
NB = lib.NB

# run_telepathy_v0.MINDS order and run_gavagai_v0.FAMILY, copied (the sources import scipy and torch)
MINDS = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Llama-3.2-1B", "Llama-3.2-3B", "Phi-3.5-mini", "gemma-2-2b",
         "gpt2", "gpt2-large", "pythia-410m", "Qwen2.5-0.5B"]
FAMILY = {"Qwen2.5-1.5B": "qwen", "Qwen2.5-3B": "qwen", "Qwen2.5-0.5B": "qwen",
          "Llama-3.2-1B": "llama", "Llama-3.2-3B": "llama", "Phi-3.5-mini": "phi",
          "gemma-2-2b": "gemma", "gpt2": "gpt2", "gpt2-large": "gpt2", "pythia-410m": "pythia"}
# Tokenizers that put a start token before the text, so the bare-word template is not read at position 0.
# Llama-3.2: measured in papers/real-convergence/ERRATUM_real_convergence_2026_11_10.md. gemma-2-2b: assumed
# from its published tokenizer settings; the erratum says no file on the lab's machine shows it.
START_TOKEN = {"Llama-3.2-1B": "measured", "Llama-3.2-3B": "measured", "gemma-2-2b": "assumed"}
PROBE_KINDS = ["tool", "clothing", "sport", "kitchen", "building", "plant", "drink", "emotion"]


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def objective(DA, DB, pi) -> float:
    """v0's own criterion at a dictionary: the mean over anchors of the correlation between the sender's
    row of distances and the receiver's row for the paired anchor, read through the dictionary."""
    DBp = DB[pi][:, pi]
    A = DA - DA.mean(1, keepdims=True)
    B = DBp - DBp.mean(1, keepdims=True)
    return float(np.mean((A * B).sum(1) / (np.sqrt((A * A).sum(1) * (B * B).sum(1)) + 1e-12)))


def rsa(DA, DB, pi) -> float:
    """Pearson correlation of the two distance matrices' upper triangles at a dictionary."""
    iu = np.triu_indices(DA.shape[0], 1)
    return float(np.corrcoef(DA[iu], DB[pi][:, pi][iu])[0, 1])


def smoke_world(seed=7, noise=0.3):
    """Ten made-up 'models': one hidden set of 192 points in 8 + 8 clusters, each model a noisy rotation."""
    r = np.random.default_rng(seed)
    cents = r.standard_normal((16, 40))
    Z = np.repeat(cents, 12, 0) + 0.6 * r.standard_normal((192, 40))
    reps = {}
    for name in MINDS:
        Q, _ = np.linalg.qr(r.standard_normal((40, 40)))
        reps[name] = ((Z + noise * r.standard_normal(Z.shape)) @ Q).astype(np.float32)
    return reps


def v0_dictionaries(pre):
    """Replay run_telepathy_v0.main()'s loop: same seed, same order of draws, one dictionary per ordered
    pair, found with the receiver's anchors in a hidden order."""
    rng = np.random.default_rng(V0_SEED)
    pis = {}
    for a in MINDS:
        for b in MINDS:
            if a == b:
                continue
            perm = rng.permutation(NB)
            pi_scr = lib.translate_v0(pre[a][0], pre[b][0][perm][:, perm])
            pis[(a, b)] = perm[pi_scr]
    return pis


def reconcile(pre, pis):
    """Every row of the committed v0 receipt, re-derived: top-1, top-5 and both oracle readings."""
    v0 = json.loads(V0_RECEIPT.read_text(encoding="utf-8"))
    want = {(r["a"], r["b"]): r for r in v0["rows"]}
    ident = np.arange(NB)
    equal, diffs = 0, []
    for (a, b), pi in pis.items():
        got = lib.read_scores(lib.decode_scores(pre[a][1], pre[b][1], pi))
        orc = lib.read_scores(lib.decode_scores(pre[a][1], pre[b][1], ident))
        mine = {"top1": round(got["top1"], 4), "top5": round(got["top5"], 4),
                "oracle_top1": round(orc["top1"], 4), "oracle_top5": round(orc["top5"], 4)}
        w = want[(a, b)]
        if all(abs(mine[k] - w[k]) < 1e-9 for k in mine):
            equal += 1
        else:
            diffs.append({"a": a, "b": b, "recomputed": mine, "committed": {k: w[k] for k in mine}})
    return {"rows": len(pis), "rows_equal": equal, "ok": int(equal == len(pis) == len(want)),
            "committed_mean_xfam_top1": v0["mean_xfam_top1"], "differing_rows": diffs[:10]}


def pipeline(pre, rng):
    """Self-pair controls. Decode of a model against itself with the true dictionary; and the dictionary
    finder on each model against its own copy in a hidden order."""
    ident = np.arange(NB)
    self_decode = min(lib.read_scores(lib.decode_scores(pre[m][1], pre[m][1], ident))["top1"] for m in MINDS)
    accs = {}
    for m in MINDS:
        perm = rng.permutation(NB)
        pi = perm[lib.translate_v0(pre[m][0], pre[m][0][perm][:, perm])]
        accs[m] = float((pi == ident).mean())
    mn = min(accs.values())
    return {"self_decode_min": _r(self_decode), "self_dictionary_min": _r(mn),
            "self_dictionary": {k: _r(v) for k, v in accs.items()},
            "ok": int(self_decode >= 0.99 and mn >= 0.99)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefreeze", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reps", default=None)
    ap.add_argument("--extract-meta", default=None)
    ap.add_argument("--prereg", default=PREREG)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    committed = a.reps is None and not a.smoke
    if a.smoke:
        reps, reps_info = smoke_world(), {"path": "made-up world, run.smoke_world(seed=7)", "sha256": None}
    else:
        path = Path(a.reps) if a.reps else REPS
        z = np.load(path)
        missing = [m for m in MINDS if m not in z.files]
        if missing:
            print(f"run.py: {path} lacks {missing}; all ten models are needed", file=sys.stderr)
            return 2
        reps = {m: z[m] for m in MINDS}
        try:
            shown = str(path.resolve().relative_to(REPO))
        except ValueError:
            shown = path.name
        reps_info = {"path": shown.replace("\\", "/"), "sha256": _sha(path)}
    for m in MINDS:
        if reps[m].shape[0] != NB + lib.NP_ or not np.all(np.isfinite(reps[m])):
            print(f"run.py: {m}: expected 192 finite rows", file=sys.stderr)
            return 2

    pre = {m: lib.profiles(reps[m]) for m in MINDS}       # (anchor distances, probe-to-anchor distances)
    pis = v0_dictionaries(pre)
    ss = np.random.SeedSequence(SEED)
    r_pipe, r_broken, r_kind, r_truth, r_oracle, r_net = (np.random.default_rng(s) for s in ss.spawn(6))

    res = {}
    if committed:
        res["recon"] = reconcile(pre, pis)
    else:
        res["recon"] = {"ok": 1, "rows": len(pis), "rows_equal": None,
                        "note": "not the committed arrays: there is no committed receipt to re-derive"}
    res["pipe"] = pipeline(pre, r_pipe)
    if a.prefreeze:
        print(json.dumps({"recon": res["recon"], "pipe": res["pipe"]}, indent=1))
        print("prefreeze: the two checks only; no other number was computed")
        return 0

    ident = np.arange(NB)
    xf = [(x, y) for (x, y) in pis if FAMILY[x] != FAMILY[y]]
    keys = ("top1", "top5", "kind", "within_kind")

    # ---- the readings of every ordered pair: v0's dictionary, and the true one
    rows = []
    for (x, y), pi in pis.items():
        got = lib.read_scores(lib.decode_scores(pre[x][1], pre[y][1], pi))
        orc = lib.read_scores(lib.decode_scores(pre[x][1], pre[y][1], ident))
        DA, DB = pre[x][0], pre[y][0]
        # refinement started at the true dictionary, in a hidden order of the receiver's anchors
        perm = r_truth.permutation(NB)
        ft = perm[lib.translate_v0(DA, DB[perm][:, perm], init=np.argsort(perm))]
        ftr = lib.read_scores(lib.decode_scores(pre[x][1], pre[y][1], ft))
        rows.append({"a": x, "b": y, "xfam": FAMILY[x] != FAMILY[y],
                     **{k: _r(got[k], 4) for k in keys},
                     **{"oracle_" + k: _r(orc[k], 4) for k in keys},
                     "dict_acc": _r((pi == ident).mean(), 4),
                     "dict_kind_acc": _r((pi // lib.GROUP == ident // lib.GROUP).mean(), 4),
                     "obj_found": _r(objective(DA, DB, pi)), "obj_truth": _r(objective(DA, DB, ident)),
                     "rsa_found": _r(rsa(DA, DB, pi)), "rsa_truth": _r(rsa(DA, DB, ident)),
                     "from_truth_dict_acc": _r((ft == ident).mean(), 4),
                     "from_truth_top1": _r(ftr["top1"], 4)})
    X = [r for r in rows if r["xfam"]]

    def mean(field, rs=X):
        return float(np.mean([r[field] for r in rs]))

    # ---- nulls: each draw gives every cross-family pair its own scrambled dictionary; the statistic is
    #      the mean over the pairs, as for the observed value
    def null_means(make_pi, rng):
        out = {k: np.empty(N_NULL) for k in keys}
        for d in range(N_NULL):
            acc = {k: 0.0 for k in keys}
            for (x, y) in xf:
                rd = lib.read_scores(lib.decode_scores(pre[x][1], pre[y][1], make_pi(x, y, rng)))
                for k in keys:
                    acc[k] += rd[k]
            for k in keys:
                out[k][d] = acc[k] / len(xf)
        return out

    broken = null_means(lambda x, y, rng: lib.derangement(NB, rng), r_broken)
    kindsc = null_means(lambda x, y, rng: lib.kind_scramble(NB, rng)[pis[(x, y)]], r_kind)
    kind_oracle = null_means(lambda x, y, rng: lib.kind_scramble(NB, rng), r_oracle)

    def desc(nv):
        return {k: {"mean": _r(v.mean()), "q95": _r(np.percentile(v, 95)), "max": _r(v.max())}
                for k, v in nv.items()}

    obs = {k: mean(k) for k in keys}
    res["T1"] = {"top1": _r(obs["top1"]), "top5": _r(obs["top5"]), "bar": 0.1042,
                 "p_broken": _r(lib.null_p(obs["top1"], broken["top1"])),
                 "oracle_top1": _r(mean("oracle_top1"))}
    res["K1"] = {"within_kind": _r(obs["within_kind"]), "chance": _r(1 / lib.GROUP), "bar": 0.1667,
                 "p_broken": _r(lib.null_p(obs["within_kind"], broken["within_kind"])),
                 "oracle_within_kind": _r(mean("oracle_within_kind"))}
    res["K2"] = {"top1": _r(obs["top1"]),
                 "p_kind_scramble": _r(lib.null_p(obs["top1"], kindsc["top1"])),
                 "scramble_mean_top1": _r(kindsc["top1"].mean()),
                 "scramble_q95_top1": _r(np.percentile(kindsc["top1"], 95)),
                 "within_kind": _r(obs["within_kind"]),
                 "p_kind_scramble_within_kind": _r(lib.null_p(obs["within_kind"], kindsc["within_kind"]))}
    higher = [r["obj_truth"] > r["obj_found"] for r in X]
    res["I1"] = {"share_truth_higher": _r(np.mean(higher)), "n_pairs": len(X),
                 "mean_obj_truth": _r(mean("obj_truth")), "mean_obj_found": _r(mean("obj_found")),
                 "share_truth_higher_rsa": _r(np.mean([r["rsa_truth"] > r["rsa_found"] for r in X])),
                 "mean_rsa_truth": _r(mean("rsa_truth")), "mean_rsa_found": _r(mean("rsa_found"))}

    # ---- the network consensus: v0's 90 pairwise dictionaries, agreed across the ten models at once.
    #      Every model's anchors are put in a hidden order first, so nothing can lean on the true order.
    hid = {m: r_net.permutation(NB) for m in MINDS}                 # hidden position p holds true anchor hid[m][p]
    inv = {m: np.argsort(hid[m]) for m in MINDS}
    pis_hidden = {(x, y): inv[y][pis[(x, y)][hid[x]]] for (x, y) in pis}
    net_hidden = lib.net_consensus(pis_hidden, MINDS)
    net = {(x, y): hid[y][net_hidden[(x, y)][inv[x]]] for (x, y) in pis}
    for r in rows:
        pn = net[(r["a"], r["b"])]
        rd = lib.read_scores(lib.decode_scores(pre[r["a"]][1], pre[r["b"]][1], pn))
        r.update({"net_top1": _r(rd["top1"], 4), "net_within_kind": _r(rd["within_kind"], 4),
                  "net_kind": _r(rd["kind"], 4), "net_dict_acc": _r((pn == ident).mean(), 4),
                  "net_dict_kind_acc": _r((pn // lib.GROUP == ident // lib.GROUP).mean(), 4)})
    by = {(r["a"], r["b"]): r for r in rows}
    wins = losses = ties = 0
    for i, x in enumerate(MINDS):
        for y in MINDS[i + 1:]:
            if FAMILY[x] == FAMILY[y]:
                continue
            v0m = (by[(x, y)]["top1"] + by[(y, x)]["top1"]) / 2.0
            ntm = (by[(x, y)]["net_top1"] + by[(y, x)]["net_top1"]) / 2.0
            wins += int(ntm > v0m + 1e-12)
            losses += int(ntm < v0m - 1e-12)
            ties += int(abs(ntm - v0m) <= 1e-12)
    res["NET"] = {"top1": _r(mean("net_top1")), "v0_top1": _r(obs["top1"]),
                  "top1_gain": _r(mean("net_top1") - obs["top1"]),
                  "pairs_better": wins, "pairs_worse": losses, "pairs_tied": ties,
                  "sign_p": _r(lib.sign_test_p(wins, losses)),
                  "within_kind": _r(mean("net_within_kind")), "kind": _r(mean("net_kind")),
                  "dict_acc": _r(mean("net_dict_acc")), "dict_kind_acc": _r(mean("net_dict_kind_acc")),
                  "v0_dict_acc": _r(mean("dict_acc")), "v0_dict_kind_acc": _r(mean("dict_kind_acc"))}

    def cls(r):
        n = sum(m in START_TOKEN for m in (r["a"], r["b"]))
        return {2: "both_start_token", 1: "one_start_token", 0: "neither_start_token"}[n]
    by_cls = {}
    for c in ("both_start_token", "one_start_token", "neither_start_token"):
        rs = [r for r in X if cls(r) == c]
        by_cls[c] = {"n_ordered_pairs": len(rs),
                     **{k: (_r(mean(k, rs), 4) if rs else None)
                        for k in ("top1", "within_kind", "kind", "oracle_top1", "oracle_within_kind",
                                  "dict_acc", "dict_kind_acc")}}
    # per probe category, v0 dictionary and true dictionary, cross-family
    per_kind = {}
    for g, kn in enumerate(PROBE_KINDS):
        lo = g * lib.GROUP
        hit, wk, ohit = [], [], []
        for (x, y) in xf:
            S = lib.decode_scores(pre[x][1], pre[y][1], pis[(x, y)])
            So = lib.decode_scores(pre[x][1], pre[y][1], ident)
            sl = slice(lo, lo + lib.GROUP)
            tr = np.arange(lo, lo + lib.GROUP)
            hit.append(float((S[sl].argmax(1) == tr).mean()))
            wk.append(float((lo + S[sl, sl].argmax(1) == tr).mean()))
            ohit.append(float((So[sl].argmax(1) == tr).mean()))
        per_kind[kn] = {"top1": _r(np.mean(hit), 4), "within_kind": _r(np.mean(wk), 4),
                        "oracle_top1": _r(np.mean(ohit), 4)}

    res["descriptive"] = {
        "observed_xfam_means": {k: _r(obs[k]) for k in keys},
        "kind_reading_chance": 0.125,
        "dictionary": {"acc": _r(mean("dict_acc")), "kind_acc": _r(mean("dict_kind_acc"))},
        "oracle_xfam_means": {k: _r(mean("oracle_" + k)) for k in keys},
        "null_broken_channel": desc(broken),
        "null_kind_scramble_of_v0_dictionary": desc(kindsc),
        "kind_only_true_dictionary": desc(kind_oracle),
        "refinement_started_at_truth": {"dict_acc": _r(mean("from_truth_dict_acc")),
                                        "top1": _r(mean("from_truth_top1"))},
        "by_start_token_class": by_cls,
        "start_token_basis": START_TOKEN,
        "per_probe_kind": per_kind,
        "same_family_means": {k: _r(mean(k, [r for r in rows if not r["xfam"]]))
                              for k in ("top1", "within_kind", "dict_acc", "oracle_top1")},
    }
    if a.extract_meta:
        meta = json.loads(Path(a.extract_meta).read_text(encoding="utf-8"))
        res["extraction"] = {"control_ok": int(bool(meta.get("control_ok"))),
                             "meta_sha256": _sha(Path(a.extract_meta)), "meta": meta}
    res["n_null"] = N_NULL
    res["pairs"] = rows

    from styxx.prereg_ci import rescore  # noqa: E402
    plan = (REPO / a.prereg).read_text(encoding="utf-8")
    receipt = {"prereg": a.prereg, "smoke": bool(a.smoke), "reps": reps_info, "seed": SEED,
               "lib_sha256": _sha(HERE / "telepathy_lib.py"), "runner_sha256": _sha(HERE / "run.py"),
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_smoke.json" if a.smoke else "receipt.json")
    if out.exists() and not a.smoke:
        print(f"run.py: {out} exists; a committed receipt is not rewritten. Pass --out for a new path.",
              file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("recon", "pipe", "T1", "K1", "K2", "I1", "NET")}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
