"""TELEPATHY v1, first contact with a cloud fit: two models that hold no anchor word in common.

    python papers/mind-instrument/telepathy-v1/run_cloud.py           the sealed run -> receipt_cloud.json
    python papers/mind-instrument/telepathy-v1/run_cloud.py --smoke   made-up worlds, code check only

First contact (`run_contact.py`) gave each model a different half of the anchors, with no word in common,
and left the handshake unchanged: the told-nothing search for a one-to-one dictionary. On the August bank a
word crossed for 7 of 16 pairs and the mean was 0.267, against 0.679 for a pairing chosen with sight of
both vocabularies. On June's short list it did not cross.

This run replaces the handshake for that case with `telepathy_cloud.align`: a rotation of the sender's
coordinates onto the receiver's, chosen so the two clouds of anchors lie on each other, with nothing paired
one to one. Every row has no shared anchor word.

  A  the August bank: five models, each side holds a seeded 196 of the 392 anchors, none in common; the 70
     probe concepts are the candidates. Three splits per ordered pair. The old search runs on the same
     splits for every cross-family row.
  F  the fresh arrays: the fifteen models of the forward test, each side holds a seeded 144 of the 288
     anchors (June's, the new kinds', the drawn words'), none in common; the other 288 words are the
     candidates. One split per ordered pair. The old search runs on a seeded 40 of the cross-family rows.

numpy only, from committed arrays. Plan: PREREG_telepathy_v1_cloud_2026_12_22.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import run as v1                    # noqa: E402
import run_forward as rf            # noqa: E402
import run_landmarks as rl          # noqa: E402
import run_nolist as nl             # noqa: E402
import telepathy_cloud as tc        # noqa: E402
import telepathy_landmarks as lm    # noqa: E402
import telepathy_lib as lib         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_cloud_2026_12_22.md"
SEED = 20261231
CODE = {"A": 1, "F": 2}
A_SPLITS = 3                        # splits per ordered pair on the bank
F_OLD_ROWS = 40                     # cross-family rows on the fresh arrays that also run the old search
N_RANDOM = 5                        # random rotations per row, for the chance reading
FAMILY = dict(rf.FAMILY)
FAMILY.update(v1.FAMILY)
_W = {}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _init(w):
    _W.update(w)


def _top(S):
    truth = np.arange(S.shape[0])
    return float((S.argmax(1) == truth).mean()), float((np.argsort(-S, axis=1)[:, :5] == truth[:, None]).any(1).mean())


def contact(arg):
    """One handshake between two models that hold no anchor word in common, and what it carries."""
    arena, x, y, rep, idx, old = arg
    w = _W[arena]
    rng = np.random.default_rng([SEED, CODE[arena], idx, rep])
    p = rng.permutation(len(w["anchors"]))
    h = w["held"]
    A_idx, B_idx = w["anchors"][p[:h]], w["anchors"][p[h:2 * h]]       # disjoint by construction, random order
    probes = w["probes"]
    DA, MA = rl.profiles_split(w["reps"][x], A_idx, probes)             # each side centres on the anchors it holds
    DB, MB = rl.profiles_split(w["reps"][y], B_idx, probes)
    fit = tc.align(DA, DB, [SEED, CODE[arena], idx, rep, 1])
    t1, t5 = _top(tc.scores(MA, MB, fit["ca"], fit["cb"], fit["Q"]))
    row = {"arena": arena, "a": x, "b": y, "rep": rep, "self": x == y, "xfam": FAMILY[x] != FAMILY[y],
           "n_held": int(h), "n_shared": int(np.isin(A_idx, B_idx).sum()), "top1": _r(t1, 4), "top5": _r(t5, 4),
           "chosen_k": int(fit["chosen_k"]), "chosen_rank": int(fit["chosen_rank"]),
           "cloud_distance": _r(fit["cloud_distance"], 4), "n_candidates": int(fit["n_candidates"])}
    # June's decoder through the one-to-one pairing the rotation implies
    pi = tc.pairing(fit["ca"], fit["cb"], fit["Q"])
    row["june_through_implied_pairing"] = _r(_top(lib.decode_scores(MA, MB, pi))[0], 4)
    # chance: random rotations
    d = fit["dim"]
    rnd = []
    for _ in range(N_RANDOM):
        Q0, _ = np.linalg.qr(rng.standard_normal((d, d)))
        rnd.append(_top(tc.scores(MA, MB, fit["ca"], fit["cb"], Q0))[0])
    row["random_rotation_top1"] = _r(np.mean(rnd), 4)
    # two ceilings that are NOT label-free: the sender, who can read both vocabularies in its own space,
    # pairs each of its anchors with the receiver's nearest free anchor
    D_all = rl.profiles_split(w["reps"][x], np.concatenate([A_idx, B_idx]), probes[:1])[0][:h, h:]
    sib = lib.lsa(D_all)
    Qs = tc.rotation(fit["ca"]["X"], fit["cb"]["X"][sib])
    row["sighted_rotation_top1"] = _r(_top(tc.scores(MA, MB, fit["ca"], fit["cb"], Qs))[0], 4)
    row["sighted_pairing_june_top1"] = _r(_top(lib.decode_scores(MA, MB, sib))[0], 4)
    if old:                                                             # first contact's handshake, same split
        out = lm.search(DA, DB, [SEED, CODE[arena], idx, rep, 2])
        row["old_search_top1"] = _r(_top(lib.decode_scores(MA, MB, out["pi"]))[0], 4)
    return row


def identity_control(arena):
    """The pipeline: one model on both sides holding the same anchors, the rotation that changes nothing.
    A word placed and compared this way must be itself."""
    w = _W[arena]
    rows = []
    for m in w["names"]:
        A_idx = w["anchors"][:w["held"]]
        DA, MA = rl.profiles_split(w["reps"][m], A_idx, w["probes"])
        c = tc.coordinates(DA, min(tc.DIMS[-1], len(A_idx) - 2))
        rows.append({"arena": arena, "model": m, "top1": _r(_top(tc.scores(MA, MA, c, c, np.eye(len(c["lam"]))))[0], 4)})
    return rows


def summarise(rows, n_probes):
    X = [r for r in rows if r["xfam"]]
    Sf = [r for r in rows if r["self"]]

    def mean(rs, f):
        v = [r[f] for r in rs if r.get(f) is not None]
        return _r(np.mean(v)) if v else None
    bar = 10.0 / n_probes
    O = [r for r in X if r.get("old_search_top1") is not None]
    out = {"n_rows": len(X), "n_held": X[0]["n_held"], "n_shared_max": max(r["n_shared"] for r in rows),
           "n_candidates": int(n_probes), "chance": _r(1.0 / n_probes), "ten_times_chance": _r(bar, 4),
           "top1": mean(X, "top1"), "top5": mean(X, "top5"), "top1_min": _r(min(r["top1"] for r in X), 4),
           "rows_at_or_above_ten_times_chance": int(sum(r["top1"] >= bar for r in X)),
           "rows_at_or_above_half": int(sum(r["top1"] >= 0.5 for r in X)),
           "june_through_implied_pairing": mean(X, "june_through_implied_pairing"),
           "random_rotation_top1": mean(X, "random_rotation_top1"),
           "sighted_rotation_top1": mean(X, "sighted_rotation_top1"),
           "sighted_pairing_june_top1": mean(X, "sighted_pairing_june_top1"),
           "old_search": {"n_rows": len(O), "old_top1": mean(O, "old_search_top1"), "new_top1_same_rows": mean(O, "top1"),
                          "old_rows_at_or_above_ten_times_chance": int(sum(r["old_search_top1"] >= bar for r in O)),
                          "rows_where_new_is_higher": int(sum(r["top1"] > r["old_search_top1"] for r in O)),
                          "rows_where_new_is_lower": int(sum(r["top1"] < r["old_search_top1"] for r in O))},
           "same_model": {"n_rows": len(Sf), "top1": mean(Sf, "top1"),
                          "sighted_rotation_top1": mean(Sf, "sighted_rotation_top1")}}
    o = out["old_search"]
    out["gain_over_old_search"] = _r(o["new_top1_same_rows"] - o["old_top1"]) if O else None
    return out


def worlds(smoke):
    reps, anchorsA, probesA = rl.load_arena_a(smoke)
    A = {"reps": reps, "anchors": np.asarray(anchorsA), "probes": np.asarray(probesA), "names": list(rl.A_MINDS),
         "held": len(anchorsA) // 2}
    names, R, anchors, words, _, _, stamp = nl.fresh_world(smoke)
    if smoke:                                   # the code check runs six of the made-up models, of six families
        names = [m for m in names if m in ("Qwen2.5-1.5B", "Llama-3.2-1B", "Phi-3.5-mini", "gemma-2-2b", "gpt2",
                                           "pythia-410m")]
    F = {"reps": R, "anchors": np.asarray(anchors), "probes": np.asarray(words), "names": list(names),
         "held": len(anchors) // 2}
    return {"A": A, "F": F}, stamp


def jobs_for(W, smoke):
    jobs = []
    for arena, splits in (("A", 1 if smoke else A_SPLITS), ("F", 1)):
        names = W[arena]["names"]
        pairs = [(x, y) for x in names for y in names]
        xf = [i for i, (x, y) in enumerate(pairs) if FAMILY[x] != FAMILY[y]]
        if arena == "A":
            old = set(xf)
        else:
            pick = np.random.default_rng([SEED, 9]).permutation(len(xf))[:(4 if smoke else F_OLD_ROWS)]
            old = {xf[i] for i in pick}
        if smoke and arena == "A":
            old = set(xf[:4])
        for i, (x, y) in enumerate(pairs):
            for rep in range(splits):
                jobs.append((arena, x, y, rep, i, i in old))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--cache", default=None, help="directory for finished rows, so a crashed run resumes")
    a = ap.parse_args()
    t0 = time.time()
    W, stamp = worlds(a.smoke)
    _init(W)
    jobs = jobs_for(W, a.smoke)
    done = {}
    cache = Path(a.cache) if a.cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        for f in cache.glob("row_*.json"):
            r = json.loads(f.read_text(encoding="utf-8"))
            done[tuple(r["key"])] = r["row"]
    todo = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]
    with Pool(a.procs, initializer=_init, initargs=(W,)) as pool:
        for j, row in zip(todo, pool.imap(contact, todo, chunksize=1)):
            key = (j[0], j[1], j[2], j[3])
            done[key] = row
            if cache:
                name = hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16]
                (cache / f"row_{name}.json").write_text(json.dumps({"key": list(key), "row": row}), encoding="utf-8")
    rows = [done[(j[0], j[1], j[2], j[3])] for j in jobs]

    res = {}
    for arena in ("A", "F"):
        res[arena] = summarise([r for r in rows if r["arena"] == arena], len(W[arena]["probes"]))
    ctrl = identity_control("A") + identity_control("F")
    low = min(c["top1"] for c in ctrl)
    res["control"] = {"identity_names_every_word_min": _r(low, 4), "n": len(ctrl), "ok": int(low >= 0.99),
                      "no_row_shares_an_anchor": int(max(r["n_shared"] for r in rows) == 0)}
    res["control"]["ok"] = int(res["control"]["ok"] == 1 and res["control"]["no_row_shares_an_anchor"] == 1)
    res["rows"] = rows
    res["control_rows"] = ctrl

    from styxx.prereg_ci import rescore
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("run_cloud.py", "telepathy_cloud.py", "run_nolist.py", "run_forward.py", "telepathy_landmarks.py",
              "run_landmarks.py", "telepathy_search.py", "telepathy_lib.py", "run.py")
    if not a.smoke:
        stamp = dict(stamp)
        stamp.update({f: rl._sha(rl.DW / f) for f in rl.A_FILES.values()})
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
               "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_cloud.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_cloud_smoke.json" if a.smoke else "receipt_cloud.json")
    if out.exists() and not a.smoke:
        print(f"run_cloud.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("control", "A", "F")}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
