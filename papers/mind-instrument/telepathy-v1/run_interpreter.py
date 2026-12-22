"""TELEPATHY v1, the interpreter: two models share no anchor word; a third model stands between them.

    python papers/mind-instrument/telepathy-v1/run_interpreter.py           the sealed run -> receipt_interpreter.json
    python papers/mind-instrument/telepathy-v1/run_interpreter.py --smoke   made-up worlds, code check only

First contact (`run_contact.py`) paired two models that hold different anchor words directly, and it worked
for some pairs and not at all for others. Here the sender X holds anchor list S1, the receiver Y holds S2,
with no word in common, and they never meet. An interpreter C holds both lists. X and C make the ordinary
handshake over S1 (same words, hidden orders, told-nothing search); C and Y make it over S2.

Three ways C can pass a word on, from most to least blind:

  guide   C never sees a message. It pairs every S1 word with its nearest free S2 word in its own space and
          hands over that pairing, read through the two dictionaries. Y decodes X's own message with it.
  blind   C gets X's message and rebuilds the word as a point in its own space: it writes the word as a mix
          of X's S1 anchors (from X's own table), makes the same mix of its own copies of those words, and
          sends on that point's distances to its S2 words. C does not hold the word and never picks one.
  relay   C holds the candidate words: it decodes the message, then sends the word it picked afresh.

Also run: two blind interpreters in a row on the August bank (X - C1 - C2 - Y over three lists), the direct
first-contact pairing on the same splits, the blind arm with the true dictionaries in place of the found, and
a simpler blind interpreter that forwards likeness scores (`likeness_route`).

numpy only. Plan: PREREG_telepathy_v1_interpreter_2026_12_22.md.
"""
from __future__ import annotations

import argparse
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
import run_landmarks as rl          # noqa: E402
import telepathy_landmarks as lm    # noqa: E402
import telepathy_lib as lib         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_interpreter_2026_12_22.md"
CLEAN = HERE / "reps_clean.npz"
SEED = 20261227
CODE = {"J": 1, "A": 2}
SPLITS = 3                          # independent seeded splits of the anchors, per word set and layout
J_KINDS, J_PER_KIND = 8, 12
A_TWO, A_THREE = 196, 130           # list sizes on the bank: two lists of 196, or three of 130 (of 392)
KEEPS = 0.8                         # "need not know the word": blind at least this share of relay
RIDGES = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)   # the blind interpreter picks one per handshake, see pick_ridge
LOO_ANCHORS = 24                    # anchors it leaves out, one at a time, to pick it
FAMILY = dict(v1.FAMILY)
_W = {}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _init(worlds):
    _W.update(worlds)


def lists_for(arena, layout, split, w):
    """The disjoint anchor lists of one split: positions in the arena's anchors.

    J, two lists: of each kind's 12 anchors, 6 to each list. A: a seeded shuffle of the bank's anchors cut
    into two lists of `two` or three of `three`."""
    rng = np.random.default_rng([SEED, CODE[arena], layout, split])
    if arena == "J":
        s1, s2 = [], []
        for k in range(J_KINDS):
            p = rng.permutation(J_PER_KIND) + J_PER_KIND * k
            s1 += list(p[:J_PER_KIND // 2])
            s2 += list(p[J_PER_KIND // 2:])
        return [np.array(s1), np.array(s2)]
    p = rng.permutation(len(w["anchors"]))
    size = w["two"] if layout == 2 else w["three"]
    return [p[i * size:(i + 1) * size] for i in range(layout)]


def dictionary(arg):
    """One told-nothing handshake: model u over list la, model v over list lb, both in hidden orders.

    la == lb is the ordinary same-words handshake. la != lb is the direct first-contact pairing."""
    arena, layout, split, la, lb, u, v, iu, iv = arg
    w = _W[arena]
    L = lists_for(arena, layout, split, w)
    A_idx, B_idx = w["anchors"][L[la]], w["anchors"][L[lb]]
    DA = rl.profiles_split(w["reps"][u], A_idx, A_idx[:1])[0]
    DB = rl.profiles_split(w["reps"][v], B_idx, B_idx[:1])[0]
    n = len(A_idx)
    seed = [SEED, CODE[arena], layout, split, la, lb, iu, iv]
    rng = np.random.default_rng(seed)
    ha, hb = rng.permutation(n), rng.permutation(n)
    out = lm.search(DA[ha][:, ha], DB[hb][:, hb], seed + [1])
    pi = np.empty(n, dtype=np.int64)
    pi[ha] = hb[out["pi"]]
    return (arena, layout, split, la, lb, u, v), pi


def _msg(w, m, idx, targets):
    """Model m's distances from `targets` to the anchors `idx`, centred on those anchors."""
    return rl.profiles_split(w["reps"][m], idx, targets)[1]


def _cos(d):
    return 1.0 - 0.5 * d * d            # unit vectors: distance -> cosine


def _own(w, m, centre, order=None):
    """Model m's own unit vectors for the words `centre` (or `order`), centred on `centre`: its private
    space. Nothing outside this model ever reads these."""
    R = np.asarray(w["reps"][m], dtype=np.float64)
    mu = R[centre].mean(0)
    X = R[centre if order is None else order] - mu
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def pick_ridge(G, b):
    """The blind interpreter's one setting, picked from what it holds: the sender's anchor table (as cosines
    G) and its own copies b of those anchors. It leaves out one anchor at a time, rebuilds it from the
    sender's row for it, and keeps the ridge whose rebuilt points lie closest to its own words."""
    n = len(G)
    idx = np.linspace(0, n - 1, min(LOO_ANCHORS, n)).astype(int)
    best = None
    for lam in RIDGES:
        tot = 0.0
        for i in idx:
            keep = np.delete(np.arange(n), i)
            a = np.linalg.solve(G[np.ix_(keep, keep)] + lam * np.eye(n - 1), G[keep, i])
            z = a @ b[keep]
            tot += float(z @ b[i]) / (np.linalg.norm(z) + 1e-12)
        if best is None or tot > best[0]:
            best = (tot, lam)
    return best[1]


def rebuild(w, m, s_in, s_out, table, msg, pi):
    """A blind interpreter's step. `msg` holds, per sent word, distances to the previous model's anchors;
    `table` is that model's own anchor table, which it showed in the handshake; pi maps its anchor to
    model m's. m writes each word as a mix of those anchors, makes the same mix of its own copies of them,
    and returns that point's distances to its own `s_out` words. m's arrays for the candidate words are
    not read."""
    b = _own(w, m, s_in)[pi]
    G = _cos(table)
    lam = pick_ridge(G, b)
    mix = np.linalg.solve(G + lam * np.eye(len(G)), _cos(msg).T).T
    z = mix @ b
    z /= (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (z @ _own(w, m, s_in, s_out).T))), lam


def blind_route(w, models, lists, pis, true_dicts=False):
    """A word passed along models[0] -> ... -> models[-1]; models[i] and models[i+1] share lists[i].

    Every model between the ends holds two lists and none of the candidate words: it rebuilds the word as
    a point in its own space and sends on that point's distances to its next list. One list is the
    ordinary handshake."""
    msg = _msg(w, models[0], lists[0], w["probes"])
    for i in range(1, len(models) - 1):
        pi = np.arange(len(lists[i - 1])) if true_dicts else pis[i - 1]
        table = rl.profiles_split(w["reps"][models[i - 1]], lists[i - 1], lists[i - 1][:1])[0]
        msg = rebuild(w, models[i], lists[i - 1], lists[i], table, msg, pi)[0]
    pi = np.arange(len(lists[-1])) if true_dicts else pis[-1]
    return lib.decode_scores(msg, _msg(w, models[-1], lists[-1], w["probes"]), pi)


def likeness_route(w, models, lists, pis):
    """A simpler blind interpreter, reported beside the other: it scores what it gets against its own words
    of the next list, as if they were the candidates, and forwards the scores."""
    msg, sign = _msg(w, models[0], lists[0], w["probes"]), 1.0
    for i in range(1, len(models) - 1):
        own = _msg(w, models[i], lists[i - 1], lists[i])          # its next-list words, over the list it shares
        msg, sign = lib.decode_scores(sign * msg, own, pis[i - 1]), -1.0   # likenesses, not distances
    return lib.decode_scores(sign * msg, _msg(w, models[-1], lists[-1], w["probes"]), pis[-1])


def relay_route(w, models, lists, pis):
    """The same path with interpreters that hold the candidate words: each decodes and sends afresh.
    Returns the index of the word the last model picks, per sent word."""
    msg = _msg(w, models[0], lists[0], w["probes"])
    for i in range(1, len(models) - 1):
        pick = lib.decode_scores(msg, _msg(w, models[i], lists[i - 1], w["probes"]), pis[i - 1]).argmax(1)
        msg = _msg(w, models[i], lists[i], w["probes"])[pick]
    return lib.decode_scores(msg, _msg(w, models[-1], lists[-1], w["probes"]), pis[-1]).argmax(1)


def guide_route(w, x, c, y, lists, pis):
    """C pairs each S1 word with its nearest free S2 word in its own space; Y decodes X's own message."""
    both = np.concatenate(lists)
    n = len(lists[0])
    cross = rl.profiles_split(w["reps"][c], both, both[:1])[0][:n, n:]
    sib = lib.lsa(cross)
    pi = pis[1][sib[pis[0]]]
    return lib.decode_scores(_msg(w, x, lists[0], w["probes"]), _msg(w, y, lists[1], w["probes"]), pi)


def _top1(S):
    return float((S.argmax(1) == np.arange(S.shape[0])).mean())


def _zrows(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def routes(arena, minds, D):
    """Every path of the arena, from the found dictionaries D."""
    w = _W[arena]
    rows, pairs, chains = [], [], []
    for split in range(SPLITS):
        L2 = [w["anchors"][s] for s in lists_for(arena, 2, split, w)]

        def pi(layout, la, lb, u, v, split=split):
            return D[(arena, layout, split, la, lb, u, v)]
        for x in minds:
            for y in minds:
                if x == y:
                    # the pipeline: one model in all three seats
                    p = [pi(2, 0, 0, x, x), pi(2, 1, 1, x, x)]
                    rows.append({"arena": arena, "split": split, "x": x, "c": x, "y": x, "self": True,
                                 "xfam": False, "third": False,
                                 "relay": _r((relay_route(w, [x, x, x], L2, p) == np.arange(len(w["probes"]))).mean(), 4),
                                 "blind": _r(_top1(blind_route(w, [x, x, x], L2, p)), 4),
                                 "guide": _r(_top1(guide_route(w, x, x, x, L2, p)), 4),
                                 "dict_xc": _r((p[0] == np.arange(len(p[0]))).mean(), 4),
                                 "dict_cy": _r((p[1] == np.arange(len(p[1]))).mean(), 4)})
                    continue
                xfam = FAMILY[x] != FAMILY[y]
                direct = lib.decode_scores(_msg(w, x, L2[0], w["probes"]), _msg(w, y, L2[1], w["probes"]),
                                           pi(2, 0, 1, x, y))
                council, council3, n3 = 0.0, 0.0, 0
                for c in minds:
                    if c in (x, y):
                        continue
                    p = [pi(2, 0, 0, x, c), pi(2, 1, 1, c, y)]
                    third = FAMILY[c] not in (FAMILY[x], FAMILY[y])
                    Sb = blind_route(w, [x, c, y], L2, p)
                    council = council + _zrows(Sb)
                    if third:
                        council3, n3 = council3 + _zrows(Sb), n3 + 1
                    rows.append({"arena": arena, "split": split, "x": x, "c": c, "y": y, "self": False,
                                 "xfam": xfam, "third": third,
                                 "blind": _r(_top1(Sb), 4),
                                 "guide": _r(_top1(guide_route(w, x, c, y, L2, p)), 4),
                                 "relay": _r((relay_route(w, [x, c, y], L2, p) == np.arange(len(w["probes"]))).mean(), 4),
                                 "blind_true_dictionaries": _r(_top1(blind_route(w, [x, c, y], L2, p, True)), 4),
                                 "likeness": _r(_top1(likeness_route(w, [x, c, y], L2, p)), 4),
                                 "dict_xc": _r((p[0] == np.arange(len(p[0]))).mean(), 4),
                                 "dict_cy": _r((p[1] == np.arange(len(p[1]))).mean(), 4)})
                pairs.append({"arena": arena, "split": split, "x": x, "y": y, "xfam": xfam,
                              "direct": _r(_top1(direct), 4), "council": _r(_top1(council), 4),
                              "council_third_family": _r(_top1(council3), 4) if n3 else None,
                              "n_third_family": n3})
        if arena != "A":
            continue
        L3 = [w["anchors"][s] for s in lists_for(arena, 3, split, w)]
        truth = np.arange(len(w["probes"]))
        for x in minds:
            for y in minds:
                if x == y:
                    continue
                for c1 in minds:
                    for c2 in minds:
                        if len({x, y, c1, c2}) < 4:
                            continue
                        p = [pi(3, 0, 0, x, c1), pi(3, 1, 1, c1, c2), pi(3, 2, 2, c2, y)]
                        chains.append({"arena": arena, "split": split, "x": x, "c1": c1, "c2": c2, "y": y,
                                       "xfam": FAMILY[x] != FAMILY[y],
                                       "blind": _r(_top1(blind_route(w, [x, c1, c2, y], L3, p)), 4),
                                       "relay": _r((relay_route(w, [x, c1, c2, y], L3, p) == truth).mean(), 4)})
    return rows, pairs, chains


def summarise(arena, rows, pairs, chains):
    w = _W[arena]
    chance = 1.0 / len(w["probes"])
    bar = 10.0 * chance

    def mean(rs, f):
        v = [r[f] for r in rs if r.get(f) is not None]
        return _r(np.mean(v)) if v else None
    X = [r for r in rows if r["xfam"] and not r["self"]]
    T = [r for r in X if r["third"]]
    out = {"chance": _r(chance), "bar": _r(bar, 4), "n_rows": len(T), "n_rows_any_interpreter": len(X)}
    for arm in ("blind", "guide", "relay", "blind_true_dictionaries", "likeness"):
        out[arm] = {"top1": mean(T, arm), "top1_any_interpreter": mean(X, arm),
                    "top1_min_row": _r(min(r[arm] for r in T), 4),
                    "rows_at_bar": int(sum(r[arm] >= bar for r in T))}
    out["dictionary_right"] = {"sender_to_interpreter": mean(T, "dict_xc"), "interpreter_to_receiver": mean(T, "dict_cy")}
    # per ordered pair of sender and receiver: the blind arm, mean over its third-family interpreters and splits
    by = {}
    for r in T:
        by.setdefault((r["x"], r["y"]), []).append(r["blind"])
    pm = {k: float(np.mean(v)) for k, v in by.items()}
    out["pairs"] = {"n": len(pm), "blind_min": _r(min(pm.values()), 4), "blind_max": _r(max(pm.values()), 4),
                    "at_bar": int(sum(v >= bar for v in pm.values())),
                    "every_pair_at_bar": int(all(v >= bar for v in pm.values())),
                    "by_pair": {f"{a} > {b}": _r(v, 4) for (a, b), v in sorted(pm.items())}}
    P = [r for r in pairs if r["xfam"]]
    dm = {}
    for r in P:
        dm.setdefault((r["x"], r["y"]), []).append(r["direct"])
    out["direct"] = {"top1": mean(P, "direct"), "n_rows": len(P),
                     "pairs_at_bar": int(sum(np.mean(v) >= bar for v in dm.values())),
                     "by_pair": {f"{a} > {b}": _r(np.mean(v), 4) for (a, b), v in sorted(dm.items())}}
    out["council"] = {"top1": mean(P, "council"), "top1_third_family_only": mean(P, "council_third_family")}
    out["blind_over_relay"] = _r(out["blind"]["top1"] / max(out["relay"]["top1"], 1e-12))
    S = [r for r in rows if r["self"]]
    out["same_model"] = {"n_rows": len(S), "relay_min": _r(min(r["relay"] for r in S), 4),
                         "blind": mean(S, "blind"), "guide": mean(S, "guide")}
    if chains:
        Cx = [r for r in chains if r["xfam"]]
        out["chain"] = {"top1": mean(Cx, "blind"), "relay_top1": mean(Cx, "relay"), "n_rows": len(Cx),
                        "top1_min_row": _r(min(r["blind"] for r in Cx), 4),
                        "rows_at_bar": int(sum(r["blind"] >= bar for r in Cx)), "list_size": int(w["three"])}
    return out


def worlds(smoke):
    if smoke:
        repsJ = v1.smoke_world()
    else:
        z = np.load(CLEAN)
        repsJ = {m: z[m] for m in v1.MINDS}
    repsA, anchorsA, probesA = rl.load_arena_a(smoke)
    two = A_TWO if not smoke else len(anchorsA) // 2
    three = A_THREE if not smoke else len(anchorsA) // 3
    return {"J": {"reps": repsJ, "anchors": np.arange(lib.NB), "probes": np.arange(lib.NB, lib.NB + lib.NP_)},
            "A": {"reps": repsA, "anchors": np.asarray(anchorsA), "probes": np.asarray(probesA),
                  "two": two, "three": three}}


def jobs_for(arena, minds):
    jobs = []
    for split in range(SPLITS):
        for iu, u in enumerate(minds):
            for iv, v in enumerate(minds):
                for la in (0, 1):                                   # the two same-words handshakes
                    jobs.append((arena, 2, split, la, la, u, v, iu, iv))
                if u != v:
                    jobs.append((arena, 2, split, 0, 1, u, v, iu, iv))   # direct first contact
                    if arena == "A":
                        for la in (0, 1, 2):
                            jobs.append((arena, 3, split, la, la, u, v, iu, iv))
    return jobs


def _dictionaries(jobs, W, procs, cache, tag):
    """Every handshake of the run. With --cache DIR the finished ones are kept on disk, so a run that is
    killed part-way picks up where it stopped. Each handshake is seeded by its own job, so the result does
    not depend on the order they finish in or on how many came from the cache."""
    D, path = {}, None
    if cache:
        import hashlib
        import pickle
        Path(cache).mkdir(parents=True, exist_ok=True)
        name = hashlib.sha256(json.dumps(tag, sort_keys=True).encode()).hexdigest()[:16]
        path = Path(cache) / f"interpreter_dictionaries_{name}.pkl"
        if path.exists():
            D = pickle.loads(path.read_bytes())
    todo = [j for j in jobs if j[:7] not in D]
    last = time.time()
    with Pool(procs, initializer=_init, initargs=(W,)) as pool:
        for key, pi in pool.imap_unordered(dictionary, todo, chunksize=1):
            D[key] = pi
            if path is not None and time.time() - last > 60:
                path.write_bytes(pickle.dumps(D))
                last = time.time()
    if path is not None:
        path.write_bytes(pickle.dumps(D))
    return {j[:7]: D[j[:7]] for j in jobs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache", default=None, help="a directory that keeps finished handshakes across restarts")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    W = worlds(a.smoke)
    _init(W)
    minds = {"J": list(v1.MINDS), "A": list(rl.A_MINDS)}
    jobs = jobs_for("A", minds["A"]) + jobs_for("J", minds["J"])
    stamp = None if a.smoke else {"reps_clean.npz": rl._sha(CLEAN),
                                  **{f: rl._sha(rl.DW / f) for f in rl.A_FILES.values()}}
    D = _dictionaries(jobs, W, a.procs, a.cache, [SEED, SPLITS, bool(a.smoke), stamp,
                                                  rl._sha(HERE / "telepathy_landmarks.py"),
                                                  rl._sha(HERE / "telepathy_lib.py")])
    res, detail = {}, {}
    for arena in ("J", "A"):
        rows, pairs, chains = routes(arena, minds[arena], D)
        res[arena] = summarise(arena, rows, pairs, chains)
        detail[arena] = {"rows": rows, "pairs": pairs, "chains": chains}
    relay_min = min(res[k]["same_model"]["relay_min"] for k in ("J", "A"))
    res["control"] = {"same_model_relay_min": _r(relay_min, 4),
                      "n": res["J"]["same_model"]["n_rows"] + res["A"]["same_model"]["n_rows"],
                      "ok": int(relay_min >= 0.99)}
    res["every_pair_ok"] = int(res["J"]["pairs"]["every_pair_at_bar"] and res["A"]["pairs"]["every_pair_at_bar"])
    res["blind_keeps_ok"] = int(res["J"]["blind_over_relay"] >= KEEPS and res["A"]["blind_over_relay"] >= KEEPS)
    res["n_dictionaries"] = len(D)
    res["detail"] = detail

    from styxx.prereg_ci import rescore
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("run_interpreter.py", "telepathy_landmarks.py", "run_landmarks.py", "telepathy_search.py",
              "telepathy_lib.py", "run.py")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED,
               "arrays_sha256": stamp,
               "locked_sha256": {f: rl._sha(HERE / f) for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_interpreter.py: the plan's table does not score this run: {sc['code']} {sc['detail']}",
              file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_interpreter_smoke.json" if a.smoke else "receipt_interpreter.json")
    if out.exists() and not a.smoke:
        print(f"run_interpreter.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    show = {k: {kk: vv for kk, vv in res[k].items() if kk not in ("pairs", "direct")} for k in ("J", "A")}
    for k in ("J", "A"):
        show[k]["pairs"] = {kk: vv for kk, vv in res[k]["pairs"].items() if kk != "by_pair"}
        show[k]["direct"] = {kk: vv for kk, vv in res[k]["direct"].items() if kk != "by_pair"}
    print(json.dumps({"control": res["control"], **show, "every_pair_ok": res["every_pair_ok"],
                      "blind_keeps_ok": res["blind_keeps_ok"]}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
