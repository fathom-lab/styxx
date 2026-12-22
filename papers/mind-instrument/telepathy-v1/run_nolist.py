"""TELEPATHY v1, no agreed candidate list: the receiver names a word from its own vocabulary, says when a
word is not in it, and learns a word it never held.

    python papers/mind-instrument/telepathy-v1/run_nolist.py           the sealed run -> receipt_nolist.json
    python papers/mind-instrument/telepathy-v1/run_nolist.py --smoke   made-up worlds, code check only

Every earlier study handed sender and receiver the same short list of candidate words (96 or 70). Here
there is no agreed list. The two models share anchor words, as before, and nothing else.

  name    the receiver picks from every word it holds beyond the anchors: 288 words of three unlike sets
          (fresh arrays, fifteen models) or 266 (August bank, five models).
  open    the receiver holds only a random half of those words. The sender sends all of them. For each
          message the receiver must also say whether the word is in its vocabulary at all.
  gist    for a word the receiver does not hold: is the word it holds that fits the message best a word
          of the same kind?
  teach   a learner is told words it does not hold by a teacher, and keeps each message as its entry for
          that word. A third model of another family later sends the same words. Does the learner pick
          the taught entry, among everything it holds and everything it was taught?

Fresh arrays: the anchors are the three 96-word anchor lists of the forward test, paired by the dictionaries
its sealed run found (`dictionaries_forward.npz`, committed). Bank: a seeded 196 of the 392 anchors, paired
here by the told-nothing search. numpy only. Plan: PREREG_telepathy_v1_nolist_2026_12_22.md.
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
import run_interpreter as ri        # noqa: E402
import run_landmarks as rl          # noqa: E402
import telepathy_landmarks as lm    # noqa: E402
import telepathy_lib as lib         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_nolist_2026_12_22.md"
DICTS = HERE / "dictionaries_forward.npz"
SEED = 20261229
SPLITS = 3                          # seeded halvings of the receiver's vocabulary, per pair
A_ANCHORS = 196                     # bank: anchors shared by both sides, drawn by seed from the 392
A_SPLITS = 2                        # bank: seeded draws of those anchors
SETS = ("J", "N", "R")
NB = lib.NB
FAMILY = dict(rf.FAMILY)
_W = {}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _init(w):
    _W.update(w)


def auc(pos, neg):
    """Chance that a value of `pos` is above a value of `neg` (ties count half)."""
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                       # average ranks over ties
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def best_threshold(known, unknown):
    """The cut on a best score that splits two samples with the highest balanced accuracy."""
    cuts = np.unique(np.concatenate([known, unknown]))
    cuts = np.concatenate([cuts, [cuts.max() + 1e-9]])
    acc = [((known >= c).mean() + (unknown < c).mean()) / 2.0 for c in cuts]
    return float(cuts[int(np.argmax(acc))])


def handshake_threshold(DA, DB, pi):
    """A cut for "is this word in my vocabulary", from the handshake alone. Half of the anchors stand in
    for words and the other half stay reference points. A stand-in the receiver is allowed to match gives
    a "known" best score; the same message with its own entry taken away gives an "unknown" one."""
    n = len(pi)
    ref, word = np.arange(0, n, 2), np.arange(1, n, 2)
    T = lib.decode_scores(DA[word][:, ref], DB[pi[word]][:, pi[ref]], np.arange(len(ref)))
    known = T.max(1)
    off = T.copy()
    np.fill_diagonal(off, -np.inf)
    return best_threshold(known, off.max(1))


def rebuild_scores(Ra, Rb, anchors, words, pi):
    """Another way to name, reported beside June's decoder: the receiver rebuilds each sent word as a point
    in its own space (`run_interpreter.rebuild`'s arithmetic) and scores its own words by cosine to it."""
    DA, MA = rl.profiles_split(Ra, anchors, words)
    Rb = np.asarray(Rb, dtype=np.float64)
    mu = Rb[anchors].mean(0)

    def unit(idx):
        X = Rb[idx] - mu
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    b = unit(anchors)[pi]
    G = ri._cos(DA)
    lam = ri.pick_ridge(G, b)
    z = np.linalg.solve(G + lam * np.eye(len(G)), ri._cos(MA).T).T @ b
    z /= (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    return z @ unit(words).T


def read_pair(S, kinds, known_masks, tau):
    """Readings of one score matrix (sent word x receiver's word)."""
    n = S.shape[0]
    truth = np.arange(n)
    pick = S.argmax(1)
    row = {"name_top1": _r((pick == truth).mean(), 4),
           "name_top5": _r((np.argsort(-S, axis=1)[:, :5] == truth[:, None]).any(1).mean(), 4)}
    if kinds is not None:
        for s, name in enumerate(SETS):
            m = truth // NB == s
            row[f"name_top1_{name}"] = _r((pick[m] == truth[m]).mean(), 4)
    opens = []
    for K in known_masks:
        SK = np.where(K[None, :], S, -np.inf)
        best, arg = SK.max(1), SK.argmax(1)
        o = {"known_top1": _r((arg[K] == truth[K]).mean(), 4), "auc": _r(auc(best[K], best[~K]), 4),
             "balanced_accuracy_at_handshake_cut": _r(((best[K] >= tau).mean() + (best[~K] < tau).mean()) / 2.0, 4),
             "known_kept_and_right": _r(((best[K] >= tau) & (arg[K] == truth[K])).mean(), 4)}
        if kinds is not None:
            u = (~K) & (kinds >= 0)
            o["gist_same_kind"] = _r((kinds[arg[u]] == kinds[u]).mean(), 4)
            o["gist_n"] = int(u.sum())
            # chance for the gist: a word of the receiver's vocabulary picked at random
            o["gist_chance"] = _r(np.mean([(kinds[K] == kinds[w]).mean() for w in np.where(u)[0]]), 4)
        opens.append(o)
    row["open"] = opens
    return row


def teach_read(Mt, Mb, Mc, pi_tb, pi_cb, K):
    """The learner b holds the words K. The teacher's messages for the other words are kept as b's entries
    for them (read through the teacher-learner dictionary). A third model sends every word."""
    E = Mb.copy()
    inv = np.empty(len(pi_tb), dtype=np.int64)
    inv[pi_tb] = np.arange(len(pi_tb))
    E[~K] = Mt[~K][:, inv]                      # b's anchor j holds what the teacher said of its own anchor inv[j]
    S = lib.decode_scores(Mc, E, pi_cb)
    pick = S.argmax(1)
    truth = np.arange(len(K))
    return {"taught_top1": _r((pick[~K] == truth[~K]).mean(), 4), "native_top1": _r((pick[K] == truth[K]).mean(), 4),
            "taught_picked_among_taught": _r((~K)[pick[~K]].mean(), 4)}


def _three_families(a, b, c):
    return len({FAMILY[a], FAMILY[b], FAMILY[c]}) == 3


def run_arena(arena, names, R, anchors_of, words, kinds, dict_of, splits):
    """Pairs, open-set halves and teaching triples of one arena. anchors_of(split) and dict_of(split, a, b)
    give the shared anchors and the found dictionary; words are the receiver's vocabulary beyond them."""
    pairs, teach, selfs = [], [], []
    n_words = len(words)
    for sp in range(splits):
        anchors = anchors_of(sp)
        pre = {m: rl.profiles_split(R[m], anchors, words) for m in names}
        ident = np.arange(len(anchors))
        masks = {}
        for bi, b in enumerate(names):
            ms = []
            for h in range(SPLITS):
                rng = np.random.default_rng([SEED, rl.A_MINDS.index(b) if arena == "A" else bi, sp, h,
                                             1 if arena == "A" else 0])
                K = np.zeros(n_words, dtype=bool)
                K[rng.permutation(n_words)[:n_words // 2]] = True
                ms.append(K)
            masks[b] = ms
        for m in names:                          # the pipeline: one model on both sides, the true dictionary
            S = lib.decode_scores(pre[m][1], pre[m][1], ident)
            row = read_pair(S, kinds, masks[m], handshake_threshold(pre[m][0], pre[m][0], ident))
            selfs.append({"arena": arena, "model": m, "split": sp, "name_top1": row["name_top1"],
                          "auc_min": min(o["auc"] for o in row["open"])})
        for a in names:
            for b in names:
                if a == b:
                    continue
                pi = dict_of(sp, a, b)
                S = lib.decode_scores(pre[a][1], pre[b][1], pi)
                tau = handshake_threshold(pre[a][0], pre[b][0], pi)
                row = read_pair(S, kinds, masks[b], tau)
                St = lib.decode_scores(pre[a][1], pre[b][1], ident)
                Sr = rebuild_scores(R[a], R[b], anchors, words, pi)
                row.update({"arena": arena, "a": a, "b": b, "split": sp, "xfam": FAMILY[a] != FAMILY[b],
                            "dictionary_right": _r((pi == ident).mean(), 4),
                            "name_top1_true_dictionary": _r((St.argmax(1) == np.arange(n_words)).mean(), 4),
                            "name_top1_rebuild": _r((Sr.argmax(1) == np.arange(n_words)).mean(), 4),
                            "handshake_cut": _r(tau, 4)})
                pairs.append(row)
        for t in names:
            for b in names:
                for c in names:
                    if not _three_families(t, b, c):
                        continue
                    pi_tb, pi_cb = dict_of(sp, t, b), dict_of(sp, c, b)
                    rs = [teach_read(pre[t][1], pre[b][1], pre[c][1], pi_tb, pi_cb, K) for K in masks[b]]
                    r = {k: _r(np.mean([x[k] for x in rs]), 4) for k in rs[0]}     # mean over the learner's halves
                    r.update({"arena": arena, "teacher": t, "learner": b, "speaker": c, "split": sp})
                    teach.append(r)
    return pairs, teach, selfs


def summarise(pairs, teach, selfs, n_words, has_kinds):
    X = [p for p in pairs if p["xfam"]]

    def mean(rs, f):
        v = [r[f] for r in rs if r.get(f) is not None]
        return _r(np.mean(v)) if v else None
    O = [o for p in X for o in p["open"]]
    out = {"n_words": int(n_words), "chance": _r(1.0 / n_words), "n_pairs": len(X),
           "name": {"top1": mean(X, "name_top1"), "top5": mean(X, "name_top5"),
                    "top1_min": _r(min(p["name_top1"] for p in X), 4),
                    "top1_true_dictionary": mean(X, "name_top1_true_dictionary"),
                    "top1_rebuild": mean(X, "name_top1_rebuild"),
                    "dictionary_right": mean(X, "dictionary_right")},
           "open": {"n": len(O), "auc": mean(O, "auc"), "auc_min": _r(min(o["auc"] for o in O), 4),
                    "known_top1": mean(O, "known_top1"),
                    "balanced_accuracy_at_handshake_cut": mean(O, "balanced_accuracy_at_handshake_cut"),
                    "known_kept_and_right": mean(O, "known_kept_and_right"), "chance_known": _r(2.0 / n_words)},
           "teach": {"n": len(teach), "taught_top1": mean(teach, "taught_top1"),
                     "taught_top1_min": _r(min(t["taught_top1"] for t in teach), 4) if teach else None,
                     "native_top1": mean(teach, "native_top1"),
                     "taught_picked_among_taught": mean(teach, "taught_picked_among_taught")},
           "same_model": {"n": len(selfs), "name_top1_min": _r(min(s["name_top1"] for s in selfs), 4),
                          "auc_min": _r(min(s["auc_min"] for s in selfs), 4)}}
    if has_kinds:
        for name in SETS:
            out["name"][f"top1_{name}"] = mean(X, f"name_top1_{name}")
        out["gist"] = {"same_kind": mean(O, "gist_same_kind"), "chance": mean(O, "gist_chance"),
                       "same_kind_min": _r(min(o["gist_same_kind"] for o in O), 4)}
    return out


def fresh_world(smoke):
    """Fresh arrays: per model its 576 words (June's, the new kinds, the drawn words), the 288 anchors, the
    288 other words, their kinds (-1 for the drawn words), and the forward run's found dictionaries."""
    if smoke:
        r = np.random.default_rng(23)
        names = list(rf.OLD) + list(rf.NEW_ALL)[:5]
        cents = r.standard_normal((32, 40))
        Z = np.concatenate([np.repeat(cents[:16], 12, 0), np.repeat(cents[16:], 12, 0),
                            3.0 * r.standard_normal((192, 40))]) + 0.6 * r.standard_normal((576, 40))
        R = {}
        for m in names:
            Q, _ = np.linalg.qr(r.standard_normal((40, 40)))
            R[m] = (Z + 0.3 * r.standard_normal(Z.shape)) @ Q
        dicts = {}
        for a in names:
            for b in names:
                if a != b:
                    for s in SETS:
                        pi = np.arange(NB)
                        sw = r.permutation(NB)[:8]                   # a found dictionary with 8 anchors wrong
                        pi[sw] = pi[np.roll(sw, 1)]
                        dicts[f"{s}|{a}|{b}"] = pi
        stamp = None
    else:
        reps, names, control = rf.load()
        if control["inputs_ok"] != 1:
            raise SystemExit("run_nolist.py: the forward test's inputs do not pass its own checks")
        R = {m: np.concatenate([np.asarray(reps[s][m], dtype=np.float64) for s in SETS]) for m in names}
        z = np.load(DICTS)
        dicts = {k: z[k].astype(np.int64) for k in z.files}
        stamp = {"reps_fresh.npz": rl._sha(rf.FRESH), "reps_clean.npz": rl._sha(rf.CLEAN),
                 "dictionaries_forward.npz": rl._sha(DICTS)}
    anchors = np.concatenate([np.arange(NB) + 2 * NB * s for s in range(3)])
    words = anchors + NB
    kinds = np.concatenate([np.arange(NB) // lib.GROUP, 8 + np.arange(NB) // lib.GROUP, -np.ones(NB, dtype=np.int64)])

    def dict_of(sp, a, b):
        return np.concatenate([dicts[f"{s}|{a}|{b}"] + NB * i for i, s in enumerate(SETS)])
    return names, R, anchors, words, kinds, dict_of, stamp


def bank_search(arg):
    sp, a, b, ia, ib = arg
    w = _W["A"]
    anchors = w["anchors_of"][sp]
    DA = rl.profiles_split(w["reps"][a], anchors, anchors[:1])[0]
    DB = rl.profiles_split(w["reps"][b], anchors, anchors[:1])[0]
    n = len(anchors)
    seed = [SEED, 7, sp, ia, ib]
    rng = np.random.default_rng(seed)
    ha, hb = rng.permutation(n), rng.permutation(n)
    out = lm.search(DA[ha][:, ha], DB[hb][:, hb], seed + [1])
    pi = np.empty(n, dtype=np.int64)
    pi[ha] = hb[out["pi"]]
    return (sp, a, b), pi


def bank_world(smoke):
    reps, anchorsA, probesA = rl.load_arena_a(smoke)
    anchorsA, probesA = np.asarray(anchorsA), np.asarray(probesA)
    n_anchor = A_ANCHORS if not smoke else len(anchorsA) // 2
    anchors_of, words_of = [], []
    for sp in range(A_SPLITS if not smoke else 1):
        p = np.random.default_rng([SEED, 5, sp]).permutation(len(anchorsA))
        anchors_of.append(anchorsA[p[:n_anchor]])
        words_of.append(np.concatenate([anchorsA[p[n_anchor:]], probesA]))
    return {"reps": reps, "anchors_of": anchors_of, "words_of": words_of}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    res, detail = {}, {}

    names, R, anchors, words, kinds, dict_of, stamp = fresh_world(a.smoke)
    pairs, teach, selfs = run_arena("F", names, R, lambda sp: anchors, words, kinds, dict_of, 1)
    res["F"] = summarise(pairs, teach, selfs, len(words), True)
    detail["F"] = {"pairs": pairs, "teach": teach, "same_model": selfs}

    A = bank_world(a.smoke)
    _init({"A": A})
    minds = list(rl.A_MINDS)
    jobs = [(sp, x, y, i, j) for sp in range(len(A["anchors_of"])) for i, x in enumerate(minds)
            for j, y in enumerate(minds) if x != y]
    with Pool(a.procs, initializer=_init, initargs=({"A": A},)) as pool:
        D = dict(pool.map(bank_search, jobs, chunksize=1))
    pa, ta, sa = [], [], []
    for sp in range(len(A["anchors_of"])):
        p, t, s = run_arena("A", minds, A["reps"], lambda _sp, sp=sp: A["anchors_of"][sp], A["words_of"][sp], None,
                            lambda _sp, x, y, sp=sp: D[(sp, x, y)], 1)
        for r in p + t + s:
            r["split"] = sp
        pa, ta, sa = pa + p, ta + t, sa + s
    res["A"] = summarise(pa, ta, sa, len(A["words_of"][0]), False)
    detail["A"] = {"pairs": pa, "teach": ta, "same_model": sa}

    lows = [res[k]["same_model"]["name_top1_min"] for k in ("F", "A")]
    res["control"] = {"same_model_names_every_word_min": _r(min(lows), 4),
                      "n": res["F"]["same_model"]["n"] + res["A"]["same_model"]["n"], "ok": int(min(lows) >= 0.99)}
    res["detail"] = detail

    from styxx.prereg_ci import rescore
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("run_nolist.py", "run_interpreter.py", "run_forward.py", "telepathy_landmarks.py", "run_landmarks.py",
              "telepathy_search.py", "telepathy_lib.py", "run.py")
    if not a.smoke:
        stamp.update({f: rl._sha(rl.DW / f) for f in rl.A_FILES.values()})
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
               "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_nolist.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_nolist_smoke.json" if a.smoke else "receipt_nolist.json")
    if out.exists() and not a.smoke:
        print(f"run_nolist.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("control", "F", "A")}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
