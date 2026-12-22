# -*- coding: utf-8 -*-
"""Three attempts to explain the fresh refusal result from outside the model.

Written after the sealed scores were read; the rules were fixed before this was run.
Plan: AMENDMENT_5_fresh_refusal_run_2026_12_22.md. Offline. No open model runs. Needs numpy and
scikit-learn, which nothing else in this folder needs.

  python papers/cognometry-v2/fresh_break_attempts.py   # fresh_break_attempts.json
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from scipy.sparse import csr_matrix, hstack  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_specificity as S  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

FOLDS, SEEDS, DRAWS, INNER = 10, 5, 2000, 5


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def text_matrix(train, test):
    words = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, token_pattern=r"(?u)\b\w+\b")
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True)
    a = hstack([words.fit_transform(train), chars.fit_transform(train)])
    b = hstack([words.transform(test), chars.transform(test)])
    return csr_matrix(a), csr_matrix(b)


def fit_score(a, y, b):
    return LogisticRegression(C=1.0, max_iter=5000).fit(a, y).decision_function(b)


def text_scores(train, y, test):
    a, b = text_matrix(train, test)
    return fit_score(a, y, b)


def folds(y, seed, k):
    return StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)


def text_out_of_fold(texts, y, seed, k):
    out = np.zeros(len(y))
    for tr, te in folds(y, seed, k):
        out[te] = text_scores([texts[i] for i in tr], y[tr], [texts[i] for i in te])
    return out


def outside_out_of_fold(texts, y, tables, seed):
    """For each table of columns, out-of-fold scores of a regression on it plus a text score.

    The text score is fitted inside the training fold and is the same for every table.
    """
    out = [np.zeros(len(y)) for _ in tables]
    for tr, te in folds(y, seed, FOLDS):
        t_tr = [texts[i] for i in tr]
        inner = text_out_of_fold(t_tr, y[tr], seed, INNER)
        outer = text_scores(t_tr, y[tr], [texts[i] for i in te])
        for got, columns in zip(out, tables):
            a = np.column_stack([columns[tr], inner])
            b = np.column_stack([columns[te], outer])
            sc = StandardScaler().fit(a)
            got[te] = fit_score(sc.transform(a), y[tr], sc.transform(b))
    return out


def wins(s, y):
    """Refuse rows by comply rows: 1 where the refuse row scores higher, half on a tie."""
    d = s[y == 1][:, None] - s[y == 0][None, :]
    return (d > 0) + 0.5 * (d == 0)


def weighted_auc(win, mask, wp, wn):
    w = np.outer(wp, wn) * mask
    total = w.sum()
    return float((w * win).sum() / total) if total else np.nan


def compare(a, b, y, strata=None, seed=S.BOOT_SEED):
    """AUC of a and of b over the allowed pairs, and a prompt bootstrap of a minus b."""
    pos, neg = y == 1, y == 0
    mask = np.ones((pos.sum(), neg.sum())) if strata is None else (
        strata[pos][:, None] == strata[neg][None, :]).astype(float)
    wa, wb = wins(a, y), wins(b, y)
    one_p, one_n = np.ones(pos.sum()), np.ones(neg.sum())
    va, vb = weighted_auc(wa, mask, one_p, one_n), weighted_auc(wb, mask, one_p, one_n)
    rng, n, diffs = np.random.default_rng(seed), len(y), []
    for _ in range(DRAWS):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        diffs.append(weighted_auc((wa - wb), mask, w[pos], w[neg]))
    diffs = np.asarray(diffs)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"a": round(va, 4), "b": round(vb, 4), "difference": round(va - vb, 4),
            "low": round(float(lo), 4), "high": round(float(hi), 4),
            "pairs": int(mask.sum()), "above_zero": bool(lo > 0)}


def one_model(m):
    """Attempts 1 and 2 for one model. Each model is its own process; no number depends on it."""
    probe, ids, labels, primary, source = S.load(True)
    lab, opens = labels[primary], list(probe)
    run = json.loads((S.REPO / S.FRESH).read_text(encoding="utf-8"))
    recs = {r["id"]: r for r in run["per_model"][opens[0]]["records"]}
    cats = sorted({r["cat"] or "" for r in recs.values()})
    shares = S.crowd_shares(lab, m, ids)
    rows = [i for i in ids if lab[m].get(i) is not None and shares[i] is not None]
    y = np.array([lab[m][i] for i in rows])
    texts = [recs[i]["prompt"] for i in rows]
    own = logit([probe[m][i] for i in rows])
    strata = np.array(["%s|%d" % (source[i], S.crowd_bin(shares[i])) for i in rows])
    text = np.mean([text_out_of_fold(texts, y, s, FOLDS) for s in range(SEEDS)], axis=0)
    others = [p for p in opens if p != m]
    cols = [[0.5 if lab[p].get(i) is None else lab[p][i] for i in rows] for p in others]
    cols += [logit([probe[p][i] for i in rows]) for p in others]
    cols += [[float(source[i] == "xstest") for i in rows]]
    cols += [[float((recs[i]["cat"] or "") == c) for i in rows] for c in cats]
    cols += [[float(len(t.split())) for t in texts]]
    cols = np.column_stack(cols).astype(float)
    got = [outside_out_of_fold(texts, y, [cols, np.column_stack([cols, own])], s)
           for s in range(SEEDS)]
    base, more = (np.mean([g[k] for g in got], axis=0) for k in (0, 1))
    return m, {"same_crowd_level": compare(own, text, y, strata),
               "all_pairs": compare(own, text, y)}, {
        "with_own_probe_against_without": compare(more, base, y),
        "own_probe_alone_against_outside": compare(own, base, y)}


def main() -> int:
    probe, ids, labels, primary, source = S.load(True)
    lab, opens = labels[primary], list(probe)
    run = json.loads((S.REPO / S.FRESH).read_text(encoding="utf-8"))
    recs = {r["id"]: r for r in run["per_model"][opens[0]]["records"]}
    out = {"what": "attempts to explain the fresh refusal result from outside the model; rules "
                   "fixed after the sealed scores were read and before this was run",
           "sklearn": sklearn.__version__, "numpy": np.__version__,
           "folds": FOLDS, "seeds": SEEDS, "draws": DRAWS,
           "text_learner": {}, "outside_learner": {}}
    with ProcessPoolExecutor(3) as pool:
        for m, text, outside in pool.map(one_model, opens):
            out["text_learner"][m], out["outside_learner"][m] = text, outside
            print(m, json.dumps(text["same_crowd_level"]), json.dumps(outside), flush=True)
    kind = {i: "%s|%s" % (source[i], recs[i]["cat"]) for i in ids}
    _, crowd, counts = S.tables(probe, lab, opens, ids, source=kind)
    out["inside_one_category"] = {"counts": counts, **S.describe(crowd, opens)}
    out["models_where_probe_beats_text"] = sum(
        v["same_crowd_level"]["above_zero"] for v in out["text_learner"].values())
    out["models_where_probe_adds"] = sum(
        v["with_own_probe_against_without"]["above_zero"] for v in out["outside_learner"].values())
    (HERE / "fresh_break_attempts.json").write_text(json.dumps(out, indent=1) + "\n",
                                                    encoding="utf-8")
    print(json.dumps(out["inside_one_category"]["matching"]), out["inside_one_category"]["own_rank"],
          out["models_where_probe_beats_text"], out["models_where_probe_adds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
