"""TELEPATHY v1, rows back: the plan's decision rule on arrays that are made up.

    python papers/mind-instrument/telepathy-v1/rows_back_rule_on_made_up_worlds.py [--out FILE] [--only N]

numpy and this checkout's styxx package. No array file of the study is opened: every array here is made up
from a seed. The script is not locked by the plan and gates nothing. It is the record, made before the plan
was sealed, of how the plan's table behaves where the answer is known.

Ten made-up models with the study's families and start-token models. A clean row is the mean of 7 unit
states of a word. A "June" row is the mean of those 7 and one more unit state, as the lab's rows are
built. What the eighth state is decides the kind of world:

  planted   in the made-up position-0 rows it is one fixed unit vector per model; in every other row it is
            one more ordinary state of the word
  even      in every row it is a much noisier state of the word: no kind of row is special
  mixed     both: the fixed vector in the position-0 rows, the noisier state in every other row

Each world is scored with run_rows_back's own functions, the two known sets and the two gated sets. The
verdict is the plan's table reading of it (styxx.prereg_ci.rescore) with the control taken as passed. The
four sets the table does not read are not scored: their places are filled with the clean set's hits. For
comparison the same worlds are also read with the draw of the probe words alone, the rule of an earlier
draft of the plan.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_rows_back as rb          # noqa: E402
v1, lib = rb.v1, rb.lib

KINDS = ("planted", "even", "mixed")
SEEDS = tuple(range(101, 113))
DIM = 40
N_P0 = 80                           # made-up position-0 rows per model that has any
BAR = 0.975


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def world(seed: int, kind: str) -> tuple:
    """(june, clean, rows) for one made-up world. rows[m]: the made-up position-0 rows of model m."""
    if kind not in KINDS:
        raise ValueError(kind)
    r = np.random.default_rng(seed)
    n = rb.N_ROWS
    groups = r.standard_normal((n // lib.GROUP, DIM))              # 16 groups of 12 words
    words = np.repeat(groups, lib.GROUP, 0) + 0.6 * r.standard_normal((n, DIM))
    base = r.choice(n, N_P0, replace=False)
    lists, june, clean, rows = {}, {}, {}, {}
    for m in v1.MINDS:
        q, _ = np.linalg.qr(r.standard_normal((DIM, DIM)))
        w = (words + 0.3 * r.standard_normal(words.shape)) @ q     # this model's own view of the words
        mean = unit(r.standard_normal(DIM)) * 2.0 * np.linalg.norm(w, axis=1).mean()
        states = unit(mean[None, None, :] + w[:, None, :] + 0.5 * r.standard_normal((n, 7, DIM)))
        c = states.mean(1)
        if m in v1.START_TOKEN:
            p0 = []
        else:
            fam = v1.FAMILY[m]
            if fam not in lists:    # one list per family: the base list with about a fifth of it exchanged
                keep = base[r.random(N_P0) > 0.2]
                other = r.choice(np.setdiff1d(np.arange(n), base), N_P0 - len(keep), replace=False)
                lists[fam] = sorted(int(i) for i in np.concatenate([keep, other]))
            p0 = lists[fam]
        spread = 1.5 if kind in ("even", "mixed") else 0.5
        eighth = unit(mean[None, :] + w + spread * r.standard_normal((n, DIM)))
        if p0 and kind in ("planted", "mixed"):
            fixed = unit(r.standard_normal(DIM))
            eighth[p0] = unit(fixed[None, :] + 0.02 * r.standard_normal((len(p0), DIM)))
        clean[m] = c.astype(np.float32)
        june[m] = ((7.0 * c + eighth) / 8.0).astype(np.float32)
        rows[m] = p0
    return june, clean, rows


def read(june: dict, clean: dict, rows: dict) -> dict:
    """The receipt-shaped numbers the plan's table reads, for one world."""
    hits, xpairs = {}, None
    for arm in rb.KNOWN + rb.GATED:
        _, hits[arm], xpairs = rb.score(rb.build(june, clean, rows, arm))
    for arm in rb.SECONDARY:
        hits[arm] = hits["clean"]                                   # not scored and not read
    totals = rb.hit_totals(hits)
    resampled = rb.resample(rb.hits_per_word(hits), rb.hits_per_pair(hits), xpairs)
    return {"hits": totals, "decodings": len(xpairs) * lib.NP_,
            "shares": rb.shares_in_hits(totals, len(xpairs) * lib.NP_),
            "side": rb.side_of_the_share(totals, resampled)}


def words_only(got: dict) -> str:
    """The same rows read with the draw of the probe words alone."""
    p, o = (got["side"][g] for g in rb.GATED)
    if p["over_probe_words"] < BAR or o["over_probe_words"] < BAR:
        return "NOT_SETTLED"
    return {(True, False): "ONLY_POSITION0", (False, True): "ONLY_OTHER", (True, True): "EACH",
            (False, False): "NEITHER"}[(p["share_is_at_least_half"], o["share_is_at_least_half"])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "rows_back_rule_on_made_up_worlds.txt"))
    ap.add_argument("--only", type=int, default=None, help="score this many seeds of each kind (a quick look)")
    a = ap.parse_args()
    from styxx.prereg_ci import rescore
    plan = (rb.REPO / rb.PREREG).read_text(encoding="utf-8")
    seeds = SEEDS[:a.only] if a.only else SEEDS
    out, tally, tally_words = [], {}, {}
    say = out.append
    say("the plan's table on made-up arrays: %d kinds of world, seeds %d to %d, %d models, %d dimensions, "
        "%d made-up position-0 rows in each model that has any" % (len(KINDS), seeds[0], seeds[-1],
                                                                    len(v1.MINDS), DIM, N_P0))
    say("kind    seed | top-1 clean  June | rise in hits | share: position-0 rows back, other rows back | "
        "side over words, over pairs: position-0 ; other | the table | words alone")
    for kind in KINDS:
        for seed in seeds:
            got = read(*world(seed, kind))
            h, sh, sd = got["hits"], got["shares"], got["side"]
            if sh[rb.GATED[0]] is None:
                verdict = alone = "NO_RISE (no share is given)"
                cells = "     -      - |    -     - ;    -     -"
            else:
                sc = rescore(plan, {"smoke": False, "result": {
                    "control": {"ok": 1}, "shares": {"top1": sh}, "side_of_the_share": sd}})
                if sc["code"] is not None:
                    raise SystemExit("the plan's table does not read this: %s %s" % (sc["code"], sc["detail"]))
                verdict, alone = sc["verdict"], words_only(got)
                p, o = (sd[g] for g in rb.GATED)
                cells = "%+6.3f %+6.3f | %.4f %.4f ; %.4f %.4f" % (
                    sh[rb.GATED[0]], sh[rb.GATED[1]], p["over_probe_words"], p["over_pairs_of_models"],
                    o["over_probe_words"], o["over_pairs_of_models"])
            tally.setdefault(kind, {}).setdefault(verdict, []).append(seed)
            tally_words.setdefault(kind, {}).setdefault(alone, []).append(seed)
            say("%-7s %4d | %.4f %.4f | %5d | %s | %s | %s" % (
                kind, seed, h["clean"] / got["decodings"], h["june"] / got["decodings"],
                h["clean"] - h["june"], cells, verdict, alone))
            print(out[-1], flush=True)
    say("")
    for kind in KINDS:
        say("%s, %d worlds. The table: %s" % (kind, len(seeds), "; ".join(
            "%s %d" % (v, len(s)) for v, s in sorted(tally[kind].items()))))
        say("%s  with the draw of words alone: %s" % (" " * len(kind), "; ".join(
            "%s %d" % (v, len(s)) for v, s in sorted(tally_words[kind].items()))))
    say("")
    say("made-up arrays only; %d worlds. Another machine's linear algebra can make slightly different "
        "worlds: the counts are the record, not their last digits." % (len(KINDS) * len(seeds)))
    if not a.only:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(out) + "\n")
    print("\n".join(out[-(2 * len(KINDS) + 2):]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
