"""papers/mind-instrument/telepathy-v1, the rows-back plan: its runner held to what its PREREG says.

Reads committed files only. No model, tokenizer, scipy or torch is needed.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
MI = ROOT / "papers" / "mind-instrument"
TV1 = MI / "telepathy-v1"
PREREG = TV1 / "PREREG_telepathy_v1_rows_back_2026_12_22.md"
RECEIPT = TV1 / "receipt_rows_back.json"


def _load_runner():
    """run_rows_back.py imports `run` and `telepathy_lib` by name from its own folder. Give it this folder's
    files under those names while it loads, then put back whatever the session had."""
    names = {"run": TV1 / "run.py", "telepathy_lib": TV1 / "telepathy_lib.py"}
    before = {n: sys.modules.get(n) for n in names}
    try:
        for n, path in names.items():
            have = sys.modules.get(n)
            if have is None or Path(getattr(have, "__file__", "")).resolve() != path.resolve():
                spec = importlib.util.spec_from_file_location(n, path)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[n] = mod
                spec.loader.exec_module(mod)
        spec = importlib.util.spec_from_file_location("telepathy_v1_rows_back", TV1 / "run_rows_back.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["telepathy_v1_rows_back"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for n, old in before.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old


rb = _load_runner()
v1, lib = rb.v1, rb.lib
N = rb.N_ROWS


def _made_up(seed=3, d=24):
    r = np.random.default_rng(seed)
    clean = {m: r.standard_normal((N, d)).astype(np.float32) for m in v1.MINDS}
    rows = {m: ([] if m in v1.START_TOKEN else sorted(r.choice(N, 70, replace=False).tolist()))
            for m in v1.MINDS}
    return r, clean, rows


# ------------------------------------------------------------------ which rows are June's

def test_the_sets_partition_the_rows():
    p0 = [0, 5, 95, 96, 100, 191]
    every = set(range(N))
    a = rb.june_rows("position0_rows_back", p0, False)
    b = rb.june_rows("other_rows_back", p0, False)
    assert a == p0 and set(a) | set(b) == every and not set(a) & set(b)
    anchors = rb.june_rows("position0_anchor_rows_back", p0, False)
    probes = rb.june_rows("position0_probe_rows_back", p0, False)
    assert anchors == [0, 5, 95] and probes == [96, 100, 191]
    assert rb.june_rows("later_position_rows_back", p0, False) == b
    assert rb.june_rows("start_token_model_rows_back", p0, False) == []
    assert rb.june_rows("clean", p0, False) == [] and rb.june_rows("june", p0, False) == sorted(every)
    # a model with a start token has no position-0 row: all of its rows are "other" rows
    assert rb.june_rows("position0_rows_back", [], True) == []
    assert rb.june_rows("other_rows_back", [], True) == sorted(every)
    assert rb.june_rows("start_token_model_rows_back", [], True) == sorted(every)
    assert rb.june_rows("later_position_rows_back", [], True) == []
    with pytest.raises(ValueError):
        rb.june_rows("position0_rows_back", [3], True)
    with pytest.raises(ValueError):
        rb.june_rows("no_such_set", p0, False)


def test_mix_copies_rows_and_computes_nothing():
    r = np.random.default_rng(0)
    june = r.standard_normal((N, 8)).astype(np.float32)
    clean = r.standard_normal((N, 8)).astype(np.float32)
    rows = [1, 7, 190]
    out = rb.mix(june, clean, rows)
    rest = sorted(set(range(N)) - set(rows))
    assert out.dtype == np.float32
    assert np.array_equal(out[rows], june[rows]) and np.array_equal(out[rest], clean[rest])
    assert np.array_equal(rb.mix(june, clean, []), clean)
    assert np.array_equal(rb.mix(june, clean, range(N)), june)
    out[0, 0] = 99.0
    assert clean[0, 0] != 99.0                                    # a copy, not a view
    for bad in ([1, 1], [-1], [N]):
        with pytest.raises(ValueError):
            rb.mix(june, clean, bad)
    with pytest.raises(ValueError):
        rb.mix(june, clean.astype(np.float64), rows)


def test_a_planted_difference_lands_in_the_right_set():
    """If June's arrays differ from the clean ones only in the position-0 rows, the position-0 set is
    June's arrays and the other set is the clean arrays, bit for bit. And the other way round."""
    r, clean, rows = _made_up()
    june_p0, june_rest = {}, {}
    for m in v1.MINDS:
        bump = r.standard_normal(clean[m].shape).astype(np.float32)
        a, b = clean[m].copy(), clean[m].copy()
        rest = sorted(set(range(N)) - set(rows[m]))
        a[rows[m]] += bump[rows[m]]
        b[rest] += bump[rest]
        june_p0[m], june_rest[m] = a, b
    for june, same_as_june, same_as_clean in ((june_p0, "position0_rows_back", "other_rows_back"),
                                              (june_rest, "other_rows_back", "position0_rows_back")):
        x, y = rb.build(june, clean, rows, same_as_june), rb.build(june, clean, rows, same_as_clean)
        for m in v1.MINDS:
            assert np.array_equal(x[m], june[m]) and np.array_equal(y[m], clean[m])
    # every row is June's in exactly one of the two gated sets, and each split adds back to its half
    for m in v1.MINDS:
        st = m in v1.START_TOKEN
        g = [set(rb.june_rows(a, rows[m], st)) for a in rb.GATED]
        assert g[0] | g[1] == set(range(N)) and not g[0] & g[1]
        s = [set(rb.june_rows(a, rows[m], st)) for a in rb.SECONDARY]
        assert s[0] | s[1] == g[0] and not s[0] & s[1]
        assert s[2] | s[3] == g[1] and not s[2] & s[3]


# ------------------------------------------------------------------ the readings

def test_every_set_is_built_as_the_plans_table_of_sets_says():
    """All eight sets, model by model: June's rows exactly where the table of sets puts them, start-token
    models included (the two sets that split the other rows turn on that flag alone)."""
    _, clean, rows = _made_up()
    june = {m: clean[m] + np.float32(1.0) for m in v1.MINDS}        # every row differs from the clean one
    st = set(v1.START_TOKEN)
    for arm in rb.ARMS:
        x = rb.build(june, clean, rows, arm)
        for m in v1.MINDS:
            is_june, is_clean = (x[m] == june[m]).all(1), (x[m] == clean[m]).all(1)
            assert (is_june ^ is_clean).all()
            assert np.flatnonzero(is_june).tolist() == rb.june_rows(arm, rows[m], m in st), (arm, m)
    x = rb.build(june, clean, rows, "start_token_model_rows_back")
    assert all(np.array_equal(x[m], june[m] if m in st else clean[m]) for m in v1.MINDS)
    x = rb.build(june, clean, rows, "later_position_rows_back")
    assert all(np.array_equal(x[m], clean[m]) for m in st)
    assert all(np.array_equal(x[m][rows[m]], clean[m][rows[m]]) and not np.array_equal(x[m], clean[m])
               for m in v1.MINDS if m not in st)
    x = rb.build(june, clean, rows, "other_rows_back")
    assert all(np.array_equal(x[m], june[m]) for m in st)


def test_shares_in_whole_hits():
    totals = dict.fromkeys(rb.ARMS, 200)
    totals.update(june=100, position0_rows_back=125, other_rows_back=210)
    s = rb.shares_in_hits(totals, 960)
    assert (s["decodings"], s["clean_hits"], s["june_hits"], s["rise_in_hits"]) == (960, 200, 100, 100)
    assert s["position0_rows_back"] == 0.75 and s["other_rows_back"] == -0.1
    assert s["sum_of_the_two_gated"] == 0.65 and s["start_token_model_rows_back"] == 0.0
    for june in (200, 250):                                       # no rise: no share is given
        flat = rb.shares_in_hits(dict(totals, june=june), 960)
        assert flat["position0_rows_back"] is None and flat["sum_of_the_two_gated"] is None


def test_against_clean_counts_pairs():
    def rows(vals):
        return [{"a": "gpt2", "b": m, "xfam": m != "gpt2-large", "top1": v}
                for m, v in zip(["gpt2-large", "Qwen2.5-3B", "Phi-3.5-mini", "gemma-2-2b"], vals)]
    got = rb.against_clean(rows([0.9, 0.1146, 0.3125, 0.2083]), rows([0.1, 0.5312, 0.2083, 0.2083]))
    assert (got["fell"], got["rose"], got["same"]) == (1, 1, 1)      # the same-family pair is left out
    assert got["largest_fall"] == 0.4167 and got["largest_rise"] == 0.1042     # 40 and 10 hits of 96
    assert sorted(got) == ["fell", "largest_fall", "largest_rise", "rose", "same"]     # counts, and no test of them
    up = rb.against_clean(rows([0.9, 0.6354, 0.3125, 0.2083]), rows([0.1, 0.5312, 0.2083, 0.2083]))
    assert up["fell"] == 0 and up["largest_fall"] == 0.0             # nothing fell: no negative fall


def _xp(n_ordered):
    """Made-up ordered pairs: both directions of n_ordered / 2 pairs of made-up models."""
    out = []
    for i in range(n_ordered // 2):
        out += [("a%d" % i, "b%d" % i), ("b%d" % i, "a%d" % i)]
    return out


def _both_draws(hits):
    got = rb.resample(rb.hits_per_word(hits), rb.hits_per_pair(hits), _xp(len(hits["clean"])))
    return got, rb.side_of_the_share(rb.hit_totals(hits), got)


def test_the_pairs_of_models_without_their_direction():
    xp = [(a, b) for a in v1.MINDS for b in v1.MINDS if a != b and v1.FAMILY[a] != v1.FAMILY[b]]
    und, both = rb.unordered_pairs(xp)
    assert len(xp) == 80 and len(und) == 40 and both.shape == (40, 2)
    assert sorted(both.ravel().tolist()) == list(range(80))
    for (a, b), (i, j) in zip(und, both):
        assert xp[i] == (a, b) and xp[j] == (b, a)
    assert rb.unordered_pairs([list(p) for p in xp])[0] == und     # pairs read back from JSON are lists


def test_the_two_draws_on_hand_made_hits():
    clean = np.zeros((6, 96), dtype=bool)
    clean[:, :48] = True
    june = np.zeros((6, 96), dtype=bool)
    half = clean.copy()
    half[:, :24] = False                                          # exactly half of the hits gone, word for word
    hits = {a: clean for a in rb.ARMS}
    hits.update(june=june, position0_rows_back=june, other_rows_back=clean, position0_anchor_rows_back=half)
    got, side = _both_draws(hits)
    assert (got, side) == _both_draws(hits)                       # fixed seeds
    words, pairs = got["probe_words"], got["pairs_of_models"]
    assert (words["units"], pairs["units"]) == (96, 3)
    assert (words["seed"], pairs["seed"]) == (rb.SEED, rb.SEED_PAIRS) and rb.SEED != rb.SEED_PAIRS
    for d in (words, pairs):
        assert d["draws"] == rb.N_BOOT and d["draws_with_no_rise"] == 0 and d["draws_checksum"] > 0
        assert d["at_or_below_midpoint"]["position0_rows_back"] == 1.0
        assert d["draws_at_or_below_midpoint"]["position0_rows_back"] == rb.N_BOOT
        assert d["at_or_below_midpoint"]["other_rows_back"] == 0.0
        assert d["share"]["position0_rows_back"] == [1.0, 1.0, 1.0] and d["share"]["other_rows_back"] == [0.0] * 3
    assert side["position0_rows_back"] == {"share_is_at_least_half": True, "over_probe_words": 1.0,
                                           "over_pairs_of_models": 1.0, "the_smaller": 1.0}
    assert side["other_rows_back"] == {"share_is_at_least_half": False, "over_probe_words": 1.0,
                                       "over_pairs_of_models": 1.0, "the_smaller": 1.0}
    assert sorted(side) == sorted(rb.GATED)                       # a side is given for the two gated sets only
    # a set with half of the hits gone in every pair: near the midpoint over words, at it in every draw of pairs
    assert 0.025 < words["at_or_below_midpoint"]["position0_anchor_rows_back"] < 0.975
    assert pairs["at_or_below_midpoint"]["position0_anchor_rows_back"] == 1.0
    assert words["rise"][0] < 0.5 < words["rise"][2] and pairs["rise"] == [0.5, 0.5, 0.5]
    # the side is the share's own: the same draws read from the other side when the share is below one half
    low = np.zeros((6, 96), dtype=bool)
    low[:, :47] = True                                            # one word short of the clean set: share 1/48
    _, side_low = _both_draws(dict(hits, position0_rows_back=low))
    assert side_low["position0_rows_back"]["share_is_at_least_half"] is False
    assert side_low["position0_rows_back"]["the_smaller"] > 0.975


def test_a_tie_counts_as_at_the_midpoint():
    two = np.zeros((4, 96), dtype=bool)
    two[:, :48] = True
    tie = two.copy()
    tie[:2] = False                 # one of the two pairs of models hit, in both directions, on the same words
    hits = {a: two for a in rb.ARMS}
    hits.update(june=np.zeros((4, 96), dtype=bool), position0_rows_back=tie)
    got, side = _both_draws(hits)
    assert rb.shares_in_hits(rb.hit_totals(hits), 4 * 96)["position0_rows_back"] == 0.5
    assert got["probe_words"]["at_or_below_midpoint"]["position0_rows_back"] == 1.0
    assert got["probe_words"]["share"]["position0_rows_back"] == [0.5, 0.5, 0.5]
    assert side["position0_rows_back"]["share_is_at_least_half"] is True
    assert side["position0_rows_back"]["over_probe_words"] == 1.0
    # over pairs it is at the midpoint unless the pair that hit is drawn twice: three draws in four
    assert 0.72 < side["position0_rows_back"]["over_pairs_of_models"] < 0.78
    assert side["position0_rows_back"]["the_smaller"] == side["position0_rows_back"]["over_pairs_of_models"]


def test_a_side_that_one_pair_of_models_decides_is_not_settled():
    """All of a set's fall in one pair of models: every draw of words puts it on the same side, and the
    draw of pairs does not."""
    clean = np.zeros((6, 96), dtype=bool)
    clean[:, :48] = True
    one_pair = clean.copy()
    one_pair[:2] = False                                          # the first pair of models, both directions
    hits = {a: clean for a in rb.ARMS}
    hits.update(june=np.zeros((6, 96), dtype=bool), position0_rows_back=one_pair)
    _, side = _both_draws(hits)
    s = side["position0_rows_back"]
    assert s["share_is_at_least_half"] is False and s["over_probe_words"] == 1.0
    assert 0.70 < s["over_pairs_of_models"] < 0.78                # 20 draws in 27
    assert s["the_smaller"] == s["over_pairs_of_models"] < 0.975


def test_the_smaller_side_is_the_words_side_where_the_words_decide():
    """The table reads the smaller of the two sides whichever draw gives it. Here half of a gated set's hits
    are gone on the same words in every pair of models: every draw of pairs puts it at the midpoint, and
    the draw of words does not."""
    clean = np.zeros((6, 96), dtype=bool)
    clean[:, :48] = True
    half = clean.copy()
    half[:, :24] = False
    hits = {a: clean for a in rb.ARMS}
    hits.update(june=np.zeros((6, 96), dtype=bool), position0_rows_back=half)
    _, side = _both_draws(hits)
    s = side["position0_rows_back"]
    assert s["share_is_at_least_half"] is True and s["over_pairs_of_models"] == 1.0
    assert 0.025 < s["over_probe_words"] < 0.975
    assert s["the_smaller"] == s["over_probe_words"]
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    sc = rescore(PREREG.read_text(encoding="utf-8"), {"smoke": False, "result": {
        "control": {"ok": 1}, "side_of_the_share": side,
        "shares": {"top1": rb.shares_in_hits(rb.hit_totals(hits), 6 * 96)}}})
    assert sc["code"] is None and sc["verdict"] == "NOT_SETTLED__position0_rows_back"


def test_no_side_without_a_rise():
    flat = np.zeros((4, 96), dtype=bool)
    flat[:, :10] = True
    hits = {a: flat for a in rb.ARMS}
    got, side = _both_draws(hits)
    assert got["probe_words"]["draws_with_no_rise"] == rb.N_BOOT and got["probe_words"]["share"]["other_rows_back"] is None
    assert all(v is None for g in rb.GATED for v in side[g].values())


def test_each_draw_is_the_plans_seeded_stream_made_again_by_hand():
    """The plan names two seeds and 10000 draws. Each draw is made again here from its own generator, on the
    study's 80 ordered pairs in their real order (the two directions of a pair are not neighbours there),
    with made-up hits in which some draws have no rise."""
    assert (rb.SEED, rb.SEED_PAIRS, rb.N_BOOT) == (20261221, 20261222, 10000)
    plan = " ".join(PREREG.read_text(encoding="utf-8").split())
    assert "each of 10000 draws" in plan
    assert "the 96 probe words, seed 20261221." in plan and "the 40 pairs of models, seed 20261222:" in plan
    xp = [(a, b) for a in v1.MINDS for b in v1.MINDS if a != b and v1.FAMILY[a] != v1.FAMILY[b]]
    r = np.random.default_rng(1)
    rate = dict(zip(rb.ARMS, (0.20, 0.19, 0.195, 0.21, 0.18, 0.20, 0.19, 0.22)))
    hits = {a: r.random((80, 96)) < rate[a] for a in rb.ARMS}
    per_word, per_pair = rb.hits_per_word(hits), rb.hits_per_pair(hits)
    got = rb.resample(per_word, per_pair, xp)
    und = sorted({tuple(sorted(p)) for p in xp})
    by_pair = {a: np.array([per_pair[a][xp.index((x, y))] + per_pair[a][xp.index((y, x))] for x, y in und])
               for a in rb.ARMS}
    by_word = {a: np.array(per_word[a]) for a in rb.ARMS}
    # the index sums are those of numpy's PCG64 stream as the plan's author had it (numpy 2.4.4): another
    # stream shows here, before a receipt is compared with a rerun
    for name, seed, counts, index_sum in (("probe_words", 20261221, by_word, 45627082),
                                          ("pairs_of_models", 20261222, by_pair, 7811152)):
        n = len(counts["clean"])
        idx = np.random.default_rng(seed).integers(0, n, size=(10000, n))
        S = {a: counts[a][idx].sum(1) for a in rb.ARMS}
        d = got[name]
        assert (d["units"], d["draws"], d["seed"]) == (n, 10000, seed)
        assert d["draws_checksum"] == int(idx.sum()) == index_sum
        no_rise = S["clean"] <= S["june"]
        assert d["draws_with_no_rise"] == int(no_rise.sum()) > 0
        counted_without_a_rise = 0
        for a in rb.GATED + rb.SECONDARY:
            at_or_below = 2 * S[a] <= S["clean"] + S["june"]          # every draw, with a rise or without
            counted_without_a_rise += int((at_or_below & no_rise).sum())
            assert d["draws_at_or_below_midpoint"][a] == int(at_or_below.sum())
            assert d["at_or_below_midpoint"][a] == round(int(at_or_below.sum()) / 10000, 6)
        assert counted_without_a_rise > 0
    totals = rb.hit_totals(hits)
    assert totals["clean"] > totals["june"]
    side = rb.side_of_the_share(totals, got)
    for a in rb.GATED:
        high = bool(2 * totals[a] <= totals["clean"] + totals["june"])
        on = [k if high else 10000 - k for k in
              (got[name]["draws_at_or_below_midpoint"][a] for name in ("probe_words", "pairs_of_models"))]
        assert side[a] == {"share_is_at_least_half": high, "over_probe_words": round(on[0] / 10000, 6),
                           "over_pairs_of_models": round(on[1] / 10000, 6), "the_smaller": round(min(on) / 10000, 6)}


def test_shares_with_a_family_or_a_model_left_out():
    xp = [(a, b) for a in v1.MINDS for b in v1.MINDS if a != b and v1.FAMILY[a] != v1.FAMILY[b]]
    qwen = ["qwen" in (v1.FAMILY[a], v1.FAMILY[b]) for a, b in xp]
    per_pair = {"clean": [30] * 80, "june": [10] * 80, "other_rows_back": [30] * 80,
                "position0_rows_back": [10 if q else 30 for q in qwen]}
    fam = rb.left_out(per_pair, xp, v1.FAMILY)
    assert sorted(fam) == sorted(set(v1.FAMILY.values())) and len(fam) == 6
    assert fam["qwen"]["n_ordered_pairs"] == 80 - 2 * 3 * 7 and fam["qwen"]["position0_rows_back"] == 0.0
    assert 0.0 < fam["phi"]["position0_rows_back"] < 1.0 and fam["phi"]["other_rows_back"] == 0.0
    assert all(v["clean_hits"] == 30 * v["n_ordered_pairs"] and v["june_hits"] == 10 * v["n_ordered_pairs"]
               for v in fam.values())
    one = rb.left_out(per_pair, xp, {m: m for m in v1.MINDS})
    assert sorted(one) == sorted(v1.MINDS)
    assert one["gpt2"]["n_ordered_pairs"] == 80 - 16 and one["Qwen2.5-3B"]["n_ordered_pairs"] == 80 - 14
    assert one["gpt2"]["position0_rows_back"] == 0.5625          # 36 of the 64 pairs left have a Qwen model
    assert rb.left_out(dict(per_pair, june=[30] * 80), xp, v1.FAMILY)["phi"]["position0_rows_back"] is None


def test_probe_row_kinds_cover_every_sent_word():
    _, _, rows = _made_up()
    xpairs = [(a, b) for a in v1.MINDS for b in v1.MINDS if a != b and v1.FAMILY[a] != v1.FAMILY[b]]
    hits = np.ones((len(xpairs), 96), dtype=bool)
    got = rb.by_probe_row_kind(hits, xpairs, rows)
    assert len(xpairs) == 80 and sum(c["n"] for c in got.values()) == 80 * 96
    assert all(c["top1"] == 1.0 for c in got.values() if c["n"])
    assert got["sender_only"]["n"] == got["receiver_only"]["n"]    # the pairs are ordered, so the cells mirror


def test_probe_row_kinds_are_the_probe_rows_of_the_sender_and_of_the_receiver():
    xp = [(a, b) for a in v1.MINDS for b in v1.MINDS if a != b and v1.FAMILY[a] != v1.FAMILY[b]]
    rows = {m: [] for m in v1.MINDS}
    rows["gpt2"] = [0, 1, 2, 100]                   # three anchor rows and one probe row, the fifth sent word
    hits = np.zeros((80, 96), dtype=bool)
    for i, (x, _) in enumerate(xp):
        hits[i, 4] = x == "gpt2"                    # that word is decoded only where gpt2 sends it
    sends = sum(x == "gpt2" for x, _ in xp)
    got = rb.by_probe_row_kind(hits, xp, rows)
    assert sends == 8
    assert got["sender_only"] == {"n": 8, "top1": 1.0} and got["receiver_only"] == {"n": 8, "top1": 0.0}
    assert got["both"] == {"n": 0, "top1": None} and got["neither"] == {"n": 80 * 96 - 16, "top1": 0.0}


def test_scoring_a_made_up_set_and_the_checks_on_it():
    reps = v1.smoke_world()
    pair_rows, hits, xpairs = rb.score(reps)
    assert len(pair_rows) == 90 and hits.shape == (80, 96) and len(xpairs) == 80
    assert rb.hits_agree({"clean": pair_rows}, {"clean": hits})
    s = rb.summary(pair_rows)
    assert s["n_ordered_pairs"] == 80 and s["same_family"]["n_ordered_pairs"] == 10
    assert [s["by_start_token_class"][c]["n_ordered_pairs"] for c in rb.CLASSES] == [4, 42, 34]
    # untouched models: a set scored from the same arrays reads the same; a changed pair is counted
    rows = {m: ([] if m in v1.START_TOKEN else [0, 1, 100]) for m in v1.MINDS}
    other = [dict(r, kind=r["kind"] + 1.0) for r in pair_rows]      # stands for June's set: every row differs
    st = set(v1.START_TOKEN)
    mixed = [o if (r["a"] in st and r["b"] in st) else r for r, o in zip(pair_rows, other)]
    sets = {"clean": pair_rows, "june": other, "start_token_model_rows_back": mixed}
    assert rb.untouched_pairs(sets, rows) == {"checked": 48, "differ": 0}
    # a set that reads as the clean one everywhere: its six pairs among the start-token models are wrong
    assert rb.untouched_pairs(dict(sets, start_token_model_rows_back=pair_rows), rows) == {"checked": 48, "differ": 6}
    wrong = [dict(r, top1=r["top1"] + 0.5) if (r["a"], r["b"]) == ("gpt2", "pythia-410m") else r for r in mixed]
    assert rb.untouched_pairs(dict(sets, start_token_model_rows_back=wrong), rows)["differ"] == 1
    # the set that changes probe rows only has to keep the clean set's dictionaries
    assert rb.kept_dictionaries({"clean": pair_rows}) is None
    assert rb.kept_dictionaries({"clean": pair_rows, "position0_probe_rows_back": pair_rows}) == 90
    off = [dict(r, dict_acc=r["dict_acc"] + 0.0104) if i < 5 else r for i, r in enumerate(pair_rows)]
    assert rb.kept_dictionaries({"clean": pair_rows, "position0_probe_rows_back": off}) == 85


def test_probe_rows_do_not_move_a_dictionary():
    """The control's seventh item rests on this: a dictionary is found from the anchor rows alone."""
    clean = v1.smoke_world()
    r = np.random.default_rng(5)
    june = {m: (clean[m] + 2.0 * r.standard_normal(clean[m].shape)).astype(clean[m].dtype) for m in v1.MINDS}
    rows = {m: ([] if m in v1.START_TOKEN else [3, 40] + list(range(96, 144))) for m in v1.MINDS}
    base, _, _ = rb.score(rb.build(june, clean, rows, "clean"))
    probe, _, _ = rb.score(rb.build(june, clean, rows, "position0_probe_rows_back"))
    assert rb.kept_dictionaries({"clean": base, "position0_probe_rows_back": probe}) == 90
    assert [x["top1"] for x in probe] != [x["top1"] for x in base]       # and the readings do move


# ------------------------------------------------------------------ the committed files

def test_the_whole_path_on_the_smoke_world_without_main():
    """What --smoke does, through the functions: the eight sets of the runner's made-up world, the checks on
    the mixed sets, and the plan's table on the numbers. About 50 seconds: eight sets are scored."""
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    june, clean, rows = rb.smoke_world()
    assert all(not rows[m] for m in v1.START_TOKEN)
    pair_rows, hits, xp = {}, {}, None
    for arm in rb.ARMS:
        pair_rows[arm], hits[arm], xp = rb.score(rb.build(june, clean, rows, arm))
    assert rb.hits_agree(pair_rows, hits)
    assert rb.untouched_pairs(pair_rows, rows) == {"checked": rb.UNTOUCHED_PAIRS, "differ": 0}
    assert rb.kept_dictionaries(pair_rows) == 90
    totals = rb.hit_totals(hits)
    shares = rb.shares_in_hits(totals, len(xp) * 96)
    # the plan gives the two gated shares of this made-up world as 1.006 and 0.065. Another machine's linear
    # algebra can move a made-up world by a hit, so the bounds are wide
    assert 0.95 < shares["position0_rows_back"] < 1.05 and 0.0 < shares["other_rows_back"] < 0.15
    got = rb.resample(rb.hits_per_word(hits), rb.hits_per_pair(hits), xp)
    result = {"control": {"ok": 1}, "shares": {"top1": shares}, "side_of_the_share": rb.side_of_the_share(totals, got)}
    plan = PREREG.read_text(encoding="utf-8")
    assert rescore(plan, {"smoke": True, "result": result})["verdict"] == "INVALID__smoke"
    sc = rescore(plan, {"smoke": False, "result": result})
    assert sc["code"] is None and sc["verdict"] == "ONLY_POSITION0_ROWS_BACK__undoes_at_least_half"


def test_the_row_lists_are_the_tokenizers_and_fit_the_extraction():
    masks = json.loads((TV1 / "one_token_masks.json").read_text(encoding="utf-8"))
    meta = json.loads((TV1 / "extract_meta.json").read_text(encoding="utf-8"))["models"]
    assert list(masks["models"]) == list(v1.MINDS) and masks["words"] == N and masks["template"] == "{w}"
    total = 0
    for m in v1.MINDS:
        e = masks["models"][m]
        counts = e["tokens_per_bare_input"]
        assert len(counts) == N and min(counts) >= 1
        assert e["one_token_rows"] == [i for i, c in enumerate(counts) if c == 1]
        assert len(e["one_token_rows"]) == meta[m]["one_token_inputs_bare_template"]
        assert e["revision"] == meta[m]["revision"]
        assert e["start_token_on_every_bare_input"] == (m in v1.START_TOKEN)
        assert bool(meta[m]["start_token_on_every_input"]) == (m in v1.START_TOKEN)
        if m in v1.START_TOKEN:
            assert e["one_token_rows"] == [] and min(counts) >= 2
        total += len(e["one_token_rows"])
    rows = {m: masks["models"][m]["one_token_rows"] for m in v1.MINDS}
    assert rows["Qwen2.5-1.5B"] == rows["Qwen2.5-3B"] == rows["Qwen2.5-0.5B"] and rows["gpt2"] == rows["gpt2-large"]
    assert total == 574
    assert all(rb.rows_fit_the_extraction(rows, meta).values())


def test_the_row_lists_fit_the_extraction_item_by_item():
    """Each of the three parts of control item 3 by itself, on made-up records."""
    meta = json.loads((TV1 / "extract_meta.json").read_text(encoding="utf-8"))["models"]
    masks = json.loads((TV1 / "one_token_masks.json").read_text(encoding="utf-8"))["models"]
    rows = {m: masks[m]["one_token_rows"] for m in v1.MINDS}
    yes = {"row_counts_equal_the_extractions": True, "no_position0_row_where_a_start_token": True,
           "start_token_models_are_run_pys": True}
    assert rb.rows_fit_the_extraction(rows, meta) == yes
    counted = copy.deepcopy(meta)                   # a start-token model with one position-0 row, counted as one
    counted["gemma-2-2b"]["one_token_inputs_bare_template"] = 1
    assert rb.rows_fit_the_extraction(dict(rows, **{"gemma-2-2b": [5]}), counted) == dict(
        yes, no_position0_row_where_a_start_token=False)
    fewer = copy.deepcopy(meta)                     # the record names two start-token models, run.py three
    fewer["gemma-2-2b"]["start_token_on_every_input"] = False
    assert rb.rows_fit_the_extraction(rows, fewer) == dict(yes, start_token_models_are_run_pys=False)
    assert rb.rows_fit_the_extraction(dict(rows, gpt2=rows["gpt2"][1:]), meta) == dict(
        yes, row_counts_equal_the_extractions=False)


def _receipt_rows(path: Path):
    """The pair rows of a committed receipt in the runner's shape, and hits that give each top-1 back."""
    rec = json.loads(path.read_text(encoding="utf-8"))
    rows = [{k: r[k] for k in ("a", "b", "xfam") + rb.PAIR_FIELDS} for r in rec["result"]["pairs"]]
    hits = np.array([[j < round(r["top1"] * 96) for j in range(96)] for r in rows if r["xfam"]])
    return rows, hits


def test_the_control_on_the_two_receipts_own_rows():
    masks = json.loads((TV1 / "one_token_masks.json").read_text(encoding="utf-8"))["models"]
    rows = {m: masks[m]["one_token_rows"] for m in v1.MINDS}
    assert rb.untouched_pairs({a: [] for a in rb.ARMS}, rows)["checked"] == 0
    pj, hj = _receipt_rows(TV1 / "receipt.json")
    pc, hc = _receipt_rows(TV1 / "receipt_clean_reps.json")
    assert rb.untouched_pairs({a: (pj if a == "june" else pc) for a in rb.KNOWN + ("position0_rows_back",)},
                              rows) == {"checked": 6, "differ": 0}
    plan = PREREG.read_text(encoding="utf-8")
    locked = rb.plan_locked(plan)

    def ctl(pair_rows=None, hits=None, rows_=None, locked_=None):
        pr = pair_rows or {"clean": pc, "june": pj}
        return rb.control(pr, hits or {"clean": hc, "june": hj}, {k: rb.summary(pr[k]) for k in pr},
                          rows_ or rows, locked_ or locked, plan)

    good = ctl()
    assert good["ok"] == 1 and good["june_pairs_equal_to_the_sealed_studys_receipt"] == 90
    assert good["clean_pairs_equal_to_the_clean_receipt"] == 90 and good["locked_files_are_the_plans"]
    assert good["pairs_where_the_probe_rows_set_keeps_the_clean_dictionary"] is None      # no mixed set here
    spoiled = [dict(r, top5=r["top5"] + 0.0001) if i == 7 else r for i, r in enumerate(pj)]
    assert ctl(pair_rows={"clean": pc, "june": spoiled})["ok"] == 0
    assert ctl(pair_rows={"clean": pj, "june": pj})["ok"] == 0                   # the clean set reads as June's
    assert ctl(hits={"clean": hc, "june": ~hj})["ok"] == 0                       # hits that do not give top-1 back
    assert ctl(rows_=dict(rows, gpt2=rows["gpt2"][1:]))["ok"] == 0               # a row list one row short
    assert ctl(rows_=dict(rows, **{"gemma-2-2b": [5]}))["ok"] == 0               # a position-0 row with a start token
    assert ctl(locked_=dict(locked, **{"run.py": "0" * 64}))["ok"] == 0          # other bytes
    assert ctl(locked_=dict(locked, **{"reps_clean.npz": "0" * 64}))["ok"] == 0


def test_the_control_holds_each_part_of_item_3(monkeypatch, tmp_path):
    """Item 3 has three parts. The count is spoiled in the control test above; here the other two are made
    false one at a time, with the count kept right, and each has to bring ok to 0."""
    masks = json.loads((TV1 / "one_token_masks.json").read_text(encoding="utf-8"))["models"]
    rows = {m: masks[m]["one_token_rows"] for m in v1.MINDS}
    pj, hj = _receipt_rows(TV1 / "receipt.json")
    pc, hc = _receipt_rows(TV1 / "receipt_clean_reps.json")
    plan = PREREG.read_text(encoding="utf-8")
    locked = rb.plan_locked(plan)
    pr = {"clean": pc, "june": pj}

    def ctl(rows_):
        return rb.control(pr, {"clean": hc, "june": hj}, {k: rb.summary(pr[k]) for k in pr}, rows_, locked, plan)

    meta = json.loads((TV1 / "extract_meta.json").read_text(encoding="utf-8"))
    assert ctl(rows)["ok"] == 1
    counted = copy.deepcopy(meta)                 # gemma-2-2b with one position-0 row, and the record counts one
    counted["models"]["gemma-2-2b"]["one_token_inputs_bare_template"] = 1
    (tmp_path / "meta_counted.json").write_text(json.dumps(counted), encoding="utf-8")
    monkeypatch.setattr(rb, "META", tmp_path / "meta_counted.json")
    c = ctl(dict(rows, **{"gemma-2-2b": [5]}))
    assert c["row_counts_equal_the_extractions"] and c["start_token_models_are_run_pys"]
    assert not c["no_position0_row_where_a_start_token"] and c["ok"] == 0
    fewer = copy.deepcopy(meta)                   # the record names two start-token models, run.py three
    fewer["models"]["gemma-2-2b"]["start_token_on_every_input"] = False
    (tmp_path / "meta_fewer.json").write_text(json.dumps(fewer), encoding="utf-8")
    monkeypatch.setattr(rb, "META", tmp_path / "meta_fewer.json")
    c = ctl(rows)
    assert c["row_counts_equal_the_extractions"] and c["no_position0_row_where_a_start_token"]
    assert not c["start_token_models_are_run_pys"] and c["ok"] == 0


def _eight_sets_from_the_two_receipts(rows):
    """Made-up mixed sets out of the two receipts' own pair rows: a pair reads as June's where both of its
    models carry June's arrays whole in that set, and as the clean set everywhere else. Stand-ins for the
    control only: for a pair that touches a partly changed model they say nothing about the real arrays."""
    pj, _ = _receipt_rows(TV1 / "receipt.json")
    pc, _ = _receipt_rows(TV1 / "receipt_clean_reps.json")
    assert [(r["a"], r["b"]) for r in pj] == [(r["a"], r["b"]) for r in pc]
    sets = {"clean": pc, "june": pj}
    for arm in rb.GATED + rb.SECONDARY:
        whole = {m: len(rb.june_rows(arm, rows[m], m in v1.START_TOKEN)) == N for m in v1.MINDS}
        sets[arm] = [j if whole[c["a"]] and whole[c["b"]] else c for c, j in zip(pc, pj)]
    return sets


def _hits_of(sets):
    return {a: np.array([[k < round(r["top1"] * 96) for k in range(96)] for r in sets[a] if r["xfam"]])
            for a in sets}


def test_the_control_on_all_eight_sets():
    """Items 5, 6 and 7 are read on the mixed sets, and each of them is part of ok."""
    masks = json.loads((TV1 / "one_token_masks.json").read_text(encoding="utf-8"))["models"]
    rows = {m: masks[m]["one_token_rows"] for m in v1.MINDS}
    plan = PREREG.read_text(encoding="utf-8")
    locked = rb.plan_locked(plan)

    def ctl(sets, plan_=plan, locked_=locked, sums=None):
        return rb.control(sets, _hits_of(sets), sums or {a: rb.summary(sets[a]) for a in sets}, rows, locked_, plan_)

    def spoil(sets, arm, pair, field):
        return dict(sets, **{arm: [dict(r, **{field: r[field] + 0.0104}) if (r["a"], r["b"]) == pair else r
                                    for r in sets[arm]]})

    sets = _eight_sets_from_the_two_receipts(rows)
    good = ctl(sets)
    assert good["ok"] == 1 and good["pairs_of_untouched_models"] == {"checked": 78, "differ": 0}
    assert good["pairs_where_the_probe_rows_set_keeps_the_clean_dictionary"] == 90
    # item 6: a pair of two clean models reads otherwise in a mixed set (top-5 alone: no hit moves)
    bad = ctl(spoil(sets, "position0_rows_back", ("Llama-3.2-1B", "gemma-2-2b"), "top5"))
    assert bad["ok"] == 0 and bad["pairs_of_untouched_models"] == {"checked": 78, "differ": 1}
    # item 7: one dictionary moved in the set that changes probe rows only, in a pair item 6 does not read
    bad = ctl(spoil(sets, "position0_probe_rows_back", ("gpt2", "pythia-410m"), "dict_acc"))
    assert bad["ok"] == 0 and bad["pairs_of_untouched_models"]["differ"] == 0
    assert bad["pairs_where_the_probe_rows_set_keeps_the_clean_dictionary"] == 89
    # seven sets are not the run's eight
    assert ctl({a: v for a, v in sets.items() if a != "later_position_rows_back"})["ok"] == 0
    # item 6 counts its pairs: a mixed set that lacks one of them is not 78 pairs checked
    short = dict(sets, position0_rows_back=[r for r in sets["position0_rows_back"]
                                            if (r["a"], r["b"]) != ("Llama-3.2-1B", "gemma-2-2b")])
    bad = ctl(short)
    assert bad["ok"] == 0 and bad["pairs_of_untouched_models"] == {"checked": 77, "differ": 0}
    # item 1 on the clean set's own rows, and on a mean
    two = {"clean": sets["clean"], "june": sets["june"]}
    assert ctl(two)["ok"] == 1
    assert ctl(spoil(two, "clean", ("gpt2", "pythia-410m"), "top5"))["ok"] == 0
    off = {a: rb.summary(two[a]) for a in two}
    off["clean"] = dict(off["clean"], within_kind=off["clean"]["within_kind"] + 0.000001)
    assert ctl(two, sums=off)["ok"] == 0
    # item 2 by itself: the plan and the files agree on a hash that is not the one the clean receipt names
    other = plan.replace(locked["reps_clean.npz"], "0" * 64)
    bad = ctl(two, plan_=other, locked_=rb.plan_locked(other))
    assert bad["locked_files_are_the_plans"] and not bad["arrays_are_the_ones_the_receipts_scored"]
    assert bad["ok"] == 0
    # the receipt test's step: the control made again from pair rows that went through JSON
    back = json.loads(json.dumps(sets))
    assert ctl(back) == json.loads(json.dumps(good))


def test_the_count_of_untouched_pairs_with_the_committed_row_lists():
    masks = json.loads((TV1 / "one_token_masks.json").read_text(encoding="utf-8"))["models"]
    rows = {m: masks[m]["one_token_rows"] for m in v1.MINDS}
    pc, _ = _receipt_rows(TV1 / "receipt_clean_reps.json")
    assert rb.untouched_pairs({a: pc for a in rb.ARMS}, rows) == {"checked": rb.UNTOUCHED_PAIRS, "differ": 0}
    assert rb.UNTOUCHED_PAIRS == 78


def _skip_on_converted_line_ends():
    """The two tests that start the runner: with converted line ends in a locked file that no rule of this
    repository pins, the runner refuses to start, so they have nothing to run."""
    if any(b"\r\n" in (TV1 / n).read_bytes() for n in UNPINNED):
        pytest.skip("converted line ends in a locked file: the runner refuses to start on this checkout")


def _no_scoring(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("nothing may be loaded, built or scored here")
    for name in ("score", "build"):
        monkeypatch.setattr(rb, name, boom)
    monkeypatch.setattr(rb.np, "load", boom)


def test_the_runner_refuses_before_anything_is_scored(monkeypatch, tmp_path, capsys):
    _skip_on_converted_line_ends()
    _no_scoring(monkeypatch)
    # (a) the receipt exists
    there = tmp_path / "there.json"
    there.write_text("kept", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_rows_back.py", "--out", str(there)])
    assert rb.main() == 2 and there.read_text(encoding="utf-8") == "kept"
    # a smoke run does not write over a file that is not a smoke receipt
    monkeypatch.setattr(sys, "argv", ["run_rows_back.py", "--smoke", "--out", str(there)])
    assert rb.main() == 2 and there.read_text(encoding="utf-8") == "kept"
    # (b) a locked file that is not the listed bytes
    plan = PREREG.read_text(encoding="utf-8")
    sha = rb.plan_locked(plan)["run.py"]
    other = tmp_path / "plan_other_hash.md"
    other.write_bytes(plan.replace(sha, "0" * 64).encode("utf-8"))
    new = tmp_path / "new.json"
    monkeypatch.setattr(sys, "argv", ["run_rows_back.py", "--prereg", str(other), "--out", str(new)])
    assert rb.main() == 2 and not new.exists()
    # (c) a plan whose table cannot read the runner's receipt
    broken = tmp_path / "plan_other_metric.md"
    broken.write_bytes(plan.replace("result.shares.top1.other_rows_back",
                                    "result.shares.top1.no_such_set").encode("utf-8"))
    monkeypatch.setattr(sys, "argv", ["run_rows_back.py", "--prereg", str(broken), "--out", str(new)])
    assert rb.main() == 2 and not new.exists()
    # (d) row lists that do not fit the extraction's record
    masks = json.loads((TV1 / "one_token_masks.json").read_text(encoding="utf-8"))
    masks["models"]["gpt2"]["one_token_rows"] = masks["models"]["gpt2"]["one_token_rows"][1:]
    short = tmp_path / "masks_short.json"
    short.write_text(json.dumps(masks), encoding="utf-8")
    monkeypatch.setattr(rb, "MASKS", short)
    monkeypatch.setattr(sys, "argv", ["run_rows_back.py", "--out", str(new)])
    assert rb.main() == 2 and not new.exists()
    err = capsys.readouterr().err
    assert err.count("Nothing was scored") == 4 and "not a smoke receipt" in err


def test_the_known_sets_are_read_before_any_mixture_is_built(monkeypatch, tmp_path, capsys):
    _skip_on_converted_line_ends()
    pj, hj = _receipt_rows(TV1 / "receipt.json")
    pc, hc = _receipt_rows(TV1 / "receipt_clean_reps.json")
    xpairs = [(r["a"], r["b"]) for r in pc if r["xfam"]]
    built = []
    monkeypatch.setattr(rb, "build", lambda june, clean, rows, arm: built.append(arm) or arm)
    monkeypatch.setattr(rb, "score", lambda arm: {"clean": (pc, hc, xpairs), "june": (pj, hj, xpairs)}[arm])
    shape = {m: np.zeros((rb.N_ROWS, 2), dtype=np.float32) for m in v1.MINDS}

    class Files(dict):
        files = list(v1.MINDS)
    monkeypatch.setattr(rb.np, "load", lambda path: Files(shape))
    # --prefreeze: the two known sets, the control, and nothing else
    monkeypatch.setattr(sys, "argv", ["run_rows_back.py", "--prefreeze"])
    assert rb.main() == 0 and built == ["clean", "june"]
    assert '"ok": 1' in capsys.readouterr().out
    # the run itself: a control that fails on the known sets stops it before any mixed set is built
    built.clear()
    spoiled = [dict(r, kind=r["kind"] + 0.0001) if i == 3 else r for i, r in enumerate(pj)]
    monkeypatch.setattr(rb, "score", lambda arm: {"clean": (pc, hc, xpairs), "june": (spoiled, hj, xpairs)}[arm])
    new = tmp_path / "new.json"
    monkeypatch.setattr(sys, "argv", ["run_rows_back.py", "--out", str(new)])
    assert rb.main() == 2 and built == ["clean", "june"] and not new.exists()
    assert "No mixed set was built or scored" in capsys.readouterr().err


def test_the_plans_table_of_rows_is_the_file():
    masks = json.loads((TV1 / "one_token_masks.json").read_text(encoding="utf-8"))["models"]
    seen = {}
    for line in PREREG.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0] in v1.MINDS:
            seen[cells[0]] = (int(cells[1]), int(cells[2]), cells[3])
    assert sorted(seen) == sorted(v1.MINDS)
    for m in v1.MINDS:
        rows = masks[m]["one_token_rows"]
        assert seen[m] == (len(rows), sum(i < lib.NB for i in rows), "yes" if m in v1.START_TOKEN else "no")


UNPINNED = ("run.py", "telepathy_lib.py", "receipt.json")
PINNED = ("run_rows_back.py", "build_one_token_masks.py", "one_token_masks.json", "extract_meta.json",
          "receipt_clean_reps.json")


def _plan_bytes(name: str) -> bytes:
    data = (TV1 / name).read_bytes()
    # three locked files were committed before this plan, LF in the repository and not pinned in
    # .gitattributes, so a checkout may hold them with CRLF; every other locked file is read as it is
    if name in UNPINNED:
        data = data.replace(b"\r\n", b"\n")
    return data


def test_the_locked_text_files_this_plan_adds_are_never_eol_translated():
    assert sorted(UNPINNED + PINNED) == sorted(f for f in rb.LOCKED if not f.endswith(".npz"))
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    for name in PINNED:
        path = (TV1 / name).relative_to(ROOT).as_posix()
        r = subprocess.run(["git", "check-attr", "text", "--", path], cwd=str(ROOT), capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0 and r.stdout.strip().endswith(": unset"), (
            f"{path} is not -text in .gitattributes; a CRLF checkout would change bytes the plan locks by sha256")


def test_locked_files_are_the_sealed_bytes():
    locked = rb.plan_locked(PREREG.read_text(encoding="utf-8"))
    assert sorted(locked) == sorted(rb.LOCKED)
    for name in rb.LOCKED:
        assert hashlib.sha256(_plan_bytes(name)).hexdigest() == locked[name], name


def _receipt(control=1, p0=0.8, others=0.1, p0_side=1.0, others_side=1.0, smoke=False) -> dict:
    return {"smoke": smoke,
            "result": {"control": {"ok": control},
                       "shares": {"top1": {"position0_rows_back": p0, "other_rows_back": others}},
                       "side_of_the_share": {"position0_rows_back": {"the_smaller": p0_side},
                                             "other_rows_back": {"the_smaller": others_side}}}}


@pytest.mark.parametrize("kw,verdict", [
    (dict(control=0), "INVALID__control"),
    (dict(control=0, p0_side=0.6, others_side=0.6), "INVALID__control"),
    (dict(p0_side=0.6, others_side=0.6), "NOT_SETTLED__neither_share"),
    (dict(p0_side=0.9749), "NOT_SETTLED__position0_rows_back"),
    (dict(others_side=0.9), "NOT_SETTLED__other_rows_back"),
    (dict(p0=0.5, others=0.4999, p0_side=0.975, others_side=0.975), "ONLY_POSITION0_ROWS_BACK__undoes_at_least_half"),
    (dict(p0=1.2, others=-0.3), "ONLY_POSITION0_ROWS_BACK__undoes_at_least_half"),
    (dict(p0=0.2, others=0.9), "ONLY_OTHER_ROWS_BACK__undoes_at_least_half"),
    (dict(p0=0.7, others=0.6), "EACH_SET_ALONE__undoes_at_least_half"),
    (dict(p0=0.3, others=0.2), "NEITHER_SET_ALONE__undoes_half"),
    (dict(p0=0.4999, others=0.5, p0_side=0.975, others_side=0.975), "ONLY_OTHER_ROWS_BACK__undoes_at_least_half"),
    (dict(p0=0.5, others=0.5), "EACH_SET_ALONE__undoes_at_least_half"),
    (dict(p0=0.4999, others=0.4999), "NEITHER_SET_ALONE__undoes_half"),
    (dict(others_side=0.9749), "NOT_SETTLED__other_rows_back"),
    (dict(p0_side=0.9749, others_side=0.9749), "NOT_SETTLED__neither_share"),
    (dict(control=0.9999), "INVALID__control"),
    (dict(smoke=True), "INVALID__smoke"),
])
def test_the_plans_table_reads_as_written(kw, verdict):
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    sc = rescore(PREREG.read_text(encoding="utf-8"), _receipt(**kw))
    assert sc["code"] is None and sc["verdict"] == verdict


def test_the_table_reads_what_the_runners_functions_build():
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    plan = PREREG.read_text(encoding="utf-8")
    clean = np.zeros((6, 96), dtype=bool)
    clean[:, :48] = True
    none = np.zeros((6, 96), dtype=bool)
    hits = {a: clean for a in rb.ARMS}
    hits.update(june=none, position0_rows_back=none)

    def receipt(h):
        got, side = _both_draws(h)
        return {"smoke": False, "result": {"control": {"ok": 1}, "resampled": got, "side_of_the_share": side,
                                           "shares": {"top1": rb.shares_in_hits(rb.hit_totals(h), 6 * 96)}}}

    sc = rescore(plan, receipt(hits))
    assert sc["code"] is None and sc["verdict"] == "ONLY_POSITION0_ROWS_BACK__undoes_at_least_half"
    assert sc["gates"] == {"G_control": True, "G_position0_half": True, "G_position0_settled": True,
                           "G_others_half": False, "G_others_settled": True}
    # all of the fall in one pair of models: the words agree, the pairs do not, and the table says so
    one_pair = clean.copy()
    one_pair[:2] = False
    sc = rescore(plan, receipt(dict(hits, position0_rows_back=one_pair)))
    assert sc["code"] is None and sc["verdict"] == "NOT_SETTLED__position0_rows_back"
    # no rise: no share, and the table refuses to read the receipt
    assert rescore(plan, receipt({a: clean for a in rb.ARMS}))["code"] is not None


def test_the_known_sets_whole_hits_are_the_plans():
    plan = PREREG.read_text(encoding="utf-8")
    for name, want in (("receipt.json", 1107), ("receipt_clean_reps.json", 1536)):
        _, hits = _receipt_rows(TV1 / name)
        assert int(hits.sum()) == want
    assert "H(june) = 1107 and H(clean) = 1536, a rise of 429 hits" in plan
    assert "H(X) <= 1321" in plan and (1107 + 1536) // 2 == 1321


def test_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    if not RECEIPT.exists():
        pytest.skip("the rows-back plan's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(RECEIPT.read_text(encoding="utf-8"))
    sc = rescore(PREREG.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["seeds"] == {"probe_words": rb.SEED, "pairs_of_models": rb.SEED_PAIRS}
    assert rec["locked_sha256"] == rb.plan_locked(PREREG.read_text(encoding="utf-8"))
    res = rec["result"]
    assert sorted(res["sets"]) == sorted(rb.ARMS) and all(len(res["pairs"][a]) == 90 for a in rb.ARMS)
    # every gated number can be made again from the receipt's own pair rows and hits
    for a in rb.ARMS:
        assert rb.summary(res["pairs"][a]) == res["sets"][a], a
    xp = [tuple(p) for p in res["cross_family_ordered_pairs"]]
    assert len(xp) == 80 and xp == [(r["a"], r["b"]) for r in res["pairs"]["clean"] if r["xfam"]]
    per_word, per_pair = res["hits_per_probe_word"], res["hits_per_ordered_pair"]
    for a in rb.ARMS:
        assert per_pair[a] == [round(r["top1"] * 96) for r in res["pairs"][a] if r["xfam"]], a
        assert sum(per_word[a]) == sum(per_pair[a]) == res["hits"][a], a
    assert rb.shares_in_hits(res["hits"], 80 * 96) == res["shares"]["top1"]
    again = rb.resample(per_word, per_pair, xp)
    assert again == res["resampled"] and again["probe_words"]["draws"] == rb.N_BOOT
    assert rb.side_of_the_share(res["hits"], again) == res["side_of_the_share"]
    assert rb.left_out(per_pair, xp, v1.FAMILY) == res["left_out"]["one_family"]
    assert rb.left_out(per_pair, xp, {m: m for m in v1.MINDS}) == res["left_out"]["one_model"]
    for a in rb.GATED + rb.SECONDARY + ("june",):
        assert rb.against_clean(res["pairs"][a], res["pairs"]["clean"]) == res["against_clean"][a], a
    # the control, from stand-in tables that hold each pair's number of hits (the tables by word are not in
    # a receipt), the committed row lists, the receipt's own record of the locked bytes, and the plan
    masks = json.loads((TV1 / "one_token_masks.json").read_text(encoding="utf-8"))["models"]
    stand_in = {a: np.array([[k < n for k in range(96)] for n in per_pair[a]]) for a in rb.ARMS}
    assert rb.control(res["pairs"], stand_in, res["sets"], {m: masks[m]["one_token_rows"] for m in v1.MINDS},
                      rec["locked_sha256"], PREREG.read_text(encoding="utf-8")) == res["control"]
    v0 = json.loads((TV1 / "receipt.json").read_text(encoding="utf-8"))
    cl = json.loads((TV1 / "receipt_clean_reps.json").read_text(encoding="utf-8"))
    if res["control"]["ok"] == 1:
        assert res["sets"]["june"]["top1"] == v0["result"]["T1"]["top1"]
        assert res["sets"]["clean"]["top1"] == cl["result"]["T1"]["top1"]
        assert res["control"]["pairs_of_untouched_models"] == {"checked": rb.UNTOUCHED_PAIRS, "differ": 0}
        assert res["control"]["pairs_where_the_probe_rows_set_keeps_the_clean_dictionary"] == 90
    else:
        assert rec["verdict"] == "INVALID__control"
