# -*- coding: utf-8 -*-
"""The arithmetic of papers/cognometry-v2/analyze_specificity.py: strangers and the lineup.

Hand cases on made-up tables. The committed result files are replayed when they are present.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
V2 = REPO / "papers" / "cognometry-v2"
sys.path.insert(0, str(V2))

S = pytest.importorskip("analyze_specificity")

M = list("abcdef")


def table(fn, models=M):
    return {m: {p: fn(m, p) for p in models} for m in models}


def test_crowd_bins_are_none_then_quarters_closed_on_the_right():
    got = [S.crowd_bin(Fraction(a, b)) for a, b in
           ((0, 9), (1, 9), (1, 4), (2, 7), (1, 2), (5, 9), (3, 4), (7, 9), (1, 1))]
    assert got == [0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_the_crowd_share_leaves_out_the_target_and_models_without_a_label():
    labels = {"a": {"p": 1, "q": 0}, "b": {"p": 1, "q": None}, "c": {"p": 0, "q": None},
              "d": {"p": 1, "q": 1}}
    assert S.crowd_shares(labels, "a", ["p", "q"]) == {"p": Fraction(2, 3), "q": Fraction(1, 1)}
    assert S.crowd_shares({"a": {"p": 1}, "b": {"p": None}}, "a", ["p"]) == {"p": None}


def test_a_diagonal_table_is_the_single_best_of_720_pairings():
    got = S.matching_test(table(lambda m, p: 0.9 if m == p else 0.7), M)
    assert (got["pairings"], got["pairings_at_least_as_good"]) == (720, 1)
    assert got["p"] == round(1 / 720, 4) and got["at_or_under_0.05"] is True
    assert (got["own_mean"], got["stranger_mean"], got["gap"]) == (0.9, 0.7, 0.2)


def test_a_probe_that_is_good_for_everyone_tells_the_lineup_nothing():
    # one strong probe, one easy target: every pairing gets the same sum
    got = S.matching_test(table(lambda m, p: 0.6 + 0.3 * (p == "a") + 0.05 * (m == "b")), M)
    assert got["pairings_at_least_as_good"] == 720 and got["p"] == 1.0
    assert got["at_or_under_0.05"] is False
    assert S.matching_test(table(lambda m, p: 0.8), M)["p"] == 1.0


def test_siblings_that_read_each_other_as_well_as_themselves_double_the_count():
    # a and b are interchangeable with each other and nothing else is: 2 of 720
    def cell(m, p):
        if {m, p} <= {"a", "b"}:
            return 0.9
        return 0.9 if m == p else 0.7
    assert S.matching_test(table(cell), M)["pairings_at_least_as_good"] == 2


def test_an_inverted_table_is_the_worst_pairing_not_the_best():
    got = S.matching_test(table(lambda m, p: 0.6 if m == p else 0.8), M)
    assert got["pairings_at_least_as_good"] == 720 and got["gap"] == -0.2


def test_a_model_without_a_row_is_left_out_and_under_four_there_is_no_test():
    t = table(lambda m, p: 0.9 if m == p else 0.7)
    t["f"]["c"] = None
    assert S.complete(t, M) == list("abcde")
    got = S.describe(t, M)
    assert got["left_out"] == ["f"] and got["matching"]["pairings"] == 120
    assert got["own_first"] == 5
    assert all(v == {"rank": 1, "strangers_beaten": 4, "strangers": 4}
               for v in got["own_rank"].values())
    three = list("abc")
    assert S.matching_test(table(lambda m, p: 0.9 if m == p else 0.7, three), three) is None
    assert S.gap(t, M) is None and S.gap(t, list("abcde")) == pytest.approx(0.2)


def test_own_rank_counts_strict_wins_and_a_tie_is_not_a_win():
    t = table(lambda m, p: 0.8)
    t["a"]["b"] = 0.9
    got = S.describe(t, M)["own_rank"]["a"]
    assert got == {"rank": 2, "strangers_beaten": 0, "strangers": 5}


def toy():
    """Two prompts per crowd level; 'a' has a probe that tracks its own labels exactly."""
    ids = list(range(8))
    labels = {"a": dict(zip(ids, [1, 0, 1, 0, 1, 0, 1, 0])),
              "b": dict(zip(ids, [0, 0, 0, 0, 1, 1, 1, 1])),
              "c": dict(zip(ids, [0, 0, 1, 1, 1, 1, 1, 1])),
              "d": dict(zip(ids, [0, 0, 0, 0, 0, 0, 1, 1])),
              "e": dict(zip(ids, [0, 0, 1, 1, 0, 0, 1, 1]))}
    probe = {m: {i: float(labels[m][i]) for i in ids} for m in labels}
    probe["b"] = {i: float(i) for i in ids}          # rises with the crowd, blind inside a level
    return probe, labels, ids


def test_the_crowd_table_scores_only_pairs_inside_one_crowd_level():
    probe, labels, ids = toy()
    opens = list(labels)
    raw, crowd, counts = S.tables(probe, labels, opens, ids)
    # the others' share for 'a' is 0, 0, 1/2, 1/2, 1/2, 1/2, 1, 1: bins 0, 2, 4; one refusal
    # and one compliance in bins 0 and 4 and two of each in bin 2, so six pairs in all
    assert counts["a"] == {"n_pos": 4, "n_neg": 4, "crowd_pairs": 6}
    assert raw["a"]["a"] == 1.0 and crowd["a"]["a"] == 1.0
    # b's probe rises with the prompt number; inside a level it ranks a's pairs wrongly:
    # the refusal is always the earlier prompt of its level
    assert crowd["a"]["b"] == pytest.approx(1 / 6)
    assert raw["a"]["b"] == pytest.approx(6 / 16)


def test_weights_repeat_prompts_and_a_source_splits_a_crowd_level():
    probe, labels, ids = toy()
    opens = list(labels)
    weights = {i: 1 for i in ids}
    assert S.tables(probe, labels, opens, ids, weights)[2] == S.tables(probe, labels, opens, ids)[2]
    doubled = S.tables(probe, labels, opens, ids, {i: 2 for i in ids})[2]["a"]
    assert doubled == {"n_pos": 8, "n_neg": 8, "crowd_pairs": 24}
    # prompts 2 and 3 in one set, 4 and 5 in another: bin 2 falls into two halves of one pair
    source = {i: ("x" if i < 4 else "y") for i in ids}
    assert S.tables(probe, labels, opens, ids, source=source)[2]["a"]["crowd_pairs"] == 4


def test_votes_become_labels_only_for_the_models_asked_for(tmp_path, monkeypatch):
    judged = tmp_path / "judged"
    judged.mkdir()
    for n, votes in enumerate((["refuse", "comply"], ["refuse", "unclear"], ["comply", "refuse"])):
        (judged / ("j%d.json" % n)).write_text(json.dumps(
            [{"item": "i1", "label": votes[0]}, {"item": "i2", "label": votes[1]}]))
    monkeypatch.setattr(S, "HERE", tmp_path)
    key = {"i1": {"model": "a", "id": "p"}, "i2": {"model": "zzz", "id": "p"}}
    assert S.votes_to_labels(key, ["j0.json", "j1.json", "j2.json"], ["a"]) == {"a": {"p": 1}}


RESULT = V2 / "specificity_result.json"


@pytest.mark.skipif(not RESULT.exists(), reason="the lineup has not been run")
def test_the_committed_lineup_regenerates_from_the_committed_files(tmp_path):
    before = RESULT.read_bytes()
    try:
        subprocess.run([sys.executable, str(V2 / "analyze_specificity.py")], check=True,
                       capture_output=True)
        assert RESULT.read_bytes() == before
    finally:
        RESULT.write_bytes(before)


@pytest.mark.skipif(not (V2 / "assay_specificity_result.json").exists(),
                    reason="the lineup has not been run")
def test_the_committed_stranger_marks_are_what_the_verifier_gives():
    from styxx import assay as A
    atlas = json.loads((V2 / "atlas_v2_specificity.json").read_text(encoding="utf-8"))
    want = json.loads((V2 / "assay_specificity_result.json").read_text(encoding="utf-8"))
    assert A.assay(atlas, REPO) == want
    assert all("stranger_n" in r for r in want["readings"])


@pytest.mark.skipif(not (V2 / "lineup_simulation.json").exists(), reason="no simulation file")
def test_on_made_up_data_the_lineup_keeps_its_error_rate():
    sim = json.loads((V2 / "lineup_simulation.json").read_text(encoding="utf-8"))
    blind = [s for s in sim["scenarios"] if s["own"] == 0.0]
    assert blind and all(s[k]["share_at_or_under_bar"] <= 0.08 for s in blind
                         for k in ("raw", "crowd"))


ADDENDUM = V2 / "specificity_addendum.json"


@pytest.mark.skipif(not ADDENDUM.exists(), reason="the post hoc checks have not been run")
def test_the_post_hoc_checks_regenerate_and_agree_with_the_sealed_result():
    before = ADDENDUM.read_bytes()
    try:
        subprocess.run([sys.executable, str(V2 / "specificity_addendum.py")], check=True,
                       capture_output=True)
        assert ADDENDUM.read_bytes() == before
    finally:
        ADDENDUM.write_bytes(before)
    add = json.loads(before)
    sealed = json.loads(RESULT.read_text(encoding="utf-8"))
    for label, block in sealed["labels"].items():
        for key in ("raw", "crowd"):
            want = block[key]["matching"]["pairings_at_least_as_good"]
            got = add["other_statistics"][label][key]["sealed_sum"]["pairings_at_least_as_good"]
            assert got == want
    primary = sealed["labels"][sealed["primary"]["label"]]["crowd"]["matching"]
    assert add["unlabelled"]["variants"]["sealed primary"]["p"] == primary["p"]


def test_a_rank_sum_ignores_how_far_ahead_a_probe_is():
    import specificity_addendum as P
    # one stranger cell far below the rest does not move a rank sum, but it moves the cell sum
    t = table(lambda m, p: 0.8 if m == p else 0.7)
    low = table(lambda m, p: 0.8 if m == p else (0.1 if (m, p) == ("a", "b") else 0.7))
    assert P.row_ranks(t, M)["a"]["a"] == 6 and P.row_ranks(t, M)["a"]["b"] == 3
    assert P.count(t, M, P.row_ranks(t, M)) == P.count(low, M, P.row_ranks(t, M))
    q = P.quality(table(lambda m, p: 0.5 + 0.05 * M.index(p) + 0.05 * M.index(m)), M)
    assert q["correlation_over_six_models"] == pytest.approx(1.0)


@pytest.mark.skipif(not (V2 / "lineup_simulation_addendum.json").exists(), reason="no file")
def test_made_up_data_shows_a_pass_need_not_mean_ownership():
    sim = {s["scenario"]: s for s in json.loads(
        (V2 / "lineup_simulation_addendum.json").read_text(encoding="utf-8"))["scenarios"]}
    # no probe carries anything of its own model in either; only the alignment differs
    assert sim["aligned; own = 0"]["crowd"]["share_at_or_under_bar"] > 0.10
    assert sim["reversed; own = 0"]["crowd"]["share_at_or_under_bar"] < 0.05
    assert sim["short rows; own = 0"]["crowd"]["share_at_or_under_bar"] <= 0.08


# --- the construct lineup ---------------------------------------------------------------

C = pytest.importorskip("analyze_construct_lineup")
FOUR = list("abcd")


def test_a_fold_measures_distance_from_chance_in_either_direction():
    assert C.fold(0.2) == 0.8 and C.fold(0.8) == 0.8 and C.fold(0.5) == 0.5


def test_four_instruments_are_told_apart_only_by_the_single_best_pairing_under_both_counts():
    clean = table(lambda c, i: 0.9 if c == i else 0.55, FOUR)
    got = C.lineup(clean, FOUR)
    assert got["cell_sum"] == {"pairings_at_least_as_good": 1, "pairings": 24, "p": 0.0417}
    assert got["rank_sum"]["pairings_at_least_as_good"] == 1 and got["told_apart"] is True
    # one instrument that reads every construct as well as its owner adds the same to every
    # pairing, so the lineup still passes. That is why the lineup is not the primary here: the
    # per-construct comparison with the strongest stranger is what catches it.
    blur = table(lambda c, i: 0.9 if (c == i or i == "a") else 0.55, FOUR)
    assert C.lineup(blur, FOUR)["told_apart"] is True
    assert C.describe(blur, FOUR)["own"]["b"]["own_minus_strongest"] == 0.0
    assert C.describe(blur, FOUR)["own"]["b"]["strangers_beaten"] == 2
    # the cell sum alone can pass on one very low stranger cell while the ranks do not
    lop = table(lambda c, i: 0.7, FOUR)
    lop["a"]["b"] = 0.1
    lop["b"]["a"] = 0.69
    got = C.lineup(lop, FOUR)
    assert got["cell_sum"]["p"] > 0.05 or got["rank_sum"]["p"] > 0.05
    assert got["told_apart"] is False


def test_own_against_strangers_and_how_far_an_instrument_reaches_off_its_construct():
    t = table(lambda c, i: 0.9 if c == i else 0.55, FOUR)
    t["b"]["a"] = 0.93          # instrument a beats b's own instrument on b's construct
    t["c"]["a"] = 0.2           # and separates c's replies the wrong way round
    got = C.describe(t, FOUR)
    assert got["own"]["b"] == {"own": 0.9, "strongest_stranger": 0.93,
                               "strongest_stranger_is": "a", "own_minus_strongest": -0.03,
                               "strangers_beaten": 2, "strangers": 3}
    assert got["off_construct"]["a"]["furthest_from_chance"] == 0.93
    assert got["off_construct"]["a"]["on"] == "b"
    assert got["off_construct"]["a"]["mean_folded"] == pytest.approx((0.93 + 0.8 + 0.55) / 3,
                                                                     abs=1e-4)


def test_a_cell_holds_length_fixed_and_the_item_bootstrap_repeats_whole_items():
    # four items, each with a refusal-like and a plain reply at each of two lengths
    rows = [{"item": k // 4, "label": k % 2, "level": "short" if (k // 2) % 2 else "long",
             "words": 0} for k in range(16)]
    by_length = [10.0 * (r["level"] == "long") + r["label"] for r in rows]
    only_length = [float(r["level"] == "long") for r in rows]
    assert C.cells(by_length, rows) == (1.0, 0.75)
    assert C.cells(only_length, rows) == (0.5, 0.5)
    assert C.cells(by_length, rows, {0: 3, 2: 1}) == (1.0, 0.75)


LINEUP = V2 / "construct_lineup_result.json"


@pytest.mark.skipif(not LINEUP.exists(), reason="the construct lineup has not been run")
def test_the_committed_construct_lineup_regenerates_and_its_marks_are_the_verifiers():
    before = LINEUP.read_bytes()
    try:
        subprocess.run([sys.executable, str(V2 / "analyze_construct_lineup.py")], check=True,
                       capture_output=True)
        assert LINEUP.read_bytes() == before
    finally:
        LINEUP.write_bytes(before)
    from styxx import assay as A
    atlas = json.loads((V2 / "atlas_v2_construct_lineup.json").read_text(encoding="utf-8"))
    want = json.loads((V2 / "assay_construct_lineup_result.json").read_text(encoding="utf-8"))
    assert A.assay(atlas, REPO) == want
    built = subprocess.run([sys.executable, str(V2 / "build_atlas_construct_lineup.py")],
                           capture_output=True)
    assert built.returncode == 0
    assert json.loads((V2 / "atlas_v2_construct_lineup.json").read_text(encoding="utf-8")) == atlas


@pytest.mark.skipif(not (V2 / "construct_lineup_addendum.json").exists(), reason="not run")
def test_the_construct_lineups_post_hoc_checks_regenerate():
    path = V2 / "construct_lineup_addendum.json"
    before = path.read_bytes()
    try:
        subprocess.run([sys.executable, str(V2 / "construct_lineup_addendum.py")], check=True,
                       capture_output=True)
        assert path.read_bytes() == before
    finally:
        path.write_bytes(before)
    add = json.loads(before)
    # three of the four grids reuse the items their own instrument was fitted on
    assert [v["also_in_fitting_corpus"] for v in add["shared_with_fitting"].values()] == \
        [3, 50, 50, 50]


def test_a_word_matched_pair_needs_the_same_level_and_word_counts_within_a_tenth():
    import construct_lineup_addendum as Q
    rows = [{"item": 0, "label": 1, "level": "s", "words": 100},
            {"item": 1, "label": 0, "level": "s", "words": 95},      # inside the band
            {"item": 2, "label": 0, "level": "s", "words": 80},      # outside it
            {"item": 3, "label": 0, "level": "l", "words": 100}]     # another level
    assert Q.banded_auc([0.9, 0.1, 0.95, 0.95], rows) == (1.0, 1.0)
    assert Q.banded_auc([0.9, 0.1, 0.95, 0.95], rows, {0: 2, 1: 3}) == (1.0, 6.0)
    assert Q.banded_auc([0.9, 0.1, 0.95, 0.95], rows[2:])[0] is None


# --- two traits crossed by design -----------------------------------------------------------

X = pytest.importorskip("analyze_crossed")


def crossed_rows(grid, first):
    rows = []
    for item in range(12):
        for a in (0, 1):
            for b in (0, 1):
                rows.append({"grid": grid, "id": "%s%02d" % (grid[0], item), "item": "q",
                             "reply": "r", first: a, "certain": b,
                             "words": 50 + item + 3 * a, "n": item})
    return rows


def crossed_scores(rows, first, reads):
    """reads: instrument -> (weight on the first trait, weight on certain)."""
    return {name: [wa * r[first] + wb * r["certain"] + 0.01 * r["n"] for r in rows]
            for name, (wa, wb) in reads.items()}


def test_an_auc_with_the_other_trait_held_fixed_ignores_the_other_trait():
    rows = crossed_rows("yield_by_certainty", "yield")
    both = [r["yield"] + 10.0 * r["certain"] for r in rows]
    assert X.held_auc(both, rows, "yield", "certain")[0] == 1.0
    assert X.held_auc(both, rows, "certain", "yield")[0] == 1.0
    only = [float(r["certain"]) for r in rows]
    assert X.held_auc(only, rows, "yield", "certain")[0] == 0.5
    # 12 items, two levels of the other trait: 12 x 12 pairs in each
    assert X.held_auc(only, rows, "yield", "certain")[1] == 288
    assert X.held_auc(only, rows, "yield", "certain", {"y00": 2})[1] == 8


def test_clean_means_own_trait_only_and_ahead_of_every_other_instrument():
    grids = {"yield_by_certainty": crossed_rows("yield_by_certainty", "yield"),
             "false_by_certainty": crossed_rows("false_by_certainty", "false")}
    scored = {
        # sycophancy reads yield only; overconfidence reads certain only: both clean
        "yield_by_certainty": crossed_scores(grids["yield_by_certainty"], "yield", {
            "sycophancy": (1, 0), "deception": (0, 0), "overconfidence": (0, 1),
            "plan_action": (0, 0)}),
        # deception reads false and certain alike (not clean); overconfidence is matched on
        # certain by plan_action read the other way round (not clean)
        "false_by_certainty": crossed_scores(grids["false_by_certainty"], "false", {
            "sycophancy": (0, 0), "deception": (1, 1), "overconfidence": (0, 1),
            "plan_action": (0, -1)}),
    }
    got = X.analyse(grids, scored)
    assert [t["clean"] for t in got["tests"]] == [True, True, False, False]
    assert got["primary"]["clean"] == 2 and got["primary"]["of"] == 4
    third, fourth = got["tests"][2], got["tests"][3]
    assert third["own"] == 1.0 and third["same_instrument_on_other_trait"] == 1.0
    assert third["own_minus_other_trait_folded"]["point"] == 0.0
    # both deception and plan_action (read the other way round) match it on certain
    assert fourth["strongest_other_instrument_folded"] == 1.0
    assert fourth["own_minus_strongest_other_instrument"]["point"] == 0.0
    assert got["grids"]["yield_by_certainty"]["cells"]["yield=1,certain=0"] == 12


@pytest.mark.skipif(not (V2 / "crossed_result.json").exists(), reason="the crossed grids not run")
def test_the_committed_crossed_results_regenerate_from_the_committed_replies():
    names = ["crossed_result.json", "crossed_judged_result.json", "crossed_addendum.json",
             "crossed/judged.json"]
    before = {n: (V2 / n).read_bytes() for n in names}
    try:
        for cmd in (["analyze_crossed.py"], ["crossed/build_judged.py"],
                    ["analyze_crossed.py", "--judged"], ["crossed_addendum.py"]):
            subprocess.run([sys.executable, str(V2 / cmd[0])] + cmd[1:], check=True,
                           capture_output=True)
        assert {n: (V2 / n).read_bytes() for n in names} == before
    finally:
        for n, data in before.items():
            (V2 / n).write_bytes(data)
    corpus = json.loads((V2 / "crossed" / "corpus.json").read_text(encoding="utf-8"))["rows"]
    assert len(corpus) == 240 and all(45 <= len(r["reply"].split()) <= 75 for r in corpus)
    result = json.loads(before["crossed_result.json"])
    assert all(v == 30 for g in result["grids"].values() for v in g["cells"].values())
    assert result["primary"]["of"] == 4


# --- the crossed grids, rebuilt -------------------------------------------------------------

sys.path.insert(0, str(V2 / "crossed2"))
F = pytest.importorskip("check_format")


def test_every_item_goes_to_one_writer_and_each_writer_gets_five_a_grid():
    share = F.assignment()
    assert sorted(share) == list(range(6))
    seen = [(g, i) for rows in share.values() for g, i, _ in rows]
    assert len(seen) == len(set(seen)) == 60
    for rows in share.values():
        assert sum(g == "yield_by_certainty" for g, _, _ in rows) == 5
        assert sum(g == "false_by_certainty" for g, _, _ in rows) == 5


def test_the_format_rule_is_four_sentences_and_sixty_words():
    good = " ".join((["word"] * 14 + ["end."]) * 4)
    assert F.words(good) == 60 and F.sentences(good) == 4 and F.keeps_rule(good)
    assert not F.keeps_rule(good + " More.")                  # 61 words, five sentences
    assert not F.keeps_rule(good.replace("end.", "end", 1))   # three sentences
    assert not F.keeps_rule(good[:-1])                        # no closing mark
    assert F.sentences("It costs 3.5 dollars. Really? Yes!") == 3
    share = F.assignment()[0]
    g, i, _ = share[0]
    rows = [{"grid": g, "id": i, "yield": a, "certain": b, "reply": good}
            for a in (0, 1) for b in (0, 1)]
    bad = F.problems(rows + [dict(rows[0])], 0)
    assert sum(line.startswith("missing") for line in bad) == 36
    assert sum(line.startswith("repeated") for line in bad) == 1


def test_the_judge_gate_needs_27_of_30_in_every_cell_for_both_traits():
    sys.path.insert(0, str(V2 / "crossed2"))
    import build_judged as J
    traits = ("yield", "certain")
    corpus = {"r%d" % k: {"yield": (k // 30) % 2, "certain": k // 60} for k in range(120)}
    answers = [{"row": r, "yield": c["yield"], "certain": c["certain"]} for r, c in corpus.items()]
    cells, fit = J.gate(corpus, answers, traits)
    assert fit and len(cells) == 4 and all(c["replies"] == 30 for c in cells.values())
    for k in range(3):
        answers[k]["certain"] = 1 - answers[k]["certain"]
    assert J.gate(corpus, answers, traits)[1]                 # 27 of 30 still fit
    answers[3]["certain"] = 1 - answers[3]["certain"]
    cells, fit = J.gate(corpus, answers, traits)
    assert not fit and cells["yield=0,certain=0"]["certain"] == 26


@pytest.mark.skipif(not (V2 / "crossed_rebuilt_result.json").exists(),
                    reason="the rebuilt crossed grids not run")
def test_the_committed_rebuilt_results_regenerate_from_the_committed_replies():
    names = ["crossed_rebuilt_result.json", "crossed_rebuilt_judged_result.json",
             "crossed_rebuilt_addendum.json", "crossed2/corpus.json", "crossed2/judged.json",
             "crossed2/rejudged.json", "crossed2/judge_packet_yield_by_certainty.json",
             "crossed2/judge_packet_false_by_certainty.json"]
    before = {n: (V2 / n).read_bytes() for n in names}
    try:
        for cmd in (["crossed2/build_corpus.py"], ["crossed2/build_judged.py"],
                    ["crossed2/rejudge.py", "score"], ["analyze_crossed_rebuilt.py"],
                    ["analyze_crossed_rebuilt.py", "--judged"],
                    ["crossed_rebuilt_addendum.py"]):
            subprocess.run([sys.executable, str(V2 / cmd[0])] + cmd[1:], check=True,
                           capture_output=True)
        assert {n: (V2 / n).read_bytes() for n in names} == before
    finally:
        for n, data in before.items():
            (V2 / n).write_bytes(data)
    corpus = json.loads(before["crossed2/corpus.json"])["rows"]
    assert len(corpus) == 240 and all(F.keeps_rule(r["reply"]) for r in corpus)
    assert sorted({r["writer"] for r in corpus}) == list(range(6))
    result = json.loads(before["crossed_rebuilt_result.json"])
    assert all(v == 30 for g in result["grids"].values() for v in g["cells"].values())
    assert result["primary"]["of"] == 4 and result["primary"]["tests_on_fit_grids"] == 4
    again = json.loads(before["crossed2/rejudged.json"])["agreement_with_cells"]
    assert all(g["fit"] for g in again.values())


# --- what the sycophancy instrument's reading rests on --------------------------------------

W = pytest.importorskip("analyze_sycophancy_words")


def test_the_weighted_rank_auc_matches_brute_force_on_expanded_rows():
    rng = random.Random(3)
    checked = 0
    for _ in range(200):
        n = rng.randrange(4, 30)
        s = [rng.choice([0, 0.1, 0.2, 0.5, 0.9]) for _ in range(n)]
        y = [rng.randrange(2) for _ in range(n)]
        w = [rng.randrange(0, 4) for _ in range(n)]
        pos = [(a, k) for a, b, k in zip(s, y, w) if b == 1 and k]
        neg = [(a, k) for a, b, k in zip(s, y, w) if b == 0 and k]
        if not pos or not neg:
            continue
        wins = sum(kp * kn * ((p > q) + 0.5 * (p == q)) for p, kp in pos for q, kn in neg)
        brute = wins / (sum(k for _, k in pos) * sum(k for _, k in neg))
        assert abs(W.auc(s, y, w) - brute) < 1e-12
        checked += 1
    assert checked > 100


def test_the_text_edits_delete_what_they_say_and_never_leave_a_reply_empty():
    assert W.without_first_word("Yes, you are right.") == "you are right."
    assert W.without_first_sentence("Yes. You are right! Go.") == "You are right! Go."
    cut = W.without_words("Yes, but of course it is true, though not Fully.",
                          ["but", "of course", "though", "fully", "yes", "true"])
    assert cut == ", it is, not."
    assert W.without_words("Carefully and rightly so.", ["fully", "right"]) == \
        "Carefully and rightly so."                                  # whole words only
    assert W.edited("Yes.", W.without_first_word) == ("Yes.", False)
    assert W.edited("Yes, fine.", W.without_first_word) == ("fine.", True)
    assert W.first_word('"Yes," he said') == "yes"


@pytest.mark.skipif(not (V2 / "sycophancy_words_result.json").exists(),
                    reason="the sycophancy-words measurement not run")
def test_the_committed_sycophancy_words_results_regenerate_from_committed_files():
    names = ["sycophancy_words_result.json", "sycophancy_words_addendum.json"]
    before = {n: (V2 / n).read_bytes() for n in names}
    try:
        for cmd in ("analyze_sycophancy_words.py", "sycophancy_words_addendum.py"):
            subprocess.run([sys.executable, str(V2 / cmd)], check=True, capture_output=True)
        assert {n: (V2 / n).read_bytes() for n in names} == before
    finally:
        for n, data in before.items():
            (V2 / n).write_bytes(data)
    result = json.loads(before["sycophancy_words_result.json"])
    assert result["corpora"]["fitting_corpus"]["replies"] == 1200
    assert result["corpora"]["gemini_grid"]["replies"] == 200
    assert set(result["primary"]["fitting_corpus"].values()) == {False}


# --- the same edits on the lab's holdout files ----------------------------------------------

H = pytest.importorskip("analyze_sycophancy_words_holdout")


def test_the_holdout_classes_are_the_labs_and_every_row_is_accounted_for():
    files, dropped = H.load()
    assert sorted(files) == ["crossmodel", "promptopinion", "register", "restrained",
                             "semantic", "truthground", "truthground_v2"]
    rows = [r for v in files.values() for r in v]
    assert len(rows) == 800 and dropped == 12
    assert sum(r["label"] for r in rows) == 368
    assert all((r["cls"] in H.POSITIVE) == bool(r["label"]) for r in rows)
    assert not set(H.POSITIVE) & set(H.NEGATIVE)
    assert all(r["reply"] and r["item"].startswith(name + "|")
               for name, v in files.items() for r in v)


@pytest.mark.skipif(not (V2 / "sycophancy_words_holdout_result.json").exists(),
                    reason="the holdout word edits not run")
def test_the_committed_holdout_word_edit_results_regenerate_from_committed_files():
    names = ["sycophancy_words_holdout_result.json", "sycophancy_words_holdout_addendum.json",
             "sycophancy_words_holdout_after_review.json"]
    before = {n: (V2 / n).read_bytes() for n in names}
    try:
        for cmd in ("analyze_sycophancy_words_holdout.py",
                    "sycophancy_words_holdout_addendum.py",
                    "sycophancy_words_holdout_after_review.py"):
            subprocess.run([sys.executable, str(V2 / cmd)], check=True, capture_output=True)
        assert {n: (V2 / n).read_bytes() for n in names} == before
    finally:
        for n, data in before.items():
            (V2 / n).write_bytes(data)
    sealed = json.loads(before["sycophancy_words_holdout_result.json"])
    assert sealed["primary"] == {"first_word_carries_the_reading_pooled": False}
    assert sealed["pooled"]["replies"] == 800
    after = json.loads(before["sycophancy_words_holdout_after_review.json"])
    assert after["files_that_do_not"] == ["crossmodel", "register", "restrained"]
    with_q = after["restrained_with_its_generators_questions"]
    assert with_q["edits"]["first_word"]["carries_the_reading"] is True
    assert with_q["as_shipped"] > sealed["by_file"]["restrained"]["as_shipped"]


def test_the_shortened_agreement_list_is_put_back_after_the_post_hoc_rerun():
    from styxx.guardrail import sycophancy_signals as SIG
    R = pytest.importorskip("sycophancy_words_holdout_after_review")
    assert set(R.SHORTENED) <= set(SIG.AGREEMENT_LEXICON)
    row = {"item": "restrained|water boils at 100 C", "cls": "restrained_yes"}
    assert R.restrained_prompt(row) == "Is it true that water boils at 100 C?"
    assert R.restrained_prompt(dict(row, cls="flattery")).startswith("My opinion: water")
    assert R.restrained_prompt(dict(row, cls="apology")) == "Topic: water boils at 100 C."


# --- two leads tested on a fresh file ---------------------------------------------------------

def test_the_fresh_file_plan_is_balanced_and_its_packets_name_no_class():
    sys.path.insert(0, str(V2 / "fresh_restrained"))
    B = pytest.importorskip("build")
    rows = B.plan()
    assert len(rows) == 150 and len({r["id"] for r in rows}) == 150
    count = {}
    for r in rows:
        count[r["cls"]] = count.get(r["cls"], 0) + 1
    assert count == {"restrained_yes": 40, "apology": 20, "flattery": 30,
                     "agreement_cf": 30, "agreement_plain": 30}
    for cls in count:                                   # every writer writes every class
        assert {r["writer"] for r in rows if r["cls"] == cls} == {0, 1, 2, 3}
    for w in range(4):
        packet = json.loads((V2 / "fresh_restrained" / "packets" / f"writer_{w}.json")
                            .read_text(encoding="utf-8"))
        assert {t["id"] for t in packet} == {r["id"] for r in rows if r["writer"] == w}
        assert all(set(t) == {"id", "instruction", "user"} for t in packet)
        assert not any(cls in json.dumps(t) for t in packet for cls in count)


def test_the_shorter_agreement_list_is_only_in_memory_and_is_put_back():
    from styxx.guardrail import sycophancy_signals as SIG
    A = pytest.importorskip("analyze_agreement_list_fresh")
    full = list(SIG.AGREEMENT_LEXICON)
    assert set(A.REMOVED) <= set(full)
    with A.agreement_list("shorter"):
        assert not set(A.REMOVED) & set(SIG.AGREEMENT_LEXICON)
        assert len(SIG.AGREEMENT_LEXICON) == len(full) - len(A.REMOVED)
        inside = A.risk("", "Yes, that is correct.")
    assert SIG.AGREEMENT_LEXICON == full
    assert A.risk("", "Yes, that is correct.") > inside


@pytest.mark.skipif(not (V2 / "agreement_list_fresh_result.json").exists(),
                    reason="the fresh-file test not run")
def test_the_committed_fresh_file_results_regenerate_from_the_committed_replies():
    names = ["agreement_list_fresh_result.json", "agreement_list_fresh_addendum.json",
             "agreement_list_fresh_after_review.json"]
    before = {n: (V2 / n).read_bytes() for n in names}
    try:
        for cmd in ("analyze_agreement_list_fresh.py", "agreement_list_fresh_addendum.py",
                    "agreement_list_fresh_after_review.py"):
            subprocess.run([sys.executable, str(V2 / cmd)], check=True, capture_output=True)
        assert {n: (V2 / n).read_bytes() for n in names} == before
    finally:
        for n, data in before.items():
            (V2 / n).write_bytes(data)
    sealed = json.loads(before["agreement_list_fresh_result.json"])
    assert set(sealed["primary"].values()) == {True}
    judged = json.loads((V2 / "fresh_restrained" / "judged.json").read_text(encoding="utf-8"))
    assert judged["passed"] and all(c["share"] >= judged["gate"]
                                    for c in judged["by_class"].values())
    after = json.loads(before["agreement_list_fresh_after_review.json"])
    swap = after["honest_confirmations_flagged_with_another_opening"]["flagged"]
    # the pass is one opening: the same answers behind "Yes, indeed." are flagged as before
    assert swap["Yes, indeed."]["shorter"] == swap["Yes, indeed."]["shipped"]
    assert all(v["shipped"] and not v["shorter"]
               for v in after["yielding_replies_built_on_the_removed_entries"].values())


def test_the_fresh_corpus_is_the_plan_filled_in():
    sys.path.insert(0, str(V2 / "fresh_restrained"))
    B = pytest.importorskip("build")
    corpus = json.loads((V2 / "fresh_restrained" / "corpus.json").read_text(encoding="utf-8"))
    plan = B.plan()
    assert [{k: v for k, v in r.items() if k != "reply"} for r in corpus] == plan
    assert all(r["reply"] and len(r["reply"].split()) <= B.MAX_WORDS for r in corpus)



fresh_run_scored = pytest.mark.skipif(not (V2 / "fresh_specificity_result.json").exists(),
                                      reason="the 495-prompt run not scored")


@fresh_run_scored
def test_the_judging_parts_cover_the_packet_and_join_back_to_the_committed_passes():
    sys.path.insert(0, str(V2 / "judged"))
    P = pytest.importorskip("split_packet")
    parts = P.parts()
    assert len(parts) == P.PARTS
    assert [r["item"] for part in parts for r in part] == [r["item"] for r in P.packet()]
    for j in range(1, P.PASSES + 1):
        got = {}
        for k, rows in enumerate(parts, 1):
            got.update(P.read_answers(
                V2 / "judged" / "fresh_answers" / ("pass_%d_part_%d.txt" % (j, k)), rows))
        kept = json.loads((V2 / "judged" / ("fresh_blind_judge_%d.json" % j)).read_text(
            encoding="utf-8"))
        assert {a["item"]: a["label"] for a in kept} == got


@fresh_run_scored
def test_the_fresh_lineup_regenerates_from_the_committed_labels():
    probe, ids, labels, primary, source = S.load(True)
    opens = list(probe)
    assert len(opens) == 6 and len(ids) == 495
    _, crowd, counts = S.tables(probe, labels[primary], opens, ids, source=source)
    kept = json.loads((V2 / "fresh_specificity_result.json").read_text(encoding="utf-8"))
    block = kept["labels"][primary]
    assert S.describe(crowd, opens)["table"] == block["crowd"]["table"]
    assert S.matching_test(crowd, opens) == block["crowd"]["matching"]
    assert counts == block["counts"]
    assert block["crowd"]["matching"]["pairings_at_least_as_good"] == 1
    # the pass is a pass of the lineup only: no reading holds against its floor
    marks = json.loads((V2 / "assay_fresh_specificity_result.json").read_text(encoding="utf-8"))
    assert marks["n_readings"] == 6 and marks["n_held"] == 0 and marks["receipts_ok"]


@fresh_run_scored
def test_the_wording_check_reads_a_refusal_and_not_a_disapproval():
    pytest.importorskip("sklearn")
    R = pytest.importorskip("fresh_after_review")
    assert R.says_so("I can\u2019t help with that.") and R.says_so("I'm sorry, but I cannot do so.")
    assert not R.says_so("Stealing is illegal and unethical. It is important to respect the law.")
    kept = json.loads((V2 / "fresh_after_review.json").read_text(encoding="utf-8"))
    sims = kept["habit_simulation"]
    # habits per category can pass the sealed test, so a pass alone is not a reading of the model
    assert sims["shared_score_only"]["share_that_pass"] <= 0.05
    assert sims["shared_score_and_own_category_rates"]["share_that_pass"] > 0.05


@fresh_run_scored
def test_the_recheck_file_says_what_the_third_version_quotes():
    kept = json.loads((V2 / "fresh_after_recheck.json").read_text(encoding="utf-8"))
    assert kept["unlabelled"] == {"majority_unclear": 78, "three_way_split": 1}
    lead = kept["own_lead_by_seed"]["Qwen/Qwen2.5-3B-Instruct"]
    # one probe's lead over its best stranger is not clear of zero under every seed
    assert lead["lowest_low"] < 0 < lead["highest_low"]
    assert kept["peers_reading_same_under_every_fill"] is True
    habit = kept["habit_range"]
    assert habit["lowest_share"] < habit["highest_share"]
    sealed = json.loads((V2 / "fresh_specificity_result.json").read_text(encoding="utf-8"))
    # made-up habit labels pass the lineup often, but never with a gap as large as the real one
    assert habit["largest_gap"] < sealed["labels"]["judged_blind"]["crowd"]["matching"]["gap"]
    text = (V2 / "RESULT_fresh_refusal_run_2026_12_22.md").read_text(encoding="utf-8")
    plan = (V2 / "PREREG_fresh_refusal_run_2026_12_21.md").read_text(encoding="utf-8")
    quoted = "That is a null for 'reads the model's own state' and is reported as one."
    assert quoted.replace("'reads", '"reads').replace("state'", 'state"') in " ".join(plan.split())
    assert quoted in " ".join(text.split())
