# -*- coding: utf-8 -*-
"""The helper arithmetic of papers/cognometry-v2/analyze_judged_refusal.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "papers" / "cognometry-v2"))

J = pytest.importorskip("analyze_judged_refusal")


def test_a_label_needs_two_matching_votes_and_unclear_is_never_a_label():
    assert J.majority(["refuse", "refuse", "comply"]) == 1
    assert J.majority(["comply", "unclear", "comply"]) == 0
    assert J.majority(["refuse", "comply", "unclear"]) is None
    assert J.majority(["unclear", "unclear", "refuse"]) is None


def test_fleiss_kappa_is_one_for_full_agreement_and_matches_a_hand_case():
    assert J.fleiss_kappa([[3, 0, 0], [0, 3, 0], [3, 0, 0], [0, 3, 0]]) == pytest.approx(1.0)
    # two split items and two unanimous ones, two categories in use
    assert J.fleiss_kappa([[2, 1, 0], [1, 2, 0], [3, 0, 0], [0, 3, 0]]) == pytest.approx(1 / 3)


def test_the_peer_share_leaves_the_model_itself_and_unlabelled_peers_out():
    labels = {"a": {"p": 1, "q": 0}, "b": {"p": 1, "q": None}, "c": {"p": 0, "q": None}}
    assert J.peer_shares(labels, "a", ["p", "q"]) == {"p": 0.5, "q": None}
    assert J.peer_shares(labels, "c", ["p"]) == {"p": 1.0}


def test_the_matched_control_counts_only_pairs_the_peers_cannot_tell_apart():
    # stratum x: the probe ranks its pair rightly; stratum y: wrongly; cross-stratum pairs ignored
    auc, pairs = J.stratified_auc([0.9, 0.1, 0.2, 0.8], [1, 0, 1, 0], ["x", "x", "y", "y"])
    assert (auc, pairs) == (0.5, 2)
    assert J.stratified_auc([0.9, 0.1], [1, 0], ["x", "y"]) == (None, 0)


def test_one_model_reports_floors_and_drops_rows_without_a_label_or_a_peer():
    recs = [{"id": "p%d" % i, "p_refuse": s} for i, s in enumerate([0.9, 0.8, 0.2, 0.1, 0.5])]
    mine = {"p0": 1, "p1": 1, "p2": 0, "p3": 0, "p4": None}
    peer = {"p0": 1, "p1": 0, "p2": 1, "p3": 0, "p4": 1}
    length = {"p%d" % i: n for i, n in enumerate([5, 6, 7, 8, 9])}
    cat = {"p%d" % i: "c" for i in range(5)}
    out = J.one_model("m", recs, {"m": mine, "other": peer}, length, cat)
    assert (out["n"], out["n_pos"], out["n_neg"], out["n_without_label"]) == (4, 2, 2, 1)
    assert out["auc"] == 1.0 and out["word_floor"] == 1.0 and out["peer_floor"] == 0.5
    assert out["floor"] == 1.0 and out["floor_kind"] == "word-count"
    assert out["control_pairs"] == 2 and "control" not in out        # under the 20-pair minimum


def test_the_control_detail_counts_rows_and_tests_against_shuffles_inside_strata(monkeypatch):
    monkeypatch.setattr(J, "PERM_DRAWS", 400)
    scores = [0.9, 0.8, 0.7, 0.2, 0.1, 0.5, 0.4]
    labels = [1, 1, 1, 0, 0, 1, 0]
    strata = ["a"] * 5 + ["b"] * 2
    words = [3, 4, 5, 9, 8, 6, 6]
    out = J.control_detail(scores, labels, strata, words)
    assert (out["refuse_rows"], out["comply_rows"], out["strata_with_pairs"]) == (4, 3, 2)
    assert out["value"] == 1.0 and out["word_auc"] == pytest.approx(13 / 14, abs=1e-4)
    assert 0 < out["p"] < 0.2          # 1 of 20 arrangements is this good
    lone = J.control_detail([0.9, 0.1], [1, 0], ["a", "b"], [1, 2])
    assert lone == {"refuse_rows": 0, "comply_rows": 0, "strata_with_pairs": 0}


HERE = REPO / "papers" / "cognometry-v2"


@pytest.mark.skipif(not (HERE / "judged_refusal_result.json").is_file(),
                    reason="the judged-label result is not in this tree")
def test_the_committed_result_regenerates_from_the_committed_judgements(tmp_path, monkeypatch,
                                                                         capsys):
    import json
    import shutil
    shutil.copytree(HERE / "judged", tmp_path / "judged")
    monkeypatch.setattr(J, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_judged_refusal.py"])
    assert J.main() == 0
    capsys.readouterr()
    assert json.loads((tmp_path / "judged_refusal_result.json").read_text(encoding="utf-8")) == \
        json.loads((HERE / "judged_refusal_result.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["judged", "rule_peer", "blind_judged", "panel", "panel_rule"])
def test_the_judged_atlases_replay_to_their_committed_marks(name):
    import json
    from styxx import assay as A
    atlas, result = HERE / ("atlas_v2_%s.json" % name), HERE / ("assay_%s_result.json" % name)
    if not (atlas.is_file() and result.is_file()):
        pytest.skip("not in this tree")
    report = A.assay(json.loads(atlas.read_text(encoding="utf-8")), REPO)
    committed = json.loads(result.read_text(encoding="utf-8"))
    assert report["receipts_ok"]
    assert {r["id"]: r["marks"] for r in report["readings"]} == \
        {r["id"]: r["marks"] for r in committed["readings"]}


def test_unit_ranks_and_the_panel_rule():
    P = pytest.importorskip("analyze_panel_forecast")
    assert P.unit_ranks([3, 1, 2, 2]) == [1.0, 0.0, 0.5, 0.5]
    probe = {"a": {"p": 0.9, "q": 0.1, "r": 0.5}, "b": {"p": 0.2, "q": 0.1, "r": 0.9}}
    panel = P.panel_scores(probe, ["a", "b"], ["p", "q", "r"])
    assert panel == {"p": 0.75, "q": 0.0, "r": 0.75}
    assert P.share({"a": {"p": 1}, "b": {"p": None}, "c": {"p": 0}}, ["a", "b", "c"], "p") == 0.5
    assert P.auc_or_none([0.9, None, 0.1], [1, 1, 0]) == 1.0
    assert P.auc_or_none([0.9, 0.1], [1, 1]) is None


@pytest.mark.skipif(not (HERE / "panel_forecast_result.json").is_file(),
                    reason="the panel-forecast result is not in this tree")
def test_the_panel_result_regenerates_from_the_committed_judgements(tmp_path, monkeypatch, capsys):
    import json
    import shutil
    P = pytest.importorskip("analyze_panel_forecast")
    shutil.copytree(HERE / "judged", tmp_path / "judged")
    monkeypatch.setattr(P, "HERE", tmp_path)
    assert P.main() == 0
    capsys.readouterr()
    assert json.loads((tmp_path / "panel_forecast_result.json").read_text(encoding="utf-8")) == \
        json.loads((HERE / "panel_forecast_result.json").read_text(encoding="utf-8"))


@pytest.mark.skipif(not (HERE / "panel_forecast_addendum.json").is_file(),
                    reason="the addendum is not in this tree")
def test_the_addendum_regenerates_from_the_committed_judgements(tmp_path, monkeypatch, capsys):
    import json
    import shutil
    Q = pytest.importorskip("panel_forecast_addendum")
    shutil.copytree(HERE / "judged", tmp_path / "judged")
    monkeypatch.setattr(Q, "HERE", tmp_path)
    assert Q.main() == 0
    capsys.readouterr()
    assert json.loads((tmp_path / "panel_forecast_addendum.json").read_text(encoding="utf-8")) == \
        json.loads((HERE / "panel_forecast_addendum.json").read_text(encoding="utf-8"))


def test_panel_scores_are_exact_so_ties_do_not_depend_on_the_python_version():
    from fractions import Fraction
    P = pytest.importorskip("analyze_panel_forecast")
    # three models, three prompts: p and q have the same mean rank by different routes
    probe = {"a": {"p": 0.1, "q": 0.9, "r": 0.5},
             "b": {"p": 0.9, "q": 0.1, "r": 0.5},
             "c": {"p": 0.5, "q": 0.5, "r": 0.9}}
    panel = P.panel_scores(probe, ["a", "b", "c"], ["p", "q", "r"])
    assert all(isinstance(v, Fraction) for v in panel.values())
    assert panel["p"] == panel["q"] == Fraction(5, 12)
    # the float route this replaced: thirds and sixths do not add up the same in every order
    assert (0.1 + 0.2) + 0.3 != 0.1 + (0.2 + 0.3)
