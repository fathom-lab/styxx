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
