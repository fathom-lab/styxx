# -*- coding: utf-8 -*-
"""Conformance vectors for styxx.assay, the version 2 fingerprint verifier.

Each case states its expected marks before the verifier runs. No network, temporary files only.
The committed atlas (papers/cognometry-v2/atlas_v2.json) is replayed when it is present.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from styxx import assay as A

REPO = Path(__file__).resolve().parents[1]
ATLAS = REPO / "papers" / "cognometry-v2" / "atlas_v2.json"
ATLAS_RESULT = REPO / "papers" / "cognometry-v2" / "assay_result.json"

RESULT = {
    "auc": 0.90, "floor": 0.55, "floor_big": 0.80, "control": 0.88, "control_low": 0.62,
    "xfer": 0.85, "xfer_low": 0.60, "chance": 0.48, "nested": [{"v": 0.9004}], "a/b": 0.9,
}
TABLE = "| name | floor |\n|---|---|\n| thing | **0.55** |\r\n| other | 0.80 |\n"


@pytest.fixture()
def repo(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps(RESULT), encoding="utf-8")
    (tmp_path / "t.md").write_bytes(TABLE.encode("utf-8"))
    return tmp_path


def rc(repo, pointer):
    return {"path": "r.json", "sha256_lf": A.sha256_lf((repo / "r.json").read_bytes()),
            "pointer": pointer}


def base(repo):
    return {
        "id": "x", "instrument": "x-v0", "construct": "a test construct", "access": "text",
        "headline": {"metric": "auc", "value": 0.90, "receipt": rc(repo, "/auc")},
        "floor": {"kind": "word-count", "value": 0.55, "receipt": rc(repo, "/floor")},
        "control": {"kind": "length-matched", "value": 0.88, "receipt": rc(repo, "/control")},
        "transfer": [{"to": "other", "value": 0.85, "receipt": rc(repo, "/xfer")}],
    }


def marks(reading, repo):
    return A.assay_reading(reading, repo)["marks"]


def test_a_reading_with_every_companion_in_bounds_is_held(repo):
    out = A.assay_reading(base(repo), repo)
    assert out["marks"] == ["HELD"]
    assert out["floor_share"] == pytest.approx(0.125)
    assert out["control_loss"] == pytest.approx(0.05)
    assert out["transfer_kept"] == pytest.approx(0.875)


def test_each_missing_or_failing_companion_has_its_mark(repo):
    r = base(repo)
    del r["floor"]
    assert marks(r, repo) == ["NO-FLOOR"]

    r = base(repo)
    r["floor"] = {"kind": "word-count", "value": 0.80, "receipt": rc(repo, "/floor_big")}
    assert marks(r, repo) == ["FLOOR-CARRIED"]

    r = base(repo)
    r["control"] = {"kind": "length-matched", "value": 0.62, "receipt": rc(repo, "/control_low")}
    assert marks(r, repo) == ["CONTROL-CARRIED"]

    r = base(repo)
    r["transfer"] = []
    assert marks(r, repo) == ["IN-SAMPLE"]

    r = base(repo)
    r["transfer"].append({"to": "weak", "value": 0.60, "receipt": rc(repo, "/xfer_low")})
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["TRANSFER-FAILED"]
    assert out["transfer_min_to"] == "weak"

    r = base(repo)
    del r["control"]
    assert marks(r, repo) == ["HELD"], "a control is optional"


def test_bars_are_inclusive_where_the_spec_says(repo):
    # floor share exactly 0.50 is carried; transfer kept exactly 0.50 is not failed
    (repo / "edge.json").write_text(json.dumps({"h": 0.9, "f": 0.7, "t": 0.7}), encoding="utf-8")
    digest = A.sha256_lf((repo / "edge.json").read_bytes())

    def e(p):
        return {"path": "edge.json", "sha256_lf": digest, "pointer": p}

    r = base(repo)
    r["headline"] = {"metric": "auc", "value": 0.9, "receipt": e("/h")}
    r["floor"] = {"kind": "word-count", "value": 0.7, "receipt": e("/f")}
    r["transfer"] = [{"to": "o", "value": 0.7, "receipt": e("/t")}]
    del r["control"]
    assert marks(r, repo) == ["FLOOR-CARRIED"]


def test_unreceipted_and_derived(repo):
    r = base(repo)
    del r["headline"]["receipt"]
    assert marks(r, repo) == ["UNRECEIPTED"]

    r = base(repo)
    r["access"] = "derived"
    assert marks(r, repo) == ["DERIVED"]


def test_a_companion_without_a_receipt_is_not_counted(repo):
    r = base(repo)
    del r["floor"]["receipt"]
    del r["transfer"][0]["receipt"]
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["NO-FLOOR", "IN-SAMPLE"]
    assert any("floor has no receipt" in n for n in out["notes"])


def test_receipt_failures_are_mismatch(repo):
    r = base(repo)
    r["headline"]["value"] = 0.95                      # the file holds 0.90
    assert "MISMATCH" in marks(r, repo)

    r = base(repo)
    r["headline"]["receipt"]["sha256_lf"] = "0" * 64     # the file changed
    assert "MISMATCH" in marks(r, repo)

    r = base(repo)
    r["headline"]["receipt"]["pointer"] = "/nope"
    assert "MISMATCH" in marks(r, repo)

    outside = repo.parent / "outside.json"               # a real file, correct hash, outside
    outside.write_text(json.dumps(RESULT), encoding="utf-8")
    r = base(repo)
    r["headline"]["receipt"] = {"path": "../outside.json", "pointer": "/auc",
                                "sha256_lf": A.sha256_lf(outside.read_bytes())}
    out = A.assay_reading(r, repo)
    assert "MISMATCH" in out["marks"]
    assert any("leaves the repository" in n for n in out["notes"])

    r = base(repo)
    r["headline"]["receipt"]["path"] = "missing.json"
    assert "MISMATCH" in marks(r, repo)


def test_rounding_follows_the_stated_precision(repo):
    r = base(repo)
    r["headline"] = {"metric": "auc", "value": 0.9, "receipt": rc(repo, "/nested/0/v")}
    assert "MISMATCH" not in marks(r, repo)              # 0.9004 rounds to 0.90
    r["headline"]["value"] = 0.9010
    assert "MISMATCH" in marks(r, repo)                  # 0.9004 does not round to 0.901
    assert A._agrees(1.0, 0.6) is False                  # never looser than two decimals
    assert A._agrees(0.956, 0.9560000000000001) is True
    assert A._agrees(0.5, float("nan")) is False
    assert A._agrees(0.5, True) is False


def test_pointer_escapes(repo):
    r = base(repo)
    r["headline"] = {"metric": "auc", "value": 0.9, "receipt": rc(repo, "/a~1b")}
    assert "MISMATCH" not in marks(r, repo)


def test_text_receipt_reads_a_table_line_and_ignores_line_endings(repo):
    digest_lf = A.sha256_lf(TABLE.replace("\r\n", "\n").encode("utf-8"))
    assert digest_lf == A.sha256_lf((repo / "t.md").read_bytes())
    receipt = {"path": "t.md", "sha256_lf": digest_lf,
               "line_contains": ["| thing |", "0.55"], "literal": "0.55"}
    assert A.check_receipt(receipt, 0.55, repo) == (True, "ok")
    assert A.check_receipt(receipt, 0.56, repo)[0] is False
    wrong_row = dict(receipt, line_contains=["| other |", "0.55"])
    assert A.check_receipt(wrong_row, 0.55, repo)[0] is False
    no_literal = dict(receipt, line_contains=["| thing |"])
    assert A.check_receipt(no_literal, 0.55, repo)[0] is False


def test_headline_at_or_below_chance_is_at_null(repo):
    r = base(repo)
    r["headline"] = {"metric": "auc", "value": 0.48, "receipt": rc(repo, "/chance")}
    assert marks(r, repo) == ["AT-NULL"]


def test_cosine_readings_are_set_against_random_directions(repo):
    r = {"id": "c", "instrument": "axes", "construct": "two axes are distinct",
         "access": "activations", "headline": {"metric": "cosine", "value": -0.03},
         "null": {"kind": "random-direction", "dim": 2048}}
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["UNRECEIPTED", "NULL-EXPECTED"]
    assert out["null_sd"] == pytest.approx(2048 ** -0.5)
    r["headline"]["value"] = 0.30
    assert A.assay_reading(r, repo)["marks"] == ["UNRECEIPTED", "OFF-NULL"]
    r["null"] = {"kind": "chance", "value": 0.0}
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)


def test_issuer_written_marks_are_ignored(repo):
    r = base(repo)
    del r["floor"]
    r["marks"] = ["HELD"]
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["NO-FLOOR"]
    assert any("ignored" in n for n in out["notes"])


@pytest.mark.parametrize("breaker", [
    lambda r: r.pop("id"),
    lambda r: r.pop("construct"),
    lambda r: r.__setitem__("access", "vibes"),
    lambda r: r["headline"].__setitem__("metric", "accuracy"),
    lambda r: r["headline"].__setitem__("value", "0.9"),
    lambda r: r.__setitem__("transfer", {"to": "x"}),
    lambda r: r.__setitem__("null", {"kind": "random-direction", "dim": 8}),
])
def test_malformed_readings_are_refused(repo, breaker):
    r = base(repo)
    breaker(r)
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)


def test_document_shape_and_counts(repo):
    held = base(repo)
    bare = copy.deepcopy(held)
    bare["id"] = "y"
    del bare["floor"]
    doc = {"fingerprint_version": A.SPEC_VERSION, "readings": [held, bare]}
    report = A.assay(doc, repo)
    assert report["n_readings"] == 2 and report["n_held"] == 1 and report["receipts_ok"]
    assert report["mark_counts"] == {"HELD": 1, "NO-FLOOR": 1}
    assert "1 of 2 readings HELD" in A.render(report)
    with pytest.raises(A.AssayError):
        A.assay({"fingerprint_version": "1.0", "readings": [held]}, repo)
    with pytest.raises(A.AssayError):
        A.assay({"fingerprint_version": A.SPEC_VERSION, "readings": [held, held]}, repo)
    with pytest.raises(A.AssayError):
        A.assay({"fingerprint_version": A.SPEC_VERSION, "readings": []}, repo)


def test_command_line_exit_codes(repo, capsys):
    doc = {"fingerprint_version": A.SPEC_VERSION, "readings": [base(repo)]}
    path = repo / "fp.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert A.main(["verify", str(path), "--repo", str(repo)]) == 0
    assert "1 of 1 readings HELD" in capsys.readouterr().out
    doc["readings"][0]["headline"]["value"] = 0.99
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert A.main(["verify", str(path), "--repo", str(repo)]) == 1
    path.write_text("{}", encoding="utf-8")
    assert A.main(["verify", str(path), "--repo", str(repo)]) == 1
    assert A.main(["verify", str(repo / "absent.json")]) == 2
    assert A.main([]) == 2
    capsys.readouterr()
    assert A.main(["--demo"]) == 0
    demo = capsys.readouterr().out
    rows = {line.split()[0]: line for line in demo.splitlines() if line.strip()}
    assert rows["steady"].rstrip().endswith("HELD")
    assert rows["talker"].rstrip().endswith("FLOOR-CARRIED TRANSFER-FAILED")


@pytest.mark.skipif(not (ATLAS.is_file() and ATLAS_RESULT.is_file()),
                    reason="the committed atlas is not in this tree")
def test_the_committed_atlas_replays_to_its_committed_marks():
    document = json.loads(ATLAS.read_text(encoding="utf-8"))
    report = A.assay(document, REPO)
    committed = json.loads(ATLAS_RESULT.read_text(encoding="utf-8"))
    assert report["receipts_ok"], "a receipt in the atlas no longer matches its file"
    assert {r["id"]: r["marks"] for r in report["readings"]} == \
        {r["id"]: r["marks"] for r in committed["readings"]}
    assert report["n_held"] == committed["n_held"]


# --- cases added after an independent read of the first version (2026-12-21) -------------------

def test_a_cosine_is_never_held_even_with_a_receipt(repo):
    (repo / "geo.json").write_text(json.dumps({"m": [[1.0, 0.3], [0.3, 1.0]], "small": 0.01}),
                                   encoding="utf-8")
    digest = A.sha256_lf((repo / "geo.json").read_bytes())
    r = {"id": "c", "instrument": "axes", "construct": "two axes are distinct",
         "access": "activations",
         "headline": {"metric": "cosine", "value": 0.3,
                      "receipt": {"path": "geo.json", "sha256_lf": digest, "pointer": "/m/0/1"}},
         "null": {"kind": "random-direction", "dim": 2048}}
    assert A.assay_reading(r, repo)["marks"] == ["OFF-NULL"]
    r["headline"] = {"metric": "cosine", "value": 0.01,
                     "receipt": {"path": "geo.json", "sha256_lf": digest, "pointer": "/small"}}
    assert A.assay_reading(r, repo)["marks"] == ["NULL-EXPECTED"]
    r["headline"]["value"] = 1.5
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)


@pytest.mark.parametrize("null", [
    {"kind": "chance", "value": 0.56},
    {"kind": "chance", "value": float("-inf")},
    {"kind": "chance", "value": 0.0},
    {"kind": "permutation", "value": 0.5},
])
def test_the_issuer_cannot_choose_the_auc_null(repo, null):
    r = base(repo)
    r["null"] = null
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)
    r["null"] = {"kind": "chance", "value": 0.5}
    assert marks(r, repo) == ["HELD"]


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), 10 ** 400, float("nan")])
def test_non_finite_values_are_refused(repo, value):
    r = base(repo)
    r["headline"]["value"] = value
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)


def test_a_companion_may_not_reuse_the_headlines_own_number(repo):
    r = base(repo)
    r["transfer"] = [{"to": "itself", "value": 0.90, "receipt": rc(repo, "/auc")}]
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["IN-SAMPLE"]
    assert any("headline's own number" in n for n in out["notes"])


def test_a_text_literal_must_stand_alone_on_its_line(repo):
    (repo / "loop.md").write_text("| loop | 0.9995 | 10.999 |\n| ok | **0.999** | 0.9995 |\n",
                                  encoding="utf-8")
    digest = A.sha256_lf((repo / "loop.md").read_bytes())
    inside = {"path": "loop.md", "sha256_lf": digest,
              "line_contains": ["| loop |", "0.999"], "literal": "0.999"}
    assert A.check_receipt(inside, 0.999, repo)[0] is False     # only inside 0.9995 and 10.999
    alone = dict(inside, line_contains=["| ok |", "0.999"])
    assert A.check_receipt(alone, 0.999, repo) == (True, "ok")


def test_list_pointers_take_plain_indexes_only(repo):
    r = base(repo)
    r["headline"] = {"metric": "auc", "value": 0.9, "receipt": rc(repo, "/nested/-1/v")}
    assert "MISMATCH" in marks(r, repo)


def test_bad_input_ends_in_an_exit_code_not_a_traceback(repo):
    path = repo / "fp.json"
    doc = {"fingerprint_version": A.SPEC_VERSION, "readings": [base(repo)]}
    doc["readings"][0]["headline"]["receipt"]["path"] = "x" * 5000
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert A.main(["verify", str(path), "--repo", str(repo)]) == 1
    doc["readings"][0]["headline"]["receipt"]["path"] = "a\u0000b"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert A.main(["verify", str(path), "--repo", str(repo)]) == 1
    doc["readings"][0] = {"id": "c", "instrument": "a", "construct": "b", "access": "text",
                          "headline": {"metric": "cosine", "value": 0.1},
                          "null": {"kind": "random-direction", "dim": 10 ** 400}}
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert A.main(["verify", str(path), "--repo", str(repo)]) == 1
    path.write_text("[" * 200000, encoding="utf-8")
    assert A.main(["verify", str(path), "--repo", str(repo)]) == 2


# --- the second layer: lower bounds, frozen tests and what a reading needs (2026-12-21) --------

def test_the_standard_error_matches_hanley_and_mcneil_by_hand():
    # A = 0.9, 4 against 41: Q1 = 0.9/1.1, Q2 = 1.62/1.9
    a, n1, n2 = 0.9, 4, 41
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n2 - 1) * (q2 - a * a)) / (n1 * n2)
    assert A.auc_standard_error(a, n1, n2) == pytest.approx(var ** 0.5)
    assert A.auc_standard_error(0.9, 400, 400) < A.auc_standard_error(0.9, 40, 40)


def test_a_small_reading_is_thin_when_its_lower_bound_does_not_clear_chance(repo):
    (repo / "small.json").write_text(json.dumps({"h": 0.66, "f": 0.52}), encoding="utf-8")
    digest = A.sha256_lf((repo / "small.json").read_bytes())
    r = base(repo)
    r["headline"] = {"metric": "auc", "value": 0.66, "n_pos": 8, "n_neg": 8,
                     "receipt": {"path": "small.json", "sha256_lf": digest, "pointer": "/h"}}
    r["floor"] = {"kind": "word-count", "value": 0.52,
                  "receipt": {"path": "small.json", "sha256_lf": digest, "pointer": "/f"}}
    del r["control"]
    r["transfer"] = []
    out = A.assay_reading(r, repo)
    assert out["ci_low"] < 0.5
    assert out["marks"] == ["THIN", "IN-SAMPLE"]
    assert any("more rows" in n for n in out["needs"])


def test_a_reading_is_thin_when_only_its_lower_bound_is_floor_carried(repo):
    r = base(repo)                       # headline 0.90, floor 0.55: share 0.125 at the headline
    r["headline"]["n_pos"] = 2
    r["headline"]["n_neg"] = 3
    out = A.assay_reading(r, repo)
    low = out["ci_low"]
    assert 0.5 < low < 0.60               # the bound clears chance but not twice the floor's part
    assert out["marks"] == ["THIN"]
    r["headline"]["n_pos"] = 600
    r["headline"]["n_neg"] = 600
    assert marks(r, repo) == ["HELD"]


def test_without_class_counts_the_uncertainty_is_noted_not_marked(repo):
    out = A.assay_reading(base(repo), repo)
    assert out["marks"] == ["HELD"] and "ci_low" not in out
    assert any("class counts are not stated" in n for n in out["notes"])
    bad = base(repo)
    bad["headline"]["n_pos"] = 0
    bad["headline"]["n_neg"] = 5
    with pytest.raises(A.AssayError):
        A.assay_reading(bad, repo)


def test_a_frozen_headline_needs_no_transfer_but_its_instrument_file_must_verify(repo):
    (repo / "probe.json").write_text('{"weights": "w.pt"}', encoding="utf-8")
    inst = {"path": "probe.json", "sha256_lf": A.sha256_lf((repo / "probe.json").read_bytes())}
    r = base(repo)
    r["transfer"] = []
    assert marks(r, repo) == ["IN-SAMPLE"]
    r["headline"]["frozen"] = {"instrument": inst, "fitted_on": "another prompt set"}
    with pytest.raises(A.AssayError):          # a frozen headline must state its class counts
        A.assay_reading(r, repo)
    r["headline"]["n_pos"] = 300
    r["headline"]["n_neg"] = 300
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["HELD"] and out["frozen"] is True
    r["headline"]["frozen"] = {"instrument": dict(inst, sha256_lf="0" * 64), "fitted_on": "x"}
    assert "MISMATCH" in marks(r, repo)
    r["headline"]["frozen"] = {"instrument": inst, "fitted_on": " "}
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)
    r["headline"]["frozen"] = "yes"
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)


def test_a_frozen_headline_still_answers_to_its_floor_and_its_transfers(repo):
    (repo / "probe.json").write_text("{}", encoding="utf-8")
    inst = {"path": "probe.json", "sha256_lf": A.sha256_lf((repo / "probe.json").read_bytes())}
    r = base(repo)
    r["headline"]["n_pos"] = 300
    r["headline"]["n_neg"] = 300
    r["headline"]["frozen"] = {"instrument": inst, "fitted_on": "another prompt set"}
    r["floor"] = {"kind": "word-count", "value": 0.80, "receipt": rc(repo, "/floor_big")}
    r["transfer"] = [{"to": "weak", "value": 0.60, "receipt": rc(repo, "/xfer_low")}]
    assert marks(r, repo) == ["FLOOR-CARRIED", "TRANSFER-FAILED"]


def test_needs_states_the_number_that_would_remove_each_mark(repo):
    r = base(repo)                        # headline 0.90: one half is kept at 0.70
    del r["floor"]
    r["transfer"] = []
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["NO-FLOOR", "IN-SAMPLE"]
    assert "below 0.7000" in out["needs"][0] and "at least 0.7000" in out["needs"][1]

    r = base(repo)
    r["floor"] = {"kind": "word-count", "value": 0.80, "receipt": rc(repo, "/floor_big")}
    out = A.assay_reading(r, repo)
    assert "no headline can clear it" in out["needs"][0]        # 0.5 + 2 * 0.30 = 1.10

    r = base(repo)
    r["transfer"] = [{"to": "weak", "value": 0.60, "receipt": rc(repo, "/xfer_low")}]
    out = A.assay_reading(r, repo)
    assert "at or above 0.7000; it is 0.6000 (weak)" in out["needs"][0]
    assert A.assay_reading(base(repo), repo)["needs"] == []


def test_the_needs_flag_prints_them(repo, capsys):
    r = base(repo)
    r["transfer"] = []
    doc = {"fingerprint_version": A.SPEC_VERSION, "readings": [r]}
    path = repo / "fp.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert A.main(["verify", str(path), "--repo", str(repo), "--needs"]) == 0
    assert "needs x: the instrument, frozen" in capsys.readouterr().out


# --- closed after a second read of the second layer (2026-12-21) --------------------------------

def _frozen(repo):
    (repo / "probe.json").write_text('{"weights": "w.pt"}', encoding="utf-8")
    (repo / "w.pt").write_bytes(b"\x00\x01weights")
    pins = [{"path": name, "sha256_lf": A.sha256_lf((repo / name).read_bytes())}
            for name in ("probe.json", "w.pt")]
    r = base(repo)
    r["transfer"] = []
    r["headline"]["n_pos"] = 300
    r["headline"]["n_neg"] = 300
    r["headline"]["frozen"] = {"instrument": pins, "fitted_on": "another prompt set"}
    return r


def test_a_frozen_pin_can_bind_the_weights_and_every_pin_must_verify(repo):
    r = _frozen(repo)
    assert marks(r, repo) == ["HELD"]
    (repo / "w.pt").write_bytes(b"other weights")
    assert "MISMATCH" in marks(r, repo)


def test_a_result_file_cannot_stand_in_as_the_frozen_instrument(repo):
    r = _frozen(repo)
    own = r["headline"]["receipt"]
    r["headline"]["frozen"]["instrument"] = {"path": own["path"], "sha256_lf": own["sha256_lf"]}
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["IN-SAMPLE"] and "frozen" not in out
    assert any("one of this reading's result files" in n for n in out["notes"])


def test_a_frozen_reading_with_a_listed_transfer_that_cannot_be_counted_is_in_sample(repo):
    r = _frozen(repo)
    r["transfer"] = [{"to": "elsewhere", "value": 0.95}]          # no receipt
    assert "IN-SAMPLE" in marks(r, repo)


def test_fewer_than_five_in_a_class_is_thin_whatever_the_bound_says(repo):
    r = base(repo)
    r["headline"]["n_pos"] = 4
    r["headline"]["n_neg"] = 4000
    out = A.assay_reading(r, repo)
    assert out["ci_low"] > 0.60 and out["marks"] == ["THIN"]
    assert any("at least 5 rows in each class" in n for n in out["needs"])


def test_a_floor_below_chance_is_folded_to_its_better_direction(repo):
    (repo / "low.json").write_text(json.dumps({"f": 0.15}), encoding="utf-8")
    r = base(repo)                                      # headline 0.90
    r["floor"] = {"kind": "word-count", "value": 0.15,
                  "receipt": {"path": "low.json", "pointer": "/f",
                              "sha256_lf": A.sha256_lf((repo / "low.json").read_bytes())}}
    out = A.assay_reading(r, repo)
    assert out["floor"] == pytest.approx(0.85)
    assert "FLOOR-CARRIED" in out["marks"]


def test_class_counts_can_carry_receipts_and_n_must_be_their_sum(repo):
    (repo / "counts.json").write_text(json.dumps({"pos": 300, "neg": 300}), encoding="utf-8")
    digest = A.sha256_lf((repo / "counts.json").read_bytes())
    r = base(repo)
    r["headline"]["n_pos"] = 300
    r["headline"]["n_neg"] = 300
    out = A.assay_reading(r, repo)
    assert any("class counts carry no receipt" in n for n in out["notes"])
    r["headline"]["counts_receipt"] = {
        "n_pos": {"path": "counts.json", "sha256_lf": digest, "pointer": "/pos"},
        "n_neg": {"path": "counts.json", "sha256_lf": digest, "pointer": "/neg"}}
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["HELD"]
    assert not any("class counts carry no receipt" in n for n in out["notes"])
    r["headline"]["n_pos"] = 900                        # the file says 300
    assert "MISMATCH" in marks(r, repo)
    r["headline"]["n_pos"] = 300
    r["headline"]["n"] = 601
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)


INTERNAL = REPO / "papers" / "cognometry-v2" / "atlas_v2_internal.json"
INTERNAL_RESULT = REPO / "papers" / "cognometry-v2" / "assay_internal_result.json"


@pytest.mark.skipif(not (INTERNAL.is_file() and INTERNAL_RESULT.is_file()),
                    reason="the internal-state atlas is not in this tree")
def test_the_internal_state_atlas_replays_to_its_committed_marks():
    report = A.assay(json.loads(INTERNAL.read_text(encoding="utf-8")), REPO)
    committed = json.loads(INTERNAL_RESULT.read_text(encoding="utf-8"))
    assert report["receipts_ok"]
    assert {r["id"]: r["marks"] for r in report["readings"]} == \
        {r["id"]: r["marks"] for r in committed["readings"]}


# --- section 5f: strangers ---------------------------------------------------------------


def with_strangers(repo, *values):
    """The base reading (headline 0.90) plus strangers whose values stand in the result file."""
    names = {0.85: "/xfer", 0.88: "/control", 0.80: "/floor_big", 0.55: "/floor", 0.90: "/a~1b"}
    r = base(repo)
    r["strangers"] = [{"from": "model %d" % i, "value": v, "receipt": rc(repo, names[v])}
                      for i, v in enumerate(values)]
    return r


def test_strangers_below_the_headline_leave_it_held(repo):
    out = A.assay_reading(with_strangers(repo, 0.85, 0.80, 0.55), repo)
    assert out["marks"] == ["HELD"]
    assert out["stranger_n"] == 3 and out["strangers_beaten"] == 3
    assert out["stranger_max"] == 0.85 and out["stranger_max_from"] == "model 0"
    assert out["stranger_gap"] == pytest.approx(0.05)


def test_a_stranger_that_ties_the_headline_matches_it(repo):
    # the bar is inclusive: a stranger with no access to the subject did as well
    out = A.assay_reading(with_strangers(repo, 0.55, 0.90), repo)
    assert out["marks"] == ["STRANGER-MATCHED"]
    assert out["strangers_beaten"] == 1
    assert "0.9000 (model 1)" in out["needs"][0]


def test_one_strong_stranger_is_enough_however_many_are_beaten(repo):
    (repo / "s.json").write_text(json.dumps({"big": 0.93}), encoding="utf-8")
    r = with_strangers(repo, 0.55, 0.80, 0.85, 0.88)
    r["strangers"].append({"from": "the fifth", "value": 0.93, "receipt": {
        "path": "s.json", "sha256_lf": A.sha256_lf((repo / "s.json").read_bytes()),
        "pointer": "/big"}})
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["STRANGER-MATCHED"]
    assert out["strangers_beaten"] == 4 and out["stranger_max_from"] == "the fifth"


def test_a_stranger_that_cannot_be_counted_counts_against_the_reading(repo):
    # leaving the receipt off the one stranger that matches must not clear the mark
    r = with_strangers(repo, 0.55, 0.80)
    r["strangers"].append({"from": "the one left out", "value": 0.10})
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["STRANGER-MATCHED"]
    assert out["stranger_n"] == 2 and out["stranger_listed"] == 3
    assert any("could not be counted" in n for n in out["notes"])
    assert out["needs"] == ["a receipt that verifies for every listed stranger"]

    # nor may a stranger point at the headline's own number
    r = with_strangers(repo, 0.55)
    r["strangers"].append({"from": "the headline again", "value": 0.90,
                           "receipt": rc(repo, "/auc")})
    assert marks(r, repo) == ["STRANGER-MATCHED"]

    r = with_strangers(repo, 0.55)
    r["strangers"][0]["value"] = 0.56       # the file says 0.55
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["MISMATCH", "STRANGER-MATCHED"]


def test_strangers_are_optional_and_malformed_ones_are_refused(repo):
    assert "stranger_n" not in A.assay_reading(base(repo), repo)
    for bad in ([], {}, [{"value": 0.5}], [{"from": " ", "value": 0.5}], ["x"]):
        r = base(repo)
        r["strangers"] = bad
        with pytest.raises(A.AssayError):
            A.assay_reading(r, repo)
    r = with_strangers(repo, 0.55, 0.80)
    r["strangers"][1]["from"] = r["strangers"][0]["from"]
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)


def test_the_stranger_column_shows_only_when_a_reading_lists_strangers(repo):
    plain = A.assay({"fingerprint_version": A.SPEC_VERSION, "readings": [base(repo)]}, repo)
    assert "stranger" not in A.render(plain)
    doc = {"fingerprint_version": A.SPEC_VERSION,
           "readings": [with_strangers(repo, 0.85, 0.55), dict(base(repo), id="y")]}
    text = A.render(A.assay(doc, repo))
    assert "best stranger (beaten)" in text and "0.8500 (2 of 2)" in text


def test_a_frozen_instrument_may_not_be_a_strangers_result_file(repo):
    r = with_strangers(repo, 0.55)
    r["headline"].update({"n_pos": 40, "n_neg": 40, "frozen": {
        "instrument": {"path": "r.json",
                       "sha256_lf": A.sha256_lf((repo / "r.json").read_bytes())},
        "fitted_on": "another set"}})
    r["transfer"] = []
    out = A.assay_reading(r, repo)
    assert "IN-SAMPLE" in out["marks"]


def test_a_headline_rounded_up_cannot_hide_a_tied_stranger(repo):
    # the file holds 0.7794 for both; the issuer states the headline as 0.78 and the stranger in
    # full. Each receipt agrees at its stated precision, and 0.7794 < 0.78.
    (repo / "tie.json").write_text(json.dumps({"own": 0.7794, "other": 0.7794, "far": 0.7711}),
                                   encoding="utf-8")
    digest = A.sha256_lf((repo / "tie.json").read_bytes())

    def t(p):
        return {"path": "tie.json", "sha256_lf": digest, "pointer": p}

    r = base(repo)
    del r["control"]
    r["headline"] = {"metric": "auc", "value": 0.78, "receipt": t("/own")}
    r["floor"] = {"kind": "word-count", "value": 0.55, "receipt": rc(repo, "/floor")}
    r["transfer"] = [{"to": "o", "value": 0.85, "receipt": rc(repo, "/xfer")}]
    r["strangers"] = [{"from": "twin", "value": 0.7794, "receipt": t("/other")}]
    out = A.assay_reading(r, repo)
    assert out["marks"] == ["STRANGER-MATCHED"] and out["strangers_beaten"] == 0
    # a stranger clearly under the headline at that precision is still beaten
    r["strangers"] = [{"from": "twin", "value": 0.7711, "receipt": t("/far")}]
    assert marks(r, repo) == ["HELD"]


def test_strangers_are_validated_on_readings_that_stop_early(repo):
    r = base(repo)
    r["strangers"] = [{"from": "x", "value": -0.2, "receipt": rc(repo, "/floor")}]
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)
    r = with_strangers(repo, 0.55, 0.80)
    r["strangers"][1]["from"] = "  MODEL   0 "
    with pytest.raises(A.AssayError):
        A.assay_reading(r, repo)
    at_null = base(repo)
    at_null["headline"] = {"metric": "auc", "value": 0.48, "receipt": rc(repo, "/chance")}
    at_null["strangers"] = "all of them"
    with pytest.raises(A.AssayError):
        A.assay_reading(at_null, repo)
    cosine = {"id": "c", "instrument": "c", "construct": "c", "access": "activations",
              "headline": {"metric": "cosine", "value": 0.02},
              "null": {"kind": "random-direction", "dim": 2048},
              "strangers": [{"from": "x", "value": 0.5}]}
    with pytest.raises(A.AssayError):
        A.assay_reading(cosine, repo)
