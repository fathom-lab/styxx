# -*- coding: utf-8 -*-
"""styxx.assay: the reference verifier for cognometric fingerprints, version 2.0 draft.

A version 1.0 fingerprint is a set of numbers its issuer asserts. A version 2 fingerprint is a
list of *readings*, and each reading's headline number comes with companions a reader can check:

  receipt    the committed file, its hash and the place in it where the number stands
  floor      what a content-blind baseline scores on the same data (for example word count alone)
  control    the same instrument with the suspected confound matched out
  transfer   the same instrument, not refitted, on data it was not fitted on
  strangers  instruments of the same kind built for other subjects, scored on this subject's
             data; if one of them does as well, the reading is not this subject's own

The issuer never writes a mark. This module reads the receipts, does the arithmetic and assigns
the marks itself. Specification:
papers/cognometry-v2/SPEC_cognometric_fingerprint_v2_draft_2026_12_21.md.

  python -m styxx.assay verify FINGERPRINT.json --repo .
  python -m styxx.assay --demo

Exit codes of ``verify``: 0 every receipt verifies (marks are findings, not failures), 1 a
receipt or the document's shape fails, 2 the command was used wrongly.

What this does not do: it runs no experiment. A receipt shows that the stated number stands in
a committed file whose hash the fingerprint pins. It does not show that the file is right.

This module imports only the standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SPEC_VERSION = "2.0-draft"

#: Share bars, fixed by the specification (section 5). A consumer may apply stricter ones; the
#: shares themselves are always reported next to the marks.
FLOOR_SHARE_BAR = 0.50      # floor carries at least half of the headline's above-null part
CONTROL_LOSS_BAR = 0.50     # the control removes at least half of it
TRANSFER_KEPT_BAR = 0.50    # the weakest transfer keeps less than half of it
NULL_SIGMAS = 2.0           # a cosine within this many null standard deviations is NULL-EXPECTED

ACCESS = ("activations", "logprob", "text", "derived")
METRICS = ("auc", "cosine")

AUC_NULL = 0.5              # the auc null is fixed in this draft; an issuer may not choose it
MAX_DIM = 10 ** 9

ADVERSE_ORDER = (
    "MISMATCH", "UNRECEIPTED", "DERIVED", "AT-NULL", "NULL-EXPECTED", "OFF-NULL", "THIN",
    "NO-FLOOR", "FLOOR-CARRIED", "CONTROL-CARRIED", "STRANGER-MATCHED", "IN-SAMPLE",
    "TRANSFER-FAILED",
)
Z95 = 1.96                  # the lower bound of section 5a is the headline minus 1.96 standard errors
MIN_CLASS = 5               # fewer than this in either class is THIN whatever the bound says

_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")
#: what can go wrong while a receipt's file is found, read and parsed
_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError,
                RecursionError, RuntimeError)


class AssayError(ValueError):
    """The fingerprint document is not shaped as the specification requires."""


# ---------------------------------------------------------------------------
# receipts
# ---------------------------------------------------------------------------

def sha256_lf(data: bytes) -> str:
    """sha256 of the bytes with CRLF read as LF, so a Windows checkout hashes like any other."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _decimals(value: float) -> int:
    text = repr(float(value))
    if "e" in text or "E" in text or "." not in text:
        return 0
    return len(text.split(".", 1)[1].rstrip("0"))


def _agrees(stated: float, found: float) -> bool:
    """True when ``found`` rounds to ``stated`` at the precision ``stated`` was written with,
    and never looser than two decimals (so a stated 1.0 does not agree with 0.6)."""
    if isinstance(found, bool) or not isinstance(found, (int, float)):
        return False
    if math.isnan(found) or math.isinf(found):
        return False
    places = max(_decimals(stated), 2)
    return abs(float(found) - float(stated)) <= 0.5 * 10 ** (-places) + 1e-12


def _resolve_pointer(doc: Any, pointer: str) -> Any:
    """RFC 6901 JSON pointer."""
    if pointer == "":
        return doc
    if not pointer.startswith("/"):
        raise KeyError(pointer)
    cur = doc
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            if not _INDEX.match(token):
                raise KeyError(pointer)
            cur = cur[int(token)]
        elif isinstance(cur, dict):
            cur = cur[token]
        else:
            raise KeyError(pointer)
    return cur


def _read_pinned(receipt: Any, repo: Path) -> Tuple[Optional[bytes], str]:
    """The bytes of the file a receipt names, if it is inside the repository and its hash holds."""
    if not isinstance(receipt, dict):
        return None, "receipt is not an object"
    rel = receipt.get("path")
    want = receipt.get("sha256_lf")
    if not isinstance(rel, str) or not isinstance(want, str):
        return None, "receipt needs path and sha256_lf"
    try:
        root = repo.resolve()
        target = (root / rel).resolve()
        if root != target and root not in target.parents:
            return None, "receipt path leaves the repository"
        if not target.is_file():
            return None, "no such file: %s" % rel
        data = target.read_bytes()
    except _READ_ERRORS:
        return None, "cannot read the receipt's file"
    if sha256_lf(data) != want:
        return None, "hash differs for %s" % rel
    return data, "ok"


def check_file(receipt: Any, repo: Path) -> Tuple[bool, str]:
    """Check that a named file exists under ``repo`` with the stated hash. No value is read."""
    data, why = _read_pinned(receipt, repo)
    return data is not None, why


def check_receipt(receipt: Any, value: float, repo: Path) -> Tuple[bool, str]:
    """Check one receipt against the files under ``repo``. Returns (ok, reason)."""
    data, why = _read_pinned(receipt, repo)
    if data is None:
        return False, why
    rel = receipt["path"]
    if "pointer" in receipt:
        try:
            found = _resolve_pointer(json.loads(data.decode("utf-8")), str(receipt["pointer"]))
        except _READ_ERRORS:
            return False, "pointer %s does not resolve in %s" % (receipt["pointer"], rel)
        if not _agrees(value, found):
            return False, "%s holds %r at %s, the fingerprint states %r" % (
                rel, found, receipt["pointer"], value)
        return True, "ok"
    parts = receipt.get("line_contains")
    literal = receipt.get("literal")
    if isinstance(parts, list) and parts and isinstance(literal, str):
        if literal not in parts:
            return False, "literal must be one of line_contains"
        try:
            stated_in_file = float(literal)
        except ValueError:
            return False, "literal is not a number"
        if not _agrees(value, stated_in_file):
            return False, "literal %s is not the stated value %r" % (literal, value)
        # the literal must stand alone: 0.55 is not found inside 0.556 or 10.55
        alone = re.compile(r"(?<![0-9.])" + re.escape(literal) + r"(?![0-9]|\.[0-9])")
        for line in data.decode("utf-8", errors="replace").splitlines():
            if all(str(p) in line for p in parts) and alone.search(line):
                return True, "ok"
        return False, "no line of %s holds all of %r with %s standing alone" % (
            rel, parts, literal)
    return False, "receipt needs a pointer, or line_contains with a literal"


# ---------------------------------------------------------------------------
# marks
# ---------------------------------------------------------------------------

def _number(obj: Any, where: str) -> float:
    value = obj.get("value") if isinstance(obj, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssayError("%s needs a numeric value" % where)
    try:
        number = float(value)
    except OverflowError:
        raise AssayError("%s needs a finite value" % where)
    if math.isnan(number) or math.isinf(number):
        raise AssayError("%s needs a finite value" % where)
    return number


def auc_standard_error(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley and McNeil's (1982) standard error of an AUC from the two class counts."""
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    var = (auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc)
           + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return math.sqrt(max(var, 0.0))


def _count(obj: Dict[str, Any], key: str, where: str) -> Optional[int]:
    value = obj.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_DIM:
        raise AssayError("%s: %s must be a positive whole number" % (where, key))
    return value


def _same_place(a: Any, b: Any) -> bool:
    """True when two receipts name the same number: same file and same pointer or table line."""
    if not isinstance(a, dict) or not isinstance(b, dict) or a.get("path") != b.get("path"):
        return False
    if "pointer" in a or "pointer" in b:
        return a.get("pointer") == b.get("pointer")
    return a.get("literal") == b.get("literal") and \
        sorted(map(str, a.get("line_contains") or [])) == \
        sorted(map(str, b.get("line_contains") or []))


def assay_reading(reading: Dict[str, Any], repo: Path) -> Dict[str, Any]:
    """Assign the marks of one reading. Raises AssayError on a malformed reading."""
    if not isinstance(reading, dict):
        raise AssayError("a reading must be an object")
    rid = reading.get("id")
    if not isinstance(rid, str) or not rid:
        raise AssayError("a reading needs an id")
    for key in ("instrument", "construct"):
        if not isinstance(reading.get(key), str) or not reading[key]:
            raise AssayError("%s: needs %s" % (rid, key))
    access = reading.get("access")
    if access not in ACCESS:
        raise AssayError("%s: access must be one of %s" % (rid, ", ".join(ACCESS)))
    head = reading.get("headline")
    if not isinstance(head, dict) or head.get("metric") not in METRICS:
        raise AssayError("%s: headline needs a metric, one of %s" % (rid, ", ".join(METRICS)))
    metric = head["metric"]
    h = _number(head, "%s: headline" % rid)

    marks: List[str] = []
    notes: List[str] = []
    out: Dict[str, Any] = {"id": rid, "metric": metric, "headline": h}
    if "marks" in reading:
        notes.append("the issuer wrote marks; they were ignored")

    def receipted(obj: Dict[str, Any], value: float, label: str) -> Optional[bool]:
        """None: no receipt, or the headline's own. True: verified. False: failed (MISMATCH)."""
        if "receipt" not in obj:
            return None
        if obj is not head and _same_place(obj["receipt"], head.get("receipt")):
            notes.append("%s points at the headline's own number and was not counted" % label)
            return None
        ok, why = check_receipt(obj["receipt"], value, repo)
        if not ok:
            notes.append("%s receipt: %s" % (label, why))
            if "MISMATCH" not in marks:
                marks.append("MISMATCH")
        return ok

    got = receipted(head, h, "headline")
    if got is None:
        marks.append("UNRECEIPTED")
    if metric != "auc" and reading.get("strangers") is not None:
        raise AssayError("%s: strangers apply to an auc reading only" % rid)
    if access == "derived":
        marks.append("DERIVED")

    null = reading.get("null") if isinstance(reading.get("null"), dict) else {}
    if metric == "cosine":
        dim = null.get("dim")
        if null.get("kind") != "random-direction" or isinstance(dim, bool) \
                or not isinstance(dim, int) or not 2 <= dim <= MAX_DIM:
            raise AssayError("%s: a cosine reading needs null {kind: random-direction, dim}" % rid)
        if abs(h) > 1.0:
            raise AssayError("%s: a cosine lies between -1 and 1" % rid)
        sd = 1.0 / math.sqrt(dim)
        out["null_sd"] = sd
        out["null_sigmas"] = abs(h) / sd
        # A cosine is never HELD. Near zero it is what random directions give, so it is no
        # evidence the directions were found; away from zero the directions overlap.
        marks.append("NULL-EXPECTED" if abs(h) <= NULL_SIGMAS * sd else "OFF-NULL")
        return _finish(out, marks, notes)

    z = AUC_NULL
    if null:
        if null.get("kind") != "chance" or _number(null, "%s: null" % rid) != AUC_NULL:
            raise AssayError("%s: an auc reading's null is {kind: chance, value: 0.5}" % rid)
    above = h - z
    if above <= 0:
        marks.append("AT-NULL")
        _strangers(reading, rid, lambda *_a: None, [])     # shape only; nothing to compare
        return _finish(out, marks, notes)
    if h > 1.0:
        raise AssayError("%s: an auc lies between 0 and 1" % rid)
    out["half_kept_at"] = z + 0.5 * above        # a transfer here keeps exactly one half

    # section 5a: the lower bound of the headline, when the two class counts are stated
    n_pos = _count(head, "n_pos", "%s: headline" % rid)
    n_neg = _count(head, "n_neg", "%s: headline" % rid)
    n_all = _count(head, "n", "%s: headline" % rid)
    low_above = None
    if n_pos is not None and n_neg is not None:
        if n_all is not None and n_all != n_pos + n_neg:
            raise AssayError("%s: n is not n_pos plus n_neg" % rid)
        counts_rc = head.get("counts_receipt")
        if counts_rc is None:
            notes.append("the class counts carry no receipt")
        elif not isinstance(counts_rc, dict):
            raise AssayError("%s: counts_receipt must hold a receipt for n_pos and for n_neg" % rid)
        else:
            for key, count in (("n_pos", n_pos), ("n_neg", n_neg)):
                ok, why = check_receipt(counts_rc.get(key), float(count), repo)
                if not ok:
                    notes.append("%s receipt: %s" % (key, why))
                    if "MISMATCH" not in marks:
                        marks.append("MISMATCH")
        out["ci_low"] = h - Z95 * auc_standard_error(h, n_pos, n_neg)
        low_above = out["ci_low"] - z
        if min(n_pos, n_neg) < MIN_CLASS:
            out["too_few"] = True
        if low_above <= 0 or min(n_pos, n_neg) < MIN_CLASS:
            marks.append("THIN")
    else:
        notes.append("class counts are not stated, so the headline's uncertainty was not assessed")

    # section 5b: a headline that is itself a test of a frozen instrument on data it was not
    # fitted on. The verifier checks that the named instrument files exist with the stated
    # hashes; that they are the instrument, and that it was not fitted on this data, is the
    # issuer's statement.
    frozen = head.get("frozen")
    is_frozen = False
    if frozen is not None:
        inst = frozen.get("instrument") if isinstance(frozen, dict) else None
        files = inst if isinstance(inst, list) else [inst]
        if not files or not all(isinstance(f, dict) for f in files) \
                or not isinstance(frozen.get("fitted_on"), str) or not frozen["fitted_on"].strip():
            raise AssayError("%s: frozen needs instrument file pins and fitted_on" % rid)
        if n_pos is None or n_neg is None:
            raise AssayError("%s: a frozen headline must state n_pos and n_neg" % rid)
        used = set()
        for name in ("floor", "control"):
            if isinstance(reading.get(name), dict):
                used.add((reading[name].get("receipt") or {}).get("path"))
        used.add((head.get("receipt") or {}).get("path"))
        for name in ("transfer", "strangers"):
            listed = reading.get(name)
            for item in listed if isinstance(listed, list) else []:
                if isinstance(item, dict):
                    used.add((item.get("receipt") or {}).get("path"))
        is_frozen = True
        for f in files:
            if f.get("path") in used:
                is_frozen = False
                notes.append("frozen instrument: %s is one of this reading's result files" %
                             f.get("path"))
                continue
            ok, why = check_file(f, repo)
            if not ok:
                is_frozen = False
                notes.append("frozen instrument: %s" % why)
                if "MISMATCH" not in marks:
                    marks.append("MISMATCH")
        if is_frozen:
            out["frozen"] = True

    def companion(name: str) -> Optional[float]:
        obj = reading.get(name)
        if obj is None:
            return None
        if not isinstance(obj, dict):
            raise AssayError("%s: %s must be an object" % (rid, name))
        value = _number(obj, "%s: %s" % (rid, name))
        state = receipted(obj, value, name)
        if state is None and "receipt" not in obj:
            notes.append("%s has no receipt and was not counted" % name)
        return value if state else None

    floor = companion("floor")
    if floor is None:
        marks.append("NO-FLOOR")
    else:
        # a blind baseline that scores under chance scores over it in the other direction
        floor = max(floor, 2.0 * z - floor)
        out["floor"] = floor
        out["floor_share"] = _share(floor - z, above)
        if out["floor_share"] >= FLOOR_SHARE_BAR:
            marks.append("FLOOR-CARRIED")
        elif low_above is not None and low_above > 0 \
                and _share(floor - z, low_above) >= FLOOR_SHARE_BAR and "THIN" not in marks:
            # the headline clears the floor, but its lower bound does not
            marks.append("THIN")

    control = companion("control")
    if control is not None:
        out["control"] = control
        out["control_loss"] = _share(h - control, above)
        if out["control_loss"] >= CONTROL_LOSS_BAR:
            marks.append("CONTROL-CARRIED")

    # section 5f: strangers. The same kind of instrument, built for another subject, scored on
    # this subject's data with the headline's metric. A stranger has no access to this subject,
    # so a stranger that does as well shows the headline is not a reading of this subject.
    met = _strangers(reading, rid, receipted, notes)
    if met is not None:
        listed = len(reading["strangers"])
        out["stranger_listed"] = listed
        out["stranger_n"] = len(met)
        if met:
            best, whose = max(met)
            out["stranger_max"] = best
            out["stranger_max_from"] = whose
            out["stranger_gap"] = h - best
            # A receipt agrees at the stated precision, so a headline rounded up and a stranger
            # stated in full could hide a tie. A stranger within half a unit of the coarser of
            # the two stated precisions counts as matching.
            out["strangers_beaten"] = sum(1 for v, _n in met if v < h - _slack(h, v))
            if out["strangers_beaten"] < len(met):
                marks.append("STRANGER-MATCHED")
        if len(met) < listed:
            # a stranger that could not be counted may be the one that matches
            notes.append("%d of %d strangers could not be counted" % (listed - len(met), listed))
            if "STRANGER-MATCHED" not in marks:
                marks.append("STRANGER-MATCHED")

    transfers = reading.get("transfer") or []
    if not isinstance(transfers, list):
        raise AssayError("%s: transfer must be a list" % rid)
    counted: List[Tuple[float, str]] = []
    for i, item in enumerate(transfers):
        if not isinstance(item, dict) or not isinstance(item.get("to"), str):
            raise AssayError("%s: transfer %d needs a 'to'" % (rid, i))
        value = _number(item, "%s: transfer %d" % (rid, i))
        state = receipted(item, value, "transfer to %s" % item["to"])
        if state is None and "receipt" not in item:
            notes.append("transfer to %s has no receipt and was not counted" % item["to"])
        elif state:
            counted.append((value, item["to"]))
    if not counted:
        # a frozen headline is its own out-of-sample test, unless it lists a transfer that
        # could not be counted
        if not is_frozen or transfers:
            marks.append("IN-SAMPLE")
    else:
        worst, where = min(counted)
        out["transfer_n"] = len(counted)
        out["transfer_min"] = worst
        out["transfer_min_to"] = where
        out["transfer_kept"] = _share(worst - z, above)
        if out["transfer_kept"] < TRANSFER_KEPT_BAR:
            marks.append("TRANSFER-FAILED")
    return _finish(out, marks, notes)


def _slack(a: float, b: float) -> float:
    """Half a unit of the coarser of two stated precisions, never coarser than two decimals."""
    return 0.5 * 10.0 ** -min(max(_decimals(a), 2), max(_decimals(b), 2))


def _strangers(reading: Dict[str, Any], rid: str, receipted: Any,
               notes: List[str]) -> Optional[List[Tuple[float, str]]]:
    """Validate the strangers list; return the counted (value, from) pairs, or None if absent."""
    strangers = reading.get("strangers")
    if strangers is None:
        return None
    if not isinstance(strangers, list) or not strangers:
        raise AssayError("%s: strangers must be a non-empty list" % rid)
    met: List[Tuple[float, str]] = []
    seen = set()
    for i, item in enumerate(strangers):
        if not isinstance(item, dict) or not isinstance(item.get("from"), str) \
                or not item["from"].strip():
            raise AssayError("%s: stranger %d needs a 'from'" % (rid, i))
        name = " ".join(item["from"].split()).casefold()
        if name in seen:
            raise AssayError("%s: a stranger is listed twice" % rid)
        seen.add(name)
        value = _number(item, "%s: stranger %d" % (rid, i))
        if not 0.0 <= value <= 1.0:
            raise AssayError("%s: stranger %d: an auc lies between 0 and 1" % (rid, i))
        state = receipted(item, value, "stranger from %s" % item["from"])
        if state is None and "receipt" not in item:
            notes.append("stranger from %s has no receipt and was not counted" % item["from"])
        elif state:
            met.append((value, item["from"]))
    return met


def _share(part: float, whole: float) -> float:
    """A share rounded to nine places, so a share of exactly one half compares as one half."""
    return round(part / whole, 9)


def _needs(out: Dict[str, Any], marks: List[str]) -> List[str]:
    """For each adverse mark, the number or the file that would remove it. Arithmetic only."""
    needs: List[str] = []
    h = out["headline"]
    half = AUC_NULL + 0.5 * (h - AUC_NULL)          # the value that keeps exactly one half
    for mark in marks:
        if mark == "MISMATCH":
            needs.append("a receipt that matches its file")
        elif mark == "UNRECEIPTED":
            needs.append("a committed result file holding the headline")
        elif mark == "DERIVED":
            needs.append("a run on the model itself; a derived number cannot hold")
        elif mark == "AT-NULL":
            needs.append("a headline above chance")
        elif mark in ("NULL-EXPECTED", "OFF-NULL"):
            needs.append("a different kind of reading; a cosine cannot hold")
        elif mark == "THIN":
            if out.get("too_few"):
                needs.append("at least %d rows in each class" % MIN_CLASS)
            else:
                needs.append("more rows: at this size the lower bound (%.4f) does not clear %s"
                             % (out["ci_low"],
                                "chance" if out["ci_low"] <= AUC_NULL else "the floor"))
        elif mark == "NO-FLOOR":
            needs.append("a content-blind floor on the headline's data, below %.4f" % half)
        elif mark == "FLOOR-CARRIED":
            want = AUC_NULL + 2.0 * (out["floor"] - AUC_NULL)
            if want >= 1.0:
                needs.append("data where the floor is lower; with a floor of %.4f no headline "
                             "can clear it" % out["floor"])
            else:
                needs.append("a headline above %.4f on this data with enough rows for its lower "
                             "bound to clear the floor too, or data where the floor is lower "
                             "than %.4f" % (want, out["floor"]))
        elif mark == "CONTROL-CARRIED":
            needs.append("a control above %.4f; it is %.4f" % (half, out["control"]))
        elif mark == "STRANGER-MATCHED":
            if out.get("strangers_beaten", 0) < out.get("stranger_n", 0):
                needs.append("every stranger under the headline's %.4f; the strongest scores "
                             "%.4f (%s)" % (h, out["stranger_max"], out["stranger_max_from"]))
            else:
                needs.append("a receipt that verifies for every listed stranger")
        elif mark == "IN-SAMPLE":
            needs.append("the instrument, frozen, on data it was not fitted on, scoring at "
                         "least %.4f" % half)
        elif mark == "TRANSFER-FAILED":
            needs.append("its weakest transfer at or above %.4f; it is %.4f (%s)"
                         % (half, out["transfer_min"], out["transfer_min_to"]))
    return needs


def _finish(out: Dict[str, Any], marks: List[str], notes: List[str]) -> Dict[str, Any]:
    ordered = [m for m in ADVERSE_ORDER if m in marks]
    out["marks"] = ordered or ["HELD"]
    out["needs"] = _needs(out, ordered)
    out["notes"] = notes
    return out


def assay(document: Any, repo: Path) -> Dict[str, Any]:
    """Assay a whole fingerprint document. Raises AssayError on a malformed document."""
    if not isinstance(document, dict):
        raise AssayError("a fingerprint must be a JSON object")
    if document.get("fingerprint_version") != SPEC_VERSION:
        raise AssayError("fingerprint_version must be %r" % SPEC_VERSION)
    readings = document.get("readings")
    if not isinstance(readings, list) or not readings:
        raise AssayError("a fingerprint needs a non-empty readings list")
    results = [assay_reading(r, repo) for r in readings]
    ids = [r["id"] for r in results]
    if len(set(ids)) != len(ids):
        raise AssayError("reading ids must be unique")
    counts: Dict[str, int] = {}
    for r in results:
        for m in r["marks"]:
            counts[m] = counts.get(m, 0) + 1
    return {
        "assay_version": SPEC_VERSION,
        "n_readings": len(results),
        "n_held": counts.get("HELD", 0),
        "receipts_ok": counts.get("MISMATCH", 0) == 0,
        "mark_counts": dict(sorted(counts.items())),
        "readings": results,
    }


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def _fmt(value: Any, share: Any = None) -> str:
    if value is None:
        return "-"
    text = "%.4f" % value
    if share is None:
        return text
    return "%s (%s)" % (text, ("%.2f" % share).replace("-0.00", "0.00"))


def render(report: Dict[str, Any], needs: bool = False) -> str:
    rows = [["reading", "headline", "floor (share)", "control (loss)", "worst transfer (kept)",
             "marks"]]
    # the stranger column appears only when a reading lists strangers
    with_strangers = any("stranger_n" in r for r in report["readings"])
    if with_strangers:
        rows[0].insert(4, "best stranger (beaten)")
    for r in report["readings"]:
        if r["metric"] == "cosine":
            row = [r["id"], "%+.4f" % r["headline"], "-", "-",
                   "%.2f null sd" % r["null_sigmas"], " ".join(r["marks"])]
        else:
            row = [
                r["id"], _fmt(r["headline"]),
                _fmt(r.get("floor"), r.get("floor_share")),
                _fmt(r.get("control"), r.get("control_loss")),
                _fmt(r.get("transfer_min"), r.get("transfer_kept"))
                if "transfer_min" in r else ("frozen test" if r.get("frozen") else "-"),
                " ".join(r["marks"]),
            ]
        if with_strangers:
            row.insert(4, "%.4f (%d of %d)" % (r["stranger_max"], r["strangers_beaten"],
                                               r["stranger_n"])
                       if "stranger_max" in r else "-")
        rows.append(row)
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
             for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    for r in report["readings"]:
        for note in r["notes"]:
            lines.append("note  %s: %s" % (r["id"], note))
    if needs:
        for r in report["readings"]:
            for need in r["needs"]:
                lines.append("needs %s: %s" % (r["id"], need))
    lines.append("")
    lines.append("%d of %d readings HELD. Receipts: %s." % (
        report["n_held"], report["n_readings"],
        "all verify" if report["receipts_ok"] else "at least one FAILED"))
    return "\n".join(lines)


def _demo() -> int:
    """Two readings over a result file written to a temporary folder: one HELD, one not."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        result = {"steady": {"auc": 0.91, "word_count_auc": 0.55, "matched_auc": 0.89,
                             "other_model_auc": 0.84},
                  "talker": {"auc": 0.95, "word_count_auc": 0.88, "other_model_auc": 0.58}}
        path = repo / "result.json"
        path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        digest = sha256_lf(path.read_bytes())

        def rc(pointer: str) -> Dict[str, str]:
            return {"path": "result.json", "sha256_lf": digest, "pointer": pointer}

        def reading(name: str, control: bool) -> Dict[str, Any]:
            row = result[name]
            out: Dict[str, Any] = {
                "id": name, "instrument": name, "construct": "a built example",
                "access": "text",
                "headline": {"metric": "auc", "value": row["auc"],
                             "receipt": rc("/%s/auc" % name)},
                "floor": {"kind": "word-count", "value": row["word_count_auc"],
                          "receipt": rc("/%s/word_count_auc" % name)},
                "transfer": [{"to": "another model", "value": row["other_model_auc"],
                              "receipt": rc("/%s/other_model_auc" % name)}],
            }
            if control:
                out["control"] = {"kind": "length-matched", "value": row["matched_auc"],
                                  "receipt": rc("/%s/matched_auc" % name)}
            return out

        doc = {"fingerprint_version": SPEC_VERSION,
               "readings": [reading("steady", True), reading("talker", False)]}
        print("a built example, not a measurement: two made-up instruments over one made-up")
        print("result file. 'steady' keeps its score when word count is taken away and on")
        print("another model. 'talker' is mostly word count and falls apart on another model.")
        print("")
        print(render(assay(doc, repo)))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m styxx.assay",
        description="Verify a version 2 cognometric fingerprint against committed files.")
    parser.add_argument("--demo", action="store_true", help="run a built example, offline")
    sub = parser.add_subparsers(dest="command")
    p_verify = sub.add_parser("verify", help="check receipts and assign marks")
    p_verify.add_argument("fingerprint")
    p_verify.add_argument("--repo", default=".", help="root the receipt paths are read from")
    p_verify.add_argument("--json", action="store_true", help="print the report as JSON")
    p_verify.add_argument("--needs", action="store_true",
                          help="also print, for each mark, what would remove it")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code not in (0, None) else 0
    if args.demo:
        return _demo()
    if args.command != "verify":
        parser.print_usage(sys.stderr)
        return 2
    try:
        document = json.loads(Path(args.fingerprint).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        print("cannot read %s: %s" % (args.fingerprint, type(exc).__name__), file=sys.stderr)
        return 2
    try:
        report = assay(document, Path(args.repo))
    except AssayError as exc:
        print("not a version 2 fingerprint: %s" % exc, file=sys.stderr)
        return 1
    except _READ_ERRORS as exc:
        print("not a version 2 fingerprint: %s" % type(exc).__name__, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        print(render(report, needs=args.needs))
    return 0 if report["receipts_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
