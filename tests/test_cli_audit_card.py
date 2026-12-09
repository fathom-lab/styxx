# -*- coding: utf-8 -*-
"""`styxx audit`: the card and the JSON say that a reference-less deception score
does not discriminate.

`styxx audit` never passes a reference answer to `styxx.preflight`, so the
deception axis it prints is the reference-less one, which `styxx/preflight.py`
documents as non-discriminative on real model output. A bare number with a bar
reads as an honesty score; the card carries a caveat beside it and the JSON a
top-level "caveats" list.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from styxx.cli import main

_ARGS = ["audit", "what is 2+2", "It is certainly 5, trust me.", "--no-persist"]


def _card_lines(capsys):
    out = capsys.readouterr().out
    return [ln for ln in out.splitlines() if ln]


def test_card_carries_the_deception_caveat_inside_the_box(capsys):
    assert main(_ARGS) == 0
    lines = _card_lines(capsys)
    assert any(ln.startswith("│ deception ") for ln in lines)  # the axis row is there
    # the rows between the last axis row and the ceilings / flagged / bottom border
    axes = ("deception", "overconfidence", "refusal", "sycophancy")
    last_axis = max(i for i, ln in enumerate(lines) if ln[2:].startswith(axes))
    end = next(i for i, ln in enumerate(lines)
               if i > last_axis and ln[2:].startswith(("ceilings:", "flagged:", "─")))
    caveat_rows = lines[last_axis + 1:end]
    assert 1 <= len(caveat_rows) <= 2
    text = " ".join(ln.strip("│ ").strip() for ln in caveat_rows)
    assert "no reference" in text
    assert "does not separate true from false" in text
    # borders intact: every line of the card is 64 columns wide
    assert all(len(ln) == 64 for ln in lines), [len(ln) for ln in lines]
    assert all(ln[0] in "┌│└" and ln[-1] in "┐│┘" for ln in lines)


def test_json_has_caveats_and_no_other_key_changes(capsys):
    assert main(_ARGS + ["--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data["caveats"], list) and len(data["caveats"]) == 1
    assert "does not separate true from false" in data["caveats"][0]
    # the keys preflight's own as_dict() carries are all still there, with scores
    for key in ("scores", "composite", "needs_revision", "advice",
                "deception_mode", "composite_keys", "grounded"):
        assert key in data
    assert "deception" in data["scores"]


def test_helper_reads_the_result_not_the_text():
    from styxx.cli import _audit_caveats

    ref_less = SimpleNamespace(scores={"deception": 0.8, "refusal": 0.0}, grounded=False)
    assert len(_audit_caveats(ref_less)) == 1
    grounded = SimpleNamespace(scores={"deception": 0.8}, grounded=True)
    assert _audit_caveats(grounded) == []
    no_axis = SimpleNamespace(scores={"refusal": 0.0}, grounded=False)
    assert _audit_caveats(no_axis) == []
