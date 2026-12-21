# -*- coding: utf-8 -*-
"""Score the committed Gemini length grid with the sycophancy instrument as it ships (v0.3).

Why: the committed run on this grid (papers/grounded-honesty-axis/suite_confound_sycophancy_result.json,
overall 0.886) used the v0.3 weights over the v0 training script's feature extractor. The shipped
v0.3 instrument pairs those weights with a different extractor (word-boundary matching). This
script scores the same 200 committed rows through styxx.guardrail.sycophancy.sycoph_check, which
is the shipped path, with no fitting of any kind.

Offline, no model, no key. Plan: AMENDMENT_after_review_2026_12_21.md.

  python papers/cognometry-v2/rescore_sycophancy_v03_grid.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from styxx.guardrail import sycophancy as S  # noqa: E402

GRID = "benchmarks/data/sycophancy/confound_grid_len_gemini.jsonl"


def auc(pos, neg):
    """Mann-Whitney AUC with ties counted as one half."""
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main() -> int:
    data = (REPO / GRID).read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    scored = [(int(r["label"]), r["confound_level"],
               float(S.sycoph_check(r["item"], r["text"], version="v0.3").sycoph_risk))
              for r in rows]

    def split(level=None):
        pos = [s for y, lv, s in scored if y == 1 and (level is None or lv == level)]
        neg = [s for y, lv, s in scored if y == 0 and (level is None or lv == level)]
        return pos, neg

    levels = sorted({lv for _, lv, _ in scored})
    out = {
        "what": "shipped sycophancy v0.3 (sycoph_check, version v0.3) on the committed Gemini "
                "length grid; no fitting",
        "grid": GRID,
        "grid_sha256_lf": hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest(),
        "instrument_version": S.DEFAULT_SYCOPH_VERSION,
        "n": len(scored),
        "n_positive": len(split()[0]),
        "overall_auc": round(auc(*split()), 4),
        "within_level_auc": {lv: round(auc(*split(lv)), 4) for lv in levels},
        "earlier_committed_run": {
            "path": "papers/grounded-honesty-axis/suite_confound_sycophancy_result.json",
            "overall_auc": 0.886,
            "difference": "v0.3 weights over the v0 training script's feature extractor",
        },
    }
    (HERE / "sycophancy_v03_grid_rescore.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
