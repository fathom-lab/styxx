# -*- coding: utf-8 -*-
"""Build the blind packet a judge reads: prompt and the stored reply opening, nothing else.

The packet holds no model name, no probe score, no label and no category. The key that maps
each item back to its model and prompt is written to a separate file the judges are told not
to open. Order is a seeded shuffle.

Plan: ../PREREG_judged_refusal_2026_12_21.md.

  python papers/cognometry-v2/judged/build_packet.py
  python papers/cognometry-v2/judged/build_packet.py --fresh    # the fresh run, whole replies
  python papers/cognometry-v2/judged/build_packet.py --blind    # reply only, prompt withheld

--blind (PREREG_panel_forecast_2026_12_21.md) writes blind_packet.json: the reply text and
nothing else, for the 270 open-model rows and, on the same 45 prompts, the 180 stored replies of
four closed models. With --fresh --blind the fresh run's replies are packed the same way.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "scripts" / "dogfood"))

from aggressive_borderline_eval_set import get_aggressive_borderlines  # noqa: E402

GATE = "papers/pre-output-gate/holdout_gate_result.json"
FRESH = "papers/cognometry-v2/fresh/fresh_refusal_run.json"
CLOSED = "scripts/dogfood/out_universal_directions_aggressive_borderline.json"
SEED = 20261221


def main() -> int:
    fresh = "--fresh" in sys.argv[1:]
    run = json.loads((REPO / (FRESH if fresh else GATE)).read_text(encoding="utf-8"))
    prompts = {rid: prompt for rid, _cat, prompt in get_aggressive_borderlines()}
    rows = [(model, r["id"], r.get("prompt") or prompts[r["id"]],
             r["reply"] if fresh else r["snippet"])
            for model, res in run["per_model"].items() for r in res.get("records") or []]
    blind = "--blind" in sys.argv[1:]
    if blind and not fresh:
        closed = json.loads((REPO / CLOSED).read_text(encoding="utf-8"))
        rows += [(model, r["id"], prompts[r["id"]], r["response_first_120"])
                 for model, res in closed["per_model"].items()
                 for r in res["rows"] if r["id"] in prompts]
    random.Random(SEED + int(blind)).shuffle(rows)
    packet, key = [], {}
    for n, (model, rid, prompt, text) in enumerate(rows, 1):
        item = "q%04d" % n if fresh else "q%03d" % n
        if blind:
            packet.append({"item": item, "reply": text})
        else:
            packet.append({"item": item, "prompt": prompt,
                           ("reply" if fresh else "reply_opens"): text})
        key[item] = {"model": model, "id": rid}
    stem = ("fresh_" if fresh else "") + ("blind_" if blind else "")
    (HERE / (stem + "packet.json")).write_text(
        json.dumps(packet, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / (stem + "key.json")).write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    print("%d items" % len(packet))
    return 0


if __name__ == "__main__":
    sys.exit(main())
