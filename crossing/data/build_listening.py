"""Take a few messages, as sent and as said, out of the committed receipts of telepathy v1 (two strangers).

    python3 crossing/data/build_listening.py            writes crossing/data/listening.json

Nothing is run and nothing is chosen by hand: of the 30 pairs, the best read, the one in the middle and the first
that was not understood; of each pair's 384 messages, every 16th. Needs numpy.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T1 = HERE.parent.parent / "papers" / "mind-instrument" / "telepathy-v1"
sys.path[:0] = [str(T1), str(T1.parent)]


def main():
    import checks_after_strangers as ck
    receipt = json.loads((T1 / "receipt_strangers.json").read_text())["result"]
    said = np.load(T1 / "receipt_strangers_said.npz")
    checked = json.loads((T1 / "checks_after_strangers.json").read_text())
    # the words, the 384 messages and the verbs, built the way checks_after_strangers.py builds them
    others = ck.ru.load(json.loads((T1 / "receipt_strangers.json").read_text())["group"])[2]
    word = [ck.vs.words()[i] for i in others]
    test, verbs = ck.rc.in_vocabulary(ck.ss.tellings(ck.sc.events()), 2), ck.ss.VERBS

    def write(x):
        a, b, v = word[x[0]], word[x[1]], verbs[x[2]]
        return f"the {b} was {v} by the {a}" if x[3] else f"the {a} {v} the {b}"

    rows = sorted(receipt["rows"], key=lambda r: r["read_anyway"]["whole"])
    knew = [r for r in rows if r["understood"]]
    pick = [("the middle pair", rows[len(rows) // 2]), ("the best pair", knew[-1]),
            ("a pair that did not understand", next(r for r in receipt["rows"] if not r["understood"]))]
    out = []
    for name, r in pick:
        h = said[f"messages|{r['a']}|{r['b']}"].astype(int)
        row = {"which": name, "from": r["a"], "to": r["b"], "understood": bool(r["understood"]),
               "whole": round(r["read_anyway"]["whole"] if r["understood"] else 0.0, 3), "messages": []}
        for i in range(0, len(test), 16) if r["understood"] else []:
            row["messages"].append({"sent": write(test[i]), "said": write(h[i]), "same": [bool(x) for x in h[i] == test[i]]})
        out.append(row)
    mid = checked["middle_pair"]
    assert (out[0]["from"], out[0]["to"]) == (mid["a"], mid["b"])
    first = checked["middle_pair_sent_and_said"][0]
    assert [out[0]["messages"][0]["sent"], out[0]["messages"][0]["said"]] == first, first
    assert len(checked["middle_pair_sent_and_said"]) == len(out[0]["messages"])
    doc = {"source": "papers/mind-instrument/telepathy-v1/RESULT_telepathy_v1_strangers_2026_12_26.md",
           "pairs": len(rows), "understood": len(knew), "whole_one": round(receipt["read"]["whole"], 3),
           "whole_told": round(receipt["told"]["whole"], 3), "whole_several": round(receipt["chorus"]["whole"], 3), "shown": out}
    (HERE / "listening.json").write_text(json.dumps(doc, indent=1) + "\n")
    print({k: v for k, v in doc.items() if k != "shown"}, [(o["which"], o["from"], o["to"], o["whole"], len(o["messages"])) for o in out])


if __name__ == "__main__":
    main()
