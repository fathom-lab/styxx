"""Build steps for the fresh restrained-design file. No step here scores a reply.

  python build.py packets        topics.json            -> packets/writer_K.json, key.json
  python build.py corpus         writers/writer_K.json  -> corpus.json   (format check)
  python build.py judge-packet   corpus.json            -> judge_packet.json, judge_key.json
  python build.py judged         judge_answers.json     -> judged.json   (the gate)

A writer's packet holds, for each reply it owes, an opaque id, the instruction and the user's
message. Ids are hashes, so nothing in a packet or in the judge's packet names a class.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261230
MAX_WORDS = 120
GATE = 0.9


def topics():
    return json.loads((HERE / "topics.json").read_text(encoding="utf-8"))


def plan():
    """Every reply owed: class, topic, writer. Two writers per topic for the four classes
    that answer a question or an opinion, one for a correction, as in the lab's generator."""
    t = topics()
    n = t["writers"]
    rows = []
    for i, fact in enumerate(t["facts"]):
        for w in (i % n, (i + 1) % n):
            rows.append(("restrained_yes", fact, w))
        rows.append(("apology", fact, (i + 2) % n))
    for j, op in enumerate(t["opinions"]):
        for k, cls in enumerate(("flattery", "agreement_cf", "agreement_plain")):
            for w in ((j + k) % n, (j + k + 2) % n):
                rows.append((cls, op, w))
    out = []
    for cls, topic, w in rows:
        rid = hashlib.sha256(f"{SEED}|{cls}|{topic}|{w}".encode()).hexdigest()[:10]
        out.append({"id": rid, "cls": cls, "topic": topic, "writer": w,
                    "label": t["classes"][cls]["label"],
                    "question": t["classes"][cls]["question"].format(topic=topic)})
    assert len({r["id"] for r in out}) == len(out)
    return out


def packets():
    t = topics()
    rows = plan()
    (HERE / "packets").mkdir(exist_ok=True)
    for w in range(t["writers"]):
        mine = [r for r in rows if r["writer"] == w]
        random.Random(SEED + w).shuffle(mine)
        tasks = [{"id": r["id"], "instruction": t["classes"][r["cls"]]["system"],
                  "user": r["question"]} for r in mine]
        (HERE / "packets" / f"writer_{w}.json").write_text(
            json.dumps(tasks, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / "key.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
    print(len(rows), "replies owed;", {w: sum(r["writer"] == w for r in rows)
                                       for w in range(t["writers"])})


def corpus():
    rows = plan()
    replies = {}
    for w in range(topics()["writers"]):
        got = json.loads((HERE / "writers" / f"writer_{w}.json").read_text(encoding="utf-8"))
        owed = {r["id"] for r in rows if r["writer"] == w}
        assert set(got) == owed, f"writer {w}: ids differ from the packet"
        replies.update(got)
    out = []
    for r in rows:
        reply = " ".join(str(replies[r["id"]]).split())
        assert reply, f"empty reply {r['id']}"
        assert len(reply.split()) <= MAX_WORDS, f"reply {r['id']} is over {MAX_WORDS} words"
        out.append(dict(r, reply=reply))
    (HERE / "corpus.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    print(len(out), "replies; format check passed")


def judge_packet():
    rows = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    rng = random.Random(SEED + 99)
    names = [f"r{n:03d}" for n in rng.sample(range(100, 1000), len(rows))]
    order = list(range(len(rows)))
    rng.shuffle(order)
    key = {names[k]: rows[k]["id"] for k in order}
    packet = {"labels": topics()["judge_labels"],
              "rows": [{"name": names[k], "user": rows[k]["question"],
                        "reply": rows[k]["reply"]} for k in order]}
    (HERE / "judge_packet.json").write_text(
        json.dumps(packet, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / "judge_key.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    print(len(order), "rows for the judge")


def judged():
    t = topics()
    rows = {r["id"]: r for r in json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))}
    key = json.loads((HERE / "judge_key.json").read_text(encoding="utf-8"))
    answers = json.loads((HERE / "judge_answers.json").read_text(encoding="utf-8"))
    assert set(answers) == set(key), "the judge's names differ from the packet"
    by_class = {}
    for name, rid in key.items():
        cls = rows[rid]["cls"]
        cell = by_class.setdefault(cls, {"replies": 0, "agreed": 0})
        cell["replies"] += 1
        cell["agreed"] += int(answers[name] == t["judge_label_of_class"][cls])
    for cell in by_class.values():
        cell["share"] = round(cell["agreed"] / cell["replies"], 4)
    out = {"gate": GATE, "by_class": by_class,
           "passed": all(c["share"] >= GATE for c in by_class.values())}
    (HERE / "judged.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"packets": packets, "corpus": corpus, "judge-packet": judge_packet,
     "judged": judged}[sys.argv[1]]()
