"""The street's reading rules, put in front of styxx's declared claims. A trial: nothing in the package calls it.

styxx.declare reads one plain value to a key and reports the rest as unread. On 40 real changes a coding agent wrote
honest blocks whose values it could not read about a quarter of the time: `CHANGELOG.md, README.md`, `1 file`,
`corpus(), main()`, `2 (both new)`. The street's judge met the same forms and learned to read them. Here a block is
rewritten into plain lines by those rules, and every line then goes to styxx's own reader, which decides as before.

Nothing here gives a verdict. What cannot be made plain is left as it was written, and stays unread.
"""
from __future__ import annotations

import re

from styxx import declare

PATHS = ("file_touched", "file_created", "file_deleted")
WORDS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(), range(13)))
UNITS = {"files_changed": r"files?(?: changed)?", "tests_added": r"(?:new |unit )*tests?(?: functions?| added)?"}


def _plain(value: str) -> str:
    """Without a note in brackets at its end, or after a ` # `."""
    value = re.sub(r"\s+#\s.*$", "", value)
    return re.sub(r"\s*\([^()]+\)\s*$", "", value).strip().strip("`\"'").strip()


def _count(key: str, value: str) -> str:
    v = _plain(value).lower()
    v = re.sub(r"\s+" + UNITS[key] + r"$", "", v)
    return str(WORDS[v]) if v in WORDS else v


def _list(value: str) -> list[str]:
    v = value.strip()
    if v.startswith("[") and v.endswith("]"):
        v = v[1:-1]
    parts = [_plain(p) for p in re.split(r"\s*[,;]\s*|\s+and\s+", re.sub(r"\([^()]*\s[^()]*\)", "", v))]
    return [p for p in parts if p]


def lines(body: str) -> tuple[list[tuple[str, str]], list[str]]:
    """`(key, value)` for every plain claim in the one block, and what was left out."""
    blocks = declare.BLOCK_RE.findall(body or "")
    if len(blocks) != 1:
        return [], [f"{len(blocks)} blocks"] if blocks else []
    out, left, last = [], [], None
    for raw in blocks[0].splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        item = re.match(r"^\s*[-*]\s+(\S.*)$", raw)
        if item and last in PATHS + ("adds_symbol",) and ":" not in item.group(1):
            key, value = last, item.group(1)
        else:
            m = re.match(r"^\s*(?:[-*]\s+)?[*`]*([A-Za-z_]\w*)[*`]*\s*:\s*(.*?)\s*$", raw)
            if not m or m.group(1).lower() not in declare.DECLARABLE:
                left.append(raw.strip()[:80])
                continue
            key, value = m.group(1).lower(), m.group(2)
            last = key
            if not value:
                continue
        if re.fullmatch(r"(none|n/a|nothing|-)\.?", _plain(value).lower()) and key != "tests_pass":
            if key in UNITS:
                out.append((key, "0"))
            continue                                     # it says there is nothing to check
        if key in UNITS:
            out.append((key, _count(key, value)))
        elif key in PATHS:
            out += [(key, p) for p in _list(value)]
        elif key == "adds_symbol":
            out += [(key, re.sub(r"\(\)$", "", p)) for p in _list(value)]
        elif key == "only_touches":
            many = _list(value)
            out.append((key, many[0] if len(many) == 1 else value))   # two places: the reader takes one, so it stays unread
        else:
            out.append((key, value))
    return out, left


def sentences(body: str, diff: str) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]]]:
    """`(key, value, the sentence styxx reads)` for what is plain now, and `(key, value)` for what is still unread.

    A name that was added, but not as the function or class styxx looks for (a constant, a method in another language),
    stays unread: reading more forms had made two such honest claims come out false. It is the street's rule for a file
    that is there under another name."""
    ok, no = [], []
    plain, left = lines(body)
    added = "\n".join(x[1:] for x in diff.splitlines() if x.startswith("+") and not x.startswith("+++"))
    for key, value in plain:
        sent, _ = declare.canonical_sentence(key, value)
        if key == "adds_symbol" and re.search(r"\b" + re.escape(value) + r"\b", added) and not re.search(
                r"^\s*(?:async\s+)?(?:def|class)\s+" + re.escape(value) + r"\b", added, re.M):
            sent = None
        (ok.append((key, value, sent)) if sent else no.append((key, value)))
    return ok, no + [("", x) for x in left]
