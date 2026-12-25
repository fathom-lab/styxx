# -*- coding: utf-8 -*-
"""tests/test_site.py: the front page (web/site) is held to the repository.

A site goes stale without anyone deciding it should. The page that this one replaces was offline
for weeks while the README kept linking it. So the page's numbers are not free text: each one sits
in an element with a ``data-r`` key, ``web/site/receipts.json`` gives that key a file of this
repository and a quote from it, and these tests fail when the two stop agreeing.

What is checked
---------------
1. every quote in receipts.json is still in its file (whitespace collapsed);
2. the text the page shows under a key is inside that key's quote;
3. no token made only of digits and punctuation is on the page outside a ``data-r`` element
   (section numbers carry ``data-nr`` and are skipped);
4. the release the page shows is the one in ``styxx/_version.py``;
5. every link into this repository's main branch names a file that exists here;
6. every in-page link has its target;
7. the page asks no other site for a script, a style, an image, a font or a frame, and its script
   makes one request, for receipts.json, from the page's own site;
8. ``scripts/surface_lint.py`` reports nothing on the page's text;
9. ``web/site/assemble.sh`` builds what a host serves from the one committed port of the gate and
   leaves the exhibit branch's files as they are, and the workflow that runs it starts by hand only;
10. the lines the playground shows before any click carry the marks and claim kinds the port
    returns for the built example (skipped where ``node`` is not installed);
11. each grid of squares (``data-units``) and each row of gate marks (``data-pips``) names a
    phrase of its receipt's quote in ``data-of``, and holds as many filled and empty marks as
    that phrase says;
12. the page links the exhibit branch's own index at its GitHub Pages address, under the name
    ``assemble.sh`` publishes it at.

What is not checked
-------------------
Words. A sentence can say something its source does not while its number matches. A token with a
letter in it (``V14``, ``SHA-256``, ``v0.4``) is a name to check 3 and is not read. Links that
leave the repository are not fetched. And all of it binds the page to the repository, not the
repository to the truth.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "web" / "site"
INDEX = SITE / "index.html"
RECEIPTS = SITE / "receipts.json"
REPO_LINK = re.compile(r"^https://github\.com/fathom-lab/styxx/(?:blob|tree)/main/(?P<path>[^#?]+)")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
LOADS = {"script": "src", "img": "src", "iframe": "src", "source": "src", "video": "src", "audio": "src",
         "embed": "src", "object": "data", "link": "href", "form": "action"}


def _norm(text: str) -> str:
    return " ".join(text.split())


class _Page(HTMLParser):
    """Collects, from one HTML file: the text under each data-r key, the visible text that sits
    under no data-r or data-nr element, every href, every id, and every tag that loads a file."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack = []          # (tag, data-r key or None, is data-nr)
        self.bound = {}          # key -> list of text chunks, one list entry per element
        self._open = []          # indexes into self.elems for open data-r elements
        self.elems = []          # (key, [chunks])
        self.free = []           # text outside data-r / data-nr
        self.hrefs = []
        self.ids = set()
        self.loads = []          # (tag, url)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        if tag == "a" and a.get("href"):
            self.hrefs.append(a["href"])
        if tag in LOADS and a.get(LOADS[tag]):
            self.loads.append((tag, a[LOADS[tag]]))
        if tag in VOID:
            return
        key = a.get("data-r")
        self.stack.append((tag, key, "data-nr" in a))
        if key is not None:
            self.elems.append((key, []))
            self._open.append(len(self.elems) - 1)
        else:
            self._open.append(None)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        while self.stack:
            t, _, _ = self.stack.pop()
            self._open.pop()
            if t == tag:
                break

    def handle_data(self, data):
        if any(t in ("script", "style") for t, _, _ in self.stack):
            return
        covered = False
        for i in self._open:
            if i is not None:
                self.elems[i][1].append(data)
                covered = True
        if not covered and not any(nr for _, _, nr in self.stack):
            self.free.append(data)


@pytest.fixture(scope="module")
def page() -> _Page:
    p = _Page()
    p.feed(INDEX.read_text(encoding="utf-8"))
    return p


@pytest.fixture(scope="module")
def receipts() -> dict:
    doc = json.loads(RECEIPTS.read_text(encoding="utf-8"))
    return {k: v for k, v in doc.items() if not k.startswith("_")}


def test_each_quote_is_still_in_its_file(receipts):
    missing = []
    for key, r in sorted(receipts.items()):
        path = ROOT / r["file"]
        if not path.is_file():
            missing.append(f"{key}: no file {r['file']}")
        elif _norm(r["quote"]) not in _norm(path.read_text(encoding="utf-8")):
            missing.append(f"{key}: {r['file']} no longer holds: {r['quote'][:90]}")
    assert not missing, "the page quotes lines the repository no longer has:\n  " + "\n  ".join(missing)


def test_bound_text_is_inside_its_quote(page, receipts):
    bad = []
    for key, chunks in page.elems:
        shown = _norm("".join(chunks))
        if key not in receipts:
            bad.append(f"{key}: on the page, not in receipts.json")
        elif shown not in _norm(receipts[key]["quote"]):
            bad.append(f"{key}: the page shows {shown[:80]!r}, which is not in its quote")
    assert not bad, "\n  ".join(bad)


def test_every_receipt_is_used(page, receipts):
    used = {key for key, _ in page.elems}
    assert sorted(set(receipts) - used) == []


def test_no_bare_number_without_a_receipt(page):
    bare = [tok for chunk in page.free for tok in chunk.split()
            if re.search(r"\d", tok) and not re.search(r"[A-Za-z]", tok)]
    assert bare == [], f"numbers on the page with no data-r key: {bare}"


def test_the_release_shown_is_the_package_version(page):
    version = re.search(r'^__version__ = "([^"]+)"', (ROOT / "styxx" / "_version.py").read_text(encoding="utf-8"),
                        re.M).group(1)
    shown = [_norm("".join(chunks)) for key, chunks in page.elems if key == "version"]
    assert shown and all(s == version for s in shown), (shown, version)


def test_links_into_the_repository_name_files_that_exist(page):
    gone = []
    for href in page.hrefs:
        m = REPO_LINK.match(href)
        if m and not (ROOT / m.group("path")).exists():
            gone.append(href)
    assert gone == []


def test_in_page_links_have_targets(page):
    assert [h for h in page.hrefs if h.startswith("#") and h[1:] not in page.ids] == []


def test_the_page_links_the_exhibit_index_the_build_keeps(page):
    """assemble.sh keeps the exhibit branch's own index beside the front page under another name,
    and the front page takes its address. The front page links that name at the address GitHub
    Pages serves it from, so the page the site used to open on is one click away and not only an
    address to type."""
    kept = re.search(r'mv "\$out/index\.html" "\$out/([^"/]+)"', (SITE / "assemble.sh").read_text(encoding="utf-8"))
    assert kept, "assemble.sh no longer renames the exhibit branch's index.html"
    link = "https://fathom-lab.github.io/styxx/" + kept.group(1)
    assert link in page.hrefs, f"the front page has no link to {link}"


@pytest.mark.parametrize("name", ["index.html", "404.html"])
def test_the_page_loads_nothing_from_another_site(name):
    p = _Page()
    p.feed((SITE / name).read_text(encoding="utf-8"))
    outside = [(tag, url) for tag, url in p.loads if re.match(r"(?i)^(?:[a-z][a-z0-9+.-]*:|//)", url)]
    assert outside == []


def test_the_stylesheet_and_script_reach_nothing_else():
    css = (SITE / "style.css").read_text(encoding="utf-8")
    assert "url(" not in css and "@import" not in css
    js = (SITE / "app.js").read_text(encoding="utf-8")
    assert re.findall(r"\bfetch\(([^)]*)\)", js) == ['"receipts.json"']
    for word in ("XMLHttpRequest", "WebSocket", "sendBeacon", "EventSource", "import(", "document.cookie",
                 "localStorage", "innerHTML"):
        assert word not in js, word


def test_the_word_lint_reports_nothing():
    files = [str(SITE / n) for n in ("index.html", "404.html", "README.md", "app.js")]
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "surface_lint.py"), "--files", *files],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert run.returncode == 0, run.stdout + run.stderr


def test_the_site_is_assembled_from_the_one_committed_port(tmp_path):
    """assemble.sh builds what a host serves: the exhibit branch as it is, its index kept as
    exhibit.html, the front page at the root and the port copied from web/gate."""
    assert "web/site/diffgate.js" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert 'src="diffgate.js"' in INDEX.read_text(encoding="utf-8")
    bash = shutil.which("bash")
    if bash is None or sys.platform.startswith("win"):
        pytest.skip("assemble.sh needs bash, find and sed")
    exhibit = tmp_path / "exhibit"
    (exhibit / "ledger").mkdir(parents=True)
    (exhibit / ".git").mkdir()
    (exhibit / "index.html").write_text("the exhibit's own index", encoding="utf-8")
    (exhibit / "ledger" / "ledger.jsonl").write_text("{}\n", encoding="utf-8")
    out = tmp_path / "out"
    run = subprocess.run([bash, str(SITE / "assemble.sh"), str(exhibit), str(out), "/styxx/"],
                         capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    assert (out / "exhibit.html").read_text(encoding="utf-8") == "the exhibit's own index"
    assert (out / "ledger" / "ledger.jsonl").read_text(encoding="utf-8") == "{}\n"
    assert not (out / ".git").exists() and not (out / "README.md").exists()
    assert (out / "index.html").read_bytes() == INDEX.read_bytes()
    assert (out / "diffgate.js").read_bytes() == (ROOT / "web" / "gate" / "diffgate.js").read_bytes()
    assert 'href="/styxx/"' in (out / "404.html").read_text(encoding="utf-8")
    # a file of the front page's name on the exhibit branch stops the build, it is not replaced
    (exhibit / "style.css").write_text("x", encoding="utf-8")
    again = subprocess.run([bash, str(SITE / "assemble.sh"), str(exhibit), str(tmp_path / "out2"), "/"],
                           capture_output=True, text=True, encoding="utf-8")
    assert again.returncode != 0


class _Marks(HTMLParser):
    """Collects every element that carries data-units or data-pips: its key, the phrase in its
    data-of, and how many of the <i> marks inside it are filled (class "on") and how many are not."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found = []          # [attribute, key, phrase, filled, empty]
        self._at = None          # depth of the open counted element, in open non-void tags
        self._depth = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in VOID:
            return
        self._depth += 1
        for attribute in ("data-units", "data-pips"):
            if attribute in a:
                self.found.append([attribute, a[attribute], a.get("data-of", ""), 0, 0])
                self._at = self._depth
                return
        if tag == "i" and self._at is not None:
            self.found[-1][3 if "on" in (a.get("class") or "").split() else 4] += 1

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if self._at is not None and self._depth == self._at:
            self._at = None
        self._depth -= 1


_COUNT_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def test_each_grid_and_each_row_of_gate_marks_counts_what_its_quote_says(receipts):
    marks = _Marks()
    marks.feed(INDEX.read_text(encoding="utf-8"))
    assert marks.found, "the page has no grid and no gate marks"
    bad = []
    for attribute, key, phrase, filled, empty in marks.found:
        if key not in receipts or not phrase or phrase not in _norm(receipts[key]["quote"]):
            bad.append(f"{attribute}={key}: {phrase!r} is not in that receipt's quote")
            continue
        if attribute == "data-units":
            m = re.fullmatch(r"(\d+) of (?:the )?(\d+)", phrase)
            want = tuple(map(int, m.groups())) if m else None
        else:
            words = phrase.lower().split()
            want = (_COUNT_WORDS.get(words[0]), _COUNT_WORDS.get(words[-1])) if " of " in phrase.lower() else None
        if want is None or None in want:
            bad.append(f"{attribute}={key}: cannot read a count from {phrase!r}")
        elif (filled, filled + empty) != want:
            bad.append(f"{attribute}={key}: {phrase!r} drawn as {filled} of {filled + empty}")
    assert not bad, "\n  ".join(bad)


def test_the_workflow_deploys_only_when_started_by_hand():
    text = (ROOT / ".github" / "workflows" / "site.yml").read_text(encoding="utf-8")
    triggers = text[text.index("\non:\n"):text.index("\npermissions:")]
    assert triggers.split() == ["on:", "workflow_dispatch:"]
    assert "web/site/assemble.sh" in text


def test_the_built_example_reads_as_the_port_reads_it(page, tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    texts = {key: "".join(chunks) for key, chunks in page.elems}
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"summary": _norm(texts["demo_summary"]), "diff": texts["demo_diff"].lstrip("\n")}),
                   encoding="utf-8")
    script = ("const {gateDiffText} = require(process.argv[1]);"
              "const j = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8'));"
              "const g = gateDiffText(j.summary, j.diff);"
              "console.log(JSON.stringify({verdict: g.verdict, claims: g.claims.map(c => [c.verdict, c.kind])}));")
    run = subprocess.run([node, "-e", script, str(ROOT / "web" / "gate" / "diffgate.js"), str(job)],
                         capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    mark = {"VERIFIED": "[ok ]", "CONTRADICTED": "[CONTRADICTED]", "UNCHECKABLE": "[ ? ]"}
    shown = [_norm(line) for line in texts["demo_output"].splitlines() if line.strip().startswith("[")]
    assert len(shown) == len(got["claims"])
    for line, (verdict, kind) in zip(shown, got["claims"]):
        assert line.startswith(f"{mark[verdict]} {kind} "), (line, verdict, kind)
    assert f"verdict: {got['verdict']} " in texts["demo_output"]
