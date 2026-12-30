# -*- coding: utf-8 -*-
"""papers/qday-drill/collect_inventory.py, on a small made-up repository and made-up servers.

No test reads the drill's frame, and none opens a connection: the plan reads each source once, on the day the count
starts, so the tests must not do it earlier.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collect_inventory", ROOT / "papers/qday-drill/collect_inventory.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)

PLAN = (ROOT / ci.PLAN).read_text(encoding="utf-8")
T = dt.datetime(2026, 12, 28, 15, 0, 0, tzinfo=dt.timezone.utc)


# ---- the constants are the sealed plan's ----

def test_the_constants_are_the_plans():
    assert ci.sha256((ROOT / ci.PLAN).read_bytes().replace(b"\r\n", b"\n")) == ci.SEAL_SHA256
    assert "| frame | `%s` |" % ci.FRAME in PLAN
    assert "`%s`," % ci.S4_PATTERN in PLAN
    assert "`%s`" % ci.S7_PATTERN in PLAN
    seals = [json.loads(line) for line in (ROOT / "prereg-ci.seals.jsonl").read_text(encoding="utf-8").splitlines()]
    seal = [s for s in seals if s["path"] == ci.PLAN][0]
    assert (seal["commit"], seal["blob_sha256"]) == (ci.SIGNING_COMMIT, ci.SEAL_SHA256)
    assert ci.stamp(ci.DEADLINE) == "2027-01-04T08:12:23Z"
    assert "30-second timeout and at most three\ntries" in PLAN and (ci.TIMEOUT, ci.TRIES) == (30, 3)


def test_the_addresses_are_the_plans(world):
    col = world.collect()
    asked = [i["asked"] for i in col.items.values()]
    frame = col.frame
    for text in ("https://pypi.org/pypi/styxx/json", "https://pypi.org/pypi/styxx/<version>/json",
                 "https://pypi.org/integrity/styxx/<version>/<filename>/provenance",
                 "https://zenodo.org/api/records/<id>", "https://api.datacite.org/dois/<doi>",
                 "https://archive.softwareheritage.org/api/1/origin/https://github.com/fathom-lab/styxx/visits/",
                 "https://web.archive.org/cdx/search/cdx?url=github.com/fathom-lab/styxx*&to="):
        assert text in PLAN
        shape = re.sub(r"<[a-z]+>", "@", text)
        shape = re.escape(shape).replace("@", ".+")
        assert any(re.match(shape, a) for a in asked), text
    for text in ("git rev-list a3ba9e4d", "git ls-tree -r --name-only a3ba9e4d",
                 "git ls-remote --tags https://github.com/fathom-lab/styxx"):
        assert text in PLAN and text.replace("a3ba9e4d", frame) in " \n".join(asked)
    for text in ("git log -1 --format='%H%x09%P%x09%G?%x09%GK%x09%aI%x09%cI%x09%an%x09%cn' <id>",
                 "gh api repos/fathom-lab/styxx/commits/<id> --jq .commit.verification",
                 "gh api 'repos/fathom-lab/styxx/pulls?state=closed&per_page=100' --paginate",
                 "gh api repos/fathom-lab/styxx/releases --paginate"):
        assert text in PLAN and text.replace("'", "") in asked, text


# ---- a made-up world ----

class World:
    def __init__(self, tmp):
        self.repo, self.out = tmp / "repo", tmp / "inventory"
        self.repo.mkdir()
        files = {
            "README.md": "doi [x](https://doi.org/10.5281/zenodo.111). and 10.1234/abc(1).\n",
            "CITATION.cff": "doi: 10.5281/zenodo.222\n",
            "zenodo/a.json": '{"doi": "10.5281/zenodo.111"}\n',
            "papers/other.md": "10.9999/not-a-source\n",
            "papers/x/PREREG_x.md": "seed: Bitcoin block 978,902, hash %s\nsee 10.5281/zenodo.222.\n" % (
                "0" * 19 + "1" * 45),
            "papers/x/a.md.ots": "\0binary",
            "web/pq/verify.js": "no anchor here\n",
            "web/PQ/upper.js": "not S7: the plan's S7 expression minds case\n",
            "styxx/slhdsa.py": "x = 1\n",
        }
        for p, text in files.items():
            (self.repo / p).parent.mkdir(parents=True, exist_ok=True)
            if p == "web/PQ/upper.js" and (self.repo / "web" / "PQ").exists():
                continue  # a file system that ignores case
            (self.repo / p).write_bytes(text.encode("utf-8"))
        self.git("init", "-q")
        self.git("add", "-A")
        for n in range(3):
            self.git("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit",
                     "-q", "--allow-empty", "-m", str(n))
        self.head = self.git("rev-parse", "HEAD").strip()
        self.commands, self.urls, self.slept = [], [], []
        self.answers, self.down, self.remaining, self.free = {}, set(), 5000, 10 ** 12

    def git(self, *a):
        return subprocess.run(["git"] + list(a), cwd=str(self.repo), check=True, stdout=subprocess.PIPE).stdout.decode()

    def runner(self, args, cwd=None, timeout=30):
        self.commands.append(args)
        if args[0] == "gh":
            if "gh" in self.down:
                return 1, b"", b"error connecting"
            if args[2] == "rate_limit":
                return 0, json.dumps({"resources": {"core": {"remaining": self.remaining,
                                                             "reset": int(T.timestamp()) + 600}}}).encode(), b""
            if "/commits/" in args[2]:
                return 0, b'{"verified":false,"reason":"unsigned"}\n', b""
            if "/pulls/" in args[2]:
                return 0, b'{"number":2,"merged_by":"m"}\n', b""
            if "/pulls?" in args[2]:
                return 0, ('[{"number":1,"merge_commit_sha":null}][{"number":2,"merge_commit_sha":"%s"}]'
                           % self.head).encode(), b""
            return 0, b"[]", b""
        if "ls-remote" in args:
            return 0, b"abc\trefs/tags/v1\n", b""
        return ci.run(args, cwd=cwd, timeout=timeout)

    def fetcher(self, url, timeout=30):
        self.urls.append(url)
        host = url.split("/")[2]
        if host in self.down or "all" in self.down:
            return None, b"", "", "no route"
        if url in self.answers:
            return self.answers[url]
        if url.endswith("/pypi/styxx/json"):
            return 200, b'{"releases": {"1.0": [], "2.0": []}}', "", ""
        if "/pypi/styxx/" in url:
            v = url.split("/")[5]
            return 200, json.dumps({"urls": [{"filename": "styxx-%s.tar.gz" % v}]}).encode(), "", ""
        if "/integrity/styxx/1.0/" in url:
            return 404, b"none", "", "HTTP 404"
        if url.endswith("fathom-lab/styxx/visits/"):
            return 200, b"[1]", '<https://archive.softwareheritage.org/next>; rel="next"', ""
        if "project/styxx" in url:
            return 404, b"{}", "", "HTTP 404"
        return 200, b"{}", "", ""

    def collector(self):
        return ci.Collector(self.repo, self.out, frame=self.head, runner=self.runner, fetcher=self.fetcher,
                            sleep=self.slept.append, clock=lambda: T, say=lambda *_: None, workers=2,
                            free=lambda p: self.free)

    def collect(self):
        self.out.mkdir(exist_ok=True)
        col = self.collector()
        col.collect("2026-12-28")
        return col


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def test_a_full_run_saves_every_source_and_its_digest(world):
    col = world.collect()
    assert {i["source"] for i in col.items.values()} == set(ci.SOURCES)
    assert col.errors() == []
    for name, item in col.items.items():
        assert ci.sha256((world.out / name).read_bytes()) == item["sha256"], name
    lines = [json.loads(x) for x in (world.out / "S1_git.jsonl").read_text().splitlines()]
    assert [r["id"] for r in lines] == (world.out / "S1_commits.txt").read_text().split() and len(lines) == 3
    assert all(r["out"].split("\t")[0] == r["id"] and r["out"].split("\t")[2] == "N" for r in lines)
    assert not list(world.out.rglob("*.part"))


def test_the_record_lists_follow_the_two_expressions(world):
    world.collect()
    assert (world.out / "S4_records.txt").read_text().split() == ["papers/x/PREREG_x.md", "papers/x/a.md.ots"]
    assert (world.out / "S7_records.txt").read_text().split() == ["styxx/slhdsa.py", "web/pq/verify.js"]


def test_each_kept_pull_request_is_read_for_its_merging_account(world):
    world.collect()
    assert [c[2] for c in world.commands if c[0] == "gh" and "/pulls/" in c[2]] == ["repos/fathom-lab/styxx/pulls/2"]
    row, = [json.loads(x) for x in (world.out / "S2_merged.jsonl").read_text().splitlines()]
    assert row["id"] == "2" and json.loads(row["out"])["merged_by"] == "m"


def test_no_kept_pull_request_is_an_empty_file(world):
    world.collect()
    col = world.collector()
    col.one_each("S2", "none.jsonl", [], lambda n: ["gh", "api", n], 100, True)
    assert (world.out / "none.jsonl").read_bytes() == b"" and col.items["none.jsonl"]["ok"]


def test_dois_come_from_the_named_places_alone(world):
    world.collect()
    assert json.loads((world.out / "S6_dois.json").read_text()) == {
        "10.1234/abc(1)": ["README.md"], "10.5281/zenodo.111": ["README.md", "zenodo/a.json"],
        "10.5281/zenodo.222": ["CITATION.cff"]}
    assert "https://zenodo.org/api/records/222" in world.urls and not any("abc" in u and "zenodo.org" in u
                                                                          for u in world.urls)


def test_anchors_are_listed_with_their_lines(world):
    world.collect()
    got = [json.loads(x) for x in (world.out / "S8_anchors.jsonl").read_text().splitlines()]
    assert {(a["kind"], a["line"]) for a in got if a["path"].endswith("PREREG_x.md")} == {
        ("bitcoin_height", 1), ("bitcoin_hash", 1), ("doi", 2)}
    assert [a["kind"] for a in got if a["path"].endswith(".ots")] == ["file"]


def test_captures_stop_the_day_before_d(world):
    world.collect()
    assert any(u.endswith("&to=20261227") for u in world.urls)


def test_the_archives_next_page_is_read(world):
    world.collect()
    assert "https://archive.softwareheritage.org/next" in world.urls


def test_a_second_run_asks_nothing_again(world):
    world.collect()
    world.urls.clear()
    world.commands.clear()
    world.collect()
    assert world.urls == [] and world.commands == []


def test_a_run_cut_off_between_commits_goes_on(world):
    world.out.mkdir()
    ids = world.git("rev-list", world.head).split()
    (world.out / "S1_github.jsonl.part").write_text(
        json.dumps({"id": ids[0], "exit": 0, "tries": 1, "out": "kept", "sha256": "x", "stderr": ""}) + '\n{"id": "bro')
    world.collect()
    asked = [c[2] for c in world.commands if c[0] == "gh" and "/commits/" in c[2]]
    assert sorted(asked) == sorted("repos/fathom-lab/styxx/commits/" + i for i in ids[1:])
    assert json.loads((world.out / "S1_github.jsonl").read_text().splitlines()[0])["out"] == "kept"


def test_a_source_that_is_down_is_tried_three_times_and_listed(world):
    world.down = {"web.archive.org"}
    col = world.collect()
    assert [e["name"] for e in col.errors()] == ["S8/archive_captures.txt"]
    assert col.errors()[0]["tries"] == 3 and col.errors()[0]["error"] == "no route"
    done = ci.finish(col, {"d": "2026-12-28", "started_at": "x", "on_time": True}, clock=lambda: T)
    assert [e["name"] for e in done["errors"]] == ["S8/archive_captures.txt"]
    assert set(done["files"]) == set(col.items)


def test_a_refusal_is_not_asked_again_and_a_busy_server_is(world):
    url = "https://zenodo.org/api/records/111"
    world.answers[url] = (410, b"gone", "", "HTTP 410")
    col = world.collect()
    assert world.urls.count(url) == 1 and [e["name"] for e in col.errors()] == ["S6/zenodo_111.json"]
    facts, _, _ = col.address("https://zenodo.org/api/records/111")
    world.answers[url] = (503, b"", "", "HTTP 503")
    assert facts["tries"] == 1 and col.address(url)[0]["tries"] == 3


def test_losing_the_connection_stops_without_recording_a_failure(world):
    world.down = {"all", "gh"}
    with pytest.raises(ci.Offline):
        world.collect()
    assert all(i["ok"] for i in world.collector().items.values())
    world.down = set()
    assert world.collect().errors() == []


def test_a_disk_that_fills_stops_the_run_and_the_next_one_goes_on(world):
    fetcher = world.fetcher

    def filling(url, timeout=30):
        if "zenodo.org" in url:
            world.free = ci.FLOOR - 1
        return fetcher(url, timeout)

    world.fetcher = filling
    with pytest.raises(ci.NoRoom):
        world.collect()
    kept = set(world.collector().items)
    assert "S5_pypi.json" in kept and "S6/zenodo_111.json" in kept and "S6/zenodo_222.json" not in kept
    world.fetcher, world.free = fetcher, 10 ** 12
    world.urls.clear()
    assert world.collect().errors() == [] and not {"https://pypi.org/pypi/styxx/json",
                                                   "https://zenodo.org/api/records/111"} & set(world.urls)


def test_a_broken_journal_line_is_read_again(world):
    world.collect()
    j = world.out / "journal.jsonl"
    lines = j.read_text(encoding="utf-8").splitlines(True)
    j.write_text("".join(lines[:-1]) + lines[-1][:20], encoding="utf-8")
    col = world.collect()
    assert len(col.items) == len(lines) and [json.loads(x) for x in j.read_text(encoding="utf-8").splitlines()]


def test_it_waits_out_githubs_hourly_limit(world):
    world.remaining = 10
    world.collect()
    assert 605 in world.slept


# ---- starting ----

def test_d_is_read_once_and_kept(tmp_path):
    a = ci.begin(tmp_path / "inv", "start it", clock=lambda: T)
    b = ci.begin(tmp_path / "inv", "again", clock=lambda: T + dt.timedelta(days=9))
    assert a == b and (a["d"], a["go"], a["on_time"]) == ("2026-12-28", "start it", True)


@pytest.mark.parametrize("late, on_time", [(0, True), (1, False)])
def test_the_limit_is_thirty_days_from_the_freeze(tmp_path, late, on_time):
    assert ci.begin(tmp_path, "go", clock=lambda: ci.DEADLINE + dt.timedelta(seconds=late))["on_time"] is on_time


def test_start_needs_the_operators_words(capsys, monkeypatch):
    monkeypatch.setattr(ci, "ready", lambda *_: pytest.fail("nothing is read before the words are given"))
    assert ci.main(["start"]) == 2 and ci.main(["start", "--go", "  "]) == 2
    assert "Not started" in capsys.readouterr().out


def test_check_reads_nothing_the_plan_names(world):
    ci.ready(world.repo, runner=world.runner, fetcher=world.fetcher)
    assert not any("styxx" in u or "fathom" in u for u in world.urls)
    assert not any("commits/" in " ".join(c) or "pulls" in " ".join(c) or "rev-list" in c or "ls-tree" in c
                   for c in world.commands)


def test_check_stops_on_a_short_history_or_a_closed_host(world):
    world.down = {"zenodo.org"}
    lines = dict((line, ok) for ok, line in ci.ready(world.repo, runner=world.runner, fetcher=world.fetcher))
    assert lines["Zenodo does not answer: no route"] is False
    assert any("sealed plan is not here" in s and not ok for s, ok in lines.items())


def test_paged_output_reads_either_way():
    assert ci.rows(b'[{"a":1}]\n[{"a":2}]') == [{"a": 1}, {"a": 2}] == ci.rows(b'[{"a":1},{"a":2}]')
