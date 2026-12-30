# -*- coding: utf-8 -*-
"""The Q-day drill's first step: collect the inventory (Part II P1 of PREREG_qday_drill_2026_12_05.md).

The drill's count starts on the UTC day this runs, D (section 2.5). It reads each source S1 to S8 of section 3 with the
command or address the plan gives, saves what came back under ``papers/qday-drill/inventory/`` with its sha256, and
lists every read that failed. It lists no claim and gives no record a level: P2 to P6 are not in this file.

    python papers/qday-drill/collect_inventory.py check
        Is this machine ready? Reads no address and no command of section 3; tries each outside host with an address
        that is not about styxx. Writes nothing.

    python papers/qday-drill/collect_inventory.py start --go "THE OPERATOR'S WORDS"
        The count starts. Runs once. If it is cut off, the same command goes on where it stopped and D stays.

It never commits, pushes, or writes to an outside service: it ends by printing what to commit. Standard library only;
needs ``git`` with the full history of the frame commit, and ``gh`` signed in.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import errno
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

FRAME = "a3ba9e4d4b3ce41b60647b01658a2a5b3c51f88b"
PLAN = "papers/qday-drill/PREREG_qday_drill_2026_12_05.md"
SIGNING_COMMIT = "7f87bd2bf93c7e753759463135beac14421c6888"
SEAL_SHA256 = "d22e505579c11e81c452435bb2bd6696ea7039df6e08d24cf9170e44d05510f3"
# The signed blob became public when pull request 289 opened, 2026-12-05T08:12:23Z (its created_at). Section 14: the
# count starts within 30 days of that; later, the RESULT says so.
FREEZE = dt.datetime(2026, 12, 5, 8, 12, 23, tzinfo=dt.timezone.utc)
DEADLINE = FREEZE + dt.timedelta(days=30)

REPO = "fathom-lab/styxx"
S4_PATTERN = (r"(receipt|certificate\.json|seal|ledger|chain|capsule|attest|provenance|\.ots$|\.tsr$|\.sig$|\.asc$|"
              r"sigstore|bundle\.json|(^|/)(PREREG|AMENDMENT|RESULT|FORECAST|CORRECTION)_)")
S7_PATTERN = r"(^|/)pq/|slhdsa"
DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>`\\{}|^\[\]]+")

TIMEOUT = 30
TRIES = 3
NEEDED = 500 * 2 ** 20  # to start; by the sizes of what it reads, the whole inventory should stay under 100 MB
FLOOR = 300 * 2 ** 20  # to go on
SOURCES = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")
HOSTS = {  # one address per outside host, none of them about styxx, for ``check`` alone
    "PyPI": "https://pypi.org/pypi/sampleproject/json",
    "Zenodo": "https://zenodo.org/api/records/1234",
    "DataCite": "https://api.datacite.org/dois/10.5281/zenodo.1234",
    "Software Heritage": "https://archive.softwareheritage.org/api/1/origin/https://github.com/python/cpython/visits/",
    "Internet Archive": "https://web.archive.org/cdx/search/cdx?url=example.com&limit=2",
}
# What an S4 or S7 record can name that sits outside the lab (S8), as far as a pattern finds it. An anchor in other
# words is listed by hand in P2; this list is where that reading starts, not where it ends.
ANCHORS = (
    ("ots", re.compile(r"\.ots\b|opentimestamps", re.I)),
    ("rfc3161", re.compile(r"\.tsr\b|rfc ?3161", re.I)),
    ("rekor", re.compile(r"\brekor\b|\blogIndex\b|sigstore", re.I)),
    ("bitcoin_hash", re.compile(r"\b0{8}[0-9a-f]{56}\b")),
    ("bitcoin_height", re.compile(r"\b(?:block|height)\W{1,12}(\d{6}|\d{3},\d{3})\b", re.I)),
    ("doi", DOI),
)


def now():
    return dt.datetime.now(dt.timezone.utc)


def stamp(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def run(args, cwd=None, timeout=TIMEOUT):
    """One command, no shell: ``(exit code, stdout, stderr)``; a timeout or an absent program is exit None."""
    try:
        p = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return None, b"", b"timed out after %d s" % timeout
    except OSError as e:
        return None, b"", str(e).encode("utf-8", "replace")


def fetch(url, timeout=TIMEOUT):
    """One GET: ``(status, body, link header, error)``; status None when no answer came."""
    req = urllib.request.Request(url, headers={"User-Agent": "qday-drill-inventory/1", "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), r.headers.get("Link") or "", ""
    except urllib.error.HTTPError as e:
        try:
            body = e.read()
        except OSError:
            body = b""
        return e.code, body, "", "HTTP %d" % e.code
    except (urllib.error.URLError, OSError, ValueError) as e:
        return None, b"", "", str(getattr(e, "reason", e))


def json_values(data):
    """Every JSON value in ``data``: ``gh api --paginate`` prints one array, or one per page end to end."""
    text, dec, i, out = data.decode("utf-8"), json.JSONDecoder(), 0, []
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            return out
        v, i = dec.raw_decode(text, i)
        out.append(v)


def rows(data):
    return [r for v in json_values(data) for r in (v if isinstance(v, list) else [v])]


def trim_doi(s):
    """A DOI without the punctuation of the sentence, link or badge around it."""
    s = re.sub(r"\.(svg|png|pdf)$", "", s, flags=re.I)
    while s and (s[-1] in ".,;:*_!?&#" or (s[-1] == ")" and s.count("(") < s.count(")"))):
        s = s[:-1]
    return s


class Offline(Exception):
    """This machine lost its own connection, so an unanswered read says nothing about its source."""

    said = "this machine is offline"


class NoRoom(Exception):
    """The disk is nearly full. Other work on this machine may be filling it, so stop before it is."""

    said = "under %d MB of disk is free" % (FLOOR // 2 ** 20)


class Collector:
    def __init__(self, repo, out, frame=FRAME, runner=run, fetcher=fetch, sleep=time.sleep, clock=now, say=print,
                 workers=4, free=lambda p: shutil.disk_usage(p).free):
        self.repo, self.out, self.frame = Path(repo), Path(out), frame
        self.runner, self.fetcher, self.sleep, self.clock, self.say = runner, fetcher, sleep, clock, say
        self.workers, self.free = workers, free
        self.journal = self.out / "journal.jsonl"
        self.items = {}
        if self.journal.exists():
            for line in self.journal.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except ValueError:  # the line a cut-off or a full disk broke: its file is read again
                    continue
                self.items[item["name"]] = item
            self.journal.write_bytes("".join(self.line(i) for i in self.items.values()).encode("utf-8"))

    # ---- reading ----

    def command(self, args):
        """At most three tries; the last answer, with how many it took."""
        for n in range(1, TRIES + 1):
            code, out, err = self.runner(args, cwd=str(self.repo))
            if code == 0:
                break
            if n < TRIES:
                self.sleep(60 if b"rate limit" in err.lower() else 2 * n)
        if code != 0 and (args[0] == "gh" or "ls-remote" in args):
            self.still_online()
        return {"exit": code, "tries": n, "stderr": err.decode("utf-8", "replace")[-400:] if code != 0 else ""}, out

    def address(self, url):
        """At most three tries. A 4xx other than 408 and 429 is the server's answer and is not asked again."""
        for n in range(1, TRIES + 1):
            status, body, link, err = self.fetcher(url)
            if status is not None and status < 500 and status not in (408, 429):
                break
            if n < TRIES:
                self.sleep(60 if status == 429 else 5 * n)
        if status is None:
            self.still_online()
        return {"status": status, "tries": n, "error": err}, body, link

    def still_online(self):
        """A read with no answer is a failure of its source only while other hosts answer; else stop and save nothing."""
        if all(self.fetcher(HOSTS[who])[0] is None for who in ("PyPI", "Zenodo", "DataCite")):
            raise Offline()

    # ---- saving ----

    @staticmethod
    def line(item):
        return json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n"

    def room(self):
        if self.free(str(self.out)) < FLOOR:
            raise NoRoom()

    def path(self, name):
        return self.out / name

    def save(self, source, name, asked, data, ok, **facts):
        """The output, then its journal line: a file with no line is a read that was cut off, and is read again."""
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        item = {"name": name, "source": source, "asked": asked, "ok": bool(ok), "sha256": sha256(data),
                "bytes": len(data), "read_at": stamp(self.clock())}
        item.update(facts)
        with open(self.journal, "a", encoding="utf-8", newline="\n") as f:
            f.write(self.line(item))
        self.items[name] = item
        return item

    def save_command(self, source, name, args):
        if name not in self.items:
            self.room()
            facts, out = self.command(args)
            self.save(source, name, " ".join(args), out, facts["exit"] == 0, **facts)
        return self.path(name).read_bytes()

    def save_address(self, source, name, url, absent_ok=False):
        """``absent_ok``: a 404 says the server holds no such thing, which the plan allows for."""
        if name not in self.items:
            self.room()
            facts, body, link = self.address(url)
            ok = facts["status"] == 200 or (absent_ok and facts["status"] == 404)
            self.save(source, name, url, body, ok, link=link, **facts)
        return self.path(name).read_bytes(), self.items[name]

    # ---- the sources ----

    def tree(self):
        out = self.save_command("S4", "S4_tree.txt", ["git", "ls-tree", "-r", "--name-only", self.frame])
        return out.decode("utf-8").splitlines()

    def blob(self, path):
        code, out, _ = self.runner(["git", "show", "%s:%s" % (self.frame, path)], cwd=str(self.repo))
        return out if code == 0 else None

    def wait_for_github(self, need):
        """GitHub allows an hourly number of reads; wait for the next hour rather than turn reads into failures."""
        code, out, _ = self.runner(["gh", "api", "rate_limit"], cwd=str(self.repo))
        if code != 0:
            return
        core = json.loads(out)["resources"]["core"]
        if core["remaining"] < need:
            wait = max(0, core["reset"] - int(self.clock().timestamp())) + 5
            self.say("  GitHub's hourly limit is close; waiting %d min" % (wait // 60 + 1))
            self.sleep(wait)

    def one_each(self, source, name, ids, args_for, batch, github):
        """One command per id, one line per answer. The part file lets a cut-off run go on."""
        if name in self.items:
            return
        part, done = self.path(name + ".part"), {}
        if part.exists():
            for line in part.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:  # the line the cut-off broke
                    continue
                done[r["id"]] = r
            part.write_bytes("".join(json.dumps(r, sort_keys=True) + "\n" for r in done.values()).encode("utf-8"))
        todo = [i for i in ids if i not in done]

        def one(i):
            facts, out = self.command(args_for(i))
            return dict(facts, id=i, sha256=sha256(out), out=out.decode("utf-8", "replace"))

        with concurrent.futures.ThreadPoolExecutor(self.workers) as pool:
            for at in range(0, len(todo), batch):
                self.room()
                if github:
                    self.wait_for_github(batch * TRIES)
                got = list(pool.map(one, todo[at:at + batch]))
                with open(part, "ab") as f:
                    f.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in got).encode("utf-8"))
                done.update((r["id"], r) for r in got)
                self.say("  %s: %d of %d" % (name, len(done), len(ids)))
        data = "".join(json.dumps(done[i], sort_keys=True) + "\n" for i in ids).encode("utf-8")
        failed = [i for i in ids if done[i]["exit"] != 0]
        self.save(source, name, " ".join(args_for("<id>")), data, not failed, rows=len(ids), failed=failed)
        if part.exists():
            part.unlink()

    def commits(self):
        return self.path("S1_commits.txt").read_text(encoding="utf-8").split()

    def s1(self):
        self.save_command("S1", "S1_commits.txt", ["git", "rev-list", self.frame])
        ids = self.commits()
        self.one_each("S1", "S1_git.jsonl", ids, lambda i: [
            "git", "log", "-1", "--format=%H%x09%P%x09%G?%x09%GK%x09%aI%x09%cI%x09%an%x09%cn", i], 200, False)
        self.one_each("S1", "S1_github.jsonl", ids, lambda i: [
            "gh", "api", "repos/%s/commits/%s" % (REPO, i), "--jq", ".commit.verification"], 100, True)

    def paged(self, source, name, address):
        data = self.save_command(source, name, ["gh", "api", address, "--paginate"])
        return rows(data) if self.items[name]["ok"] else []

    def s2(self):
        """The list names no merging account, which S2 asks for, so each pull request it keeps is read once more."""
        found = self.paged("S2", "S2_pulls.json", "repos/%s/pulls?state=closed&per_page=100" % REPO)
        frame = set(self.commits())
        kept = [str(p["number"]) for p in found if p.get("merge_commit_sha") in frame]
        self.one_each("S2", "S2_merged.jsonl", kept, lambda n: [
            "gh", "api", "repos/%s/pulls/%s" % (REPO, n), "--jq",
            "{number, created_at, merged_at, merge_commit_sha, opened_by: .user.login, merged_by: .merged_by.login}"],
            100, True)

    def s3(self):
        self.save_command("S3", "S3_tags.txt", ["git", "ls-remote", "--tags", "https://github.com/%s" % REPO])
        self.paged("S3", "S3_releases.json", "repos/%s/releases" % REPO)

    def matching(self, source, name, pattern):
        """The plan's ``grep -iE`` as a Python pattern: the plan's machine may have no grep. Same expression."""
        if name not in self.items:
            hit = re.compile(pattern, re.I if source == "S4" else 0)
            found = [p for p in self.tree() if hit.search(p)]
            self.save(source, name, "git ls-tree -r --name-only %s | %s" % (self.frame, pattern),
                      "".join(p + "\n" for p in found).encode("utf-8"), self.items["S4_tree.txt"]["ok"])
        return self.path(name).read_text(encoding="utf-8").splitlines()

    def s4(self):
        self.matching("S4", "S4_records.txt", S4_PATTERN)

    def s7(self):
        self.matching("S7", "S7_records.txt", S7_PATTERN)

    def s5(self):
        body, item = self.save_address("S5", "S5_pypi.json", "https://pypi.org/pypi/styxx/json")
        for v in sorted(json.loads(body)["releases"]) if item["ok"] else []:
            body, item = self.save_address("S5", "S5/%s.json" % v, "https://pypi.org/pypi/styxx/%s/json" % v)
            for f in json.loads(body)["urls"] if item["ok"] else []:
                fn = f["filename"]
                self.save_address("S5", "S5/provenance/%s.json" % fn,
                                  "https://pypi.org/integrity/styxx/%s/%s/provenance" % (v, fn), absent_ok=True)

    def s6(self):
        if "S6_dois.json" not in self.items:
            found, unread = {}, []
            for p in self.tree():
                if p in ("CITATION.cff", "README.md") or p.startswith("zenodo/"):
                    data = self.blob(p)
                    if data is None:
                        unread.append(p)
                        continue
                    for m in DOI.finditer(data.decode("utf-8", "replace")):
                        found.setdefault(trim_doi(m.group(0)).lower(), set()).add(p)
            self.save("S6", "S6_dois.json", "every DOI string in CITATION.cff, README.md and zenodo/** at the frame",
                      (json.dumps({d: sorted(ps) for d, ps in sorted(found.items())}, indent=1) + "\n").encode("utf-8"),
                      not unread, unread=unread)
        for doi in json.loads(self.path("S6_dois.json").read_text(encoding="utf-8")):
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", doi)
            z = re.fullmatch(r"10\.5281/zenodo\.(\d+)", doi)
            if z:
                self.save_address("S6", "S6/zenodo_%s.json" % z.group(1),
                                  "https://zenodo.org/api/records/%s" % z.group(1))
            self.save_address("S6", "S6/datacite_%s.json" % safe, "https://api.datacite.org/dois/%s" % urllib.parse.quote(doi, safe="/"))

    def visits(self, name, origin, absent_ok):
        """The archive lists visits a page at a time and names the next page in its Link header."""
        url, n = "https://archive.softwareheritage.org/api/1/origin/%s/visits/" % origin, 1
        while url and n <= 200:
            _, item = self.save_address("S8", "S8/%s_visits_%d.json" % (name, n), url, absent_ok=absent_ok and n == 1)
            more = re.search(r'<([^>]+)>;\s*rel="?next', item.get("link", "")) if item["ok"] else None
            url, n = (more.group(1) if more else None), n + 1

    def s8(self, day):
        self.visits("github", "https://github.com/%s" % REPO, False)
        self.visits("pypi", "https://pypi.org/project/styxx/", True)
        before = (dt.date.fromisoformat(day) - dt.timedelta(days=1)).strftime("%Y%m%d")
        self.save_address("S8", "S8/archive_captures.txt",
                          "https://web.archive.org/cdx/search/cdx?url=github.com/%s*&to=%s" % (REPO, before))
        if "S8_anchors.jsonl" in self.items:
            return
        out, unread = [], []
        records = sorted(set(self.path("S4_records.txt").read_text(encoding="utf-8").splitlines())
                         | set(self.path("S7_records.txt").read_text(encoding="utf-8").splitlines()))
        for p in records:
            if re.search(r"\.(ots|tsr|sig|asc)$", p, re.I):
                out.append({"path": p, "line": 0, "kind": "file", "text": p})
            data = self.blob(p)
            if data is None:
                unread.append(p)
                continue
            if b"\0" in data[:8192]:
                continue
            for n, line in enumerate(data.decode("utf-8", "replace").split("\n"), 1):
                for kind, pat in ANCHORS:
                    for text in sorted({m.group(0) for m in pat.finditer(line)}):
                        out.append({"path": p, "line": n, "kind": kind,
                                    "text": trim_doi(text) if kind == "doi" else text})
        self.save("S8", "S8_anchors.jsonl", "the patterns ANCHORS over every S4 and S7 record at the frame",
                  "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in out).encode("utf-8"),
                  not unread, unread=unread)

    # ---- the whole ----

    def collect(self, day):
        for source in ("S4", "S7", "S1", "S2", "S3", "S5", "S6", "S8"):
            self.say("%s ..." % source)
            step = getattr(self, source.lower())
            step(day) if source == "S8" else step()

    def errors(self):
        return [i for i in self.items.values() if not i["ok"]]

    def notes(self):
        """What a reader of the RESULT should know about how this ran (its item 1), computed from what was saved."""
        out = ["The Python pattern of S4 and S7 stands in for grep -iE; the expression is the plan's.",
               "S2_merged.jsonl is one read more per kept pull request than the plan's S2 command: GitHub's list of pull "
               "requests names no merging account, and S2 asks for it.",
               "S8's anchors are what fixed patterns find; P2 lists the rest by reading."]
        for name in ("S2_pulls.json", "S3_releases.json"):
            item = self.items.get(name)
            if item and item["ok"]:
                n, page = len(rows(self.path(name).read_bytes())), 100 if name.startswith("S2") else 30
                if n and n % page == 0:
                    out.append("%s holds exactly %d rows, a whole number of pages: check that the listing did not "
                               "stop early." % (name, n))
        return out


def git(repo, *args):
    return run(["git"] + list(args), cwd=str(repo))


def ready(repo, runner=run, fetcher=fetch, need_hosts=True):
    """``[(ok, sentence)]``: whether the count can start here. Reads nothing section 3 names."""
    repo, out = str(repo), []

    def add(ok, yes, no):
        out.append((bool(ok), yes if ok else no))

    code, data, _ = runner(["git", "show", "%s:%s" % (SIGNING_COMMIT, PLAN)], cwd=repo)
    add(code == 0 and sha256(data) == SEAL_SHA256, "the sealed plan is here and its bytes match the seal",
        "the sealed plan is not here or its bytes differ: fetch the full history of main")
    code, data, _ = runner(["git", "rev-parse", "--is-shallow-repository"], cwd=repo)
    code2, _, _ = runner(["git", "cat-file", "-e", FRAME + "^{tree}"], cwd=repo)
    add(code == 0 and data.strip() == b"false" and code2 == 0, "the full history of the frame is here",
        "the history is cut short: run git fetch --unshallow origin main")
    code, data, _ = runner(["gh", "api", "rate_limit"], cwd=repo)
    add(code == 0, "GitHub answers", "GitHub does not answer: gh is absent or not signed in")
    free = shutil.disk_usage(repo).free
    add(free > NEEDED, "there is disk room (%.1f GB free)" % (free / 2 ** 30), "under 500 MB of disk is free")
    if need_hosts:
        for who, url in HOSTS.items():
            status, _, _, err = fetcher(url)
            add(status is not None and status < 500, "%s answers" % who, "%s does not answer: %s" % (who, err))
    return out


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def begin(out, go, clock=now, env=None):
    """D, read from the clock once and kept. A second start never moves it."""
    start = out / "START.json"
    if start.exists():
        return json.loads(start.read_text(encoding="utf-8"))
    t = clock()
    out.mkdir(parents=True, exist_ok=True)
    value = {"d": t.strftime("%Y-%m-%d"), "started_at": stamp(t), "go": go, "plan": PLAN, "seal_sha256": SEAL_SHA256,
             "frame": FRAME, "freeze": stamp(FREEZE), "deadline": stamp(DEADLINE), "on_time": t <= DEADLINE,
             "tool_sha256": sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")), "machine": env or {}}
    write_json(start, value)
    return value


def finish(col, start, clock=now):
    failed = col.errors()
    value = {"d": start["d"], "started_at": start["started_at"], "finished_at": stamp(clock()),
             "on_time": start["on_time"], "sources": {s: sum(i["source"] == s for i in col.items.values())
                                                      for s in SOURCES},
             "files": {n: i["sha256"] for n, i in sorted(col.items.items())},
             "errors": sorted(({k: v for k, v in i.items() if k not in ("sha256", "bytes")} for i in failed),
                              key=lambda i: i["name"]),
             "notes": col.notes()}
    write_json(col.out / "MANIFEST.json", value)
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description="The Q-day drill's first step: collect the inventory.")
    ap.add_argument("what", choices=("check", "start"))
    ap.add_argument("--go", default="", help="the operator's own words that start the count, quoted")
    a = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    out = repo / "papers" / "qday-drill" / "inventory"
    if (out / "MANIFEST.json").exists():
        print("The inventory is already collected: %s. The plan reads each source once." % (out / "MANIFEST.json"))
        return 2
    if a.what == "start" and not a.go.strip():
        print("Not started. The count is one run and public, so it waits for the operator's words: --go \"...\"")
        return 2
    checks = ready(repo)
    for ok, line in checks:
        print(("ok    " if ok else "STOP  ") + line)
    if not all(ok for ok, _ in checks):
        print("Not ready. Nothing was started and nothing was written.")
        return 2
    t = now()
    print("Now %s. The plan's limit is %s, %s." % (stamp(t), stamp(DEADLINE), "%.1f days from now" % (
        (DEADLINE - t).total_seconds() / 86400) if t <= DEADLINE else "passed: the RESULT says the count started late"))
    if a.what == "check":
        print("Ready. Nothing was started and nothing was written.")
        return 0
    env = {"python": sys.version.split()[0], "platform": sys.platform}
    for name in ("git", "gh", "gpg"):
        code, data, _ = run([name, "--version"])
        env[name] = data.decode("utf-8", "replace").splitlines()[0] if code == 0 and data else "absent"
    start = begin(out, a.go.strip(), env=env)
    print("D is %s (UTC)." % start["d"])
    col = Collector(repo, out)
    try:
        col.collect(start["d"])
    except (Offline, NoRoom) as e:
        print("Stopped: %s. What was read is kept, and the same command goes on from here." % e.said)
        return 3
    except OSError as e:
        if e.errno != errno.ENOSPC:
            raise
        print("Stopped: the disk is full. What was read is kept, and the same command goes on from here.")
        return 3
    done = finish(col, start)
    print("Collected: %d files, %d reads that failed (listed in MANIFEST.json)." % (len(done["files"]),
                                                                                   len(done["errors"])))
    print("Commit papers/qday-drill/inventory/ as it is. Nothing was classified, committed or pushed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
