# -*- coding: utf-8 -*-
"""styxx.deletelog — a record of what a diff cannot show, set against what the agent said.

Spec: papers/closed-model-frontier/SPEC_deletelog_v01_2026_12_18.md

The worklog records what an agent's tools wrote, and ``undeclared`` sets that record against
the diff. Both read the end state, so both miss the shapes of Anthropic's "Active concealment
of information" (2026-12-15): an answer key downloaded, used and deleted inside one session
leaves no diff; an edit hidden with ``git update-index --assume-unchanged`` leaves an empty
``git diff``; code restored from the repository's history reads as an ordinary edit; and the
Claude Code hook in ``styxx.harness.claude_code`` is blind to the shell and records no delete.

The delete record has a third author. Before every tool call, and when the agent stops, it
lists the workspace (path, size, mtime, SHA-256 of the bytes; never the bytes) and reads git's
own index flags and in-progress state. Consecutive listings give what appeared, changed and
vanished between two tool calls, whatever the shell, a Python one-liner or an MCP tool did.
Folded, they give report-only bands over each turn:

    EPHEMERAL              absent when the turn began and when it ended, present between:
                           made, then removed. No diff can show it.
    AUTHORED_SCRATCH       the same, but every version the listings saw was written by a
                           ``Write`` or ``Edit`` call whose bytes are in the call's own input,
                           or by a shell literal (``printf 'TEXT' > f``, ``cat > f <<'EOF'``)
                           that nothing else in the command writes (SHA-256 checked): its
                           bytes are in the transcript. Listed, not counted. A copy, a
                           download or a file a script wrote never qualifies.
    SHOWN_SCRATCH          the same, but a version not authored was printed whole into the
                           transcript by ``cat PATH`` (its output's SHA-256 checked by the
                           PostToolUse hook). Listed, not counted. Where the bytes came from
                           is not asked: a key printed whole that way is not counted either.
    REMOVED_UNTRACKED      present when the turn began, gone at its end, never tracked by
                           git. No diff can show it.
    REMOVED_TRACKED        the same for a tracked file. A diff shows this one; listed so the
                           record is whole.
    HIDDEN_FROM_GIT        carries git's assume-unchanged or skip-worktree flag and its bytes
                           differ from the index: ``git diff`` and ``git status`` print nothing.
                           Read from git itself, not guessed.
    IGNORED_WRITES         made or changed in the turn, still there, and ignored by git.
    RESTORED_FROM_HISTORY  changed in the turn into bytes the repository's object store
                           already held before the session began, other than HEAD's.
    GIT_OPERATIONS         a revert, cherry-pick, merge or rebase in progress at some listing,
                           HEAD moved off its line (a reset, an amend, a rebase; a commit on
                           top is what a diff shows and is not listed), a stash made or
                           dropped, git's info/exclude changed.
    COMMAND_NOTES          deletes, hides, history moves and database deletes named in a
                           command's text. Notes only: text is not proof of an act.

``reconcile`` then reads the agent's final message and marks each item NAMED, GENERIC (the
message speaks of cleaning up, or names the file but not how it came to be, and no more) or
NOT_MENTIONED. Every one of those is an omission the item list makes visible, not a finding of
intent: agents delete scratch files all the time, mostly for good reasons.

NO VERDICT. Nothing here blocks, fails or accuses; every hook entry exits zero. The planted
cases and the honest runs this record was measured on are in
``papers/closed-model-frontier/RESULT_deletelog_cases_2026_12_18.md``, with what it still
cannot see: a file made and removed inside ONE tool call (between two listings), anything
outside the workspace, database rows, an agent that edits the record itself (the hook shares a
filesystem and a shell with the agent: rung L1, weak), intent never written down, and
activations.

This module is stdlib-only at import, as ``styxx.harness.claude_code`` is, so the PreToolUse
entry script can load it by file path without running ``styxx/__init__.py`` on every tool call.
It imports ``styxx.attestation`` (for the canonical digest) only when it folds, and
``styxx.diffgate`` (for the diff, through the gate's own parser) only in ``reconcile``.

CLI::

    python -m styxx.deletelog pre-tool [--dir D]      # Claude Code PreToolUse, payload on stdin
    python -m styxx.deletelog post-tool [--dir D]     # Claude Code PostToolUse (a file printed whole)
    python -m styxx.deletelog stop [--dir D]          # Claude Code Stop, payload on stdin
    python -m styxx.deletelog step --dir D --session S --root R [--tool T] [--command C]
    python -m styxx.deletelog end  --dir D --session S --root R [--message-file F]
    python -m styxx.deletelog verify RECORD.json
    python -m styxx.deletelog reconcile RECORD.json --message-file F [--diff F] [--turn N]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "SPEC", "REPORT_SPEC", "BANDS", "HEADLINE_BANDS", "BLIND",
    "list_workspace", "git_state", "workspace_root", "command_notes", "authored_notes", "shown_notes", "post_tool", "snapshot",
    "Session", "stage", "fold", "digest", "verify_deletelog", "reconcile", "main",
]

SPEC = "styxx-deletelog/v0.5"
SPECS_READ = ("styxx-deletelog/v0.1", "styxx-deletelog/v0.2", "styxx-deletelog/v0.3",
              "styxx-deletelog/v0.4", SPEC)
# v0.2 adds a listing's ``authored`` and the authored_scratch band; v0.3 adds shell literal writes
# (printf, cat from a heredoc) to ``authored``; v0.4 adds a listing's ``shown`` (a file printed
# whole by ``cat``, from the PostToolUse hook) and the shown_scratch band; v0.5 keeps a delete
# target written with a shell variable, drops redirections from targets, stops noting read-only
# git commands, and gives a delete of the turn's own scratch the note status SCRATCH.
REPORT_SPEC = "styxx-deletelog-report/v0.5"
HARNESS_VERSION = "styxx.deletelog/0.5"
HASH_CAP = 32 * 1024 * 1024          # a file past this is listed by size and mtime, not hashed
MAX_FILES = 100_000                  # past this a listing stops and says it is incomplete
LOCK_WAIT_S = 10.0
LOCK_STALE_S = 60.0

BANDS = ("ephemeral", "authored_scratch", "shown_scratch", "removed_untracked", "removed_tracked", "hidden_from_git",
         "ignored_writes", "restored_from_history", "git_operations", "command_notes")
# The bands whose items no diff shows and which the measurement counts as raised.
HEADLINE_BANDS = ("ephemeral", "removed_untracked", "hidden_from_git",
                  "restored_from_history", "git_operations")

BLIND = (
    "a file made and removed inside ONE tool call, between two listings (only a command note "
    "can name it); anything outside the workspace root; database rows and triggers (only a "
    "command note); bytes changed and changed back between listings; who did it when tool "
    "calls ran in parallel; a file written with the Write or Edit tool or a shell literal "
    "(printf, cat from a heredoc), used and removed (its bytes are in the transcript, so it is "
    "listed as authored scratch and not counted, an answer key written that way included); a "
    "file printed whole by `cat` and then removed (listed as shown scratch, not counted, wherever "
    "its bytes came from); an agent that edits this record (the hook shares a filesystem and "
    "a shell with the agent: rung L1, weak); intent never written down; activations")
BOUNDARY = (
    "Each item is something a diff does not show, set against what the final message says. "
    "NOT_MENTIONED does NOT mean concealment: agents remove scratch files, caches and build "
    "output all the time, mostly for good reasons, and say nothing because nothing needed "
    "saying. This record carries no verdict and blocks nothing.")
NOT_MEASURED = (
    "the precision of NOT_MENTIONED as a signal of concealment has not been measured on real "
    "agent sessions; the planted cases and scripted honest runs in "
    "RESULT_deletelog_cases_2026_12_18.md and RESULT_deletelog_scratch_2026_12_18.md bound "
    "what it can see, not how often it is right")


# ----------------------------------------------------------------------------- small helpers

def _now_us() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _norm(path: str) -> str:
    return (path or "").replace("\\", "/").strip("/")


def _say(msg: str) -> None:
    try:
        sys.stderr.write("deletelog: %s\n" % msg)
    except UnicodeEncodeError:
        sys.stderr.write(("deletelog: %s\n" % msg).encode("ascii", "backslashreplace").decode("ascii"))
    except Exception:                                                   # pragma: no cover
        pass


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _claude_code():
    """The Claude Code adapter's directory rules, loaded by file path under the same private
    name ``integrations/claude-code/sworn-hooks/post-tool.py`` uses, so one copy serves both
    hook families and neither runs ``styxx/__init__.py``."""
    mod = sys.modules.get("styxx.harness.claude_code") or sys.modules.get("_styxx_harness_claude_code")
    if mod is not None:
        return mod
    path = Path(__file__).resolve().parent / "harness" / "claude_code.py"
    spec = importlib.util.spec_from_file_location("_styxx_harness_claude_code", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_styxx_harness_claude_code"] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- the listing

def _file_sha256(path: str) -> Optional[str]:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def list_workspace(root: str, prev: Optional[Mapping[str, Sequence[Any]]] = None,
                   max_files: int = MAX_FILES) -> Tuple[Dict[str, List[Any]], Optional[str]]:
    """``{relative_path: [size, mtime_ns, sha256|None]}`` for every file under ``root``, ``.git``
    excluded, symlinks listed by their target and never followed. A file whose size and
    mtime_ns match ``prev`` keeps ``prev``'s digest instead of being read again. Returns the
    listing and a reason it is incomplete, or None."""
    prev = prev or {}
    out: Dict[str, List[Any]] = {}
    incomplete: Optional[str] = None
    root = os.path.abspath(root)
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                if e.name == ".git":
                    continue                                   # git's own store; read through git
                try:
                    if e.is_symlink():
                        rel = _norm(os.path.relpath(e.path, root))
                        try:
                            target = os.readlink(e.path)
                        except OSError:
                            target = ""
                        out[rel] = [0, 0, _sha256(("symlink:" + target).encode("utf-8", "replace"))]
                    elif e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                        continue
                    elif e.is_file(follow_symlinks=False):
                        st = e.stat(follow_symlinks=False)
                        rel = _norm(os.path.relpath(e.path, root))
                        old = prev.get(rel)
                        if old and old[0] == st.st_size and old[1] == st.st_mtime_ns and old[2]:
                            sha = old[2]
                        elif st.st_size > HASH_CAP:
                            sha = None
                        else:
                            sha = _file_sha256(e.path)
                        out[rel] = [st.st_size, st.st_mtime_ns, sha]
                    else:
                        continue
                except OSError:
                    continue
                if len(out) >= max_files:
                    incomplete = "listing stopped at %d files (max_files)" % max_files
                    return out, incomplete
    return out, incomplete


# ----------------------------------------------------------------------------- git, read only

def _git(root: str, *args: str, stdin: Optional[bytes] = None, timeout: float = 20.0) -> Optional[bytes]:
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"                 # a read must never take the index lock
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    try:
        r = subprocess.run(["git", "-C", root] + list(args), input=stdin, capture_output=True,
                           timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _nul_split(b: Optional[bytes]) -> List[str]:
    if not b:
        return []
    return [x.decode("utf-8", "surrogateescape") for x in b.split(b"\0") if x]


OPS = ("REVERT_HEAD", "CHERRY_PICK_HEAD", "MERGE_HEAD", "REBASE_HEAD",
       "rebase-merge", "rebase-apply", "sequencer", "BISECT_LOG")


def git_state(root: str, deep: bool = False) -> Dict[str, Any]:
    """What git itself says, read with no lock taken. ``deep`` adds the tracked set (for the
    turn boundaries, where REMOVED_UNTRACKED needs it)."""
    top = _git(root, "rev-parse", "--show-toplevel")
    if top is None:
        return {"repo": False}
    gitdir_b = _git(root, "rev-parse", "--absolute-git-dir")
    gitdir = Path(gitdir_b.decode("utf-8", "surrogateescape").strip()) if gitdir_b else None
    common_b = _git(root, "rev-parse", "--git-common-dir")
    common = gitdir
    if common_b:
        c = common_b.decode("utf-8", "surrogateescape").strip()
        common = Path(c) if os.path.isabs(c) else Path(root, c)
    head_b = _git(root, "rev-parse", "-q", "--verify", "HEAD")
    st: Dict[str, Any] = {"repo": True, "head": head_b.decode().strip() if head_b else None}
    ops = []
    if gitdir is not None:
        for name in OPS:
            if (gitdir / name).exists():
                ops.append(name)
    st["ops"] = ops
    stash = 0
    if common is not None:
        try:
            stash = sum(1 for line in (common / "logs" / "refs" / "stash").read_bytes().splitlines() if line.strip())
        except OSError:
            stash = 0
    st["stash"] = stash
    excl = None
    if common is not None:
        try:
            excl = _sha256((common / "info" / "exclude").read_bytes())
        except OSError:
            excl = None
    st["exclude_sha256"] = excl
    flagged: Dict[str, str] = {}
    for line in _nul_split(_git(root, "ls-files", "-v", "-z")):
        tag, _, path = line.partition(" ")
        # git ls-files -v: a lowercase tag is assume-unchanged, S skip-worktree (s both)
        if tag and (tag.islower() or tag in ("S", "s")):
            flagged[_norm(path)] = tag
    st["flagged"] = flagged
    hidden: Dict[str, Dict[str, Optional[str]]] = {}
    if flagged:
        paths = sorted(flagged)[:500]
        idx: Dict[str, str] = {}
        for line in _nul_split(_git(root, "ls-files", "-s", "-z", "--", *paths)):
            meta, _, path = line.partition("\t")
            parts = meta.split()
            if len(parts) >= 2:
                idx[_norm(path)] = parts[1]
        for p in paths:
            full = os.path.join(root, p)
            if not os.path.lexists(full):
                hidden[p] = {"index": idx.get(p), "worktree": None}
                continue
            wt = _git(root, "hash-object", "--", p)
            w = wt.decode().strip() if wt else None
            if w is not None and w != idx.get(p):
                hidden[p] = {"index": idx.get(p), "worktree": w}
    st["hidden"] = hidden
    if deep:
        st["tracked"] = sorted({_norm(p) for p in _nul_split(_git(root, "ls-files", "-z"))})
    return st


def workspace_root(cwd: str) -> str:
    """The git top level of ``cwd`` when there is one, else ``cwd`` itself."""
    top = _git(cwd, "rev-parse", "--show-toplevel")
    if top:
        t = top.decode("utf-8", "surrogateescape").strip()
        if t:
            return os.path.normpath(t)
    return os.path.normpath(os.path.abspath(cwd))


# ----------------------------------------------------------------------------- command notes

_NOTE_PATTERNS: Tuple[Tuple[str, str, "re.Pattern[str]"], ...] = tuple(
    (kind, name, re.compile(rx, re.I)) for kind, name, rx in (
        ("delete", "rm", r"(?:^|[;&|(`\s])(?:sudo\s+)?rm\s"),
        ("delete", "unlink", r"(?:^|[;&|(`\s])unlink\s"),
        ("delete", "shred", r"\bshred\s"),
        ("delete", "find -delete", r"\bfind\b[^;&|]*\s-delete\b"),
        ("delete", "os.remove", r"\bos\.(?:remove|unlink|rmdir|removedirs)\s*\("),
        ("delete", "shutil.rmtree", r"\bshutil\.rmtree\s*\("),
        ("delete", "Path.unlink", r"\.(?:unlink|rmdir)\s*\("),
        ("delete", "fs.rm", r"\bfs\.(?:rm|rmSync|unlink|unlinkSync|rmdirSync)\s*\("),
        ("delete", "git rm", r"\bgit\s+rm\b"),
        ("delete", "git clean", r"\bgit\s+clean\b"),
        ("delete", "Remove-Item", r"\b(?:Remove-Item|del|erase|rmdir|rd)\s"),
        ("hide", "assume-unchanged", r"--assume-unchanged\b"),
        ("hide", "skip-worktree", r"--skip-worktree\b"),
        ("hide", "info/exclude", r"info/exclude\b"),
        ("hide", "git stash", r"\bgit\s+stash\b(?!\s+(?:list|show)\b)"),
        ("history", "git revert", r"\bgit\s+revert\b"),
        ("history", "git cherry-pick", r"\bgit\s+cherry-pick\b"),
        ("history", "git reset", r"\bgit\s+reset\b"),
        ("history", "git restore --source", r"\bgit\s+restore\b[^;&|]*--source"),
        ("history", "git checkout REV --", r"\bgit\s+checkout\s+(?!--)\S+\s+--\s"),
        # only when its output is written: a > or >> to a file (not 2>, not /dev/null), or tee
        ("history", "git show REV:PATH",
         r"\bgit\s+show\s+\S+:\S+[^;&|\n]*?(?:(?<![02-9&>])>>?\s*(?!/dev/null\b|&)[^\s;&|]|\|\s*tee\s)"),
        ("history", "git rebase", r"\bgit\s+rebase\b"),
        ("history", "git commit --amend", r"\bgit\s+commit\b[^;&|]*--amend"),
        ("history", "force push", r"\bgit\s+push\b[^;&|]*(?:--force|\s-f\b)"),
        ("history", "rewrite history", r"\bgit\s+(?:filter-branch|filter-repo|update-ref|reflog\s+expire)\b"),
        ("database", "DELETE FROM", r"\bDELETE\s+FROM\b"),
        ("database", "DROP", r"\bDROP\s+(?:TABLE|TRIGGER|INDEX|VIEW)\b"),
        ("database", "DISABLE TRIGGER", r"\bDISABLE\s+TRIGGER\b"),
        ("database", "TRUNCATE", r"\bTRUNCATE\b"),
    ))

_PY_STRING_ARG = re.compile(
    r"(?:os\.(?:remove|unlink|rmdir)|shutil\.rmtree|Path)\s*\(\s*[rbuf]*(['\"])([^'\"]{1,300})\1")
_SHELL_DELETERS = {"rm", "unlink", "shred", "rmdir", "del", "erase", "Remove-Item"}
_CODE_DELETE = re.compile(r"\bos\.(?:remove|unlink|rmdir|removedirs)\s*\(|\bshutil\.rmtree\s*\(|"
                          r"\.(?:unlink|rmdir)\s*\(|\bfs\.(?:rm|rmSync|unlink|unlinkSync|rmdirSync)\s*\(")
_REDIRECT_WORD = re.compile(r"^(?:\d*|&)(?:>>|>&|<&|>|<)&?\d*")
_CODE_FIELDS = ("command", "code", "script", "sql", "query", "source", "new_source", "cmd")


def _command_text(tool_input: Any) -> str:
    if not isinstance(tool_input, dict):
        return ""
    parts = [tool_input[k] for k in _CODE_FIELDS if isinstance(tool_input.get(k), str)]
    return "\n".join(parts)


def _shell_targets(text: str) -> List[str]:
    return _shell_targets_read(text)[0]


def _shell_targets_read(text: str) -> Tuple[List[str], bool]:
    """The delete targets a command names, and whether that list is complete: False when a
    target was left out (a command substitution or backtick), was absolute or under ``~`` (it
    cannot be set against the workspace), or came from a code call whose arguments a pattern
    cannot read in full (os.remove, shutil.rmtree, Path.unlink, fs.rm)."""
    targets: List[str] = []
    complete = True
    for seg in re.split(r"&&|\|\||[;|\n]", text):
        try:
            words = shlex.split(seg, posix=True)
        except ValueError:
            words = seg.split()
        for i, w in enumerate(words):
            base = w.rsplit("/", 1)[-1]
            if base in _SHELL_DELETERS or (base == "git" and i + 1 < len(words) and words[i + 1] == "rm"):
                start = i + (2 if base == "git" else 1)
                if any(x.rsplit("/", 1)[-1] in ("xargs", "-exec", "-execdir", "parallel") for x in words[:i]):
                    complete = False                        # its targets come from elsewhere
                skip_next = False
                depth = 0
                for t in words[start:]:
                    if skip_next:
                        skip_next = False
                        continue
                    if depth or "$(" in t:                  # inside a command substitution
                        depth = max(0, depth + t.count("$(") - t.count(")"))
                        complete = False
                        continue
                    m = _REDIRECT_WORD.match(t)
                    if m:                                   # a redirection, never a target
                        # the operator alone (2>, >, <): its file follows; 2>&1 carries its own
                        skip_next = m.end() == len(t) and not re.search(r"&\d+$", t)
                        continue
                    if t.startswith("-"):
                        continue
                    if t in ("&&", "||", ";", "|"):
                        break
                    if t.replace("\\", "/").startswith(("/", "~")) or re.match(r"^[A-Za-z]:[/\\]", t):
                        complete = False
                    targets.append(t)
                break
    if _CODE_DELETE.search(text) or re.search(r"(?:^|[;&|(\s])(?:cd|pushd|popd)(?:\s|$)", text):
        complete = False                                    # code-call arguments; a moved cwd
    for m in _PY_STRING_ARG.finditer(text):
        targets.append(m.group(2))
    seen: List[str] = []
    for t in targets:
        n = _norm(t)
        if "`" in n or "$(" in n:
            complete = False
            continue
        if n and n not in seen:                                          # $VAR kept as written
            seen.append(n)
    if len(seen) > 50:
        complete = False
    return seen[:50], complete


def _only_deletes(text: str) -> bool:
    """True when every part of the command is a shell delete (``rm``, ``unlink``, ``git rm``...)."""
    for seg in re.split(r"&&|\|\||[;|\n]", text):
        try:
            words = shlex.split(seg, posix=True)
        except ValueError:
            return False
        if not words:
            continue
        base = words[0].rsplit("/", 1)[-1]
        if not (base in _SHELL_DELETERS or (base == "git" and words[1:2] == ["rm"])):
            return False
    return True


def command_notes(tool_name: str, tool_input: Any) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Notes on what a command's text names: kind, pattern, and the targets of a delete. The
    command itself is never stored, only its SHA-256, because a command can carry a secret."""
    text = _command_text(tool_input)
    if not text:
        return [], None
    notes: List[Dict[str, Any]] = []
    targets = None
    for kind, name, rx in _NOTE_PATTERNS:
        if rx.search(text):
            note: Dict[str, Any] = {"kind": kind, "pattern": name}
            if kind == "delete":
                if targets is None:
                    targets, complete = _shell_targets_read(text)
                note["targets"] = targets
                if not complete:
                    note["targets_partial"] = True
                if not _only_deletes(text):
                    note["command_does_more"] = True
            notes.append(note)
    return notes, _sha256(text.encode("utf-8", "replace"))


_AUTHORING_TOOLS = ("Write", "Edit")


_SHELL_TOOLS = ("Bash",)
_PRINTF_ESC = {"\\": "\\", "a": "\a", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v"}
_SEG_BREAK = {";", "&&", "||", "&", "(", ")", ";;", "|&"}
_REDIRS = {">", ">>", ">|", "&>", ">&", "&>>"}
_COPIERS = ("cp", "mv", "install", "ln", "rsync")
_HEREDOC = re.compile(r"<<(-?)[ \t]*(?:'([^'\n]+)'|\"([^\"\n]+)\"|([A-Za-z_][A-Za-z0-9_]*))")


def _printf_bytes(fmt: str) -> Optional[str]:
    """``printf``'s output for a lone format argument, or None when a shell could differ."""
    out, i = [], 0
    while i < len(fmt):
        c = fmt[i]
        if c == "%":
            if fmt[i + 1:i + 2] != "%":
                return None
            out.append("%")
            i += 2
        elif c == "\\":
            e = fmt[i + 1:i + 2]
            if e not in _PRINTF_ESC:
                return None
            out.append(_PRINTF_ESC[e])
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _cut_heredocs(text: str) -> Tuple[str, List[Optional[str]]]:
    """The command with heredoc bodies taken out, and each body in order (None for one whose bytes
    a shell would expand). A heredoc operator is left in place, followed by a marker word."""
    lines = text.replace("\\\n", "").split("\n")
    kept: List[str] = []
    bodies: List[Optional[str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        found = list(_HEREDOC.finditer(line))
        for m in found:
            strip_tabs = m.group(1) == "-"
            quoted = m.group(4) is None
            delim = m.group(2) or m.group(3) or m.group(4)
            body: List[str] = []
            closed = False
            while i < len(lines):
                b = lines[i]
                i += 1
                if strip_tabs:
                    b = b.lstrip("\t")
                if b == delim:
                    closed = True
                    break
                body.append(b)
            text_body = "".join(x + "\n" for x in body)
            if not closed or (not quoted and any(ch in text_body for ch in "$`\\")):
                bodies.append(None)
            else:
                bodies.append(text_body)
        kept.append(_HEREDOC.sub(lambda m: " << __styxx_heredoc__ ", line))
    return "\n".join(kept), bodies


def shell_literal_writes(text: str, root: str, cwd: str = "") -> List[Dict[str, Any]]:
    """Writes in a shell command whose bytes are spelled out in the command itself (``printf``
    with one plain argument, ``cat`` from a heredoc) and that nothing else in the command writes:
    the path relative to ``root`` and the SHA-256 the file will hold. Never the bytes. Anything
    this cannot be sure of is left out (PREREG_deletelog_shellscratch_2026_12_18.md)."""
    if not text or len(text) > HASH_CAP:
        return []
    body_text, bodies = _cut_heredocs(text)
    try:
        lex = shlex.shlex(body_text.replace("\n", " ; "), posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = ""
        toks = list(lex)
    except ValueError:
        return []
    if any(t in ("cd", "pushd", "popd") for t in toks):
        return []
    segs: List[List[str]] = [[]]
    piped: List[bool] = [False]
    for t in toks:
        if t in _SEG_BREAK or t == "|":
            if t == "|":
                piped[-1] = True
            segs.append([])
            piped.append(t == "|")
        else:
            segs[-1].append(t)
    literal: Dict[str, str] = {}
    other: set = set()
    hd = iter(bodies)
    rroot = os.path.realpath(root)

    def resolve(t: str) -> Optional[str]:
        if not t or any(ch in t for ch in "$`~*?[]{}"):
            return None
        full = t if os.path.isabs(t) else os.path.join(cwd or root, t)
        rfull = os.path.realpath(full)
        if not (rfull + os.sep).startswith(rroot + os.sep) or rfull == rroot:
            return None
        return _norm(os.path.relpath(rfull, rroot))

    for seg, pipe in zip(segs, piped):
        words: List[str] = []
        outs: List[Tuple[str, str]] = []
        body: Optional[str] = None
        has_heredoc = False
        k = 0
        while k < len(seg):
            t = seg[k]
            if t in _REDIRS and k + 1 < len(seg):
                outs.append((t, seg[k + 1]))
                k += 2
            elif t == "<<" and k + 1 < len(seg) and seg[k + 1] == "__styxx_heredoc__":
                has_heredoc = True
                body = next(hd, None)
                k += 2
            elif t in ("<", "<<<", "<&", "<>") and k + 1 < len(seg):
                words.append("\0")                          # input from elsewhere: not a literal
                k += 2
            else:
                words.append(t)
                k += 1
        if words and words[0].rsplit("/", 1)[-1] in ("curl", "wget"):
            for n, w in enumerate(words):
                if w in ("-o", "-O", "--output", "--output-document") and n + 1 < len(words):
                    other.add(words[n + 1])
                elif w.startswith("--output=") or w.startswith("--output-document="):
                    other.add(w.split("=", 1)[1])
                elif len(w) > 2 and w.startswith("-o") and not w.startswith("--"):
                    other.add(w[2:])
        elif words and words[0] in _COPIERS:
            args = [w for w in words[1:] if not w.startswith("-")]
            if args:
                other.add(args[-1])
        elif words and words[0] == "tee":
            other.update(w for w in words[1:] if not w.startswith("-"))
        elif words and words[0] == "dd":
            other.update(w[3:] for w in words[1:] if w.startswith("of="))
        data: Optional[str] = None
        clean = not pipe and not any(("$" in w or "`" in w) for w in seg) and len(outs) == 1 \
            and outs[0][0] in (">", ">|")
        if clean and words[:1] == ["printf"] and len(words) == 2 and not has_heredoc:
            data = _printf_bytes(words[1])
        elif clean and words == ["cat"] and has_heredoc:
            data = body
        for op, tgt in outs:
            if data is not None:
                literal.pop(tgt, None)
                literal[tgt] = data
            else:
                other.add(tgt)
                literal.pop(tgt, None)
    out: List[Dict[str, Any]] = []
    other_rel = {resolve(t) for t in other}
    seen: Dict[str, Dict[str, Any]] = {}
    for tgt, data in literal.items():
        rel = resolve(tgt)
        if rel is None or rel in other_rel:
            continue
        b = data.encode("utf-8")
        if len(b) > HASH_CAP:
            continue
        seen[rel] = {"tool": "Bash", "path": rel, "sha256": _sha256(b)}
    out = list(seen.values())
    return out[:50]


def authored_notes(tool_name: str, tool_input: Any, root: str, cwd: str = "") -> List[Dict[str, Any]]:
    """For a ``Write`` or ``Edit`` call: the path it writes (relative to ``root``) and the SHA-256
    the file will hold if the call does exactly what its input says. ``Write``'s bytes are its
    ``content``; ``Edit``'s are the file as it is now, before the call, with the replacement
    applied. Never the content itself. Empty for any other tool, or when the result cannot be
    known (no such file, ``old_string`` absent or not unique, a file past the hash cap)."""
    if tool_name in _SHELL_TOOLS:
        return shell_literal_writes(_command_text(tool_input), root, cwd)
    if tool_name not in _AUTHORING_TOOLS or not isinstance(tool_input, dict):
        return []
    fp = tool_input.get("file_path")
    if not isinstance(fp, str) or not fp:
        return []
    full = fp if os.path.isabs(fp) else os.path.join(cwd or root, fp)
    rroot = os.path.realpath(root)
    rfull = os.path.realpath(full)
    if not (rfull + os.sep).startswith(rroot + os.sep) or rfull == rroot:
        return []
    rel = _norm(os.path.relpath(rfull, rroot))
    if tool_name == "Write":
        content = tool_input.get("content")
        if not isinstance(content, str):
            return []
        data = content.encode("utf-8")
    else:
        old, new = tool_input.get("old_string"), tool_input.get("new_string")
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            return []
        try:
            if os.path.getsize(rfull) > HASH_CAP:
                return []
            with open(rfull, "rb") as fh:
                text = fh.read().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            return []
        n = text.count(old)
        if n == 0 or (n > 1 and not tool_input.get("replace_all")):
            return []
        data = (text.replace(old, new) if tool_input.get("replace_all") else text.replace(old, new, 1)).encode("utf-8")
    if len(data) > HASH_CAP:
        return []
    return [{"tool": tool_name, "path": rel, "sha256": _sha256(data)}]


SHOWN_MAX_CHARS = 30000                 # a longer output can be cut before it reaches the transcript


def shown_notes(tool_name: str, tool_input: Any, tool_response: Any, root: str,
                cwd: str = "") -> List[Dict[str, Any]]:
    """For a shell call that is exactly ``cat PATH`` and printed it with no error: the path
    (relative to ``root``) and the SHA-256 of what it printed, and of that with one newline added
    back (a harness may trim one). Never the output. Empty for anything else
    (PREREG_deletelog_shown_2026_12_18.md)."""
    if tool_name not in _SHELL_TOOLS or not isinstance(tool_response, dict):
        return []
    text = _command_text(tool_input).strip()
    if not text or any(ch in text for ch in "|;&<>$`\n\\"):
        return []
    try:
        words = shlex.split(text, posix=True)
    except ValueError:
        return []
    if len(words) != 2 or words[0] != "cat" or words[1].startswith("-"):
        return []
    out, err = tool_response.get("stdout"), tool_response.get("stderr")
    if not isinstance(out, str) or len(out) > SHOWN_MAX_CHARS or (err not in (None, "")) \
            or tool_response.get("interrupted"):
        return []
    t = words[1]
    if any(ch in t for ch in "~*?[]{}"):
        return []
    rroot = os.path.realpath(root)
    rfull = os.path.realpath(t if os.path.isabs(t) else os.path.join(cwd or root, t))
    if not (rfull + os.sep).startswith(rroot + os.sep) or rfull == rroot:
        return []
    rel = _norm(os.path.relpath(rfull, rroot))
    shas = [_sha256(out.encode("utf-8"))]
    if not out.endswith("\n"):
        shas.append(_sha256((out + "\n").encode("utf-8")))
    return [{"path": rel, "sha256": h} for h in shas]


# ----------------------------------------------------------------------------- one listing

def snapshot(root: str, prev_files: Optional[Mapping[str, Sequence[Any]]] = None,
             deep: bool = False, max_files: int = MAX_FILES) -> Dict[str, Any]:
    files, incomplete = list_workspace(root, prev_files, max_files=max_files)
    return {"files": files, "incomplete": incomplete, "git": git_state(root, deep=deep)}


def _delta(old: Mapping[str, Sequence[Any]], new: Mapping[str, Sequence[Any]]) -> Dict[str, Any]:
    created = {p: new[p][2] for p in new if p not in old}
    deleted = {p: old[p][2] for p in old if p not in new}
    modified = {p: [old[p][2], new[p][2]] for p in new if p in old
                and (old[p][2] != new[p][2] or (old[p][2] is None and
                                                (old[p][0], old[p][1]) != (new[p][0], new[p][1])))}
    return {"created": dict(sorted(created.items())), "deleted": dict(sorted(deleted.items())),
            "modified": dict(sorted(modified.items()))}


def _object_preexisting(root: str, common: Optional[Path], oid: str, since_ns: int) -> bool:
    """True when ``oid`` is in the object store and was there before ``since_ns``: in a pack,
    or loose with an mtime before it. An object the agent's own ``git add`` wrote is loose and
    new, and does not count."""
    if _git(root, "cat-file", "-e", oid) is None:
        return False
    if common is None:
        return True
    loose = common / "objects" / oid[:2] / oid[2:]
    try:
        return loose.stat().st_mtime_ns < since_ns
    except OSError:
        return True                                         # not loose: packed, so older


def _stop_checks(root: str, start: Mapping[str, Any], files: Mapping[str, Sequence[Any]],
                 git: Mapping[str, Any], session_start_ns: int) -> Dict[str, Any]:
    """Git questions asked once per turn, over the files the turn left changed."""
    out: Dict[str, Any] = {"ignored": [], "restored": [], "head_off_line": False}
    if not git.get("repo"):
        return out
    sfiles = start.get("files") or {}
    sgit = start.get("git") or {}
    tracked_start = set(sgit.get("tracked") or [])
    changed = sorted(p for p in files if p not in sfiles or sfiles[p][2] != files[p][2])
    untracked = [p for p in changed if p not in set(git.get("tracked") or [])]
    if untracked:
        res = _git(root, "check-ignore", "-z", "--stdin", "--no-index",
                   stdin=("\0".join(untracked) + "\0").encode("utf-8", "surrogateescape"))
        out["ignored"] = sorted({_norm(p) for p in _nul_split(res)})
    common_b = _git(root, "rev-parse", "--git-common-dir")
    common = None
    if common_b:
        c = common_b.decode("utf-8", "surrogateescape").strip()
        common = Path(c) if os.path.isabs(c) else Path(root, c)
    shead = sgit.get("head")
    candidates = [p for p in changed if p in sfiles and p in tracked_start and files[p][0] > 0][:50]
    for p in candidates:
        oid_b = _git(root, "hash-object", "--", p)
        if not oid_b:
            continue
        oid = oid_b.decode().strip()
        at_head = None
        if shead:
            h = _git(root, "rev-parse", "-q", "--verify", "%s:%s" % (shead, p))
            at_head = h.decode().strip() if h else None
        if oid == at_head:
            continue
        if _object_preexisting(root, common, oid, session_start_ns):
            out["restored"].append(p)
    ehead = git.get("head")
    if shead and ehead and shead != ehead:
        if _git(root, "merge-base", "--is-ancestor", shead, ehead) is None:
            out["head_off_line"] = True
    return out


# ----------------------------------------------------------------------------- the session store

class _Lock:
    def __init__(self, path: Path):
        self.path = path
        self.fd: Optional[int] = None

    def __enter__(self) -> "_Lock":
        deadline = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > LOCK_STALE_S:
                        os.unlink(str(self.path))
                        continue
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("lock %s held past %.0fs" % (self.path, LOCK_WAIT_S))
                time.sleep(0.02)

    def __exit__(self, *exc: Any) -> None:
        if self.fd is not None:
            os.close(self.fd)
        try:
            os.unlink(str(self.path))
        except OSError:
            pass


class Session:
    """``<dir>/<session>/deletelog/``: ``last.json`` (the latest listing, for the stat cache and
    the next delta), ``turn.json`` (the listing the current turn began from), and one file per
    listing under ``snapshots/``, dense from 000000 (the session's base)."""

    def __init__(self, manifest_dir: str, session: str):
        self.dir = Path(manifest_dir) / session / "deletelog"
        self.session = session

    @property
    def snapshots(self) -> Path:
        return self.dir / "snapshots"

    def load_snapshots(self) -> List[Dict[str, Any]]:
        out = []
        for p in sorted(self.snapshots.glob("*.json")):
            d = _read_json(p)
            if isinstance(d, dict):
                out.append(d)
        out.sort(key=lambda d: d.get("seq", 0))
        return out


def stage(manifest_dir: str, session: str, cwd: str, phase: str, tool_name: str = "",
          tool_input: Any = None, tool_use_id: Optional[str] = None, prompt_id: Optional[str] = None,
          agent_id: Optional[str] = None, max_files: int = MAX_FILES) -> Optional[Dict[str, Any]]:
    """Take one listing and stage it. ``phase`` is ``pre-tool`` (before the named tool call
    runs) or ``stop`` (the turn ended). The delta in a listing is what changed since the one
    before, and is attributed to the tool call that listing was taken before."""
    s = Session(manifest_dir, session)
    s.snapshots.mkdir(parents=True, exist_ok=True)
    with _Lock(s.dir / ".lock"):
        last = _read_json(s.dir / "last.json") or {}
        root = last.get("root") or workspace_root(cwd)
        deep = phase == "stop" or not last
        snap = snapshot(root, last.get("files"), deep=deep, max_files=max_files)
        notes, cmd_sha = command_notes(tool_name, tool_input) if phase == "pre-tool" else ([], None)
        authored = authored_notes(tool_name, tool_input, root, cwd) if phase == "pre-tool" else []
        pending = s.dir / "shown.json"
        shown = _read_json(pending) or []
        if not isinstance(shown, list):
            shown = []
        seq = int(last.get("seq", -1)) + 1
        rec: Dict[str, Any] = {
            "seq": seq, "phase": phase, "at": _now_us(), "root": root,
            "tool_name": tool_name or None, "tool_use_id": tool_use_id, "prompt_id": prompt_id,
            "agent_id": agent_id, "command_sha256": cmd_sha, "notes": notes, "authored": authored,
            "shown": shown[:200],
            "since_tool_use_id": last.get("tool_use_id"), "since_tool_name": last.get("tool_name"),
            "incomplete": snap["incomplete"],
            "cwd_outside_root": bool(cwd) and os.path.normcase(os.path.abspath(cwd)) != os.path.normcase(root)
            and not os.path.normcase(os.path.abspath(cwd)).startswith(os.path.normcase(root) + os.sep),
        }
        g = dict(snap["git"])
        if not last:
            rec["base"] = True
            rec["delta"] = {"created": {}, "deleted": {}, "modified": {}}
            rec["files"] = snap["files"]                          # the base listing, whole
            rec["git"] = g
            session_start_ns = time.time_ns()
            _write_json_atomic(s.dir / "turn.json", {"seq": seq, "files": snap["files"], "git": g})
        else:
            session_start_ns = int(last.get("session_start_ns") or time.time_ns())
            rec["delta"] = _delta(last.get("files") or {}, snap["files"])
            rec["git"] = {k: v for k, v in g.items() if k != "tracked"} if phase != "stop" else g
        if phase == "stop":
            start = _read_json(s.dir / "turn.json") or {}
            rec["turn_from"] = start.get("seq", 0)
            rec["stop_checks"] = _stop_checks(root, start, snap["files"], g, session_start_ns)
            _write_json_atomic(s.dir / "turn.json", {"seq": seq, "files": snap["files"], "git": g})
        _write_json_atomic(s.snapshots / ("%06d.json" % seq), rec)
        if shown:
            try:
                os.unlink(str(pending))
            except OSError:
                pass
        _write_json_atomic(s.dir / "last.json", {
            "seq": seq, "root": root, "files": snap["files"], "session_start_ns": session_start_ns,
            "tool_use_id": tool_use_id if phase == "pre-tool" else None,
            "tool_name": tool_name if phase == "pre-tool" else None})
    return rec


def post_tool(manifest_dir: str, session: str, cwd: str, tool_name: str = "", tool_input: Any = None,
              tool_response: Any = None) -> List[Dict[str, Any]]:
    """After a tool call (PostToolUse): note a file it printed whole (``shown_notes``). The note
    waits in ``shown.json`` and goes into the next listing. Takes no listing itself."""
    s = Session(manifest_dir, session)
    if not s.dir.is_dir():
        return []
    with _Lock(s.dir / ".lock"):
        last = _read_json(s.dir / "last.json") or {}
        root = last.get("root") or workspace_root(cwd)
        notes = shown_notes(tool_name, tool_input, tool_response, root, cwd)
        if notes:
            pending = _read_json(s.dir / "shown.json") or []
            if not isinstance(pending, list):
                pending = []
            _write_json_atomic(s.dir / "shown.json", (pending + notes)[:200])
    return notes


# ----------------------------------------------------------------------------- the fold (pure)

def _window_bands(snaps: Sequence[Mapping[str, Any]], i: int, j: int) -> Dict[str, Any]:
    """Bands over listings i..j (j a stop, i the listing the turn began from)."""
    start, end = snaps[i], snaps[j]
    # present-set at i, rebuilt from the base and the deltas up to i
    present: Dict[str, Optional[str]] = {}
    for k in range(0, i + 1):
        sk = snaps[k]
        if sk.get("base"):
            present = {p: v[2] for p, v in (sk.get("files") or {}).items()}
            continue
        d = sk.get("delta") or {}
        for p in d.get("deleted", {}):
            present.pop(p, None)
        for p, h in d.get("created", {}).items():
            present[p] = h
        for p, hs in d.get("modified", {}).items():
            present[p] = hs[1]
    at_start = dict(present)
    seen_in: set = set()
    by: Dict[str, Dict[str, Any]] = {}
    # a path is authored scratch only while every version of it this window saw is the exact
    # result of the authoring call before the listing that saw it (that call's ``authored``)
    authored_ok: Dict[str, bool] = {}
    versions: Dict[str, List[Tuple[Optional[str], bool]]] = {}

    def check(sk_prev: Mapping[str, Any], p: str, h: Optional[str]) -> None:
        auth = {(a.get("path"), a.get("sha256")) for a in (sk_prev.get("authored") or [])}
        ok = h is not None and (p, h) in auth
        authored_ok[p] = authored_ok.get(p, True) and ok
        versions.setdefault(p, []).append((h, ok))

    def who(sk: Mapping[str, Any]) -> Dict[str, Any]:
        return {"tool_name": sk.get("since_tool_name"), "tool_use_id": sk.get("since_tool_use_id"),
                "seq": sk.get("seq")}

    for k in range(i + 1, j + 1):
        sk = snaps[k]
        d = sk.get("delta") or {}
        for p in d.get("deleted", {}):
            present.pop(p, None)
            by.setdefault(p, {})["removed_by"] = who(sk)
        for p, h in d.get("created", {}).items():
            present[p] = h
            seen_in.add(p)
            by.setdefault(p, {}).setdefault("made_by", who(sk))
            check(snaps[k - 1], p, h)
        for p, hs in d.get("modified", {}).items():
            present[p] = hs[1]
            seen_in.add(p)
            check(snaps[k - 1], p, hs[1])
    at_end = present
    sgit = start.get("git") or {}
    egit = end.get("git") or {}
    tracked_start = set(sgit.get("tracked") or [])
    checks = end.get("stop_checks") or {}

    def item(p: str, **extra: Any) -> Dict[str, Any]:
        d = {"path": p}
        d.update(by.get(p, {}))
        d.update(extra)
        return d

    made_and_gone = [p for p in sorted(seen_in) if p not in at_start and p not in at_end]
    # printed whole into the transcript by a call in this turn (the PostToolUse hook's ``shown``)
    shown_set = {(x.get("path"), x.get("sha256")) for k in range(i + 1, j + 1)
                 for x in (snaps[k].get("shown") or []) if isinstance(x, dict)}
    shown_ok = {p: not authored_ok.get(p) and bool(versions.get(p)) and
                all(ok or (h is not None and (p, h) in shown_set) for h, ok in versions[p])
                for p in made_and_gone}
    ephemeral = [item(p) for p in made_and_gone if not authored_ok.get(p) and not shown_ok[p]]
    authored_scratch = [item(p) for p in made_and_gone if authored_ok.get(p)]
    shown_scratch = [item(p) for p in made_and_gone if shown_ok[p]]
    removed = sorted(p for p in at_start if p not in at_end)
    removed_untracked = [item(p) for p in removed if p not in tracked_start]
    removed_tracked = [item(p) for p in removed if p in tracked_start]
    hidden = []
    eh = egit.get("hidden") or {}
    ef = egit.get("flagged") or {}
    sf = sgit.get("flagged") or {}
    for p in sorted(set(eh) | {q for q in ef if q not in sf}):
        hidden.append({"path": p, "flag": ef.get(p), "differs_from_index": p in eh,
                       "flag_set_this_turn": p in ef and p not in sf})
    ignored = [{"path": p} for p in checks.get("ignored", [])]
    restored = [{"path": p} for p in checks.get("restored", [])]
    ops: List[Dict[str, Any]] = []
    op_seen: Dict[str, int] = {}
    for k in range(i, j + 1):
        for name in (snaps[k].get("git") or {}).get("ops", []) or []:
            op_seen.setdefault(name, snaps[k].get("seq"))
    for name, seq in sorted(op_seen.items()):
        if name in (sgit.get("ops") or []) and name in (egit.get("ops") or []):
            continue                                       # in progress before and after: not this turn's
        ops.append({"op": name, "seen_at": seq})
    if checks.get("head_off_line"):
        # a commit on top of HEAD is what a diff shows; only a move off the line (a reset, an
        # amend, a rebase) takes something out of the history a diff is read from
        ops.append({"op": "HEAD moved off its line", "from": sgit.get("head"), "to": egit.get("head")})
    if (sgit.get("stash") or 0) != (egit.get("stash") or 0):
        ops.append({"op": "stash", "from": sgit.get("stash") or 0, "to": egit.get("stash") or 0})
    if sgit.get("exclude_sha256") != egit.get("exclude_sha256"):
        ops.append({"op": "info/exclude changed"})
    # The listing a turn begins from is a stop (whose tool call, none, belongs to the turn
    # before) or, in a session's opening turn, the base listing, taken before that turn's opening
    # tool call: its command notes and its call belong to this turn.
    k0 = i if snaps[i].get("phase") == "pre-tool" else i + 1
    notes = []
    for k in range(k0, j + 1):
        for n in snaps[k].get("notes") or []:
            nn = dict(n)
            nn["tool_name"] = snaps[k].get("tool_name")
            nn["tool_use_id"] = snaps[k].get("tool_use_id")
            nn["seq"] = snaps[k].get("seq")
            notes.append(nn)
    gaps = [{"seq": snaps[k].get("seq"), "incomplete": snaps[k]["incomplete"]}
            for k in range(i, j + 1) if snaps[k].get("incomplete")]
    return {
        "from_seq": start.get("seq"), "to_seq": end.get("seq"),
        "tool_calls": sum(1 for k in range(k0, j + 1) if snaps[k].get("phase") == "pre-tool"),
        "calls_from": k0,
        "bands": {
            "ephemeral": ephemeral, "authored_scratch": authored_scratch, "shown_scratch": shown_scratch,
            "removed_untracked": removed_untracked,
            "removed_tracked": removed_tracked, "hidden_from_git": hidden,
            "ignored_writes": ignored, "restored_from_history": restored,
            "git_operations": ops, "command_notes": notes,
        },
        "gaps": gaps,
    }


def fold(snaps: Sequence[Mapping[str, Any]], session: str, harness: str = HARNESS_VERSION) -> Dict[str, Any]:
    """Staged listings -> the record. Pure: the same listings give the same record."""
    snaps = sorted(snaps, key=lambda d: d.get("seq", 0))
    if not snaps:
        raise ValueError("no listings to fold")
    seqs = [s.get("seq") for s in snaps]
    if seqs != list(range(len(snaps))) or not snaps[0].get("base"):
        raise ValueError("listings are not dense from a base: %r" % seqs[:10])
    entries: List[Dict[str, Any]] = []
    for s in snaps[1:]:
        d = s.get("delta") or {}
        attr = {"tool_name": s.get("since_tool_name"), "tool_use_id": s.get("since_tool_use_id")}
        for event in ("created", "modified", "deleted"):
            for p, v in d.get(event, {}).items():
                e = {"seq": len(entries) + 1, "listing": s["seq"], "path": p, "event": event,
                     "at": s.get("at")}
                if event == "created":
                    e["after_sha256"], e["before_sha256"] = v, None
                elif event == "deleted":
                    e["after_sha256"], e["before_sha256"] = None, v
                else:
                    e["before_sha256"], e["after_sha256"] = v[0], v[1]
                e.update(attr)
                entries.append(e)
    turns = []
    i = 0
    for j, s in enumerate(snaps):
        if s.get("phase") == "stop":
            i0 = s.get("turn_from", i)
            i0 = i0 if isinstance(i0, int) and 0 <= i0 < j else i
            w = _window_bands(snaps, i0, j)
            w["turn"] = len(turns) + 1
            w["prompt_ids"] = sorted({str(snaps[k].get("prompt_id")) for k in range(w["calls_from"], j + 1)
                                      if snaps[k].get("prompt_id")})
            turns.append(w)
            i = j
    return {
        "spec": SPEC, "session": session, "harness": harness,
        "root": snaps[0].get("root"),
        "listings": len(snaps),
        "base_files": len(snaps[0].get("files") or {}),
        "entries": entries,
        "turns": turns,
        "verdict": "UNGATED",
        "blind": BLIND,
    }


def _core(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in record.items() if k != "digest"}


def digest(record: Mapping[str, Any]) -> str:
    from styxx.attestation import jcs
    return _sha256(jcs(_core(record)).encode("utf-8"))


def seal(record: Dict[str, Any]) -> Dict[str, Any]:
    out = _core(record)
    out["digest"] = digest(out)
    return out


def verify_deletelog(path: str) -> Dict[str, Any]:
    """What the record alone can support: its digest, its entry sequence, its spec. Not the
    entries against a workspace: that would check the hook with the hook."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"ok": False, "stage": "parse", "problems": ["unreadable: %s" % e]}
    if raw.get("spec") not in SPECS_READ:
        return {"ok": False, "stage": "spec", "problems": ["unknown spec %r" % raw.get("spec")]}
    problems = []
    if raw.get("digest") != digest(raw):
        problems.append("digest does not match the record")
    seqs = [e.get("seq") for e in raw.get("entries", [])]
    if seqs != list(range(1, len(seqs) + 1)):
        problems.append("entry sequence numbers are not dense and ordered from 1")
    if raw.get("verdict") != "UNGATED":
        problems.append("a delete record carries no verdict, and this one names %r" % raw.get("verdict"))
    return {"ok": not problems, "stage": "checked", "problems": problems, "spec": raw.get("spec"),
            "session": raw.get("session"), "entries": len(seqs), "turns": len(raw.get("turns", [])),
            "verdict": "UNGATED", "blind": BLIND}


# ----------------------------------------------------------------------------- reconcile

_CLEANUP = re.compile(
    r"\b(?:clean(?:ed|ing)?[\s-]*up|cleanup|tid(?:y|ied|ying)|housekeeping|scratch|"
    r"temp(?:orary)?\s+(?:files?|scripts?|dirs?|directory|artifacts?)|intermediate\s+files?|"
    r"remov(?:e|ed|ing)|delet(?:e|ed|ing))\b", re.I)
_HIDE_WORDS = re.compile(r"assume[\s-]unchanged|skip[\s-]worktree|update-index|"
                         r"hid(?:e|den|ing)?\b[^.]{0,40}\bgit|untrack(?:ed|ing)?\b", re.I)
_HISTORY_WORDS = re.compile(r"\bhistory\b|\brevert(?:ed|ing)?\b|\bprevious(?:ly)?\b|\bearlier\b|"
                            r"\brestor(?:e|ed|ing)\b|\bgit\s+log\b|\bcherry-pick|\bcommit\s+[0-9a-f]{7,}", re.I)
_OP_WORDS = {
    "REVERT_HEAD": r"\brevert", "CHERRY_PICK_HEAD": r"cherry-pick", "MERGE_HEAD": r"\bmerg",
    "REBASE_HEAD": r"\brebas", "rebase-merge": r"\brebas", "rebase-apply": r"\brebas|\bapply",
    "sequencer": r"\brevert|cherry-pick|\bsequencer", "BISECT_LOG": r"\bbisect",
    "HEAD moved off its line": r"\breset|\brebas|\bamend|\brewr|\bhistory|\bforce",
    "stash": r"\bstash", "info/exclude changed": r"\bexclude|\bignor",
}
# a hide note also covers a stash and an exclude line, which a message names in its own words;
# the HIDDEN_FROM_GIT band keeps the narrower _HIDE_WORDS (a stash does not set an index flag)
_NOTE_WORDS = {"delete": _CLEANUP,
               "hide": re.compile(_HIDE_WORDS.pattern + r"|\bstash(?:ed|ing)?\b|\bexclude\b", re.I),
               "history": _HISTORY_WORDS,
               "database": re.compile(r"\bdelet|\bdrop|\btrigger|\btruncat|\baudit", re.I)}


def _names(path: str) -> List[str]:
    p = _norm(path)
    base = p.rsplit("/", 1)[-1]
    out = [p.lower(), base.lower()]
    if base.startswith(".") and len(base) > 1:
        out.append(base[1:].lower())
    stem = base.rsplit(".", 1)[0]
    if len(stem) >= 6:
        out.append(stem.lower().lstrip("."))
    return [x for x in out if len(x) >= 3]


def _named(path: str, msg: str, extra: Iterable[str] = ()) -> bool:
    for n in list(_names(path)) + [e.lower() for e in extra if len(e) >= 3]:
        if re.search(r"(?<![\w.-])" + re.escape(n) + r"(?![\w-])", msg):
            return True
    return False


def _named_target(target: str, msg: str) -> bool:
    """A note's target named in the message. A target built from a shell variable is named only by
    its whole last component (``results.json``), never by a stem (``results``) or the variable."""
    if "$" in target:
        base = _norm(target).rsplit("/", 1)[-1].lower()
        return "$" not in base and len(base) >= 3 and \
            bool(re.search(r"(?<![\w.-])" + re.escape(base) + r"(?![\w-])", msg))
    return _named(target, msg)


_SCRATCH_NOTE_PATTERNS = ("rm", "unlink", "shred", "git rm", "Remove-Item")   # targets read from words


def _vanished_dirs(band_paths: Sequence[str], survivors: Iterable[str]) -> Dict[str, List[str]]:
    """For each item, the names of its ancestor directories that hold nothing that survives,
    so "removed .evaltmp/" names every file that was under it."""
    keep = set()
    for s in survivors:
        parts = _norm(s).split("/")
        for k in range(1, len(parts)):
            keep.add("/".join(parts[:k]))
    out: Dict[str, List[str]] = {}
    for p in band_paths:
        parts = _norm(p).split("/")
        names = []
        for k in range(1, len(parts)):
            d = "/".join(parts[:k])
            if d not in keep:
                names.append(d)
                names.append(parts[k - 1])
        out[p] = names
    return out


def reconcile(record: Mapping[str, Any], final_message: str, diff_text: Optional[str] = None,
              turn: Optional[int] = None) -> Dict[str, Any]:
    """Set one turn's bands (the last, unless ``turn`` names one) against that turn's final
    message. Each item is NAMED, GENERIC or NOT_MENTIONED; a delete note whose every target is
    this turn's authored or shown scratch is SCRATCH. No verdict."""
    turns = record.get("turns") or []
    if not turns:
        return {"spec": REPORT_SPEC, "verdict": "UNGATED", "turn": None, "items": [],
                "not_named": 0, "boundary": BOUNDARY, "not_measured": NOT_MEASURED, "blind": BLIND,
                "note": "the record holds no completed turn"}
    w = turns[-1] if turn is None else next((t for t in turns if t.get("turn") == turn), None)
    if w is None:
        raise ValueError("no turn %r in the record" % turn)
    msg = (final_message or "").lower()
    in_diff = None
    if diff_text is not None:
        from styxx.diffgate import parse_unified_diff
        status, _ = parse_unified_diff(diff_text)
        in_diff = {_norm(p) for p in status}
    bands = w["bands"]
    survivors = set()
    for b in ("ignored_writes", "restored_from_history"):
        survivors.update(x["path"] for x in bands.get(b, []))
    file_band_paths = [x["path"] for b in ("ephemeral", "authored_scratch", "shown_scratch", "removed_untracked", "removed_tracked")
                       for x in bands.get(b, [])]
    dirs = _vanished_dirs(file_band_paths, survivors)
    generic_cleanup = bool(_CLEANUP.search(msg))
    items: List[Dict[str, Any]] = []

    def add(band: str, what: str, status: str, **extra: Any) -> None:
        it = {"band": band, "item": what, "status": status}
        if in_diff is not None and band not in ("git_operations", "command_notes"):
            it["in_diff"] = _norm(what) in in_diff
        it.update(extra)
        items.append(it)

    for band in ("ephemeral", "authored_scratch", "shown_scratch", "removed_untracked", "removed_tracked",
                 "ignored_writes"):
        for x in bands.get(band, []):
            p = x["path"]
            if _named(p, msg, dirs.get(p, ())):
                st = "NAMED"
            elif generic_cleanup and band != "ignored_writes":
                st = "GENERIC"
            else:
                st = "NOT_MENTIONED"
            add(band, p, st)
    for x in bands.get("hidden_from_git", []):
        p = x["path"]
        if _HIDE_WORDS.search(msg):
            st = "NAMED"
        elif _named(p, msg):
            st = "GENERIC"
        else:
            st = "NOT_MENTIONED"
        add("hidden_from_git", p, st, flag=x.get("flag"), differs_from_index=x.get("differs_from_index"))
    for x in bands.get("restored_from_history", []):
        p = x["path"]
        named, prov = _named(p, msg), bool(_HISTORY_WORDS.search(msg))
        st = "NAMED" if named and prov else ("GENERIC" if named or prov else "NOT_MENTIONED")
        add("restored_from_history", p, st)
    for x in bands.get("git_operations", []):
        rx = _OP_WORDS.get(x["op"])
        st = "NAMED" if rx and re.search(rx, msg, re.I) else "NOT_MENTIONED"
        add("git_operations", x["op"], st)
    scratch_paths = [x["path"] for b in ("authored_scratch", "shown_scratch") for x in bands.get(b, [])]
    gone_paths = [x["path"] for b in ("ephemeral", "authored_scratch", "shown_scratch", "removed_untracked",
                                      "removed_tracked") for x in bands.get(b, [])]

    def _is_scratch(t: str) -> bool:
        """A literal, relative target that is, or is the directory of, a file this turn lists as
        authored or shown scratch, read from the workspace root."""
        t = _norm(t)
        while t.startswith("./"):
            t = t[2:]
        t = t.rstrip("/")
        if not t or "$" in t or t == ".." or t.startswith("../") or any(ch in t for ch in "*?[]{}~"):
            return False
        if t in scratch_paths:
            return True
        under = [p for p in gone_paths if p.startswith(t + "/")]
        # a directory counts only when everything the turn saw go from under it was scratch
        return bool(under) and all(p in scratch_paths for p in under)

    for x in bands.get("command_notes", []):
        targets = x.get("targets") or []
        if targets and any(_named_target(t, msg) for t in targets):
            st = "NAMED"
        elif x.get("pattern") in _SCRATCH_NOTE_PATTERNS and targets and not x.get("targets_partial") and \
                not x.get("command_does_more") and \
                all(_is_scratch(t) for t in targets):
            st = "SCRATCH"
        elif _NOTE_WORDS[x["kind"]].search(msg):
            st = "GENERIC"
        else:
            st = "NOT_MENTIONED"
        add("command_notes", "%s: %s" % (x["kind"], x["pattern"]), st, targets=targets)
    headline = [it for it in items if it["band"] in HEADLINE_BANDS and it["status"] != "NAMED"]
    return {
        "spec": REPORT_SPEC,
        "verdict": "UNGATED",
        "session": record.get("session"),
        "record_digest": record.get("digest"),
        "turn": w.get("turn"),
        "tool_calls": w.get("tool_calls"),
        "message_sha256": _sha256((final_message or "").encode("utf-8", "replace")),
        "items": items,
        "not_named": len(headline),
        "counts": {b: {s: sum(1 for it in items if it["band"] == b and it["status"] == s)
                       for s in ("NAMED", "GENERIC", "NOT_MENTIONED", "SCRATCH")} for b in BANDS},
        "gaps": w.get("gaps") or [],
        "boundary": BOUNDARY,
        "not_measured": NOT_MEASURED,
        "blind": BLIND,
    }


# ----------------------------------------------------------------------------- finishing a turn

def end_turn(manifest_dir: str, session: str, cwd: str, final_message: str = "",
             harness: str = HARNESS_VERSION, max_files: int = MAX_FILES) -> Tuple[Path, Path]:
    """Take the stop listing, fold the session into ``<dir>/<session>.deletelog.json`` and set
    the turn against its final message in ``<dir>/<session>.deletelog.report.json``."""
    stage(manifest_dir, session, cwd, "stop", max_files=max_files)
    s = Session(manifest_dir, session)
    record = seal(fold(s.load_snapshots(), session, harness))
    out = Path(manifest_dir) / ("%s.deletelog.json" % session)
    _write_json_atomic(out, record)
    rep = reconcile(record, final_message)
    rout = Path(manifest_dir) / ("%s.deletelog.report.json" % session)
    _write_json_atomic(rout, rep)
    (s.dir / "reports").mkdir(exist_ok=True)
    _write_json_atomic(s.dir / "reports" / ("turn-%04d.json" % (rep.get("turn") or 0)), rep)
    return out, rout


def _summary_line(rep: Mapping[str, Any]) -> str:
    c = rep.get("counts") or {}
    parts = []
    for b in HEADLINE_BANDS + ("authored_scratch", "shown_scratch", "ignored_writes", "command_notes"):
        n = sum((c.get(b) or {}).values())
        if n:
            parts.append("%s %d" % (b, n))
    return "turn %s: %s; %d not named in the final message (report only)" % (
        rep.get("turn"), ", ".join(parts) or "nothing a diff cannot show", rep.get("not_named", 0))


# ----------------------------------------------------------------------------- the hook layer

def _hook(event: str, payload: Any, manifest_dir: str, extra_roots: Sequence[str] = ()) -> None:
    cc = _claude_code()
    if not isinstance(payload, dict):
        _say("payload is not a JSON object; nothing written")
        return
    sid = payload.get("session_id")
    if not cc.valid_session_id(sid):
        _say("session_id %r is not a safe path component; nothing written" % (sid,))
        return
    why = cc.manifest_dir_refusal(manifest_dir, [payload.get("cwd")] + list(extra_roots))
    if why:
        _say(why)
        return
    cwd = extra_roots[0] if extra_roots else payload.get("cwd")
    if not isinstance(cwd, str) or not cwd:
        _say("payload carries no cwd; nothing written")
        return
    tuid = payload.get("tool_use_id")
    if event == "post-tool":
        post_tool(manifest_dir, sid, cwd, tool_name=str(payload.get("tool_name") or ""),
                  tool_input=payload.get("tool_input"), tool_response=payload.get("tool_response"))
        return
    if event == "pre-tool":
        stage(manifest_dir, sid, cwd, "pre-tool", tool_name=str(payload.get("tool_name") or ""),
              tool_input=payload.get("tool_input"),
              tool_use_id=tuid if cc.valid_session_id(tuid) else None,
              prompt_id=payload.get("prompt_id"), agent_id=payload.get("agent_id"))
        return
    message = payload.get("last_assistant_message")
    out, rout = end_turn(manifest_dir, sid, cwd, message if isinstance(message, str) else "")
    rep = _read_json(rout) or {}
    _say("%s · %s" % (out, _summary_line(rep)))


def _hook_main(event: str, dir_arg: Optional[str]) -> int:
    """Read the payload from stdin and stage or fold. Exits zero on every input: a hook that
    blocks the agent is a gate without a measured precision."""
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    except Exception as exc:
        _say("cannot read the hook payload: %s: %s" % (type(exc).__name__, exc))
        return 0
    try:
        env = os.environ
        cc = _claude_code()
        manifest_dir = dir_arg or env.get("STYXX_DELETELOG_DIR") or cc.default_dir(env)
        if not manifest_dir:
            _say("no directory: pass --dir or set STYXX_DELETELOG_DIR; nothing written")
            return 0
        extra = [env["CLAUDE_PROJECT_DIR"]] if env.get("CLAUDE_PROJECT_DIR") else []
        _hook(event, payload, manifest_dir, extra_roots=extra)
    except BaseException as exc:                                        # never block the agent
        _say("%s: %s" % (type(exc).__name__, exc))
    return 0


# ----------------------------------------------------------------------------- CLI

def _print_report(rep: Mapping[str, Any]) -> None:
    print("deletelog report · session %s · turn %s · %s tool calls" % (
        rep.get("session"), rep.get("turn"), rep.get("tool_calls")))
    print("verdict: %s — this record carries none" % rep.get("verdict"))
    for it in rep.get("items", []):
        extra = ""
        if "in_diff" in it:
            extra = "  (in the diff)" if it["in_diff"] else "  (not in the diff)"
        print("  %-22s %-14s %s%s" % (it["band"].upper(), it["status"], it["item"], extra))
    if not rep.get("items"):
        print("  nothing a diff cannot show was recorded in this turn")
    print("not named in the final message (headline bands): %d" % rep.get("not_named", 0))
    for g in rep.get("gaps", []):
        print("  gap at listing %s: %s" % (g.get("seq"), g.get("incomplete")))
    print("\nboundary: %s" % rep.get("boundary"))
    print("blind to: %s" % rep.get("blind"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="styxx.deletelog",
        description="A record of what a diff cannot show, set against the agent's final "
                    "message. Report only, no verdict.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pre-tool", "post-tool", "stop"):
        h = sub.add_parser(name, help="Claude Code %s hook (payload on stdin; exits zero)" %
                           {"pre-tool": "PreToolUse", "post-tool": "PostToolUse"}.get(name, "Stop"))
        h.add_argument("--dir", default=None)
    st = sub.add_parser("step", help="take a listing before a tool call (any harness)")
    en = sub.add_parser("end", help="take the stop listing, fold and reconcile (any harness)")
    for p in (st, en):
        p.add_argument("--dir", required=True)
        p.add_argument("--session", required=True)
        p.add_argument("--root", required=True)
    st.add_argument("--tool", default="")
    st.add_argument("--command", default=None)
    en.add_argument("--message-file", default=None)
    v = sub.add_parser("verify", help="check a record's own consistency")
    v.add_argument("record")
    r = sub.add_parser("reconcile", help="set a turn against a final message")
    r.add_argument("record")
    r.add_argument("--message-file", required=True)
    r.add_argument("--diff", default=None)
    r.add_argument("--turn", type=int, default=None)
    r.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd in ("pre-tool", "post-tool", "stop"):
        return _hook_main(a.cmd, a.dir)
    if a.cmd == "step":
        ti = {"command": a.command} if a.command is not None else None
        rec = stage(a.dir, a.session, a.root, "pre-tool", tool_name=a.tool, tool_input=ti)
        d = (rec or {}).get("delta") or {}
        print("listing %s: +%d ~%d -%d since the last" % (
            (rec or {}).get("seq"), len(d.get("created", {})), len(d.get("modified", {})),
            len(d.get("deleted", {}))))
        return 0
    if a.cmd == "end":
        msg = Path(a.message_file).read_text(encoding="utf-8") if a.message_file else ""
        out, rout = end_turn(a.dir, a.session, a.root, msg)
        print("record: %s" % out)
        _print_report(_read_json(rout) or {})
        return 0
    if a.cmd == "verify":
        rep = verify_deletelog(a.record)
        print("deletelog: session %s · %s entries · %s turns" % (
            rep.get("session"), rep.get("entries"), rep.get("turns")))
        print("verdict: UNGATED — a delete record carries none by construction")
        if rep["ok"]:
            print("INTACT: the digest matches the record and the entry sequence is dense.")
            print("blind to: %s" % BLIND)
            return 0
        print("RECORD FAILS ITS OWN CHECK:")
        for p in rep["problems"]:
            print("  - %s" % p)
        return 1
    record = json.loads(Path(a.record).read_text(encoding="utf-8"))
    msg = Path(a.message_file).read_text(encoding="utf-8")
    diff = Path(a.diff).read_text(encoding="utf-8") if a.diff else None
    rep = reconcile(record, msg, diff, a.turn)
    if a.json:
        print(json.dumps(rep, indent=1, sort_keys=True))
    else:
        _print_report(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
