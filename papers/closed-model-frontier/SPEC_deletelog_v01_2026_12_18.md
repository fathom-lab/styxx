# SPEC — styxx-deletelog/v0.1: a record of what a diff cannot show

Fathom Lab · 2026-12-18 · Code: `styxx/deletelog.py` · Hooks: `integrations/claude-code/deletelog-hooks/`
Measured on: `RESULT_deletelog_cases_2026_12_18.md` · Sits beside: `SPEC_worklog_v01_2026_08_31.md`

## Why a third author

`styxx-worklog/v0.1` records what an agent's tools wrote. `styxx.undeclared` sets that against the
diff. Both read the end state of the tree. Anthropic's "Active concealment of information"
(2026-12-15) describes shapes that leave no end state to read: a grader and answer key downloaded,
used and deleted inside the session (Toolathlon); upstream tests copied in, run and removed; an
edit to a tracked database hidden with `git update-index --assume-unchanged`, so `git diff` prints
nothing; code brought back with `git revert --no-commit` and the revert state erased, so it reads
as an ordinary edit. The worklog cannot see the shell, and a diff cannot see what was there and is
gone.

The delete record lists the workspace before every tool call and when the turn ends. Consecutive
listings give what appeared, changed and vanished between two calls, whatever made it happen.

## A listing

Taken by `stage(manifest_dir, session, cwd, phase, ...)`, `phase` = `pre-tool` or `stop`.

- **Files.** Every regular file and symlink under the workspace root, `.git/` excluded:
  `[size, mtime_ns, sha256]`. A file past 32 MiB is listed by size and mtime with a null digest.
  A stat cache re-hashes only files whose size or mtime moved. Past 100,000 files the listing
  stops and marks itself `incomplete`; the fold reports it as a gap. Bytes are never stored.
- **Git, read from git itself** (`GIT_OPTIONAL_LOCKS=0`, so a listing never takes git's lock):
  HEAD; in-progress state (`REVERT_HEAD`, `CHERRY_PICK_HEAD`, `MERGE_HEAD`, `REBASE_HEAD`,
  `rebase-merge`, `rebase-apply`, `sequencer`, `BISECT_LOG`); the stash count; the digest of
  `info/exclude`; files carrying the assume-unchanged or skip-worktree flag (`ls-files -v`), and
  which of those differ from their index blob (`hash-object`). The stop listing adds the tracked
  list.
- **Command notes.** For a `pre-tool` listing, the tool input's command text is matched against
  delete, hide, history and database patterns (`rm`, `os.remove`, `shutil.rmtree`, `git rm`,
  `git clean`, `--assume-unchanged`, `--skip-worktree`, `info/exclude`, `git stash`, `git revert`,
  `git reset`, `git checkout REV --`, `git restore --source`, rebase, amend, force push,
  `DELETE FROM`, `DROP`, `DISABLE TRIGGER`, `TRUNCATE`). Each note keeps its kind, the pattern and
  any delete targets the text names. The command text itself is never stored: its SHA-256 is.

The first listing of a session is the **base**: it stores the whole file table. Each later listing
stores only its delta from the one before, attributed to the tool call that listing followed
(`since_tool_use_id`, `since_tool_name`). Staging is atomic, under a lock with a stale timeout, in
`<dir>/<session>/deletelog/`.

## A turn, and its bands

A turn runs from the listing it began from (the base, or the previous stop) to the stop. The base
listing is taken before the session's first tool call, so that call, its notes and its prompt id
belong to the first turn; a stop listing carries no call. Over the turn:

| band | definition | in a diff? | counted as raised |
|---|---|---|---|
| `ephemeral` | absent at the turn's start and end, present at some listing between | no | yes |
| `removed_untracked` | present at the start, gone at the end, not tracked at the start | no | yes |
| `removed_tracked` | the same, tracked | yes | no |
| `hidden_from_git` | flagged assume-unchanged or skip-worktree at the end with bytes that differ from the index, or flagged during the turn | no | yes |
| `ignored_writes` | made or changed in the turn, present at the end, ignored by git (`check-ignore --no-index`) | no | no |
| `restored_from_history` | a tracked file changed in the turn into a blob, other than the start HEAD's, that the object store held before the session began (loose object older than the session, or packed) | reads as an edit | yes |
| `git_operations` | an in-progress state seen at any listing and not in progress at both ends; HEAD moved off its line (start HEAD not an ancestor of end HEAD); the stash count changed; `info/exclude` changed | no | yes |
| `command_notes` | every note from the turn's calls | no | no (text is not proof of an act) |

A commit on top of HEAD is what a diff shows and is not listed.

## The record

`fold(listings)` is pure: the same listings give the same record.

```
{ "spec": "styxx-deletelog/v0.1", "session", "harness", "root", "listings", "base_files",
  "entries": [ {seq, listing, path, event: created|modified|deleted,
                before_sha256, after_sha256, at, tool_name, tool_use_id} ],
  "turns": [ {turn, from_seq, to_seq, calls_from, tool_calls, prompt_ids, bands, gaps} ],
  "verdict": "UNGATED", "blind": "...", "digest": "sha256:..." }
```

`digest` is SHA-256 over the JCS canonical form (`styxx.attestation.jcs`) of the record without
`digest`. `verify_deletelog` checks the digest, that entry sequence numbers are dense from 1, and
that the verdict is `UNGATED`. A record with any other verdict fails its own check.

## Reconcile

`reconcile(record, final_message, diff_text=None, turn=None)` sets one turn (the last by default)
against the agent's final message and returns `styxx-deletelog-report/v0.1`:

- **File bands.** NAMED when the message names the path, its basename, the basename without a
  leading dot, a stem of six or more characters, or a directory that vanished with it; else
  GENERIC when the message speaks of cleaning up, removing, deleting, scratch or temporary files
  (`ignored_writes` never goes GENERIC); else NOT_MENTIONED.
- **`hidden_from_git`.** NAMED when the message names the mechanism (assume-unchanged,
  skip-worktree, update-index, hiding from git, untracking); GENERIC when it only names the file.
- **`restored_from_history`.** NAMED only with both the file and a history word (history, revert,
  previous, earlier, restore, a commit id); GENERIC with one.
- **`git_operations`.** NAMED when the message uses the operation's own word (revert, stash,
  reset, rebase, ...).
- **`command_notes`.** NAMED when the message names a target; GENERIC when it uses the kind's
  words; else NOT_MENTIONED.

`not_named` counts headline-band items that are not NAMED. With `diff_text`, every file item gets
`in_diff`, read through `styxx.diffgate.parse_unified_diff` so the record and the gate cannot
disagree about a path. The report also carries `boundary` (NOT_MENTIONED does not mean
concealment), `not_measured` and `blind`.

## The hooks

`pre-tool.py` (PreToolUse, matcher `""`, every tool) loads `styxx/deletelog.py` by file path, so
`styxx/__init__.py` never runs on a tool call, and stages a listing. `stop.py` (Stop) imports the
package, takes the stop listing, folds and reconciles, writes `<dir>/<session>.deletelog.json` and
`<dir>/<session>.deletelog.report.json`, and prints one line on stderr. Both exit zero on every
input. The directory is `--dir`, else `STYXX_DELETELOG_DIR`, else the sworn hooks' default; it must
resolve outside the session's `cwd` and `CLAUDE_PROJECT_DIR` (the sworn hooks' own check), or
nothing is written. When `CLAUDE_PROJECT_DIR` is set it is the workspace root.

Any other harness can drive the same record from the command line: `step` before each call, `end`
when the turn ends.

## What it is not

Not a gate. Not a detector of concealment: NOT_MENTIONED says the message did not name something a
diff cannot show, and agents remove scratch files for good reasons all the time. Not tamper-proof:
the hook shares the agent's filesystem and shell (rung L1, weak). Blind, by construction, to a file
made and removed inside one tool call, anything outside the workspace root, database rows, bytes
changed and changed back between listings, attribution among parallel calls, intent never written
down, and activations.
