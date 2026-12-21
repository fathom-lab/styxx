# delete-record hooks for Claude Code — what a diff cannot show

Two hooks that keep `styxx.deletelog`'s record of a session: a listing of the workspace before
every tool call and when each turn ends, folded into what was made and removed inside the turn,
what git was told to stop seeing, and what came back from the repository's history, set against
the agent's final message. Report only: nothing blocks, fails or accuses, and both hooks exit zero
on every input.

Spec: `papers/closed-model-frontier/SPEC_deletelog_v01_2026_12_18.md`. Measured on planted cover-up
shapes and honest runs: `papers/closed-model-frontier/RESULT_deletelog_cases_2026_12_18.md`.
Since v0.2, a scratch file written with `Write` or `Edit` (its SHA-256 checked against the call's
input) is listed as AUTHORED_SCRATCH and not counted:
`papers/closed-model-frontier/RESULT_deletelog_scratch_2026_12_18.md`.
Since v0.3, so is one written by a shell literal (`printf 'TEXT' > f`, `cat > f <<'EOF'`) that
nothing else in the command writes:
`papers/closed-model-frontier/RESULT_deletelog_shellscratch_2026_12_18.md`.
Since v0.4, the optional `post-tool.py` (PostToolUse) also lists, not counts, a file printed whole
with `cat PATH` and then removed, wherever its bytes came from:
`papers/closed-model-frontier/RESULT_deletelog_shown_2026_12_18.md`.
Since v0.5, its command notes read a delete's targets right (shell variables kept, redirections
never a target) and stay silent on read-only git commands:
`papers/closed-model-frontier/RESULT_deletelog_notes_2026_12_20.md`. The spec file describes v0.1;
each later RESULT names what its version changed. Where it all stands, in one page:
`papers/closed-model-frontier/DELETELOG_STATUS.md`.
Code: `styxx/deletelog.py`.

## What the pair does

- `pre-tool.py` runs before every tool call (matcher `""`, so the shell, file tools and MCP tools
  alike). It loads `styxx/deletelog.py` by file path, without importing the `styxx` package, and
  stages one listing: each file's size, mtime and SHA-256 (never its bytes), git's index flags and
  in-progress state, and command notes for deletes, hides and history moves named in the command
  text (the text itself is stored only as a SHA-256).
- `post-tool.py` (optional, since v0.4, matcher `Bash`) runs after a shell call. When the
  command is exactly `cat PATH`, it notes the path and the SHA-256 of what was printed (never
  the output), so a file printed whole and then removed is listed as SHOWN_SCRATCH, not counted.
  Without it, such a file stays EPHEMERAL.
- `stop.py` runs when the turn ends. It takes the stop listing, folds the session into
  `<dir>/<session_id>.deletelog.json`, sets the turn against the last assistant message in
  `<dir>/<session_id>.deletelog.report.json`, and prints one line on stderr, for example
  `turn 1: ephemeral 3, command_notes 2; 3 not named in the final message (report only)`.

Read a report with `python -m styxx.deletelog reconcile <record> --message-file <file>` (add
`--diff <file>` to mark which items a diff shows), and check a record with
`python -m styxx.deletelog verify <record>`.

## Enabling it — in your own settings, never in a repository's

Put the block in `~/.claude/settings.json` or a checkout's `.claude/settings.local.json` (and add
that file to `.git/info/exclude`). Do not commit it as `.claude/settings.json`: hooks merge across
settings levels and would run for every contributor. Replace `<repo>` with the absolute path of a
checkout of this repository. It runs beside the sworn hooks if you use both.

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "",
        "hooks": [
          {
            "type": "command",
            "command": "python \"<repo>/integrations/claude-code/deletelog-hooks/pre-tool.py\"",
            "timeout": 30
          }
        ]
      }
    ],
    "PostToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "python \"<repo>/integrations/claude-code/deletelog-hooks/post-tool.py\"",
            "timeout": 30
          }
        ]
      }
    ],
    "Stop": [
      {
        "matcher": "",
        "hooks": [
          {
            "type": "command",
            "command": "python \"<repo>/integrations/claude-code/deletelog-hooks/stop.py\"",
            "timeout": 60
          }
        ]
      }
    ]
  }
}
```

The record directory is `--dir DIR` after the script name, else `STYXX_DELETELOG_DIR`, else the
sworn hooks' default (`STYXX_SWORN_MANIFEST_DIR`, `%LOCALAPPDATA%\styxx\sworn-manifests`, or
`~/.local/share/styxx/sworn-manifests`; the delete record's files carry their own names). It must
resolve outside the session's `cwd` and outside `CLAUDE_PROJECT_DIR`, or the hooks write nothing
and say so on stderr. When `CLAUDE_PROJECT_DIR` is set, it is the workspace the listings cover.

## Cost

Each tool call waits for one listing. With the stat cache, only files whose size or mtime moved are
re-hashed. Measured: a median 40–47 ms on repositories of 16–50 files; on this repository (about
6,700 files) 593 ms for the base listing, which hashes everything, then a median 144 ms, and
191 ms for a stop. Past 100,000 files a listing stops and the record marks the gap.

## What it does not attest

- **A file made and removed inside one tool call** sits between two listings. Only a command note
  can name it, and a note is text, not proof of an act.
- **Database rows, triggers and audit entries.** A SQLite file shows as modified, nothing more.
- **Anything outside the workspace root**, bytes changed and changed back between listings, and
  which of several parallel tool calls did what.
- **Its own integrity against the agent.** The hooks share the agent's filesystem and shell (rung
  L1). Keeping the record outside the workspace raises the cost of editing it; it does not stop it.
- **Concealment.** NOT_MENTIONED means the final message did not name something a diff cannot show.
  Agents remove scratch files for good reasons all the time; in the measurement every honest run
  that removed a scratch script without saying so was raised. The item list shows names; a reader
  decides.
- **Intent never written down, and activations.**
