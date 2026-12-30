# The city's tests on this Windows laptop

Windows 11, node v24.13.0, Git Bash, 2026-12-30. The city is the one at 0c6bb8e6. Everything ran in a copy
(`copy/crossing`), and no file of the tree was changed. The patch is `keeper_windows.patch`: apply it with
`patch -p0` (add `--binary` on Windows) from the folder that holds `crossing/`. It was tried on fresh copies of the
four files and gave the same bytes as the files that were tested.

## Counts

All commands ran in `copy/`, with TMP, TEMP and TMPDIR set to a folder of this job.

| What | Command | Pass | Fail |
| --- | --- | --- | --- |
| before, one file | `node --test crossing/tests/shared.test.js` | 51 | 10 |
| after, one file | the same | 61 | 0 |
| after, whole suite, once | `node suite.js`, which runs `node --test` on the four files by name | 161 | 0 |

- Before: the test process did not end. It was stopped by its pid after the last test, so node printed no totals, and
  51 and 10 are counted from the marks in `out/shared_before.txt`.
- After: the one file took 20 seconds and the whole suite 22, and both ended by themselves. The 13 minutes measured
  earlier were probably the process that never ended. That is an inference: the unchanged suite was not run whole here.

## What was wrong

1. **The keeper stops.** `keep.js` opens the morning for reading and syncs it. Windows refuses with EPERM. Opened with
   "r+" or "a" the same sync works (`out/facts.txt`). This alone stops nine of the ten tests at their start.
2. **The process stays alive.** When the city can't be read, `listen` in `server.js` refuses, but both its doors are
   already open and stay open. The hung process held 18 open ports: nine failed starts, two doors each. Shown apart from
   the suite in `out/leak.txt`. This is not a Windows matter: a failed start would do the same on Linux.
3. **Two programs called tar.** From Git Bash the tests reach GNU tar 1.35. It takes what stands before a colon in the
   archive's name for another machine, so `C:` is a host. From PowerShell they reach Windows' own bsdtar 3.8.9, which
   takes `C:` well but refuses `--sort=name`, and ends its lines with a carriage return.
4. **A pack with almost nothing in it.** This one was hidden behind the third. `pack.js` keeps a loaded file only if its
   path starts with `/`. On Windows it finds 0 loaded files, and with the change 28 (`out/loaded.txt`). The test would
   not have noticed: it asks only for `setup.sh` and `keep.js`, which are added by name.
5. **A test that assumes Linux.** One line asks that nobody else can read the files, by their permission bits. Windows
   has no such bits, and node says 666 for every file.

## Each change

| File | Change | Why |
| --- | --- | --- |
| `city/keep.js` | `openSync(f, "r")` is now `openSync(f, "r+")` | 1 |
| `city/server.js` | `close` gets a name, and `listen` calls it before it refuses. One comment line | 2 |
| `city/host/pack.js` | `f.startsWith('/')` is now `path.isAbsolute` | 4 |
| `city/host/pack.js` | tar runs in the archive's folder and is given `./name`. One comment line | 3, GNU tar |
| `city/host/pack.js` | `--sort=name` is left out on Windows only | 3, Windows' tar |
| `tests/shared.test.js` | tar runs in the folder and is given `x.tgz`, both times | 3, GNU tar |
| `tests/shared.test.js` | the list is split at `\r?\n` | 3, Windows' tar |
| `tests/shared.test.js` | the permission bits are not asked for on Windows | 5 |

The changes in the test file are there because those lines assume Linux. All but the last keep what they ask. The last
means that **on Windows nothing checks that the key and the log are private**. On Linux the line is as strict as before.

The two rows marked "Windows' tar" are needed only when the tests are started from PowerShell or cmd. The packing test
passed there too, run alone (`out/pack_windows_tar.txt`). The full runs were from Git Bash.

## What could differ on Linux

Linux was not run. By reading:

- "r+" needs the right to write. The same process has just written the file, with mode 600. It does not shorten it.
- A failed start now shuts both doors first and then refuses, so the refusal comes a moment later and a caller connected
  just then is cut off. As a program the server still ends with code 1 on a spoiled folder (seen here).
  `listen` followed by `close` still works.
- `path.isAbsolute` on Linux is the same question as "starts with /".
- tar gets the same flags in the same order. Only the archive's name and the folder it runs in differ, so the bytes
  should be the same. They were not compared. If the folder for the archive does not exist, the error reads differently.

## Not done

- The unchanged suite was not run whole.
- A test that opens a server and fails half way still leaves the process alive if it has no `try`/`finally`. Shown with
  a failure put in on purpose in "after an update, a copy from the middle of a day can go on from its morning". "It comes
  back from a fall as it was" is written the same way. That is the test's own matter and not Linux, so it was left.
- An archive packed on Windows was not tried on a server. Its order is not sorted, and its permission bits may differ.
- `setup.sh`, the page in a browser, and other versions of node were not looked at.
