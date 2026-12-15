# web/pq: SLH-DSA verification in a page

`slhdsa_verify.js` checks an SLH-DSA signature (FIPS 205, August 2024) for the parameter sets
SLH-DSA-SHA2-128s and SLH-DSA-SHA2-128f. It only verifies: no keys, no signing. It has no dependencies, runs
synchronously, is plain ASCII, and is 14,547 bytes, small enough to inline into a page so that the page checks a
signature offline, with nothing fetched. Its only primitive is SHA-256, written out in the file.

    sha256 a50b1dafc890875dc3cb7b21b3630c5ef3a20630241352a720306e7f44d72047  slhdsa_verify.js

A page that inlines it should name that hash; `tests/test_port_slhdsa_verify.py` fails when this README and the
file disagree.

```js
// browser: <script> gives the global SLHDSA; node: const SLHDSA = require("./slhdsa_verify.js")
SLHDSA.verify(msg, sig, pk, ctx, "SLH-DSA-SHA2-128s")    // FIPS 205 Algorithm 24 (pure): M' = 0x00 || len(ctx) || ctx || msg
SLHDSA.verifyInternal(msg, sig, pk, "SLH-DSA-SHA2-128f") // Algorithm 20, on msg as given
SLHDSA.sha256(bytes)                                     // the SHA-256 it uses; null for anything but bytes
```

All bytes are `Uint8Array`, from any realm: a node `Buffer`, a view into a larger buffer, an array made in another
frame and shared memory all pass. `ctx` defaults to empty and the set to SLH-DSA-SHA2-128s, the default of
`styxx/slhdsa.py`, whose argument order it follows. The answer is `true` or `false`, never an exception: a wrong
type or length, a set name that is not one of the two strings, a context over 255 bytes or a detached buffer gives
`false`. Inputs are read through the typed-array intrinsics, so a redefined `length` or `byteOffset` is not
believed. SHA-256 is fed block by block, so no message is copied and any length works.

## How it was checked: the kill gate of 2026-12-03

Receipt: `killgate/RECEIPT_2026_12_03_r2.json` (run 2026-12-03T21:19:44Z, node v24.13.0, Python 3.12.10, Windows
11). It names the sha256 of the verifier above, of every script in `killgate/`, of the four ACVP files, of the fresh
signatures and of the case file, which two builds from the same inputs reproduce byte for byte. Every case went
through three implementations: this file, `styxx/slhdsa.py`, and `@noble/post-quantum` 0.7.1 (published
2026-08-27, installed outside the repository with `--ignore-scripts`; its lock file with integrity hashes is
`killgate/oracle_package-lock.json`).

| condition | result |
| --- | --- |
| (a) every NIST ACVP sigVer test of the two sets at ACVP-Server `c719d09b` gives the expected result: pure through `verify`, internal through `verifyInternal`, preHash through `verifyInternal` on an M' the gate builds (Algorithm 25, 12 hash OIDs) | 84 / 84 (28 pure, 28 preHash, 28 internal) |
| the pure `verify` rejects every valid HashSLH-DSA signature (4 from sigVer, 48 from sigGen) | 52 / 52 |
| (b) every ACVP sigGen expected signature verifies under PK = sk[32:64] | 104 / 104 |
| (b) and fails after a one-bit flip in R, FORS, each hypertree layer, the message, the context, PK.seed and PK.root | 2,096 / 2,096 rejected (8 context flips not made: those contexts are empty) |
| (c) same verdict as `styxx/slhdsa.py`, accept for accept and reject for reject, on every case | 7,165 / 7,165 |
| (c) of which fresh signatures by `styxx/slhdsa.py` under throwaway keys (120 of 128f, 100 of 128s), all accepted | 220 / 220 |
| (c) their one-bit flips, all rejected | 4,560 / 4,560 |
| (c) malformed input (lengths, a 256-byte context, the other set's name, a 256-byte context that aliases an empty-context signature), all rejected | 49 / 49 |
| (d) same verdict as `@noble/post-quantum` 0.7.1 on every case (noble throws on 25 malformed inputs; a throw counts as a reject) | 7,165 / 7,165 |

The fresh signatures were made once by `killgate/fresh_sigs.py`; the secret keys stayed in memory and were
discarded. The flipped positions and the malformed contexts come from a seeded generator.

**Can the gate fail?** `killgate/mutants.js` planted seven faults in copies of the verifier and ran every case
(receipt: `killgate/MUTANTS_2026_12_03_r2.json`). Six were caught. Two of those six were caught only by narrow
cases: an MGF1 counter stuck at 0 changes only the bytes of H_msg past 32, so only 128f (m = 34) exposes it; and a
missing 255-byte context check was caught only by the 7 aliasing cases (len(ctx) = 256 is stored as 0, so a
signature over an empty context and `ctx || msg` would verify as `msg` under a 256-byte context). The seventh,
comparing 15 of the 16 root bytes, was not caught and cannot be by any test that does not find a near-forgery:
that line is covered by reading it, not by the gate.

**Independent review.** Two reviewers, neither seeing the other's work, then tried to break the verifier and to
refute the gate. They found no cryptographic defect and confirmed the four conditions; they found five defects in
the verifier's handling of hostile input and very long messages, and four in the gate's bookkeeping. All were
repaired before the run above; `killgate/REVIEW_2026_12_03.md` lists each finding and what was done. The earlier
run's receipts (`RECEIPT_2026_12_03.json`, `MUTANTS_2026_12_03.json`) stay as they were: they cover the verifier
before the repair, and their case file cannot be rebuilt because six of its contexts were unseeded.

**Time.** In node v24.13.0, median of 50 runs after 5 warm-up runs (receipt r2): 128s 2.35 ms, 128f 7.53 ms. In a
browser (the Claude desktop app's browser pane, Chrome 156), median of 20 runs on the demo page
(`killgate/BROWSER_2026_12_03.json`): 128s 2.4 ms, 128f 6.6 ms.

## What runs on every commit

`tests/test_port_slhdsa_verify.py` (skips without node) runs `node web/pq/test_slhdsa_verify.js`: the committed
ACVP subset (`tests/fixtures/slhdsa_acvp_subset.json`, 18 sigVer and 6 sigGen tests), one-bit flips of each sigGen
signature's parts, 15 malformed and 13 hostile inputs (each false, none an exception), the same bytes in five
other containers (each true), SHA-256 against node:crypto at every length from 0 to 129, two longer ones and views
at odd offsets, and the file loaded as a bare global, also beside a clobbered `module`. It then makes signatures
with `styxx.slhdsa` under throwaway seeds, with their flips and the aliasing context, and requires the two
implementations to agree case for case.

## The demo page

`demo/build_demo.js` builds one self-contained page from `demo/demo_template.html`, the verifier, the receipt and
`demo/demo_sample.json` (one signature per set, made by `demo/demo_sample.py` under throwaway keys; the file holds
public keys and signatures only). It refuses to build when the receipt's gate did not hold or names other verifier
bytes than the file it inlines.

    node web/pq/demo/build_demo.js web/pq/demo/demo_template.html web/pq/slhdsa_verify.js \
      web/pq/demo/demo_sample.json web/pq/killgate/RECEIPT_2026_12_03_r2.json out.html

## What it is not

- Not constant-time. Verification handles only public data.
- Not the other sets: no SHAKE, no 192 or 256.
- No HashSLH-DSA wrapper. A preHash signature is checked by building M' (FIPS 205 Algorithm 25) and calling
  `verifyInternal`, as the gate does.
- Shared memory that another thread writes during a call is read as it is at that moment.

## Running the gate again

It needs the network once, then runs offline from a work directory W outside the repository:

    py -3.12 -I web/pq/killgate/fetch_acvp.py W/acvp
    (mkdir -p W/oracle && cd W/oracle && npm init -y && npm install --ignore-scripts --save-exact @noble/post-quantum@0.7.1)
    mkdir -p W/data && PYTHONPATH=. py -3.12 web/pq/killgate/fresh_sigs.py W/data/fresh_sigs.json styxx
    bash web/pq/killgate/run_gate.sh W

On Linux, use `python3` for `py -3.12` and set `PY=python3`. New fresh signatures give a new case file; the
receipts of 2026-12-03 stay as they were.
