# PREREG — the Q-day drill: once every classical signature can be forged, which claims of styxx's published records still hold, judged by a rule a stranger applies the same way — 2026-12-05

**DRAFT, not frozen.** It is frozen when two things hold: the operator's word is quoted under "Signature", and the
blob of this file at the signing commit is public on GitHub (a branch of `fathom-lab/styxx` or a pull request to it;
the freeze, §14). Seal: the sha256 of the **git blob** of this file at the signing commit, by the rule of
`M:papers/checksum/SEALS_2026_09_13.md` (`git show <commit>:<path> | sha256sum`, never the working copy). If the
operator says so (OD-2), the seal is also stamped with OpenTimestamps before the count starts, so that the drill's own
time claim rests on the one kind of time witness this file expects to survive (§5.1, P5). Scorer:
`styxx.protocol.Experiment(prereg, require_power_basis=True, require_nonvacuous_gates=True)` over the one gates block
in §10. Receipt: `papers/qday-drill/result_qday_drill.json`, written at close by Part II P6.

**Limits, before anything this file produces.** The lab classifies its own record, so every judgement call leans, if
it leans, toward the lab. Three things push back and none removes it: the rule and the predictions are sealed before
any record is classified (§§4-8); a second classifier who sees only the rule labels a seeded sample blind, and the
drill is void if the two disagree on more than one claim in ten (§7, G_BLIND); and whatever fails is published before
whatever holds (§9). The scenario is a simplification: a real break would arrive key by key and at a cost per key, not
for every classical key on one day (§2). The channel a reader uses to fetch a witness (TLS, DNS) is out of scope: the
drill grants the reader authentic copies of public pages and archives and asks what those copies prove (§2.4). The
drill measures what the evidence proves about bytes, authorship and time, not whether any result or code it covers is
correct. Every count this file licenses is printed with the blind check's agreement beside it.

**Signature.** Signed by the operator's word on 2026-12-05, against `origin/main` `a3ba9e4d` (merge of #288,
2026-12-03T22:46:08Z), the frame of §3. The session that wrote this file put the choice to the operator at
2026-12-05T03:07:42Z: "Pushing it would freeze it as a public seal before the drill runs. Your word gets quoted in
the file as the signature, and you can separately allow a Bitcoin timestamp of the file. Seal it now, or not yet?"
The operator's answer, quoted here, at 2026-12-05T08:03:13Z: **"Let's keep going"**. The lab reads it as yes to OD-1
(sign, push, the seal line) and to nothing else: OD-2 (the OpenTimestamps stamp), OD-3 (the blind seat) and OD-4 stay
open (§15). Those two times are the UTC timestamps of the two messages in the session's transcript; `date -u` read
2026-12-05T08:11:41Z when this paragraph was written.

---

## receipt key

- `M:` = `fathom-lab/styxx` at `origin/main` `a3ba9e4d4b3ce41b60647b01658a2a5b3c51f88b` (merge of #288,
  2026-12-03T22:46:08Z), fetched into the lab's checkout on 2026-12-05; line numbers are that commit's blobs. This
  commit is also the frame (§3).
- `MEM:` = the lab lead's memory notes `evidence-outlives-crypto-vision-2026-12-03.md` (the plan this drill is item 7
  of, with the lead's corrections) and `pq-js-verifier-2026-12-03.md`, in the lead's local memory folder. Local
  planning files, not receipts.
- `[J]` marks a judgement; every other number names where it was read or how it was computed.

---

## 0. What was read before this file was written (the seal record)

### 0.1 The seal

Before this file is frozen, no one in the lab and no agent working for it: classifies any record or claim under
§§4-6; reads, for this drill or in bulk, the signature status of commits in the frame (`git log --format=%G?`,
`git verify-commit`, GitHub's `verification` field); fetches styxx's state at PyPI, Zenodo, DataCite, Software
Heritage or the Internet Archive; or opens any OpenTimestamps proof, RFC 3161 response, Sigstore bundle or signature
file in the frame. Reading the frame's path names and sizes, without contents, is allowed and is listed in §0.2.

### 0.2 What this file's writer read

1. `M:` path names: `git ls-tree -r --name-only` and `git ls-tree -r -l` over the frame, summed per top-level
   directory (sizes only), and the paths containing `prereg` (names only).
2. `M:papers/tests-pass-ci/PREREG_tests_pass_ci_2026_11_02.md` l.1-75 and l.612-671 (header, seal, gates block) and
   its section headings: the house form.
3. `M:examples/prereg-ci-demo/PREREG_digits.md` l.1-80; `M:prereg-ci/README.md` l.1-40;
   `M:tests/test_prereg_ci_history.py` l.1-30 and l.78-130 (to confirm that a new gated PREREG moves no pinned count:
   those tests read revision `ca347730`); the names of `M:scripts/surface_lint.py`'s rules.
4. `MEM:` both notes, and the brief for this drill (a local file in the lab's session notes, 2026-12-03).

Nothing else in the frame, and nothing at PyPI, Zenodo, DataCite, Software Heritage, the Internet Archive or GitHub's
API, was read for this file.

### 0.3 What the writer knew before, and which predictions it shapes

Declared so a reader can discount the predictions it informs:

- The lab holds no long-term SLH-DSA key and nothing on `M:` is signed with one; the writer's own session built the
  verifier in `M:web/pq/` and was barred from making any key meant for use (`MEM:` pq-js-verifier). Shapes P1, P13.
- The verifier's README and receipts print full SHA-256 digests; the writer wrote them. Shapes P13.
- The lab's pull requests are merged in GitHub's web page or through its API (`MEM:`), and GitHub signs merge commits
  it makes with a key of its own [J: general knowledge of GitHub, not read for the frame]. Shapes P2, P3.
- The lab's releases go to PyPI from a tag push, and a working branch named for PyPI trusted publishing exists in the
  lab's working trees; whether any release carries a PyPI attestation was not read. Shapes P11.
- The house seal is a SHA-256 of the git blob, and `prereg-ci` has a `stamp` command for RFC 3161 and OpenTimestamps
  (`M:prereg-ci/README.md` l.29-34); whether any PREREG was ever stamped was not read; a memory note says anchoring
  waits on the operator. Shapes P5, P6.
- PREREGs draw seeds from Bitcoin block hashes (`M:papers/tests-pass-ci/PREREG_tests_pass_ci_2026_11_02.md`
  l.41-46). Shapes P10.
- Zenodo's API gives file checksums as MD5 [J: general knowledge; the lab's records were not read]. Shapes P12.

---

## 1. The question, and the sentences this drill can refute

**The question.** If from day D every classical signature can be forged, which of the claims that styxx's published
records make about their own bytes, their authorship and their time still hold; which hold only because copies were
spread before D; which rest on one outside party's word or on the lab's own; and which fall?

**Sentences it tests**, from the post the lab wrote on 2026-12-03 to announce the drill (this file does not record
whether or when it was posted):

- "some of our evidence will fall." Refuted if the count finds no claim that FALLS (§5.4); P3 below.
- "what fails gets published before what holds." Bound by §9; a RESULT that breaks the order is a badly run drill
  (§12).
- "predictions get sealed in the repo before the count starts". This file is that seal. It holds exactly fourteen
  predictions (§8).

---

## 2. The scenario, fixed now

### 2.1 What breaks at D

From 00:00 UTC on day D, an adversary (the forger) can make a valid signature on any message under any public key of
these schemes: RSA at any size and padding; DSA; ECDSA on any curve (secp256k1, P-256 and P-384 included); EdDSA
(Ed25519, Ed448); and any other scheme whose security rests on factoring or on discrete logarithms. That covers
OpenPGP and SSH signing keys, X.509 certificates and everything signed under them: GitHub's commit-signing key,
Sigstore's Fulcio certificates and Rekor's signed entry timestamps and checkpoints, RFC 3161 time-stamp authorities,
Certificate Transparency logs' signed timestamps, TLS certificates, and the signatures of any ledger whose order is
kept by signing validators.

### 2.2 What stays sound

The SHA-2 family at outputs of 256 bits or more; the SHA-3 family (SHAKE at 256 bits of output or more included);
BLAKE2b, BLAKE2s-256 and BLAKE3 at 256 bits; SLH-DSA (FIPS 205) under any parameter set, as a scheme built on hashing
alone; and the proof of work in the Bitcoin block header chain before D (the forger cannot, after D, produce a header
chain with more work that rewrites blocks made before D). A scheme in neither §2.1 nor §2.2 (ML-DSA and ML-KEM
included) is UNLISTED: claims resting on it are counted at OWN_WORD and printed apart [J: none is expected; arguing
for any would need its own file].

### 2.3 MD5, SHA-1 and shortened digests

MD5 and SHA-1 keep their second-preimage resistance (an outsider cannot make other bytes with the digest of bytes the
lab made) and have already lost collision resistance, with no quantum computer (MD5 from 2004, SHA-1 from 2017, with
chosen prefixes from 2020). So a claim against an outsider may rest on them; a claim against the record's own author
may not (§4.2). This repository's git object ids are SHA-1 (`M:` is a 40-hex id).

A digest printed shorter than its algorithm's full output (an 8-hex sha256 prefix) carries nothing by itself and
counts at OWN_WORD, unless the same record prints the full digest. A shortened git object id counts as its full id
when it resolves to exactly one object in the frame's object store.

### 2.4 What the reader has

After D the reader holds the frame (a clone whose head is the full commit id above, obtained by any route), the files
each record names, and authentic copies of any public page or archive as it stands on the day of the count. The reader
takes no party's word as proof; the ladder of §5 records whose word each claim rests on.

### 2.5 D

D is the UTC day on which the counting run (Part II P1) starts, read from `date -u` and printed in the RESULT. "Before
D" means a time strictly before 00:00 UTC on D, as the witness itself states it.

---

## 3. The frame and the sources

**The frame**: the commits reachable from `M:` `a3ba9e4d`, the tree at that commit, and what the places named in S2,
S3, S5, S6 and S8 hold about them on D. Records added after `a3ba9e4d`, this file included, are outside the frame;
this file's own seal is reported apart (§9 item 1).

**Sources**, each enumerated once by Part II P1 with the exact command or address below, its output saved with its
sha256:

- **S1 commits.** `git rev-list a3ba9e4d` (all parents). Per commit:
  `git log -1 --format='%H%x09%P%x09%G?%x09%GK%x09%aI%x09%cI%x09%an%x09%cn' <id>`, and GitHub's view,
  `gh api repos/fathom-lab/styxx/commits/<id> --jq .commit.verification`.
- **S2 pull requests.** `gh api 'repos/fathom-lab/styxx/pulls?state=closed&per_page=100' --paginate`, kept where
  `merge_commit_sha` is in S1: `created_at`, `merged_at`, the opening and merging accounts.
- **S3 tags and releases.** `git ls-remote --tags https://github.com/fathom-lab/styxx` and
  `gh api repos/fathom-lab/styxx/releases --paginate`, kept where the tagged commit is in S1.
- **S4 record files.** Every path in the tree at `a3ba9e4d` that matches, case ignored,
  `(receipt|certificate\.json|seal|ledger|chain|capsule|attest|provenance|\.ots$|\.tsr$|\.sig$|\.asc$|sigstore|bundle\.json|(^|/)(PREREG|AMENDMENT|RESULT|FORECAST|CORRECTION)_)`,
  listed by `git ls-tree -r --name-only a3ba9e4d | grep -iE '<that expression>'`. Each match is one record; a match
  that makes no claim is listed with zero claims. No path is excluded by pattern.
- **S5 PyPI.** `https://pypi.org/pypi/styxx/json`; `https://pypi.org/pypi/styxx/<version>/json` for every version it
  lists; for every file, `https://pypi.org/integrity/styxx/<version>/<filename>/provenance`.
- **S6 Zenodo and DOIs.** Every DOI string in the frame's `CITATION.cff`, `README.md` and `zenodo/**`; for each Zenodo
  DOI, `https://zenodo.org/api/records/<id>`; for each DOI, DataCite's `https://api.datacite.org/dois/<doi>`.
- **S7 the post-quantum pieces.** Every path in the tree matching `(^|/)pq/|slhdsa` (`M:web/pq/**` and
  `M:styxx/slhdsa.py` among them), whether or not S4 also matches it.
- **S8 archives and anchors.** Software Heritage:
  `https://archive.softwareheritage.org/api/1/origin/https://github.com/fathom-lab/styxx/visits/`, and its PyPI
  origin for styxx if one exists; the Internet Archive's capture index
  `https://web.archive.org/cdx/search/cdx?url=github.com/fathom-lab/styxx*&to=<the day before D, yyyymmdd>`; and every
  OpenTimestamps proof, RFC 3161 response, Rekor entry, Bitcoin block height or hash, DOI or other outside anchor that
  an S4 or S7 record names.

**Out of scope**: the lab's posts on social networks; its sites as served (they enter only as S8 captures); private
artifacts; branches other than main (the fork branch the 2026-12-03 post links is the lab's own copy); the truth of
any paper's findings.

---

## 4. Records and claims

### 4.1 Records

A record is one item of S1-S8: a commit, a pull request, a tag or release, a file in the tree, a PyPI release file, a
Zenodo record. A file in the tree makes only the claims its own bytes carry; who added it and when are claims of the
commit that added it (S1), not of the file.

### 4.2 The six kinds of claim

| kind | what it says | against whom | what it needs |
|---|---|---|---|
| INTEGRITY | these bytes are the bytes the record names | an outsider who did not make them | second-preimage resistance of the digest, or an unforged signature over the bytes |
| COMMITMENT | the author fixed these bytes before an event and did not swap them after | the author | (a) collision resistance of the digest, (b) a TIME_BY of the digest, (c) a TIME_AFTER of the event, with (b) earlier than (c) |
| ORIGIN | a named party (the lab, an account, a publisher) made or approved these bytes | anyone | a witness to the party |
| TIME_BY | these bytes, or their digest, existed by time T | anyone | a witness to the time |
| TIME_AFTER | these bytes were made no earlier than time T | the author | a witness that the bytes depend on something unknowable before T |
| ORDER | of two linked records, one was made before the other, as a hash chain states it | the author | collision resistance of the link's digest |

### 4.3 Claim-bearing elements (the extraction rule)

- **E1** a digest printed in a record beside the name of the bytes it covers (a path, a file name, a URL, "this
  file", a commit) gives one INTEGRITY claim. If the record also states that those bytes were fixed before an event
  (the words "sealed", "frozen", "preregistered", "before", or a line of a seal manifest), it gives one COMMITMENT
  claim too, whose event is the one stated.
- **E2** a signature over the record (attached, embedded, or in a file the record names: OpenPGP, SSH, X.509 or CMS, a
  Sigstore bundle, minisign or signify, a raw Ed25519 or ECDSA field, an SLH-DSA signature; for a commit, `%G?` other
  than `N`) is a witness to the record's ORIGIN claim and, where it covers a time, to its TIME_BY claim.
- **E3** a time stated for a record, by the record or by a witness of it (git author and committer dates, a pull
  request's `created_at` and `merged_at`, a release's `published_at`, a PyPI `upload_time`, a Zenodo publication
  date, a DataCite registration date, a "frozen at" or "signed on" line, an RFC 3161 response, an OpenTimestamps proof,
  an archive's capture or visit time), is a witness to the record's TIME_BY claim.
- **E4** an author or publisher stated for a record (a git author line, an account that opened or merged a pull
  request, a PyPI uploader or trusted publisher, a Zenodo creator) is a witness to its ORIGIN claim.
- **E5** a Bitcoin block hash, or a value derived from one, that the record's bytes depend on (a seed, a draw) gives
  one TIME_AFTER claim at that block's header time.
- **E6** a record that names the full digest of the record before it in a chain (a ledger line, a chained receipt)
  gives one ORDER claim per link.

Every record has at most one ORIGIN, one TIME_BY and one TIME_AFTER claim, each with all its witnesses; INTEGRITY and
COMMITMENT claims are one per printed digest; ORDER claims one per link. Commits have an ORIGIN and a TIME_BY claim
whether or not anything witnesses them (unwitnessed, they sit at OWN_WORD).

### 4.4 Not counted

A commit's parent links (under §2.3 every one sits at OWN_WORD in both settings and would only dilute the shares
[J]); a commit's id as integrity of itself (the id is its name); any claim about the world that a record's content
makes.

---

## 5. The ladder and the rule

### 5.1 Witness levels, strongest down

- **HASH**: checkable by the reader from bytes alone with §2.2's primitives (and, for INTEGRITY only, §2.3's
  second-preimage use of MD5 and SHA-1): a full digest that recomputes over the bytes it names; an SLH-DSA signature
  that verifies under a key whose own ORIGIN claim is REPLICATED or better; an OpenTimestamps proof that completes to
  a Bitcoin block header (a TIME_BY at that block's time); a Bitcoin block hash the bytes depend on (E5).
- **SIG**: a §2.1 signature that verifies today, under a key its signer publishes as its own.
- **REPLICATED**: two or more independent parties (§6) each hold, in a record dated by that party, the bytes, their
  full digest, or the statement the claim needs (an account, a time).
- **ONE_PARTY**: exactly one independent party holds it so.
- **OWN_WORD**: only the lab's own statement: an unsigned author line, a commit date, a sentence in a file, a
  shortened digest, a digest whose bytes are not available, a need resting on MD5 or SHA-1 collision resistance, an
  UNLISTED scheme.
- **BROKEN**: every witness of a need fails its own check today (a digest that does not recompute, a signature that
  does not verify, a proof that does not complete, two witnessed times in the wrong order). A failing witness is no
  witness: when a need has others, its level comes from them and the claim carries the mark BROKEN_WITNESS.

Order: HASH > SIG > REPLICATED > ONE_PARTY > OWN_WORD > BROKEN.

### 5.2 One claim, two settings

Each claim is classified twice:

- **TODAY**: §2.1's schemes still sound; every party record dated before the count counts.
- **AFTER_D**: every SIG witness is removed (it verifies for a forger's records too), and a party's record counts only
  if that party dated it before D.

In each setting, two mechanical rules give the claim's level:

1. **A need takes its best witness** (max over witnesses).
2. **A claim takes its worst need** (min over needs). INTEGRITY, ORIGIN, TIME_BY, TIME_AFTER and ORDER have one need
   each; COMMITMENT has three, (a)-(c) of §4.2, and if the best witnessed time of (b) is not earlier than the best
   witnessed time of (c), the claim is BROKEN.

### 5.3 Outcomes

From the AFTER_D level, in the public post's words:

| AFTER_D level | outcome |
|---|---|
| HASH | STANDS |
| REPLICATED | STANDS ONLY THROUGH REPLICATION |
| ONE_PARTY | RESTS ON ONE PARTY |
| OWN_WORD | RESTS ON OUR WORD |
| BROKEN | BROKEN NOW (its TODAY level is BROKEN too) |

### 5.4 Falls

A claim **FALLS** when its AFTER_D level is lower than its TODAY level. Every claim gets one outcome and one mark,
falls or not.

---

## 6. Independent parties

An independent party is an organisation outside the lab that the lab cannot instruct to change or delete its records,
and whose record of the matter is its own observation, not a copy of another party's. Named now: GitHub (its records
of events: pull requests, merges, accounts; its signature on merge commits is a SIG witness); PyPI; Zenodo; DataCite
(the DOI's registration date only); Software Heritage; the Internet Archive; Sigstore's public instance (a Rekor entry
is a ONE_PARTY record of Rekor once its signatures are set aside); a Bitcoin block explorer (for block data only, and
only beside the header chain). A party not named here counts if it meets the sentence above; the RESULT names it and
says why.

Never independent: the lab's accounts, forks, sites, artifacts and machines. The content of a GitHub repository is not
GitHub's observation (the lab can rewrite it); GitHub's records of events are. A party counts once per need however
many records it holds. An archive's copy of an OWN_WORD statement (an author line kept by Software Heritage) is still
OWN_WORD for ORIGIN; it is the archive's own observation only of the time it took the copy.

---

## 7. The blind check

- **The seat.** A second classifier who has not seen the main pass's labels, given only §§2, 4, 5 and 6 and Part II
  P2-P3 of this file, and, for each sampled claim, the record's bytes, its witnesses as P1 saved them, and the claim's
  kind and needs. The seat is named in the RESULT as a person or by model family (OD-3).
- **The draw.** After the main pass's claim list is complete and its sha256 is public (P4), the beacon is the Bitcoin
  block at the lowest height whose header time is at least six hours after the commit publishing that digest became
  public on GitHub, read from two explorers that must agree. For each of the six kinds, its claims are ordered by
  `sha256(beacon_hash_hex + ":" + claim_id)` ascending and the ten lowest are drawn (all of them where a kind has ten
  or fewer): at most 60 claims.
- **Order of seals.** The main pass's labels file has its sha256 public before the seat starts; the seat's answer file
  has its sha256 public before the two are compared.
- **Agreement.** A sampled claim agrees when both give the same TODAY level and the same AFTER_D level. With 60 drawn,
  54 agreeing is a share of 0.90, whose Wilson 95% interval is 0.7985 to 0.9534 (Wilson formula, z = 1.96, computed for
  this file); 53 is under the bar. The bar stays at a share of 0.90 when fewer than 60 are drawn.

---

## 8. The predictions

This file holds **exactly fourteen predictions, P1 to P14, numbered without gaps**. The lab makes no other prediction
about this drill anywhere; any other, sealed or anchored, is void (the count commitment of the lead's correction,
`MEM:` evidence-outlives-crypto-vision). Each carries the writer's probability, given before any record is classified,
and a refutation condition on the RESULT's counts. The RESULT prints the Brier score over the fourteen; no gate reads
it.

| # | prediction, in plain words | refuted if | p |
|---|---|---|---|
| P1 | No claim about who made anything stands after D: the lab signed nothing with a post-quantum key. | any ORIGIN claim is STANDS | 0.97 |
| P2 | Signatures carried authorship, and GitHub's own record is what is left of it: of the ORIGIN claims at SIG today, at least 90% rest on one party or less after D. | under 90% | 0.80 |
| P3 | Some of our evidence falls. | no claim FALLS | 0.98 |
| P4 | Most of it does not: at most a quarter of all claims fall. | over 25% of all claims FALL | 0.70 |
| P5 | Almost nothing proves its time by hashes alone: at most a tenth of TIME_BY claims stand. | over 10% of TIME_BY claims are STANDS | 0.85 |
| P6 | Preregistrations rest on GitHub's word or ours, not on mathematics or spread copies: at most a tenth of COMMITMENT claims stand or stand through replication. | over 10% are STANDS or STANDS ONLY THROUGH REPLICATION | 0.75 |
| P7 | Their weak leg was never cryptographic: at most a quarter of COMMITMENT claims fall. | over 25% of COMMITMENT claims FALL | 0.70 |
| P8 | Digests keep doing their job: at least 90% of INTEGRITY claims stand. | under 90% of INTEGRITY claims are STANDS | 0.70 |
| P9 | The drill finds damage that is ours, not quantum's: at least one claim is broken today. | no claim is BROKEN NOW | 0.60 |
| P10 | Every draw seeded by a Bitcoin block still proves it was made after that block. | any TIME_AFTER claim witnessed by a block hash is below STANDS | 0.85 |
| P11 | Releases: every PyPI file of styxx keeps its integrity (STANDS), and none keeps its authorship above one party after D. | any PyPI file's INTEGRITY below STANDS, or ORIGIN above RESTS ON ONE PARTY | 0.85 |
| P12 | Zenodo's checksums for the lab's deposits are MD5. | any Zenodo file checksum in S6 is not MD5 | 0.75 |
| P13 | The post-quantum verifier was published the classical way: every INTEGRITY claim in S7 stands, and no ORIGIN claim in S7 is above one party after D. | any S7 INTEGRITY claim below STANDS, or any S7 ORIGIN claim above RESTS ON ONE PARTY | 0.90 |
| P14 | Software Heritage holds at least one visit of the repository dated before D. | none | 0.60 |

The headline predictions, read by the gates of §10: P1 (G_ORIGIN), P5 (G_TIME), P6 (G_COMMIT).

---

## 9. Failures before successes

The RESULT (`papers/qday-drill/RESULT_qday_drill_<D as yyyy_mm_dd>.md`) prints in this order and no other:

1. this file's own seal: whether it was public before the count, the level of its own TIME_BY claim after D (HASH if
   its OpenTimestamps proof completed before D, else ONE_PARTY), and every deviation from this file, each item of
   §12 found included;
2. the verdict row of §10, with the blind check's agreement and the seat's family;
3. the refuted predictions, each with its counts;
4. BROKEN NOW, every claim listed;
5. FALLS, by kind, every claim listed;
6. RESTS ON OUR WORD, by kind;
7. RESTS ON ONE PARTY, by kind;
8. STANDS ONLY THROUGH REPLICATION, by kind;
9. STANDS, by kind;
10. the predictions that held, and the Brier score.

Any public text about the drill states items 3 to 5 before items 8 to 10, or links a page that does.

---

## 10. The gates block

```gates
{"gates": {"G_SEAL": {"metric": "result.sealed_in_order", "op": ">=", "value": 1,
                 "power_basis": "an order condition, not a sample: the drill means something only if the rule and the predictions were public before any record was classified, and the blind comparison was sealed in the order of section 7 (the decoy-key order of PREREG_tests_pass_ci_2026_11_02 l.633-635, applied to a classification): 1 when this file's blob at the signing commit was public on GitHub before the earliest classification in the main pass's log, the claim list's sha256 was public before the beacon block, the main labels' sha256 was public before the blind seat started, the seat's answers' sha256 was public before the comparison, and none of items (a) to (e) of section 12 occurred; else 0",
                 "metric_means": "1 if every seal of sections 7 and 14 came in order and no item (a)-(e) of section 12 occurred, else 0"},
           "G_INV": {"metric": "result.inventory_complete", "op": ">=", "value": 1,
                 "power_basis": "a census condition, not a sample: shares mean nothing over an inventory with silent holes; 1 when each of S1 to S8 has its command or address, its saved output and that output's sha256 in the RESULT, every record has a claims row (zero claims allowed, listed), and every source or record P1 could not read is listed with its error; else 0",
                 "metric_means": "1 if the inventory of section 3 is complete in that sense, else 0"},
           "G_BLIND": {"metric": "result.blind_agree_share", "op": ">=", "value": 0.9,
                 "power_basis": "the rule is meant to be applied the same way by a stranger; on the 60 claims of section 7 (ten per kind), 54 agreeing is 0.90 with a Wilson 95% interval of 0.7985 to 0.9534 (z = 1.96, computed for this file); under it, two careful readers of the same rule disagree on more than one claim in ten and no level count is a finding of the rule rather than of its reader; one seat, so agreement is a description of that seat and the RESULT names its family (OD-3)",
                 "metric_means": "share of sampled claims on which the blind seat gives the main pass's TODAY level and its AFTER_D level; 0.0 when no seat sat"},
           "G_ORIGIN": {"metric": "result.origin_hash_after_d", "op": "<=", "value": 0,
                 "power_basis": "a census of every ORIGIN claim in the frame, not a sample; the bar is prediction P1 itself: one ORIGIN claim at HASH after D refutes it",
                 "metric_means": "number of ORIGIN claims whose AFTER_D level is HASH"},
           "G_TIME": {"metric": "result.time_by_hash_after_d_share", "op": "<=", "value": 0.1,
                 "power_basis": "a census of every TIME_BY claim in the frame; the bar is prediction P5: a tenth of the record's times provable by hashes alone would mean the lab anchored far more than the writer believes (section 0.3)",
                 "metric_means": "share of TIME_BY claims whose AFTER_D level is HASH; 0.0 when there are none, with n printed beside it"},
           "G_COMMIT": {"metric": "result.commitment_replicated_or_better_after_d_share", "op": "<=", "value": 0.1,
                 "power_basis": "a census of every COMMITMENT claim in the frame; the bar is prediction P6: preregistrations whose fixing-before-data survives D by hashes or by spread copies would be over a tenth of them",
                 "metric_means": "share of COMMITMENT claims whose AFTER_D level is HASH or REPLICATED; 0.0 when there are none, with n printed beside it"}},
 "outcomes": [{"when": {"G_SEAL": false}, "verdict": "INVALID__not_sealed_in_order"},
              {"when": {"G_INV": false}, "verdict": "INVALID__inventory_incomplete"},
              {"when": {"G_BLIND": false}, "verdict": "INVALID__rule_not_applied_alike"},
              {"when": {"G_ORIGIN": true, "G_TIME": true, "G_COMMIT": true}, "verdict": "RAN__origin_held__time_held__commit_held"},
              {"when": {"G_ORIGIN": true, "G_TIME": true, "G_COMMIT": false}, "verdict": "RAN__origin_held__time_held__commit_refuted"},
              {"when": {"G_ORIGIN": true, "G_TIME": false, "G_COMMIT": true}, "verdict": "RAN__origin_held__time_refuted__commit_held"},
              {"when": {"G_ORIGIN": true, "G_TIME": false, "G_COMMIT": false}, "verdict": "RAN__origin_held__time_refuted__commit_refuted"},
              {"when": {"G_ORIGIN": false, "G_TIME": true, "G_COMMIT": true}, "verdict": "RAN__origin_refuted__time_held__commit_held"},
              {"when": {"G_ORIGIN": false, "G_TIME": true, "G_COMMIT": false}, "verdict": "RAN__origin_refuted__time_held__commit_refuted"},
              {"when": {"G_ORIGIN": false, "G_TIME": false, "G_COMMIT": true}, "verdict": "RAN__origin_refuted__time_refuted__commit_held"},
              {"when": {"G_ORIGIN": false, "G_TIME": false, "G_COMMIT": false}, "verdict": "RAN__origin_refuted__time_refuted__commit_refuted"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict, so a RAN row is reached only when G_SEAL,
G_INV and G_BLIND all hold.

---

## 11. Every outcome, both ways

- **INVALID__not_sealed_in_order.** No count is a finding. The RESULT's opening line says so; the public sentence
  "predictions get sealed in the repo before the count starts" was not kept, and the lab says that in the same place
  it said the sentence. A new drill needs a new PREREG.
- **INVALID__inventory_incomplete.** Counts print as partial and marked; no share is a finding.
- **INVALID__rule_not_applied_alike.** Counts print beside the disagreement table; no level is published as a
  finding; the rule is rewritten under a new PREREG.
- **A RAN row.** The counts publish in §9's order. Each "held" or "refuted" in the verdict names one headline
  prediction. `origin_refuted` means some authorship claim stands on hashes after D, which §0.3 says the writer does
  not expect: the RESULT says which claim and how, before anything else of item 3. `time_refuted` and
  `commit_refuted` mean the record proves more by hashes or spread copies than predicted: good for the lab, and printed
  after the failures like every other success.

---

## 12. What counts as a badly run drill

(a) a record classified, or a level written down, before this file is frozen; (b) the claim list changed after its
sha256 is public, other than by appending rows P1 missed, each marked LATE_ROW and printed in RESULT item 1; (c) a
prediction edited, added or removed after the freeze; (d) §§2-6 or Part II P2-P3 changed after the freeze for the main
verdict; (e) the blind seat shown the main pass's labels; (f) a source or record P1 could not read dropped without its
error listed; (g) a failure published after a success; (h) the count started more than 30 days after the freeze.

Items (a) to (e) set G_SEAL's metric to 0; (f) sets G_INV's to 0; (g) and (h) print in RESULT item 1 and leave the
verdict as it is.

---

## 13. Lock table

| item | fixed as |
|---|---|
| frame | `a3ba9e4d4b3ce41b60647b01658a2a5b3c51f88b` |
| scenario | §2 |
| sources | §3, S1-S8, the commands and addresses as written |
| rule | §§4-6 and Part II P2-P3 |
| predictions | §8: P1-P14, exactly fourteen |
| blind draw | §7: the beacon rule, ten per kind, `sha256(beacon_hash_hex + ":" + claim_id)` |
| gates | §10; its digest is the one `python -m styxx.prereg_ci lint` prints for this file at the signing commit |
| this file | the sha256 of its git blob at the signing commit, in `prereg-ci.seals.jsonl`, never inside this file |

---

## 14. Freeze, amendments, lateness

- **Freeze.** The operator's word is quoted under "Signature" in a commit that changes nothing else; that commit's
  blob is public on GitHub; the seal line is appended to `prereg-ci.seals.jsonl` by
  `python -m styxx.prereg_ci seal papers/qday-drill/PREREG_qday_drill_2026_12_05.md --commit <signing commit> --append`
  in the same branch. If the operator approves OD-2, the blob's sha256 is stamped with
  `python -m styxx.prereg_ci stamp papers/qday-drill/PREREG_qday_drill_2026_12_05.md --ots --go` at the freeze, and the
  count waits until the proof completes to a Bitcoin block header.
- **Amendments.** An `AMENDMENT_qday_drill_<date>.md` beside this file, sealed with `--amends` and `--seen`, naming what
  had been read. One made after the claim list is public cannot change §§2-8 for the main verdict; it may add a
  second verdict, labelled as amended.
- **Lateness.** The count starts within 30 days of the freeze; later, the RESULT says so in item 1 and the predictions
  are scored as made.

---

## 15. Decisions only the operator can make

- **OD-1** Sign and freeze: quote the word, push the branch or open the pull request.
- **OD-2** Stamp the seal with OpenTimestamps (it sends this file's sha256, and nothing else, to public calendar
  servers).
- **OD-3** The blind seat: a person outside the lab (preferred), a model of another family, or a fresh Claude session
  (last: the RESULT then says the agreement is within the writer's own model family, and that agreement between seats
  is a description, never validity, `M:papers/tests-pass-ci/PREREG_tests_pass_ci_2026_11_02.md` l.22-23).
- **OD-4** Each push of P4 and the publication of the RESULT and of any post about it.

Not decided here and not part of this drill: a lab SLH-DSA key, a key ceremony, countersigning old records (items 1
and 2 of the plan, `MEM:`).

---

## 16. Prior art

- **RFC 4998** (Evidence Record Syntax, 2007) and **RFC 6283** (its XML form, 2011): archive time-stamps renewed by
  re-hashing and re-stamping before an algorithm weakens. The thesis this drill tests on one lab's record is theirs;
  they assume a time-stamp authority's signature renewed in time, and the drill asks what holds where the renewal was
  never made.
- **OpenTimestamps**: SHA-256 commitments aggregated into Bitcoin transactions; its proofs rest on hashes and on the
  header chain's work, not on signatures, which is why §5.1 rates them HASH.
- **RFC 3161** (2001): time-stamp responses signed by an authority; SIG under §5.1.
- **Sigstore** (Fulcio, Rekor) and **PEP 740** attestations on PyPI: short-lived certificates and a transparency log
  whose entries and checkpoints are signed with classical keys; an inclusion proof is hash-based, but the checkpoint it
  ends in is signed.
- **Certificate Transparency** (RFC 6962, RFC 9162): the same structure for TLS certificates.
- **Software Heritage**: archives public source code under intrinsic, git-compatible identifiers; a holder under §6.
- **NIST IR 8547** (initial public draft, 2024) sets dates to deprecate and then disallow quantum-vulnerable
  signatures; **Git's SHA-256 object format** (from Git 2.29) answers §2.3 for repositories that adopt it.

What this drill adds is narrow: one lab's published record, classified claim by claim under a rule fixed in advance,
with predictions sealed before the count and failures published before successes. It claims no precedence.

---

## 17. What this PREREG does not say

- Nothing about whether any styxx result is true; only what its evidence proves about bytes, authorship and time.
- Nothing about when a cryptographically relevant quantum computer comes, or whether one comes.
- Nothing about the channel (TLS, DNS) or about availability (whether the bytes survive at all).
- It is not a security review of GitHub, PyPI, Zenodo, DataCite or Sigstore.
- It rates the Bitcoin header chain on §2.2's one assumption and does not model a quantum speed-up of mining.
- §2.3's treatment of MD5 and SHA-1 is the lab's choice. A reader who rates their second preimages as broken moves
  those INTEGRITY claims to OWN_WORD; the RESULT prints how many claims that would move.

---

# Part II — procedures

## P1. Enumerate

On D, for each of S1-S8, run each command or fetch each address once, with a 30-second timeout and at most three
tries; save each output under `papers/qday-drill/inventory/` with its sha256; record every failure with its exit code
or HTTP status. GitHub is read through `gh api` with read access only. Nothing is written to any outside service.

## P2. Claims

For each record, list its claim-bearing elements by E1-E6 and its claims by §4.3. Elements with a fixed form are
listed by machine: commit signature status and dates (S1), pull request fields (S2), PyPI digests and upload times
(S5), Zenodo checksums and dates (S6), full digests matching `\b[0-9a-f]{64}\b` within 200 characters of a path or a
file name. Everything else is listed by reading, and each row read by hand carries the line number of its element.
Claim id: `<source>:<record id>:<kind>:<n>`. The list is a JSONL file whose sha256 is made public (P4) before the
beacon block.

## P3. Classify

For each claim, list its needs (§5.2), each need's witnesses, and each witness's level in each setting; compute the
two levels by the two rules. Checks: digests are recomputed over the bytes as the frame stores them
(`git show a3ba9e4d:<path>`); signatures with the scheme's standard tool (`git verify-commit`, `gpg --verify`,
`ssh-keygen -Y verify`, `pypi-attestations verify` or `sigstore verify`, `ots verify`, `openssl ts -verify`). A
witness that could not be checked (the tool absent, the file missing) counts as absent and is listed as UNCHECKED.

## P4. The order of publication

Each step's file has its sha256 committed and pushed, on the operator's word, before the next step starts: the claim
list; then, after the beacon block, the main pass's labels; then the blind seat's answers; then the comparison, the
receipt and the RESULT.

## P5. The blind seat

Inputs as §7. Output: one JSONL row per sampled claim, `{"claim_id", "today", "after_d"}`, with levels from §5.1. The
seat sees no other file of the repository and no row of the main pass.

## P6. The receipt

`papers/qday-drill/result_qday_drill.json` names this file as its PREREG and records the verdict, the gates map and the
gates digest as `prereg-ci` reads them, and under `result`: `sealed_in_order`, `inventory_complete`,
`blind_agree_share`, `origin_hash_after_d`, `time_by_hash_after_d_share`,
`commitment_replicated_or_better_after_d_share`; the count of claims by kind and outcome, and of FALLS by kind; n per
kind; each prediction P1-P14 with `held` true or false; and the Brier score.

## P7. Cost

One counting run by one agent with network reads, expected to take under a day of agent time [J]; the operator's part
is OD-1 to OD-4.
