# PREREG: telepathy v1, the hub. Is a crowd of models a better interlocutor than any one of them? A new model joins a shared geometry built with no labels by models of other families

status: frozen 2026-12-21, after the four studies beside it ran (`RESULT_telepathy_v1_2026_12_21.md`,
`..._search_...`, `..._landmarks_...`, `..._vote_...`) and before any hub was built from any real model's
arrays. What was seen is listed under "what was seen before this seal". Every file the study runs is listed
under "locked files" with its sha256.

One lab, one machine (a cloud container: 4 CPU cores, 15 GB, no GPU, numpy 2.5.3, no scipy, no torch).
Written by an AI agent working for the lab. Outside reruns: 0.

## why

So far every dictionary was between two models. The told-nothing search finds it from the two models'
anchor distances; the network vote then corrects and certifies it. Both treat the other model as the thing
to be matched.

If the models' geometries are noisy views of something shared, the thing to match is not another model but
the average of many. Each model's own quirks should wash out of the average, and the average should be
closer to a new model than any single model is. That is a claim with consequences that can fail:

1. a model that joins the crowd's consensus should get **better dictionaries to every member** than it gets
   by pairing with each member directly;
2. it should align to the consensus **better than to its best single partner**;
3. the consensus should get easier to join **as more models are in it**.

If the families' geometries differ in ways that do not average out, none of the three need hold.

## the hub (`telepathy_hub.py`, `run_hub.py`)

For each model in turn, the **newcomer**, the **crowd** is every model of every *other* family, so nothing
of the newcomer's family is in the hub it joins. The crowd is put in a seeded random order.

1. **The crowd's dictionaries are the sealed ones**: the pairwise dictionaries the told-nothing search
   found in `receipt_landmarks.json`, found again with the same seeds and checked against that receipt row
   for row. No dictionary that involves the newcomer is used to build the hub.
2. **Vote.** The crowd's members vote among themselves (`telepathy_vote.vote`, private orders), and every
   member is read into the first member's order through its voted dictionary.
3. **Join once more.** Each member finds a new dictionary, by the told-nothing search, between its own
   anchor distances and the consensus of the other members, and that replaces its voted one.
4. **The hub** is the mean of the members' anchor distances, each divided by its mean and read in the
   common order through the member's dictionary.
5. **The newcomer joins** by one told-nothing search between its anchor distances and the hub's. Both
   sides of every search are in hidden orders.
6. The newcomer's dictionary to a member is the **route**: newcomer to hub, then hub to member.

Nothing reads a label. The newcomer costs one search, whatever the size of the crowd.

On the June words the same is done for crowds cut to their first 1, 2, 3, 5 and 7 members (a crowd of 1 is
a single model and the join is a plain pairwise search). The crowd is 7 models for the three Qwens, 8 for
the two Llamas and the two GPT-2s, 9 for Phi-3.5-mini, gemma-2-2b and pythia-410m. On the August bank only
the full crowd is built: 4 models for gemma-2-2b, 3 for each Llama and each Qwen.

Seed 20261225. The run also writes `dictionaries_landmarks.npz`, the 110 sealed dictionaries as found
again, so later work need not search for them a third time.

## the decision

```gates
{"gates": {"G_recon": {"metric": "result.recon.ok", "op": ">=", "value": 1,
                       "power_basis": "the crowd's dictionaries are the sealed ones only if all 110 rows of receipt_landmarks.json are found again exactly",
                       "metric_means": "1 if every ordered pair's dictionary accuracy and top-1, both word sets, equals its row in receipt_landmarks.json, else 0"},
           "G_J": {"metric": "result.J.route_top1_gain", "op": ">", "value": 0.0,
                   "power_basis": "160 routes (each of the 80 cross-family ordered pairs of the June words, once with each end as the newcomer); the sign test over the ten newcomers is reported and the mean decides",
                   "metric_means": "mean top-1 of June's message between a newcomer and each member of its crowd, both directions, through the route over the hub, minus the same mean through the sealed pairwise dictionaries"},
           "G_A": {"metric": "result.A.route_top1_gain", "op": ">", "value": 0.0,
                   "power_basis": "32 routes on the August bank, whose extraction the November erratum cleared; five newcomers, crowds of 3 or 4, so the mean decides and the sign test is reported",
                   "metric_means": "the same difference on the August bank"},
           "G_best": {"metric": "result.J.join_minus_best_single", "op": ">", "value": 0.0,
                      "power_basis": "ten newcomers on the June words; on made-up networks the join beat the best single partner in 4 of 8 newcomers, tied in 1, lost in 3, and by 0.030 on average, so this gate can fail",
                      "metric_means": "mean over the ten June newcomers of the share of the newcomer's anchors paired right by its join to the full hub, minus the largest share paired right by any of its sealed pairwise dictionaries to a single member of its crowd"}},
 "outcomes": [{"when": {"G_recon": false}, "verdict": "INVALID__dictionaries_not_reproduced"},
              {"when": {"G_J": true, "G_A": true, "G_best": true}, "verdict": "HUB__crowd_beats_pairing_on_both_word_sets__and_the_best_single_partner"},
              {"when": {"G_J": true, "G_A": true, "G_best": false}, "verdict": "HUB__crowd_beats_pairing_on_both_word_sets__not_the_best_single_partner"},
              {"when": {"G_J": true, "G_A": false, "G_best": true}, "verdict": "HUB__crowd_beats_pairing_on_the_june_words_only__and_the_best_single_partner"},
              {"when": {"G_J": true, "G_A": false, "G_best": false}, "verdict": "HUB__crowd_beats_pairing_on_the_june_words_only__not_the_best_single_partner"},
              {"when": {"G_J": false, "G_A": true, "G_best": true}, "verdict": "HUB__crowd_beats_pairing_on_the_august_bank_only__and_the_best_single_partner"},
              {"when": {"G_J": false, "G_A": true, "G_best": false}, "verdict": "HUB__crowd_beats_pairing_on_the_august_bank_only__not_the_best_single_partner"},
              {"when": {"G_J": false, "G_A": false, "G_best": true}, "verdict": "HUB__crowd_does_not_beat_pairing__join_beats_the_best_single_partner"},
              {"when": {}, "verdict": "HUB__crowd_does_not_beat_pairing"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict.

## what each part would and would not license

- **crowd_beats_pairing** (on a word set): a model that never met the crowd gets better dictionaries to
  its members by joining their consensus once than by searching against each of them. It would not say the
  routes beat the *voted* dictionaries of the fifth study, which let the newcomer vote too; both are
  reported side by side.
- **and_the_best_single_partner**: on the June words the newcomer aligns to the consensus of other
  families better than to the single model it aligns to best. That is the form of "the average is closer
  than any one" this study can test. It would not show a shared geometry beyond these ten models, 96 words
  and one extraction, and the June arrays carry the November erratum's caution.
- Every **not / does_not** row ships as written. If the crowd does not beat pairing on either word set,
  the consensus is not a better interlocutor here and the hub is only a cheaper route.
- **INVALID**: no other number is read.

Reported in full, gating nothing: per newcomer, its join accuracy to the full hub, its mean and best
pairwise accuracy, the members' own accuracy in the hub, and top-1 through the hub, the pairwise and the
true dictionaries; **the join accuracy by hub size on the June words (1, 2, 3, 5, 7, full)**; per route,
top-1 and dictionary accuracy both ways; the sign tests; the fifth study's voted top-1 beside the hub's.

## the author's prior, written before the run

The routes will beat pairing on the June words: the crowd's dictionaries are 0.84 right before the vote
and the made-up networks gained under worse conditions. The August bank is less sure: crowds of 3 and 4,
members' dictionaries 0.61 right, and the bank's Qwen pairs are its weak ones, so a Llama newcomer's crowd
of gemma and two Qwens may be a blurred hub. Beating the best single partner is the open one. On made-up
data it held in 4 of 8 newcomers and it failed on the code check's made-up worlds; a real newcomer's best
partner may simply be closer to it than any average of other families. The author expects this gate to fail.

## what was seen before this seal

- Everything in the four receipts beside this plan and their RESULTs, including the accuracy of every
  dictionary the crowds are built from and the voted dictionaries' top-1.
- `made_up_hub.py`, output in `made_up_hub.txt`, on the made-up networks of `made_up_vote.py`:
  - Part 1, dropped: a crowd that builds its hub by joining one at a time. A newcomer joined the full hub
    right on 0.72, 0.68, 0.80 and 0.90 of its anchors, against 0.80, 0.67, 0.67 and 0.83 for the hub of one;
    the members themselves were right on 0.67 to 0.83. Unreliable, and worse than the build below in 3 of 4.
  - Part 2, the ceiling: under the *true* dictionaries the newcomer joined the consensus of nine better
    than a single model in 8 of 8 cases (for example 0.83 to 0.98, 0.56 to 0.80, 0.54 to 0.71).
  - Part 3, the build used here: the newcomer joined the hub right on 0.885, 0.719, 0.854, 0.896 (even
    groups) and 0.771, 0.625, 0.604, 0.781 (uneven) of its anchors. Its mean pairwise accuracy was 0.767,
    0.601, 0.591, 0.744 and 0.676, 0.509, 0.478, 0.622: above in 8 of 8. Its best single partner gave 0.917,
    0.719, 0.677, 0.865 and 0.781, 0.656, 0.542, 0.740: above in 4, level in 1, below in 3. Members' own
    accuracy in the hub rose with the extra join in 7 of 8 (for example 0.664 to 0.718).
- The code check on made-up worlds (`run_hub.py --smoke`, ten made-up "models" of equal noise): top-1
  through the hub 0.917 against 0.898 through pairwise dictionaries, 9 of 10 newcomers better; **the join
  did not beat the best single partner there** (0.905 against 0.931; 3 of 10 newcomers above it); join
  accuracy by hub size 0.849, 0.839, 0.818, 0.898, 0.902, 0.905 for sizes 1, 2, 3, 5, 7 and full.
- The design was chosen on those made-up networks: building from voted dictionaries and one more join per
  member. No setting of the search or the vote was changed.
- Not seen: any consensus of real models' distances; any join of a real model to a hub; any route.

## known limits, written before the run

- June-word numbers are on arrays exposed to the bare-word template for 7 of 10 models; the sealed
  re-extraction had not run. The August bank is clean, with five models and probes that are not fresh.
- A crowd of other families still contains families with several members (three Qwens, two Llamas, two
  GPT-2s), which agree with each other more than with the rest; the hub leans toward them.
- Building the hub this way costs the crowd its pairwise searches. Only the newcomer's join is cheap.
- Closed set, single words, one lab, one machine, as in the studies beside this one.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_hub.py`, unmodified, writes
  `receipt_hub.json` and `dictionaries_landmarks.npz`. A run that crashes is rerun whole. The receipt is
  committed whatever it says.
- Any change to a locked file, a setting, a bar or the arrays is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `telepathy_hub.py` `e3bef123b786f622f338cff85fd2bfc3f58b5db7996cee453241a7102a2c5c89`
- `run_hub.py` `3200812ff7a9b62840512b1c41c2cb449f685b98f5c0385eea98f79c9f0bffa7`
- `telepathy_vote.py` `2a171a40a50995d16775cd5252dd2b3042140c9648f6e03a7bdd8490b37fcb6d`
- `run_vote.py` `27c37a8bb3e86b59fbbd930056968195562a40ffc56e6131369a5157ae86bdba`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The smoke check behind this seal (`run_hub.py --smoke`: made-up "models" in both word sets, code check
only; run before a last edit to a docstring in `telepathy_hub.py`) wrote verdict `INVALID__smoke`. Its
numbers are listed above; they test the code paths and say nothing about any real model.
