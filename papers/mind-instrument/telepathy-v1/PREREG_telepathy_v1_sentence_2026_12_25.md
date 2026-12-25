# PREREG: telepathy v1, sentences. A model reads "the barrel was pushed by the fox today" and sends the one state it formed. Can another model say who did what to whom, with new nouns, new sentences and six models no telepathy study has read?

status: frozen 2026-12-25 (UTC), before any model was run on any text of this plan. No array this plan scores exists
yet. What was seen is listed under "what was seen before this seal". Every file the study runs is listed under "locked
files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container with no torch, no transformers and no access to
the model hub. The extraction has to run on the machine that holds the models; the scoring is numpy only and
runs anywhere. Outside reruns: 0.

## why

The phrase study (`RESULT_telepathy_v1_phrase_2026_12_25.md`) got both words of "a hammer and a rose together" across, in
order, 0.479 of the time. Two things it says it does not show: that it holds on phrases new to this work, and that it
holds for sentences, where the words stand in a relation. A third is that its test models had been the test before. This
plan asks all three at once: new nouns, whole sentences, and six models this line of work has never opened.

**The trap this plan is built around.** In "the fox pushed the barrel" the one who acts is also the one named first. A
receiver that only knows which noun came first would look as if it knew who acted. So every event is told twice, once
in each voice, and in the passive the one who acts is named last. A receiver that goes by position alone gets the
passive exactly the wrong way round.

## the texts

`sentence_set.py` (locked) fixes them.

- **Shared events, 768** (one of them drawn twice), among the 192 anchor nouns of two of the forward test's word sets,
  with 16 verbs, each event in both voices: 1,536 tellings. The receiver is told, for each, which of its anchors acted,
  which was acted on, the verb and the voice.
- **Test events, 192**, among **96 new nouns** (eight hand-written kinds: court, trade, toy, weapon, container, jewelry,
  beast, creature), each in both voices: 384 messages. None of the 96 is in any word set, bank or battery of the earlier
  studies. They are the easy part taken away: the drawn words, which came back best in every earlier study, are not used.
- The state is read on " today", the last word, which is neither noun nor the verb, at 0.66 of the depth. It is averaged
  over four wordings of the same telling. The state of one single pass is kept beside it.

## the models

**The test: six fresh models.** gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b (the base model) and
mamba-1.4b, at the revisions in `extract_sentences.py` (locked). No study in this folder has read any of them. The author
picked them on 2026-12-25 from a list of what the laptop holds, by name and family, before seeing any state of any of
them, one a family so that all 30 ordered pairs cross families. OPT-125m was on the list and left out: its recorded
weights look to be in the old format that kept deepseek-coder from loading. Other papers of this lab have read some of
the six on other questions. **They are fresh, not foreign:** five of the six have a relative (same maker or same line)
among the fifteen models read before; bloom has none.

**The practice models: the nine** of the earlier studies. They choose the form of the receiver and nothing else.

**The six set aside in the earlier studies** (gemma-2-2b, gpt2, gpt2-large, pythia-410m, SmolLM2-1.7B, TinyLlama-1.1B) are
read too, and reported beside the fresh six. They gate nothing. If they do well and the fresh six do not, that
points at the models and not at the sentences.

**Nothing is downloaded.** At least 5 of the fresh six and 7 of the nine practice models must be present, or the run is
`INVALID`. None is substituted. gemma-3 overflows in float16 (the laptop session reports the same), so it is
read in float32; every other model is read in float16 as before.

The dictionaries between the fresh six are found by the scorer, with the forward test's search and settings, from each
model's distances among its own anchor words. The words' names are not used.

## the receiver

`telepathy_sentence.py` (locked): the phrase receiver, given parts for who acts, who is acted on, the verb and the voice.
The sender fits nothing and sends distances to its own states for the shared tellings. The receiver finds its own nouns
through the found dictionary, fits how a telling's place depends on its parts, weighs directions by its own measured
errors, and scores every (who, whom) among its 288 other nouns, 82,656 ordered pairs, with every verb and either voice.
**It is not told the verb or the voice of a message.**

How a noun may enter is a menu of four: by what it does, separately in each voice (`apart`); by what it does, the same
in both (`roles`); by where it is named (`order`); all three (`mixed`). **No person picks one.** The runner scores all
four on the 64 cross-family pairs among the practice models and reads every gate with the best one. Ridge, floor, folds
and the weights of the verb and voice parts are fixed in the locked file: the first three are the phrase study's, the
last three were set by hand and tried on made-up data only.

## what the words mean

- **both**: the one who acts and the one acted on are both named, in their right roles.
- **turned**: the same two nouns, the wrong way round.
- **right way**: both / (both + turned). Of the messages whose two nouns were found, how many have the roles right.

## the decision

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "the states belong with the stored word states only if the same models, layers and numerics are read again: 24 stored words a model at a cosine of at least 0.999; and a receiver with a wrong dictionary, or with the shared events' nouns dealt out wrongly, must read nothing",
                      "metric_means": "1 if the texts are the plan's, every present earlier model's 24 control words match the committed arrays at a cosine of at least 0.999 (the fresh models have none to match), shapes are right, at least 5 fresh and 7 practice models are present, and the wrong dictionary and the wrong tellings each give at most 0.01 of events right on the fresh models; else 0"},
           "G_home": {"metric": "result.home.fresh.both", "op": ">=", "value": 0.5,
                      "power_basis": "6 models of 384 messages; the phrase study read 0.751 at home on two hand-written words; chance one in 82,656",
                      "metric_means": "fresh models, each reading its own states: mean share of messages with both nouns named in their right roles"},
           "G_both": {"metric": "result.fresh.both", "op": ">=", "value": 0.25,
                      "power_basis": "30 ordered pairs of 384 messages; the phrase study read 0.370 on two hand-written words across other pairs; 0.25 is the bar the two-word study set for a whole pair and missed",
                      "metric_means": "fresh models, two different families: mean share of messages with both nouns named in their right roles"},
           "G_who": {"metric": "result.fresh.passive_right_way", "op": ">=", "value": 0.9,
                     "power_basis": "a receiver that goes by position alone scores 0 here and one that ignores roles 0.5; the mean is over 30 ordered pairs",
                     "metric_means": "fresh models, two different families, passive tellings: of the messages whose two nouns are both named, the share with the one who acts named as the one who acts"},
           "G_verb": {"metric": "result.fresh.verb", "op": ">=", "value": 0.5,
                      "power_basis": "16 verbs in equal parts, so a guess is right 0.0625 of the time",
                      "metric_means": "fresh models, two different families: mean share of messages whose verb is named right"},
           "G_every": {"metric": "result.fresh.both_min", "op": ">=", "value": 0.1,
                       "power_basis": "the lowest of the 30 ordered pairs; chance one in 82,656",
                       "metric_means": "fresh models, two different families: the lowest ordered pair's share of messages with both nouns in their right roles"},
           "G_chorus": {"metric": "result.chorus.fresh.both", "op": ">=", "value": 0.5,
                        "power_basis": "6 receivers of 384 messages, five senders of other families each; the phrase study read 0.665 on two hand-written words with four senders",
                        "metric_means": "fresh receivers hearing the other fresh models, five when all are present, that read the same telling: mean share of messages with both nouns named in their right roles"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__extraction_or_inputs"},
              {"when": {"G_home": true, "G_both": true, "G_who": true, "G_verb": true, "G_every": true, "G_chorus": true},
               "verdict": "SENTENCE__who_did_what_to_whom_crosses__new_nouns__new_models__every_pair__a_chorus_carries_half"},
              {"when": {"G_both": true, "G_who": true, "G_verb": true},
               "verdict": "SENTENCE__who_did_what_to_whom_crosses__new_nouns__new_models"},
              {"when": {"G_both": true, "G_who": true},
               "verdict": "SENTENCE__who_did_it_to_whom_crosses__the_verb_does_not"},
              {"when": {"G_both": true},
               "verdict": "SENTENCE__the_two_nouns_cross__who_acted_is_not_safe"},
              {"when": {"G_home": true, "G_who": true, "G_chorus": true},
               "verdict": "SENTENCE__held_at_home__one_sender_is_not_enough__a_chorus_is"},
              {"when": {"G_home": true},
               "verdict": "SENTENCE__held_at_home__it_does_not_cross"},
              {"when": {}, "verdict": "SENTENCE__a_reading_of_lists_does_not_carry_to_sentences"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate,
whichever row is reached.

## reported, gating nothing

- **Role or position?** The receiver learns from the shared tellings of one voice only and reads test messages of the
  other, given only the average place of the other voice. Read as: right way at or over 0.75, the state marks a noun by
  what it does; at or under 0.25, by where it stands; between, both or neither can be said. Read for each direction, on
  the fresh pairs. A receiver that sees both voices can get the roles right by reading position and voice together,
  so the gates do not answer this.
- **Spelling instead of meaning.** The same messages and the same receiver, with its own nouns replaced by their letters
  (runs of one to three) and the true dictionary given to it. If this comes near the main reading, the letters of a word
  could carry the result and "meaning" is not the word for it. Another session of the lab raised the question.
- One pass in place of the mean of four wordings; both voices apart; all four forms on the practice models;
  how much of each found dictionary is right; every reading on the six older set-aside models.

## what each row would and would not license

- **who_did_what_to_whom_crosses**: one state a small model formed on reading a short sentence tells another model who
  acted, on whom, and (when the row says so) what they did, about nouns and models new to this work. It does **not**
  license: that a message usually arrives; that the state marks roles as such, which the reported test speaks to;
  sentences of other shapes, longer texts or an open vocabulary; verbs that are not among the 16 shared ones; large
  models; that the sender's own dictionary is needed for the verb, which the shared tellings teach directly.
- **the_verb_does_not / who_acted_is_not_safe**: what the claim loses, in those words.
- **held_at_home rows**: the state holds the event for the model that made it, and one other model, or any, does not get it.
- **does_not_carry**: a loss, shipped as one. Either this state holds little of the event or this receiver cannot find it;
  the run would not say which.
- **INVALID**: no other number is read.

## the author's prior, written before the extraction

| gate | chance it holds | what the author expects |
|---|---|---|
| G_home | 0.60 | 0.4 to 0.75. More shared tellings than the phrase study had, but three things to hold and fewer wordings |
| G_both | 0.45 | 0.10 to 0.45 |
| G_who | 0.75 | if the voice is read, near 1 |
| G_verb | 0.80 | 0.5 to 0.95 |
| G_every | 0.35 | the lowest pair holds bloom or mamba |
| G_chorus | 0.55 | 0.35 to 0.75 |
| the top row | 0.25 | |
| any "crosses" row | 0.42 | |

Role or position: the author gives 0.55 to position, 0.2 to role and 0.25 to neither, in each direction.

## what was seen before this seal

- Everything in this folder, the phrase receipt and its after-run checks included: the receiver this one
  grew from has been read on all fifteen models, the set-aside six among them, on other texts.
- The texts of this plan, as text. No model has been run on them.
- The new receiver and the whole scorer on made-up data only.
- The names, sizes and revisions of the models the laptop holds, as a list.
- By its own report, relayed to the author after the six were picked: the laptop session has opened some of the six to
  see whether they load (Qwen3-0.6B and bloom-560m open, OPT-125m does not, gemma-3 overflows in float16). It gave no
  other value.
- Not seen: any state of any model for any text of this plan, or for any of the 96 new nouns; any state of any of the
  six fresh models for anything, by the author.

## known limits, written before the run

- Five of the six fresh models have a relative among those read before, and all six are small.
- The receiver and its settings grew out of studies that read the older fifteen.
- The receiver learns from 1,536 shared tellings whose parts it is told. That is supervision, and a large handshake.
- It knows the shape of the sentence and that two different nouns are in it. It picks from a closed list: the 288 nouns and words it
  holds besides its anchors, and 16 verbs. It never writes a word of its own.
- The events are odd ("the catapult joined the bison today"). They were drawn by seed so that a noun says nothing about
  what it does or whom it meets. A likelier world would be easier to guess in.
- Each noun is acted on and acts equally often, and the passive has "was" and "by" in it. Which of the two the state
  goes by, this plan does not separate.
- The two mamba models are read one block deeper than the others; one of them is in the test.
- Twenty-one small models, one extraction on one machine, one lab, hand-written nouns.

## rules for the run

On the laptop, from the repository root, at this plan's commit, with LF line ends (`git -c core.autocrlf=false`), nothing
upgraded and nothing downloaded:

1. `python papers/mind-instrument/telepathy-v1/extract_sentences.py --check`. It opens each model, reads one event of
   nouns in no word set, and prints the projected time. All twenty-one should open. A fresh model that does not open
   stays out, and the run goes on if five are left.
2. `python papers/mind-instrument/telepathy-v1/extract_sentences.py --out DIR`, with DIR outside the checkout. If it
   stops, the same command goes on from the last finished model. A model that failed may be tried again the same way;
   the attempts are reported. `--accept-missing` only if it cannot be made to run.
3. `DIR/sentence_shared.npz`, `DIR/sentence_test.npz`, `DIR/sentence_words.npz` and `DIR/extract_sentences_meta.json` are
   committed into this folder as written, whatever they hold. **No value in them is looked at and nothing is scored on the
   laptop.** The commit message lists everything done there between the seal and the run.

Then, anywhere: one run of `python papers/mind-instrument/telepathy-v1/run_sentence.py`, unmodified, writes
`receipt_sentence.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it
says.

Any change to a locked file, a bar, a seed, the menu or the fresh models is an amendment, sealed with
`prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_sentence.py` `a4b6c62b28aefe1484cd9c98cc7573b48395466dd957292acb9d078eaa9e3e2e`
- `telepathy_sentence.py` `15e46b34eba40d455184837ea483cc587419d14c59356f68c0c82497656b4ff0`
- `telepathy_phrase.py` `4e6ed89016db68286fdf2e03e1d6fc4a169eddfaa8597fd2031c6fa85a1bda30`
- `sentence_set.py` `c2855215d81d93ca0b3e4ce7d33ee0668a01b973886a33c60d7d91879dbb2c7c`
- `extract_sentences.py` `fe80c0b6d613a7fc22bcf551e939fb294cf3285912dd44695e32369f95da35b9`
- `extract_pairs_own.py` `9e3ad6474d3b25254aaa842249790d849197e3928ba35fcd00c39ef8e666a000`
- `extract_reps_clean.py` `fd52834589d69975022cbb1d285acbb51e23313d39189c4d2dfed526bac44800`
- `own_pairs.py` `0e6eadb503b3690f33c92018c3e6eac6ba3ea8b2b733d017d59e6274f721f484`
- `fresh_words.py` `861e4b9637118936a2deb8f2fba4cabd5aa722b4c371bf0c30a530f1bcda0ca1`
- `run_blend.py` `818cd7422523a736c0626dc84f11587fa5e7ad5ce003a779bafe370019563db9`
- `run_nolist.py` `80163c0700ef3c4388a7e66aab93aed90ed634f50e1e13cf277ce56b18a0a150`
- `run_interpreter.py` `402a8317c6867fe6be5ed5d83bb41e89807f34ef4340766ff943289da995b829`
- `run_forward.py` `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The committed arrays it reads: `reps_fresh.npz`, `reps_clean.npz`, `dictionaries_forward.npz` and
`extract_fresh_meta.json`, as on main. The receipt records the sha256 of each array file and of the four new files.

## the checks behind this seal

`run_sentence.py --smoke` (made-up "models", code check only) wrote verdict `INVALID__smoke`. In that world a noun's part
follows mostly what it does and partly where it stands. The runner kept `mixed`; 0.994 of events came back right between
the made-up fresh models, 0.900 from a single pass, none with a wrong dictionary or wrong tellings. The menu's `order`
read 0.752. The verb came back with a wrong dictionary too: the shared tellings teach it without any noun, so G_verb says
nothing about nouns. That smoke ran before the spelling reading was added.

The whole path, laptop script to receipt, was also rehearsed with 21 stand-in readers under the real models' names (random
vectors a word, a fading trace of the words before), spelling included, with two of the four forms. The first rehearsal
read nothing on the older models because the stand-ins numbered their words differently on a second start; with that
fixed, two of the older models read at home and two older pairs gave 0.92 to 0.98. Spelling read 0.000 there, as it must
where a word's vector is random. None of these numbers says anything about a real model.
