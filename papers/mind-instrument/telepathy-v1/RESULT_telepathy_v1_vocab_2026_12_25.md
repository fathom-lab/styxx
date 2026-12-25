# RESULT: telepathy v1, a whole vocabulary. A model reads one of 5,175 words and sends 288 distances. A model of another family, never matched with it by hand, names the exact word 0.953 of the time, and 0.605 of the time from 32 bytes. Six result gates of six

Fathom Lab, 2026-12-25 (UTC). Scored against `PREREG_telepathy_v1_vocab_2026_12_25.md`, sealed at commit `abdbf2e1`
(seal line 22) and pushed by 2026-12-25T06:30:03Z. The laptop read the models from 08:25Z to 08:34Z; the run was started
here at about 09:29Z. Receipt: `receipt_vocab.json`. One run, 502 seconds, numpy only. One lab, one extraction, written by
an AI agent working for the lab. Outside reruns: 0.

**How fresh the test is.** 4,791 of the 5,175 words had not been read in this line of work. The six test models had not
been read by any study in this folder before the sentence study, which used them on other texts the same morning. The
receiver was fixed on other models.

## verdict: `VOCAB__a_word_crosses_out_of_five_thousand__every_pair__in_32_bytes_too__more_than_spelling`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: every model names all of its own
words, a receiver with its dictionary shuffled names 0.0002 (chance 0.0002), and the 24 control words match.

| gate | reading | bar | |
|---|---|---|---|
| two families, the exact word out of 5,175 | 0.953 | 0.5 | **true** |
| the lowest of the 30 ordered pairs | 0.854 | 0.2 | **true** |
| the word is among the first ten | 0.996 | 0.75 | **true** |
| the exact word, from a 32-byte message | 0.605 | 0.25 | **true** |
| above a receiver that knows only spelling | 0.769 | 0.3 | **true** |
| five senders of other families | 0.989 | 0.8 | **true** |

The gates are read on gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, 155,250 messages.

## 1. what that means, in plain words

One model reads "hammer" in a few short frames. It does not send the word, or its state. It sends how far that state is
from its states for 288 other words. The other model is told which three lists of 96 those words are, and not which is
which; it works out the matching itself from the distances among them, and gets 0.869 of it right. Then it says which of
5,175 words the first one read. It is right 19 times in 20.

- **The length of the list hardly matters.** On shorter lists drawn from the same words: 0.992 of 288, 0.982 of 1,000, 0.969
  of 2,500, 0.953 of 5,175.
- **The misses are close.** The commonest are `fifth` for `fourth`, `authorised` for `authorized`, `organisation` for
  `organization`, `rumours` for `rumors`, `awesome` for `amazing`, `uncommon` for `unusual`.
- With the true matching in place of the found one: 0.972.
- The older six set-aside models: 0.974, lowest 0.898, 0.758 from 32 bytes.

## 2. how much is spelling

A receiver that knows its words only by their letters, and is *given* the true matching, names 0.184 and has the word in
its first ten 0.444 of the time. So a word's letters do show in these states, more than the author expected (0.02 to 0.2,
at the top of the range), and they are far from enough. That control is one simple way of knowing spelling. A better one
could do better, and it was not tried. Another session of the lab is building one.

## 3. what still costs

- **The matching is not free.** It takes 288 shared words and a table of distances at full precision, once per pair. The 32
  bytes are per word after that.
- **Fewer shared words cost a lot**: 0.897 with 192, 0.759 with 96, 0.575 with 64, 0.247 with 32, 0.073 with 16.
- **32 bytes loses a third** of what full messages carry, and the lowest pair falls to 0.337.

## 4. checks after the run (`checks_after_vocab.py`, not gated)

The gated readings counted again by separate code: 0.953 whole, lowest 0.854, 0.605 in 32 bytes. No pair differs.

## 5. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_name | 0.70 | 0.4 to 0.85 | true; 0.953, above the range |
| G_every | 0.65 | the lowest pair holds bloom | true; 0.854, and the pair is gemma-3-1b to Qwen3-0.6B |
| G_near | 0.70 | 0.65 to 0.95 | true; 0.996, above the range |
| G_short | 0.60 | 0.15 to 0.5 | true; 0.605, above the range |
| G_spell | 0.75 | spelling alone 0.02 to 0.2 | true; spelling alone 0.184 |
| G_chorus | 0.75 | 0.75 to 0.98 | true; 0.989, above the range |
| the top row | 0.45 | | yes |

The author was too low four times.

## 6. what this licenses, and what it does not

It licenses this: between these twelve small models, how a word lies among 288 shared words is enough for one model to say
which of 5,175 words another read, without being matched by hand.

It does **not** license:

- **an open vocabulary.** The receiver ranks words it is given. It does not produce one.
- that anything like a thought in use has crossed. This is a model's average state for one word on its own. The sentence
  study, scored the same morning, shows how much harder a sentence is.
- that the models understand each other, or that this happens unless somebody builds the receiver.
- large models, other languages, words outside this list.

## 7. disclosures

- The laptop's record of the run is in the message of commit `35a36b19`: all twelve models read, one start, nothing
  downloaded, no array opened. That is its own account.
- The sentence study's result was known, in part, when this run was started. Nothing here depended on it: every file was
  sealed before.
- Of the 5,175 words, 288 were read by the older models in earlier studies and 96 are the sentence study's nouns, read by
  all twelve a few hours before. The plan says 4,887 pool words are new; that count takes in those 96 nouns by mistake,
  and 4,791 is right. On the 288 hand-written nouns alone the fresh models read 0.927, on the rest 0.954.

## rerunning it

`python papers/mind-instrument/telepathy-v1/rerun.py --only vocab`, about 9 minutes on 4 cores, no GPU.
