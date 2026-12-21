# RESULT: telepathy v1, told nothing. A search given two distance matrices and no design carries the word across families 0.776 of the time on the June words and 0.777 on the August bank

Fathom Lab, 2026-12-21. Scored against `PREREG_telepathy_v1_landmarks_2026_12_21.md`, sealed at commit
`9aacdb1c` (seal line 8 of `prereg-ci.seals.jsonl`) and pushed before the run. Receipt:
`receipt_landmarks.json`. One run, 1599 seconds on 4 CPU cores, numpy only, from committed arrays: the June
arrays (`../telepathy_reps.npz`) and five banks of `papers/disjoint-worlds`. No model was loaded and
nothing was collected. One lab, one machine, written by an AI agent working for the lab. Outside reruns: 0.

## verdict: `TOLD_NOTHING__passes_on_both_word_sets`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. Both controls held: June's 90 rows
were re-derived exactly, and the search recovered every model's anchors from its own copy in a hidden order
at 1.0, for all ten June models and all five August models.

The search reads two anchor distance matrices and nothing else: no word, no label, no number of groups, no
group sizes. Means over cross-family ordered pairs:

| word set | pairs | anchors, probes | chance | June's finder | **this search** | the true dictionary | share of the true dictionary's value |
|---|---|---|---|---|---|---|---|
| J, the June words | 80 | 96, 96 | 0.0104 | 0.1441 | **0.7757** | 0.8322 | 0.932 |
| A, the August bank | 16 | 392, 70 | 0.0143 | 0.4955 | **0.7768** | 0.8482 | 0.916 |

(the receiver picks the sent word, top-1)

- **Gates.** J: 0.7757 against a bar of 0.4161. A: 0.916 of the true dictionary's value against a bar of
  0.5; gain over June's finder 0.2812 against a bar of above 0; against 1000 broken channels p = 0.000999,
  the smallest the draw count allows (broken mean 0.0130, largest 0.0295).
- **Sign tests.** J: all 40 unordered pairs better than under June's finder, none worse. A: all 8 unordered
  pairs better, none worse, p = 0.0078; all 16 ordered pairs better.
- **Top-5.** J 0.9387, A 0.9625.

## the June words: what the hint was worth

Told that the anchors come in 8 groups of 12, the earlier search scored 0.7949 and found 0.8906 of the
dictionary. Told nothing, this one scores 0.7757 and finds 0.8444. The hint was worth 0.019 of top-1.
Pair by pair the told search is ahead in 42 of 80, behind in 18, level in 20.

- The search tried 4, 6, 8, 12 and 16 groups and kept the dictionary that agreed best. In 75 of 80 pairs
  that dictionary came from 8 groups, the true design, which it was never given; in 5 it came from 12.
- 78 of 80 pairs clear the 0.4161 bar on their own. The two that do not are Phi-3.5-mini to gpt2 (0.2500)
  and Phi-3.5-mini to gpt2-large (0.3750). The six lowest pairs all involve Phi-3.5-mini.
- 6 of 80 dictionaries are right in all 96 anchors (the told search: 24). Median 0.844, lowest 0.635.
- In 2 of 80 pairs the search's dictionary scores above the true one on agreement and is not the true one
  (the told search: 11).

## the August bank: the clean side

The bank's extraction has no bare-word template (each concept is read at the last token of whole
sentences; the November erratum cleared the extractor), so the caution that sits on every June number does
not sit on this row.

| sender to receiver | June's finder | this search | true dictionary | anchors paired right (June's; search) |
|---|---|---|---|---|
| Llama-3.2-3B to gemma-2-2b | 0.9714 | 0.9857 | 0.9857 | 0.6913; 0.9541 |
| gemma-2-2b to Llama-3.2-3B | 0.9286 | 0.9857 | 0.9857 | 0.6913; 0.8776 |
| Llama-3.2-1B to gemma-2-2b | 0.9000 | 0.9571 | 0.9571 | 0.4515; 0.8954 |
| gemma-2-2b to Llama-3.2-1B | 0.8571 | 0.9000 | 0.9000 | 0.4515; 0.8648 |
| Llama-3.2-3B to Qwen2.5-1.5B | 0.5286 | 0.7857 | 0.8143 | 0.1964; 0.6454 |
| Qwen2.5-1.5B to Llama-3.2-3B | 0.5429 | 0.9000 | 0.9286 | 0.1964; 0.7423 |
| Llama-3.2-1B to Qwen2.5-1.5B | 0.7286 | 0.8429 | 0.9000 | 0.2500; 0.4796 |
| Qwen2.5-1.5B to Llama-3.2-1B | 0.6571 | 0.7143 | 0.9000 | 0.2500; 0.4413 |
| Llama-3.2-3B to Qwen2.5-3B | 0.1286 | 0.5857 | 0.7000 | 0.0383; 0.3622 |
| Qwen2.5-3B to Llama-3.2-3B | 0.1143 | 0.7857 | 0.8714 | 0.0383; 0.5842 |
| Llama-3.2-1B to Qwen2.5-3B | 0.1857 | 0.6857 | 0.7286 | 0.0918; 0.5000 |
| Qwen2.5-3B to Llama-3.2-1B | 0.1571 | 0.6714 | 0.8143 | 0.0918; 0.4541 |
| gemma-2-2b to Qwen2.5-1.5B | 0.3000 | 0.7000 | 0.7857 | 0.1224; 0.5383 |
| Qwen2.5-1.5B to gemma-2-2b | 0.3000 | 0.8143 | 0.8714 | 0.1224; 0.6811 |
| gemma-2-2b to Qwen2.5-3B | 0.3571 | 0.5571 | 0.6429 | 0.0791; 0.3673 |
| Qwen2.5-3B to gemma-2-2b | 0.2714 | 0.5571 | 0.7857 | 0.0791; 0.2959 |

- **Llama and gemma were nearly solved already.** June's finder decodes 0.9143 there (4 pairs); the search
  reaches the true dictionary's 0.9571 in all four. The gain is in the Qwen pairs: Llama with Qwen, 8
  pairs, 0.3804 to 0.7464 (true dictionary 0.8322); gemma with Qwen, 4 pairs, 0.3071 to 0.6571 (0.7714).
- **The message survives a dictionary that is far from right.** Across the 16 pairs the search pairs
  0.6052 of the 392 anchors with the right word (June's finder 0.2401; lowest pair 0.2959), and none of the
  16 dictionaries is right in every anchor. Yet the receiver's top-1 is 0.916 of what the true dictionary
  delivers. With 392 anchors a word swapped for a near neighbour costs the message little.
- **Which group count won** on the bank, which has no design: 16 in 8 pairs, 12 in 4, 8 in 4.
- In no pair did the search's dictionary outscore the true one on agreement.

### beside the August reads (a different method; not a like-for-like comparison)

`b34v3_result.json` scored three pairs from Llama-3.2-3B on the same 70 probes. Its read was a trained map
fitted on pairs discovered without labels; this is a relational message with nothing fitted.

| Llama-3.2-3B to | b34v3 pairs discovered right | b34v3 read | this search, anchors paired right | this search, top-1 |
|---|---|---|---|---|
| Llama-3.2-1B (same family) | 0.7959 | 0.6857 | 0.8827 | 0.9429 |
| gemma-2-2b | 0.5918 | 0.5714 | 0.9541 | 0.9857 |
| Qwen2.5-1.5B | 0.0536 | 0.1429 | 0.6454 | 0.7857 |

`b35b_result.json`, with Qwen2.5-3B as the source, was INVALID in August because its discovery found
nothing (0.0). Here Qwen2.5-3B as sender reaches Llama-3.2-3B at 0.7857, Llama-3.2-1B at 0.6714 and
gemma-2-2b at 0.5571.

## reported, gating nothing

- **Same-family pairs** (the development pairs, in new hidden orders; not a result). June words, 10 pairs:
  top-1 0.9792 against June's 0.4625, dictionary 0.9677 against 0.3500. August bank, 4 pairs: top-1 0.9179
  against 0.7786, dictionary 0.8355 against 0.3865.
- **Agreement of the two distance matrices at the dictionary** (search; true). J 0.8789; 0.8907. A 0.8741;
  0.8909.
- In no cross-family pair of either word set was June's own dictionary the one returned.
- The search took about 8 seconds per pair on 96 anchors and about 205 seconds per pair on 392.

## what this does not show

- **Anything about the June words on clean arrays.** The J row is read from the June arrays, exposed for 7
  of 10 models by the lab's own census. `PREREG_telepathy_v1_clean_reps_2026_12_21.md` is sealed and was
  sent to a machine with the models; it had not produced a receipt when this was written. The A row does
  not depend on it.
- **Fresh probes on the bank.** The 70 August probes are the concepts the lab's August reads were scored
  on, several times. This search fits nothing on them, but they are not fresh, and the bank's selection is
  unrecorded (`ADDENDUM_battery_and_holdout_limits_2026_09_01.md`, limits 1 and 2).
- **An open set.** The receiver picks among 96 or 70 candidates it already holds. A word outside the
  candidate list cannot be received.
- **Word sets without group structure.** On made-up points with no groups the search does worse than
  June's finder (`made_up_landmarks.txt`: 0.03 against 0.10 and 0.06). Both real word sets have structure.
- **That a pair can tell from the inside whether its dictionary is right.** Agreement does not certify a
  dictionary (`checks_after_run.json`), and every accuracy here was read with the true pairing in hand.
- **Independence from its development.** Settings were fixed before the search touched any model's arrays;
  the same-family pairs of both sets were seen once before the seal; the earlier studies' cross-family
  numbers for June's finder and for the told search on the June words had been seen.
- **Sentences, people, or models outside these.** Single words and short concepts; five families on the
  June words, three on the bank; one hand wrote the plan, the code and this file.
