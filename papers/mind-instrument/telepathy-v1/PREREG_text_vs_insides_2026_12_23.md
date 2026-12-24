# PREREG: text against insides. Does what a language model says about word meaning line up with its own hidden states more than with the hidden states of other models?

status: written 2026-12-23 and 2026-12-24 UTC (review rounds 5 to 9) and sealed before any word of the word sets J, N or R
went through the text arm, the layer extraction or the steering of this experiment. The G-PRE tables and run
facts of section 5, the G-EQ outcome and the locked-files lines of section 6 were filled from files by the
lead's fill tool after the made-up-data check G-PRE ended, and before the seal. In that check no bar blocked and
no bar failed, and no G-EQ bound met its rule, so the G-EQ gate is dropped (section 5). This plan does not pass
the lab's plan lint (one kind of finding, VERDICTS_REPEATED; section 3). Every number below was read from a
file named in its section: a code constant of the locked files, the sealed model table, a pilot meta file, or
the lead's validation tables. Those tables are two files: V1_final.txt (sha256
`5747bd7fcf6f87cfd015a4f155f1a2906a1d473f6a21f333b1374f5dc5abbfcf`) and V1_sealed_layout.txt (sha256
`d941d36023f52b938ea2311fb63a56ba918172c891a1d0eaf023f0dd3e502920`). Both are kept outside the repository,
and the seal does not pin them; section (k) of each lists its input files with their sha256. The seal commit
holds this plan, the ten tvi scripts, `tvi_sealed_table.json`, `tvi_gpre.json` and the rows the lab's checks
need (README rows). The seal, the run and the result are local commits on the branch papers/text-vs-insides:
no push, no pull request, no network time stamp. Until the branch is pushed, the order "sealed before run" is
shown only by this machine's git history and file times; nothing outside the machine attests it. Ruling names
(a letter and a number, such as A6, B4, D1 or R1) refer to the lead's written rulings of review rounds 1 to 6.
They are not in the sealed commit. Where a ruling is cited, the rule it sets is stated in words. Paths are
relative to the repository root.

One lab. Written by an AI agent working for the lab. Outside reruns: 0.

## 1. the question

Each model answers forced-choice questions about word similarity in text ("which of A or B is closer in
meaning to x?", "how similar are a and b, 1 to 7?"). From the answers we build a text record per model and word
set: one number per word pair. Separately we read the hidden states of the same words from 20 models. The
question is whether a model's text record matches the geometry of its OWN hidden states better than the
geometry of other models' hidden states. That is asked after removing what all models share, what a model
family shares, surface features of the words, and the known model-level traits (instruction tuning, size,
reliability).

Three readings are tested apart. The join asks whether the text record and the hidden geometry can be put in
register at all (part A). The own axis asks whether the own cell lies above other cells (parts B, C, E). The
causal reading asks whether moving a hidden state along the model's own direction moves its answer (part D).
A null is reported as a null.

How part A and part E are computed, in one sentence each. Part A gives each text record's word-pair matrix
and each hidden matrix to the lab's told-nothing search, which must find which word is which without labels;
G1 and G1R count how often it finds the right word, on pairs of a text model and a hidden model of different
families only. Part E fits each record's cells on blocks of predictors by cross-fitted R2 and asks whether
the share added by the model's own hidden vector, divided by the record's reliability, stays under a sealed
bound. No bound was sealed: G-EQ was dropped before the seal (section 5), so part E is computed and recorded
but gates nothing in this run.

### terms

- text record: one number per word pair, built from one model's answers on one word set (section 2).
- anchors and probes: each set has 96 anchors and 96 probes. The text arm reads the anchors only. The hidden
  extraction reads all 192 words, as the lab's extractor does; G0H compares every word with the stored arrays.
- June words (J) and August bank: J is the lab's earlier set of 16 hand-written categories. The August bank is
  a word list of the lab's earlier work (`papers/disjoint-worlds/run_g0clear.py`), kept out of R by its draw.
- family, sibling, twin: a family is one maker's model line (column family of the model table). A model's
  siblings are the other models of its family. A twin pair is the instruct model and the base model of one
  size (pairs 1 to 5).
- own cell, sibling cell, off-family cell: for text model m and hidden model k, the cell (m, k) is own when
  k = m, sibling when k is in m's family, off-family otherwise.
- read layer: hidden index max(1, int(0.66 L)) of a model with L layers.
- label head, label mass: the answer is read from the next-token logits of the label tokens (A, B, or 1 to 7);
  the label mass is the summed probability of those tokens.
- Q1, Q2: two forms of a text record. Q2 (within-kind ranks on J and N; double-centred ranks on R) feeds
  part B. Q1 (whole matrices) feeds part A.
- X0: five surface covariates per word pair (section 2).
- told-nothing search, dictionary: the search of the locked `run_forward.py` matches the words of one matrix
  to the words of another without being told which is which and returns a permutation. A dictionary holds the
  stored results of such searches between hidden matrices (`dictionaries_forward.npz`).
- impostor: a word-pair matrix with no model in it: kind blocks (0 within a kind, 1 across, small jitter),
  character-trigram distance, or word-length gap. G1 and G1R need the records to beat the best impostor.
- pool, full span: pool(k) is every hidden model that passed stage 2 and lies outside the family of column k;
  the full span is all their hidden vectors used together as controls (section 3).
- R3, E: R3 is the residual model of section 3; E is the cell statistic P minus the R3 fit.
- rho_t, own/rho_t: rho_t is a record's split-half reliability (rel_margin); own/rho_t is part E's own share
  divided by it.
- l*, matched depth: at look 2 each cell uses the layer l* chosen on J; pool columns are then read at the
  same relative depth.
- Gamma, g: part D. Gamma of an item is the change of the answer margin when the query state is pushed toward
  w_pos minus the change when it is pushed toward w_neg,
  at the 0.66 layer and a = 0.25. Each change is the half difference of a push of +a and one of -a. For a
  candidate word w of an item with options b and c, g(w) =
  |u_w - u_c| - |u_w - u_b| in the model's own unit states: how much closer w lies to b than to c. The GC2
  coefficient is the slope of the answer change on g, with item fixed effects and the trigram and length gaps
  as controls.
- t123, t4567: the two template halves (templates 1 to 3 and 4 to 7) used for the hidden reliabilities.
- CLASS, LIMIT, FAMILY, POWER (V1, section 4): CLASS worlds have no own part and lie inside the span of R3 by
  construction (bars apply). LIMIT worlds hold structure that R3 may not span (no bar). FAMILY worlds hold a
  family or twin part and no own part. POWER worlds hold an own part.
- test part: the permutation or crossover part of a gate alone, without its bootstrap leg.
- seen and fixed noise (V1): seen noise is drawn again in every bootstrap replicate; fixed noise is not.
- card (G-PRE): one made-up world fed to the real scorer (section 5).

### the word sets

Three locked sets of 96 anchors and 96 probes each, from `papers/mind-instrument/telepathy-v1/fresh_words.py`
(sha256 of each list, one word to a line, held in `tvi_common.WORDS_SHA256` and checked on every load):

- **J**: the lab's June words (16 hand-written categories); 8 kinds of 12 anchors.
- **N**: 16 hand-written categories not in J; a seeded draw made 8 of them anchors; 8 kinds of 12 anchors.
- **R**: 192 words drawn by seed from `papers/disjoint-worlds/concept_pool.json` after removing J, the August
  bank, the pool's own 462-word battery and N; no kinds; the leading 96 drawn are anchors. The list is held
  as a literal in `fresh_words.py`; `fresh_words.derive_drawn` builds it again from the pool.

The text arm reads the 96 anchors of each set. The hidden extraction reads all 192 words. The three sets hold
576 distinct words (checked by `tvi_common.check_words`). Exemplar words in the prompts (river, lake, pillow,
kayak, canoe, tractor, glad, happy, angry, fast, quick, heavy) are none of the 576; the reserve rule maps none
of them (`EXEMPLAR_MAP` is empty).

### the models

The sealed model table is `papers/mind-instrument/telepathy-v1/tvi_sealed_table.json`, sha256
`9eef0ea2714d90f177c3cab68c90f634489451e27f43cdd0b0227a9e4e710896`. It was built by `tvi_build_table.py` from
the pilot on the smoke set S only (cut `[]`; the table field `made_up_words_only: true` keeps the code's name
for that set: see below). 20 hidden models; 18 text models in 9
text families. Columns: index (used in every seed list), twin pair and role, the instruct covariate, depth L,
read layer max(1, int(0.66 L)), text arm, text dtype, text batch, uncached text arm, layers dtype, loader per
dtype, steering (D2) with its batch. All from the table and `tvi_common.MODELS`.

| # | key | family | twin | instruct | layers L | read layer | text arm | text dtype | text batch | uncached | layers dtype | loader | steering (batch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Qwen2.5-0.5B | qwen2.5 | 1 instruct | +1 | 24 | 15 | yes | float16 | 64 | no | float16 | float16: lean | no |
| 1 | Qwen2.5-0.5B-base | qwen2.5 | 1 base | -1 | 24 | 15 | yes | float16 | 64 | no | float16 | float16: lean | no |
| 2 | Qwen2.5-1.5B | qwen2.5 | 2 instruct | +1 | 28 | 18 | yes | float16 | 64 | no | float16 | float16: lean | yes (32) |
| 3 | Qwen2.5-1.5B-base | qwen2.5 | 2 base | -1 | 28 | 18 | yes | float16 | 64 | no | float16 | float16: lean | no |
| 4 | Qwen2.5-3B | qwen2.5 | 3 instruct | +1 | 36 | 23 | yes | float16 | 32 | yes | float16 | float16: lean | no |
| 5 | Qwen2.5-3B-base | qwen2.5 | 3 base | -1 | 36 | 23 | yes | float16 | 32 | no | float16 | float16: lean | no |
| 6 | Llama-3.2-1B | llama3.2 | 4 instruct | +1 | 16 | 10 | yes | float16 | 64 | no | float16 | float16: lean | yes (32) |
| 7 | Llama-3.2-1B-base | llama3.2 | 4 base | -1 | 16 | 10 | yes | float16 | 64 | no | float16 | float16: lean | no |
| 8 | Llama-3.2-3B | llama3.2 | 5 instruct | +1 | 28 | 18 | yes | float16 | 16 | no | float16 | float16: lean | no |
| 9 | Llama-3.2-3B-base | llama3.2 | 5 base | -1 | 28 | 18 | yes | float16 | 16 | no | float16 | float16: lean | no |
| 10 | Phi-3.5-mini | phi | - | +1 | 32 | 21 | no | - | - | - | float16 | float16: lean | no |
| 11 | gemma-2-2b | gemma | - | +1 | 26 | 17 | yes | float16 | 64 | yes | float16 | float16: lean | no |
| 12 | gpt2 | gpt2 | - | -1 | 12 | 7 | yes | float32 | 64 | no | float16 | float16: lean, float32: lean | no |
| 13 | gpt2-large | gpt2 | - | -1 | 36 | 23 | yes | float32 | 32 | no | float16 | float16: lean, float32: lean | no |
| 14 | pythia-410m | pythia | - | -1 | 24 | 15 | yes | float32 | 64 | no | float16 | float16: lean, float32: lean | no |
| 15 | SmolLM2-1.7B | smollm | - | -1 | 24 | 15 | yes | float16 | 64 | no | float16 | float16: lean | yes (32) |
| 16 | TinyLlama-1.1B | tinyllama | - | +1 | 22 | 14 | yes | float16 | 64 | no | float16 | float16: lean | no |
| 17 | OLMo-2-1B | olmo | - | -1 | 16 | 10 | yes | float16 | 64 | no | float16 | float16: lean | no |
| 18 | granite-3.1-2b | granite | - | +1 | 40 | 26 | yes | float16 | 64 | yes | float16 | float16: lean | yes (32) |
| 19 | mamba-790m | mamba | - | -1 | 48 | 31 | no | - | - | - | float16 | float16: standard | no |

- Phi-3.5-mini is hidden-only. Ruling B4 keeps its text arm only at 50 prompts per second or more over at least
  1000 pilot prompts (`PHI_MIN_PROMPTS_PER_S`, `PHI_MIN_PROMPTS`). The pilot ran 2552 smoke-set prompts at 2.3
  per second (batch trial: 25.1, 2.6 and 1.5 per second at batch 4, 8 and 16). Its float16 label logits reached
  70.5 against the bar of 64 (`LABEL_LOGIT_F32_BAR`); float32 for it does not fit this card. Ruling M3 applies
  the speed bar before the dtype check, so it is hidden-only and the dtype check does not apply to it.
- mamba-790m is hidden-only by design (no text arm in the model table). It uses the standard loader (the lean
  loader refuses it: its class keeps some weights in float32).
- Families with more than one model: qwen2.5 (6), llama3.2 (4), gpt2 (2). Every other family has one model.
- Twin pairs (an instruct model and its base): 1 Qwen2.5-0.5B, 2 Qwen2.5-1.5B, 3 Qwen2.5-3B, 4 Llama-3.2-1B,
  5 Llama-3.2-3B.
- G2 needs at least 8 text families with an own cell on each gated set (`G2_MIN_FAMILIES` = 8). With 9 text
  families, the loss of two families on a gated set makes G2 untestable.

The pilot words (ruling P2a). Every pilot ran on the code's smoke set S (`tvi_common.SMOKE_KINDS`): 24
ordinary English words in two kinds of 12 (vegetables, colours). This plan calls them smoke words. None of them
is in J, N or R, and none is an exemplar; this is checked by `tvi_common.check_words`. No word of J, N or R has
passed through the text arm, the layers stage or the steering stage of this experiment. A code comment and the
table field `made_up_words_only` call the smoke words made-up; they are not nonsense strings. In this plan
"made-up" means simulated only: the V1 worlds (section 4) and the G-PRE cards (section 5).

Pilot facts per model (smoke set S only; `pilot_text` rows of the sealed table). They describe the apparatus
on the smoke words and predict nothing about J, N or R:

| key | prompts | prompts per s | median label mass | valid rate | max abs label logit | cache check max diff | halvings |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 2552 | 764.3 | 0.993 | 1.000 | 26.6 | 0.03125 | 0 |
| Qwen2.5-0.5B-base | 2552 | 913.4 | 0.963 | 1.000 | 24.9 | 0.03125 | 0 |
| Qwen2.5-1.5B | 2552 | 475.8 | 0.993 | 1.000 | 32.2 | 0.04688 | 0 |
| Qwen2.5-1.5B-base | 2552 | 470.3 | 0.981 | 1.000 | 28.6 | 0.03125 | 0 |
| Qwen2.5-3B | 2552 | 41.7 | 0.997 | 0.837 | 44.1 | 0.125 | 0 |
| Qwen2.5-3B-base | 2552 | 250.0 | 0.985 | 1.000 | 28.6 | 0.03125 | 1 |
| Llama-3.2-1B | 2552 | 641.7 | 0.985 | 1.000 | 33.2 | 0.03125 | 0 |
| Llama-3.2-1B-base | 2552 | 612.7 | 0.989 | 1.000 | 32.4 | 0.03125 | 0 |
| Llama-3.2-3B | 2552 | 208.0 | 0.996 | 0.993 | 28.1 | 0.03125 | 0 |
| Llama-3.2-3B-base | 2552 | 202.5 | 0.973 | 0.902 | 28.4 | 0.03125 | 0 |
| Phi-3.5-mini | 2552 | 2.3 | 0.799 | 0.626 | 70.5 | skipped (uncached) | 0 |
| gemma-2-2b | 2552 | 48.2 | 0.982 | 0.969 | 22.3 | skipped (uncached) | 0 |
| gpt2 | 2552 | 1465.4 | 0.907 | 1.000 | 159.9 | 0.0001068 | 0 |
| gpt2-large | 2552 | 257.8 | 0.899 | 1.000 | 14.4 | 2.766e-05 | 0 |
| pythia-410m | 2552 | 562.2 | 0.885 | 1.000 | 21.5 | 0.0005054 | 0 |
| SmolLM2-1.7B | 2552 | 385.5 | 0.908 | 1.000 | 23.9 | 0.01562 | 0 |
| TinyLlama-1.1B | 2552 | 529.2 | 0.903 | 1.000 | 21.1 | 0.03125 | 0 |
| OLMo-2-1B | 2552 | 554.5 | 0.962 | 1.000 | 8.1 | 0.009766 | 0 |
| granite-3.1-2b | 2552 | 34.5 | 0.991 | 0.775 | 34.4 | 0.1406 | 0 |
| mamba-790m | - | - | - | - | - | - | - |

Two text arms run uncached by the table because their cache check exceeded the tolerance 0.05
(`tvi_elicit.CACHE_TOL`): Qwen2.5-3B (0.125) and granite-3.1-2b (0.1406); gemma-2-2b runs uncached by rule
(`UNCACHED_TEXT`). In the pilot the text arm of Qwen2.5-3B-base ran out of memory under its cap at batch 64 and
halved to 32 (an event in its meta); the table's batch for it is 32. On the smoke words the valid rate of
Qwen2.5-3B (0.837) and granite-3.1-2b (0.775) was under the G0T bar of 0.90; Llama-3.2-3B-base was at 0.902.
If the same holds on a gated set, that record does not enter there (section 3).

A risk to G2 that the pilot shows. granite-3.1-2b is the only model of its family. If its record fails G0T on
N or on R, that set has 8 text families. With 8 families the smallest sign-flip p is 1/256 = 0.0039, and the
next is 2/256 = 0.0078, above the level 0.005. G2 can then pass on that set only if every family mean is above
0. The loss of one more family there makes G2 untestable.

## 2. what is run

Every GPU stage runs one model per invocation, in sealed mode (`--prereg PLAN`). Before any forward pass it
checks the plan's seal line and locked-file lines (`tvi_common.assert_sealed`), the sealed table bytes against
the plan's line (read once, ruling S6), and the tokenizer files' sha256 and snapshot id. It also checks the
label rule and label ids per form, the loader the table names for that model and dtype, the sha256 of
config.json, and the weights sha256 (rulings B5, S1, S2). A command-line value that differs from the table is
an error. Every GPU stage writes a meta.json with the locked files' sha256, the loader, the weights sha256 and the
GPU memory cap. The CPU stages (prompts, records) write their own meta files without a GPU cap.

### the text arm (`tvi_prompts.py`, `tvi_elicit.py`, `tvi_records.py`)

Forms (`tvi_common.FORMS`):

- T1, T2: triplets. "Which word is closer in meaning to x? A: a B: b". Inside each kind of 12: every query x
  and every pair of its 11 kindmates as options: 8 kinds x 12 queries x 55 pairs = 5280 triplets
  (`tvi_prompts.N_TRIPLETS`), each in T1 and in T2. Option order per triplet is drawn from the seed (stratum
  triplet_order); T2 swaps the options of T1.
- R1, R2: ratings 1 to 7 over all 4560 anchor pairs (`N_PAIRS`), each in R1 and in R2 (order drawn from the
  seed, stratum rating_order).
- C1, C2: calibration. T1 and T2 with the query replaced by "N/A" (`CAL_QUERY`), over the 528 within-kind
  pairs (`N_CAL`), 2 forms x 2 exemplar blocks x 2 orders = 8 prompts per pair.
- Prompts per set: J and N 23904 each, R 9120 (ratings only; R has no kinds) (`tvi_prompts.BUDGET`).
- Two exemplar blocks for the triplet forms (`BLOCKS` alpha, beta). Block alpha holds four solved examples
  (river: lake or pillow, answer A; kayak: tractor or canoe, B; glad: angry or happy, B; fast: quick or heavy,
  A); beta swaps the options and the answer. For each query and form, 28 of the 55 option pairs get alpha and
  27 beta (`ALPHA_PER_QUERY`, a seeded permutation, stratum exemplar_block). The rating forms hold four solved
  rating examples.
- The answer is read from the next-token logits at the label head (labels A, B or 1 to 7; the per-model label
  rule and ids are sealed in the table). A prompt is valid when its label mass is at least 0.5
  (`tvi_records.MASS_MIN`).

Record construction (`tvi_records.record_set`):

- Triplet margin = logit(A) - logit(B), minus the mean raw margin of its (form, block) group over valid prompts
  (the position-mean step), minus the calibration margin of the same option pair, form and block,
  sign-aligned to the lower option. In the position-mean step a group with fewer than 20 valid prompts
  (`POS_MIN_VALID`) keeps 0 and is flagged. The
  triplet's margin is the mean over its valid prompts; p = sigmoid(margin). Directed distance
  delta(x, y) = 1 - mean over z of p(x; y, z); the cell value is the mean of the two directions.
- Rating cell = 7 - mean expected rating over valid prompts (expected rating = sum k p_k / sum p_k over the
  seven digit labels).
- A word whose valid rate is under 0.8 (`WORD_VALID_MIN`) has its cells set missing.
- Q2 cells (part B input): J and N: the 528 within-kind cells of the triplet distance, ranked and z-scored
  within each kind. R: the 4560 rating cells, double-centred over the 96 words and ranked.
- Split-half reliability (`rel_margin`): Spearman-Brown of the Spearman correlation between the T1 half and
  the T2 half (R1 and R2 on R); 0.0 when the half correlation is 0 or below.
- G0T per record and set: median label mass >= 0.5, valid rate >= 0.90, rel_margin >= 0.4 on J and N and
  >= 0.5 on R (`REL_MIN`). The global Q2 cell set keeps cells finite in every entering record; while it keeps
  under 80% of cells (`COMMON_MIN_FRAC`), the record with most missing cells leaves.
- Q1 (part A input): within each kind the rating values are reordered by the triplet distance (J, N); R uses
  the ratings. A record whose Q1 needs more than 10% imputed cells (`Q1_IMPUTE_MAX`) leaves Q1.
- X0, five surface covariates per cell: character-trigram distance, length gap, token-count gap, same last
  sub-token, shared sub-token ids (`tvi_records.x0`).

### the layer extraction (`tvi_extract_layers.py`)

The lab's extractor conventions (`extract_reps_clean.py`, locked): templates 1 to 7 of the lab's eight (the bare
word template is dropped), batch 1, default special tokens, the last position. Each state is cast to float32
and unit-normalised, then averaged over templates; hidden indices 1 to L-1. Halves t123 and t4567 give the
reliabilities; a repeat pass of 24 rows (`REPEAT_ROWS`) gives the G0H control; the read layer is
max(1, int(0.66 L)). Weights run in
float16 (`LAYERS_DTYPE`). For mamba-790m the depth is index / L (ruling B8). Stored models (the 15 that have
arrays in `reps_clean.npz` or `reps_fresh.npz`) are compared word by word with those arrays.

### the steering part (`tvi_steer.py`, part D)

Four models (`D2_KEYS`): Qwen2.5-1.5B and Llama-3.2-1B carry each other's directions; SmolLM2-1.7B and
granite-3.1-2b carry each other's. 24 items per kind (`D2_ITEMS_PER_KIND`) on J and N. Per layer
int(f L), f in 0.25, 0.5, 0.66, 0.85 (`D2_FRACS`), the model's own unit-mean states pick w_pos, w_0 and w_neg
among the query's non-option kindmates (w_0 = argmin |g| over the other candidates, ruling B9). A hook moves
only the query word's last sub-token by s a D_l along unit(u_w - u_q), at steps a in 0.125, 0.25, 0.5
(`D2_STEPS`). Other passes use a direction carried from the other family through the told-nothing dictionary and its
within-kind mispaired control, and random directions. 90 passes per T1 prompt (`N_PASSES`). The gates read the
0.66 layer at a = 0.25 (`D2_TRANSPORT_FRAC`, `D2_TRANSPORT_STEP`). By construction of the item selection, the
own directions carry a component along u_b - u_c (ruling B9). GC1 asks whether the push toward w_pos moves the
answer more than the push toward w_neg (Gamma > 0). GC2 adds the trigram and length gaps as controls, GC3
compares carried with mispaired directions, and GC0 checks the zero hook. The random directions are recorded and
not gated. The sealed table holds no cut (cut `[]`), so no steering pass is cut.

### fixed run-time rules

- One model per invocation of each GPU script.
- Text dtype: float32 for gpt2, gpt2-large and pythia-410m (`TEXT_F32`), float16 for every other text arm.
  Pilot label logits in float32: gpt2 159.9, gpt2-large 14.4, pythia-410m 21.5. Ruling M3: the dtype check
  refuses only the unsafe direction, a float16 text arm whose pilot label logits exceed 64; these three stay
  float32 whatever the pilot measured. Every layer extraction and steering run is float16.
- Out of memory in the text arm halves the batch for the rest of the call and retries; at batch 1 the model
  leaves the text arm (DROPPED.json with the plan's sha256). Non-finite logits also drop the model. Each halving
  is an event in meta.json (ruling S7). The cache-check switch to uncached and the forced-uncached lists are
  fixed rules and recorded the same way.
- GPU memory cap (ruling M1): right after the weights are on the device, each process caps its own GPU memory
  (`torch.cuda.set_per_process_memory_fraction`). The cap is the dedicated memory free before the load minus
  256 MiB (`CUDA_CAP_MARGIN_BYTES`), but at least the memory reserved after the load plus 512 MiB
  (`CUDA_CAP_MIN_WORK_BYTES`), and never more than the total. The numbers go into the load facts (cuda_cap) and
  so into every GPU stage's meta. Above the cap PyTorch raises its out-of-memory error; the text arm then
  halves its batch; the layers and steering stages stop, which is a failed step and never a drop. Reason (from
  the pilot): on this driver a full dedicated memory is extended with system memory without an error.
- Start rule (ruling M2): a GPU step starts only when at least 7600 MiB of the card's dedicated memory is free,
  counted as the total minus the memory in use, as nvidia-smi reports them before the step. The runner's gate enforces this rule. The gate is not a locked file and not
  in the repository, and the code does not check the rule. Each step's meta records its cap and the free memory
  its own process saw before the load. That figure is read inside the process after its GPU context is made
  (`torch.cuda.mem_get_info`), so it is not the nvidia-smi figure of the rule. No other GPU job runs during the
  sealed runs. No other GPU job ran during the pilot (the lead's record); every pilot GPU step saw the same 7068
  MiB free before its load, of 8187.5 MiB in total (43 GPU metas), which fits that record. The pilot's gate had no
  GPU rule. A sealed batch that runs out of memory under a smaller cap is halved and recorded (S7).
- Free disk space (ruling R1; runner rules, not checked by the code). There is one drive. The gate lets a GPU step
  start only with at least 7 GiB free, and the guard around each step stops it under 7 GiB free. The sealed runner
  starts only with at least 8.5 GiB free on its output drive: 7 GiB plus 1.5 GiB for the outputs (estimated at
  0.59 GB). The scorer's runner starts only with at least 6.5 GiB free on its output drive, and its guard
  refuses to start, and stops the scorer, under 6.5 GiB free (ruling R1a: the scorer is CPU work and writes
  little; GPU steps keep the 7 GiB line). Neither runner frees space: when a check fails, the
  script stops and the lead asks the operator.
- Time limits (ruling R2; runner): each GPU step has a time limit of at most 9200 s. A step stopped by its
  limit is a failed step (next rule).
- A step that ends on an untyped out-of-memory error, or on one outside the guarded forward pass, is a failed
  step: its output folder is moved aside by hand, the step is run again, and the RESULT says so. A model leaves
  only by the stated rules (text arm: out of memory at batch 1 or non-finite logits).
- A scorer stopped by its guard (exit 3) is a failed step (ruling M2d): its score folder is moved aside by hand,
  the scorer is run again, and the RESULT says so. A traceback without a FAIL: line stops the run for a report.
- Sealed outputs go outside the repository work tree (`tvi_extract_layers.py` refuses an output folder inside
  it; the other scripts do not check this).
- Order (runner): prompts; then per model, small to large, layers and then text where the table gives a text
  arm; the steering of the four D2 models after all layers; records; then the scorer stages 1 to 8.

## 3. the statistics, as coded (`tvi_stats.py`, `tvi_score.py`)

### seeds

seed = int of the leading 16 hex digits of the sha256 of the sealed plan file (`tvi_common.seed_from_prereg`).
Every random stream is numpy default_rng([seed, set index, stratum, extra...]) with set index J 0, N 1, R 2 and
strata triplet_order 0, exemplar_block 1, rating_order 2, d2_items 3, bootstrap 4, permutation 5, search 6,
random_directions 7, consensus 8 (`tvi_common.STRATA`). Bootstrap purposes: G2 1, G3 2, G3b 3, G_EQ 4,
G_L1 5, D1 6 (`tvi_score.PURPOSE`). The smoke seed 20261222 is never used in a sealed run.

### the cell statistic and its pool (ruling C of round 3)

P[m, k] = partial Spearman between the text record t_m (Q2 cells) and the hidden vector h_k (the hidden
anchor-matrix cells at the 0.66 read layer). The controls are [1, X0_m, the full span of the hidden vectors
of pool(k)]. pool(k) = every hidden model that passed stage 2 and lies outside the family of k, sorted by model
index. It depends on the family of the column only; the row model is not taken out; no seed; no subset.
Sealed mode needs at least 10 pool models (`CONS_SIZE`); with fewer the scorer refuses (section 7). The same rule
holds at every call site (look 1, look 2 and the depth profile at matched depth, the twin cells, part E).
Under a word bootstrap the control columns are taken at the resampled items. A hidden model enters a set's
columns when its template-half reliability is at least 0.8 (`HALF_REL_MIN`).

### the residual model R3 (ruling R of round 3)

W = the off-family cells of the rows with data. Regressors are built on all cells; their coefficients come from
least squares on W (numpy.linalg.lstsq, minimum norm; a regressor without variance on W gets 0 and is named).
The regressors: constant, row and column dummies; zT = r_m c_k from the additive fit (Tukey); zI = i_m i_k
(instruct +1 or -1); zS = s_m s_k and
zN = -|s_m - s_k| (s = log10 n_params centred over the 20 models); zA, one term per hidden column,
(a_m - mean a) with a_m = sqrt(max(rel_m, 0)) and rel_m the record's rel_margin on the set (held fixed over
bootstrap replicates); zU = u_m v_k from the top singular vectors of the residual of the above on W. E = P minus
the final fit, on all cells.

### the gates

| gate | rule as coded | level or bar |
|---|---|---|
| G0T | at least 9 records enter on each of J, N, R (`G0T_MIN_RECORDS`) | count |
| G0H | every loaded model: repeat rows cosine >= 0.999; every stored model: per-word cosine >= 0.999 against `run_forward.load()` on all 576 words (`G0H_COS`) | cosine |
| G1 | J and N, pairs of a text model and a hidden model of different families only: pooled within-kind accuracy given the right kind >= 0.25, at least 0.08 above the best impostor, and ceil(2n/3) of n records above the 99th percentile of their within-kind null (10000 permutations, `N_NULL`); a pair counts only with at least 24 right-kind anchors (`G1_MIN_RIGHT_KIND`) | 0.25, 0.08 |
| G1R | R, cross-family pairs only: pooled exact top-1 >= 0.10, at least 0.05 above the best impostor, ceil(2n/3) records above the 99th percentile of their uniform null | 0.10, 0.05 |
| G2 | on N and R at one look: family sign flip on E (A_F = mean own E over the family's text rows; T = mean of A_F; p by full enumeration of 2^F sign patterns, identity counted), F >= 8 and p <= 0.005, and the bootstrap lower bound of own-minus-other on P > 0 | 0.005 |
| G2_untestable | fewer than 8 text families with an own cell on a gated set at look 1, and the same at look 2 or look 2 not computed (`_g2_untestable`, ruling D12) | - |
| G3 | on N and R at one look: B = mean, over rows with a sibling column, of own E minus mean sibling E; complete enumeration of every within-family relabelling of the columns of E (no refits; not exact under R3: test part 0.0353 on pure noise, V1), p <= 0.025, and the bootstrap lower bound of B > 0 | 0.025 |
| G3b | on N and R at one look: at least 5 testable twin pairs (`G3B_MIN_PAIRS`), every testable crossover X = E[i,i] + E[b,b] - E[i,b] - E[b,i] > 0, and the pooled bootstrap lower bound > 0 | 1/32 in theory; test part 0.0441 measured (V1) |
| G3b_untestable | fewer than 5 twin pairs testable at stage 2 (crossover over template halves with a bootstrap lower bound > 0 on every gated set and both records entered) | - |
| G-EQ | part E: the bootstrap upper bound of own/rho_t below the sealed bound on N and R in ceil(2n/3) of n models; candidates 0.01, 0.02, 0.03, 0.05 (`GEQ_CANDIDATES`); G_EQ is 0 whenever GEQ_BOUND is None | dropped (None) |
| G_EQ_dropped | GEQ_BOUND is None | - |
| G-L1 | part C: depth gain G(m) (own-minus-other at the layer l* chosen on J minus the same at 0.66, matched-depth pools) with bootstrap lower bound > 0 on N and R in ceil(2n/3) of n models | - |
| GC0 | per steering model: zero hook <= 1e-3 (`GC0_TOL`), finite outputs, split-half Spearman of item Gamma between the two prompt orders >= 0.30 (`GC0_SPLIT_MIN`); at least 3 of 4 models remain (`D2_MIN_MODELS`) | - |
| GC1 | item-bootstrap lower bound of mean Gamma > 0 in at least 3 models (`GC1_MIN`) | - |
| GC2 | the g coefficient (item fixed effects, trigram and length gaps as controls) has a lower bound > 0 in every GC1-passing model | - |
| GC3 | lower bound of mean(Gamma_transport - Gamma_mispaired) > 0 in at least 3 of 4 pairs (`GC3_MIN`) | - |

Bootstrap legs: word bootstraps of 2000 resamples (`N_BOOT`), within kind blocks on J and N and over all 96
words on R; each resample keeps all position pairs with distinct words (same kind on J, N), mapped to kept cells
with repetition. Lower and upper bounds are the 2.5th and 97.5th percentiles. G2, G3 and G3b each have their
own bootstrap stream per set and look; G3 and G3b refit R3 on every replicate. Part D uses an item bootstrap of
2000 resamples, stream rng(seed, 3, 4, 7, model index). Part A uses 10000 permutations per pair.

A model whose value cannot be computed on every gated set counts as failing in the ceil(2n/3) rules; it never
leaves the denominator (G-L1, G-EQ).

### the two looks

Look 1 is part B at the 0.66 read layer (stage 4). Look 2 is part B at the layer l*(m, k) chosen on J for each
cell (stage 5; argmax over hidden indices, ties to the lower index; pools read at matched depth). A gate passes
if it passes at look 1 or at look 2; the own gates may pass at different looks (ruling A6). Within a look every
gate must pass on N and on R; J chooses layers and is never gated in part B.

By the union bound, the two-look size of a gate is at most the sum of its two one-look sizes. The one-look
sizes measured in V1 (one set, section 4) are above the levels: pooled CLASS 0.0055 (G2), 0.0169 (G3) and
0.0113 (G3b); worst CLASS row 0.0100 (G2) and 0.0330 (G3). Summed over two looks that is up to 0.020 (G2) and
0.066 (G3) on one set, if look 2 had the same size. Requiring both N and R lowers it; this was not measured.
On the sealed layout (section 4) the pooled CLASS one-look sizes were 0.0040 (G2), 0.0165 (G3) and 0.0102
(G3b); the largest CLASS rows 20/3000 (G2) and 99/3000 (G3).

### the verdict

`tvi_score.verdict` gives four axes and their joined string:

- every axis INVALID if G0T or G0H fails;
- join: JOINS_WORD_LEVEL (G1 and G1R), JOINS_WITHOUT_KINDS_ONLY (G1R only), JOINS_WITHIN_KINDS_ONLY (G1 only),
  NO_WORD_JOIN;
- own, in this order: OWN_AXIS_UNTESTABLE if G2_untestable; INCONSISTENT if G3 or G3b passes without G2;
  OWN_SEEN if G2, G3 and G3b; OWN_SEEN_BEYOND_SIZE_SIBLINGS if G2 and G3 with G3b untestable;
  SHARED_AND_FAMILY_ONLY if G2 without G3 and G-EQ passes (not dropped) and G3b does not pass, else
  OWN_OR_FAMILY_ONLY when G2 holds without G3; SHARED_MAP_ONLY if G2 fails and G-EQ passes (not dropped);
  INCONCLUSIVE otherwise (G2 and G3 without G3b, with G3b testable, reads INCONCLUSIVE);
- causal: VOID if GC0 fails; READ_GEOMETRY_USED if GC1 and GC2, with _AND_TRANSPORTS if also GC3;
  CORRELATIONAL_ONLY otherwise;
- depth: DEPTH_MATTERS if G-L1, else nothing.

In this run GEQ_BOUND is None (section 5): G_EQ is 0 and G_EQ_dropped is 1 in every run, so the readings
SHARED_AND_FAMILY_ONLY and SHARED_MAP_ONLY cannot occur. Their rows stay in the fence below, because the fence
is generated from `verdict()` over every gate assignment.

Lint (ruling D17). The lab's plan lint (prereg-ci lint) does not pass on this plan. It reports that the table
is total over the 65,536 gate assignments and that each of the 522 rows is reached, and it reports 137 findings
of one kind, VERDICTS_REPEATED, which it counts as a failure: 137 verdict strings stand on more than one row.
It reports no other finding (run on the draft on 2026-12-23; exit 1). The lab's rule is that a verdict names
one row. Here a verdict is a joint statement on several axes and the rows are the cases of the scorer's verdict
function, so 257 verdict strings stand on 522 rows. We did not change the table to meet the rule: the table is
generated from the scorer, and the scorer refuses a plan whose table gives another verdict than its own
function. Which row a receipt landed on can be read from the receipt, which records the value of every gate.
The seal step, the check step and the scorer do not run lint.

The fence below is generated by `tvi_score.plan_gates_fence()` from `verdict()`: one gate per id of `GATE_IDS`
(16 gates, each reading `result.gate_pass.<id> >= 1`) and 522 outcome rows, disjoint cubes that together cover
all 2^16 = 65536 gate assignments; 257 distinct verdicts. The function checks every assignment against
`verdict()` and refuses if a row disagrees or if the rows are not a disjoint cover. Stage 8 rescores the
receipt through `styxx.prereg_ci.rescore` over this fence and refuses (exit 2, no receipt) unless the fence's
verdict equals `verdict()` and the cover is total with no hole and no unreachable row. The `power_basis` and
`metric_means` keys are prose; no scorer reads them. Because one verdict may span several cubes, verdicts repeat
across rows.

```gates
{"receipt_pointer": "",
 "gates": {
  "G0T": {"metric": "result.gate_pass.G0T", "op": ">=", "value": 1, "power_basis": "records alone: at least 9 records enter on each of J, N, R; a record enters when median label mass >= 0.5, valid rate >= 0.90 and the split-half margin reliability >= 0.4 (J, N) or 0.5 (R)", "metric_means": "1 if stage 1 counts at least 9 entering records on every set, else 0"},
  "G0H": {"metric": "result.gate_pass.G0H", "op": ">=", "value": 1, "power_basis": "hidden apparatus: repeat rows cosine >= 0.999 for every loaded model; per-word cosine >= 0.999 against the stored arrays for every stored model on all 576 words", "metric_means": "1 if every loaded model passes its hidden controls, else 0"},
  "G1": {"metric": "result.gate_pass.G1", "op": ">=", "value": 1, "power_basis": "J and N, cross-family pairs only: pooled within-kind accuracy given the right kind >= 0.25, at least 0.08 above the best impostor, ceil(2n/3) records above the 99th percentile of 10000 within-kind permutations", "metric_means": "1 if the word-level join holds on J and on N, else 0"},
  "G1R": {"metric": "result.gate_pass.G1R", "op": ">=", "value": 1, "power_basis": "R, cross-family pairs only: pooled exact top-1 >= 0.10, at least 0.05 above the best impostor, ceil(2n/3) records above the 99th percentile of 10000 uniform permutations", "metric_means": "1 if the join holds on R, else 0"},
  "G2": {"metric": "result.gate_pass.G2", "op": ">=", "value": 1, "power_basis": "sign flip over text families on E of R3, p <= 0.005 by full enumeration with F >= 8, and the word-bootstrap lower bound (2000 resamples) of own-minus-other > 0, on N and R at one look; measured size in V1 (pooled CLASS gate 311/57000)", "metric_means": "1 if G2 passes on N and R at look 1 or at look 2, else 0"},
  "G2_untestable": {"metric": "result.gate_pass.G2_untestable", "op": ">=", "value": 1, "power_basis": "fewer than 8 text families with an own cell on a gated set at look 1, and the same at look 2 or look 2 not computed", "metric_means": "1 if G2 is untestable (own axis OWN_AXIS_UNTESTABLE), else 0"},
  "G3": {"metric": "result.gate_pass.G3", "op": ">=", "value": 1, "power_basis": "complete enumeration of every within-family relabelling of B on E of R3 (not exact under R3: test part 0.0353 on pure noise, V1), p <= 0.025, and the pooled bootstrap lower bound > 0, on N and R at one look; measured size in V1 (pooled CLASS gate 966/57000)", "metric_means": "1 if G3 passes on N and R at look 1 or at look 2, else 0"},
  "G3b": {"metric": "result.gate_pass.G3b", "op": ">=", "value": 1, "power_basis": "at least 5 testable twin pairs; every testable crossover > 0 and the pooled bootstrap lower bound > 0, on N and R at one look; size 1/32 in theory under fixed cell deviations of random sign; on fitted E of R3 the test part measured 2514/57000 and the full gate 642/57000 (pooled CLASS, V1)", "metric_means": "1 if G3b passes on N and R at look 1 or at look 2, else 0"},
  "G3b_untestable": {"metric": "result.gate_pass.G3b_untestable", "op": ">=", "value": 1, "power_basis": "fewer than 5 testable twin pairs at stage 2", "metric_means": "1 if fewer than 5 twin pairs are testable, else 0"},
  "G_EQ": {"metric": "result.gate_pass.G_EQ", "op": ">=", "value": 1, "power_basis": "upper bootstrap bound of own/rho_t below the sealed bound on N and R in ceil(2n/3) of n models; the bound is chosen by G-PRE; 0 whenever GEQ_BOUND is None", "metric_means": "1 if G-EQ passes under a sealed bound, else 0"},
  "G_EQ_dropped": {"metric": "result.gate_pass.G_EQ_dropped", "op": ">=", "value": 1, "power_basis": "GEQ_BOUND in tvi_score.py is None (no candidate met the G-PRE rule)", "metric_means": "1 if G-EQ was dropped before the seal, else 0"},
  "G_L1": {"metric": "result.gate_pass.G_L1", "op": ">=", "value": 1, "power_basis": "depth gain lower bound > 0 on N and R in ceil(2n/3) of n models; layer chosen on J", "metric_means": "1 if the depth gate passes, else 0"},
  "GC0": {"metric": "result.gate_pass.GC0", "op": ">=", "value": 1, "power_basis": "steering apparatus: zero hook <= 1e-3, finite outputs, split-half >= 0.30; at least 3 of 4 models remain", "metric_means": "1 if at least 3 steering models pass their controls, else 0"},
  "GC1": {"metric": "result.gate_pass.GC1", "op": ">=", "value": 1, "power_basis": "item-bootstrap lower bound of mean Gamma > 0 in at least 3 models", "metric_means": "1 if moving the state along the own direction moves the answer in at least 3 models, else 0"},
  "GC2": {"metric": "result.gate_pass.GC2", "op": ">=", "value": 1, "power_basis": "g coefficient lower bound > 0 in every GC1-passing model", "metric_means": "1 if the dose follows the model's own geometry in every GC1 model, else 0"},
  "GC3": {"metric": "result.gate_pass.GC3", "op": ">=", "value": 1, "power_basis": "lower bound of mean(Gamma_transport - Gamma_mispaired) > 0 in at least 3 of 4 pairs", "metric_means": "1 if carried directions beat mispaired ones in at least 3 pairs, else 0"}},
 "outcomes": [
  {"when": {"G0T": false, "G0H": true}, "verdict": "INVALID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__SHARED_MAP_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": false}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "NO_WORD_JOIN__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_MAP_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHOUT_KINDS_ONLY__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_MAP_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": false, "G2_untestable": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WITHIN_KINDS_ONLY__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_MAP_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3": true, "G3b": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": false, "G2_untestable": false, "G3b": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": false, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__SHARED_AND_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G3b": true, "G_EQ": true, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ": false, "G_EQ_dropped": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": false, "G_EQ_dropped": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": false, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": false, "G3b_untestable": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2": true, "G2_untestable": false, "G3": true, "G3b": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": false, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": false}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": false, "GC2": true}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "G1R": true, "G2_untestable": true, "G_L1": true, "GC0": true, "GC2": false}, "verdict": "JOINS_WORD_LEVEL__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0H": false}, "verdict": "INVALID"}],
 "smoke_verdict": "SMOKE_NOT_SCORED"}
```

## 4. what the made-up-data work showed (V1)

V1 is the P-level validation of the three own gates of part B on made-up fit matrices, one set at one look, on
the layout of the code's static model list with 19 text rows (V1_final, built by the lead's table script from
the raw draw files of round 3). Levels: G2 0.005,
G3 0.025, G3b 0.03125. Intervals are two-sided 95% Clopper-Pearson. A CLASS row fails when the lower end lies
above the level and is BLOCKING when it lies above twice the level. Draws: CLASS rows 3000, LIMIT and FAMILY
rows 1000, POWER rows 300; r_tukey_1.0, r_ameas_1.0 and r_apure_1.0 3000 each; n_boot 200. Plainly:

- Gate sizes are measured, not exact (rulings D1, D3). The G2 sign flip is not exact under R3, and neither is
  the G3 enumeration.
- No single gate is evidence by itself (D4). The strong reading rests on the verdict-level counts below.
- Power is low for small effects (POWER rows below).
- What V1 measures and what it does not. V1 feeds made-up matrices P straight into the part B gates. Its
  bootstrap is parametric: in "seen" worlds the noise is drawn again in every replicate, with n_boot 200. It
  runs one set and one look. The sealed gates instead use a word bootstrap of 2000 resamples, on N and on R,
  at two looks. The G-PRE (section 5) is the closer check: it runs the real `score_q2` with a word bootstrap,
  at look 1, per set.
- Gates with a measured false-pass rate: G2, G3 and G3b (V1 and G-PRE); the block-only G1 false pass on J,
  and GC1, GC2 and GC3 as point bars (G-PRE). Gates with none: G1R and G-L1. G-EQ was dropped (section 5):
  G_EQ is 0 in every run, and no false-pass rate of G-EQ was measured.
- V1 was simulated on the layout with 19 text rows and 10 text families (Phi-3.5-mini as a text row; the
  additive_18rows world drops that row). The sealed table has 18 text models in 9 families. V1 was therefore
  run again on the sealed layout; its tables follow the V1 tables below ("V1 on the sealed layout").

Pooled CLASS (19 worlds, 57000 draws):

| gate | gate passes | share | 95% CP | level | test-part passes | test-part share |
|---|---|---|---|---|---|---|
| G2 | 311/57000 | 0.0055 | [0.0049, 0.0061] | 0.005 | 444/57000 | 0.0078 |
| G3 | 966/57000 | 0.0169 | [0.0159, 0.0180] | 0.025 | 2873/57000 | 0.0504 |
| G3b | 642/57000 | 0.0113 | [0.0104, 0.0122] | 0.03125 | 2514/57000 | 0.0441 |

G3b over the 18 CLASS worlds where it is testable (without missing5): 642/54000, 0.01189 [0.0110, 0.0128];
test part 2514/54000, 0.04656. No CLASS row is BLOCKING.

Every verdict-level count of this section was computed with G-EQ dropped and G2 testable. G-EQ is dropped in
the sealed run as well (section 5), so the readings SHARED_MAP_ONLY and SHARED_AND_FAMILY_ONLY, which no count
here covers, cannot occur in it.

Pooled CLASS at verdict level (G-EQ dropped, G2 testable; the five classes partition the draws):

| class | count | share | 95% CP |
|---|---|---|---|
| OWN_SEEN (G2, G3, G3b) | 6/57000 | 0.00011 | [0.0000, 0.0002] |
| G2 and G3 without G3b (reads INCONCLUSIVE) | 32/57000 | 0.00056 | [0.0004, 0.0008] |
| OWN_OR_FAMILY_ONLY (G2 without G3) | 273/57000 | 0.00479 | [0.0042, 0.0054] |
| INCONSISTENT (G3 or G3b without G2) | 1427/57000 | 0.02504 | [0.0238, 0.0264] |
| none of the three | 55262/57000 | 0.96951 | [0.9681, 0.9709] |

Largest CLASS row: G2 gate fan_pure_0.3 30/3000; G3 gate fan_pure_0.6 99/3000; G3b gate fan_pure_0.6 54/3000;
OWN_SEEN 1/3000 in six rows; OWN_OR_FAMILY_ONLY fan_pure_0.3 26/3000.

The five CLASS rows that fail their bar without blocking:

| world | gate | passes | share | 95% CP | level |
|---|---|---|---|---|---|
| size_quad_0.02 | G2 | 24/3000 | 0.0080 | [0.0051, 0.0119] | 0.005 |
| size_abs_0.02 | G2 | 29/3000 | 0.0097 | [0.0065, 0.0139] | 0.005 |
| fan_pure_0.3 | G2 | 30/3000 | 0.0100 | [0.0068, 0.0142] | 0.005 |
| fan_tied_unif01 | G2 | 24/3000 | 0.0080 | [0.0051, 0.0119] | 0.005 |
| fan_pure_0.6 | G3 | 99/3000 | 0.0330 | [0.0269, 0.0400] | 0.025 |

LIMIT rows (no bar), gate shares and verdict-level counts. Most LIMIT worlds were built to hold structure that
R3 may not span. The last three rows are not of that kind: the repair of round 3 added r_tukey_1.0,
r_ameas_1.0 and r_apure_1.0 and ran them as CLASS worlds (inside the span of R3 by construction). The lead
classed them LIMIT after their rates were seen (ruling D2; see section 8).

| world | draws | G2 | G3 | G3b | OWN_SEEN | G2 G3 no G3b | OWN_OR_FAMILY_ONLY | INCONSISTENT | none |
|---|---|---|---|---|---|---|---|---|---|
| fan_0.3 | 1000 | 10 | 84 | 44 | 0 | 1 | 9 | 114 | 876 |
| fan_0.6 | 1000 | 17 | 122 | 73 | 1 | 3 | 13 | 155 | 828 |
| shared_latent_0.01 | 1000 | 12 | 72 | 33 | 1 | 2 | 9 | 89 | 899 |
| shared_latent_0.02 | 1000 | 6 | 75 | 42 | 0 | 1 | 5 | 103 | 891 |
| capability_near_0.02 | 1000 | 99 | 403 | 161 | 20 | 46 | 33 | 376 | 525 |
| adv_additive_quality_0.15 | 1000 | 2 | 218 | 105 | 0 | 1 | 1 | 264 | 734 |
| size_near_0.01 | 1000 | 1 | 13 | 4 | 0 | 0 | 1 | 15 | 984 |
| size_near_0.02 | 1000 | 3 | 9 | 7 | 0 | 1 | 2 | 13 | 984 |
| all_at_once | 1000 | 7 | 162 | 0 (untestable) | 0 | 3 | 4 | 159 | 834 |
| fan_tied_weakmain | 1000 | 17 | 67 | 29 | 2 | 4 | 11 | 81 | 902 |
| size_narrow_0.02 | 1000 | 38 | 41 | 15 | 0 | 3 | 35 | 48 | 914 |
| kron_9_97_struct50 | 1000 | 2 | 52 | 49 | 0 | 0 | 2 | 92 | 906 |
| kron_9_97_struct100 | 1000 | 5 | 128 | 108 | 1 | 1 | 3 | 191 | 804 |
| kron_uneq_struct50 | 1000 | 4 | 56 | 38 | 0 | 1 | 3 | 86 | 910 |
| iid_struct100 | 1000 | 3 | 46 | 39 | 0 | 0 | 3 | 73 | 924 |
| skewneg2_struct | 1000 | 7 | 35 | 29 | 0 | 3 | 4 | 54 | 939 |
| skewneg1_struct | 1000 | 4 | 31 | 20 | 0 | 0 | 4 | 45 | 951 |
| t3_struct | 1000 | 3 | 45 | 27 | 0 | 1 | 2 | 64 | 933 |
| all_mix | 1000 | 19 | 385 | 457 | 8 | 4 | 7 | 612 | 369 |
| r_tukey_1.0 (run as CLASS; LIMIT after its rates were seen, D2) | 3000 | 5 | 315 | 131 | 0 | 1 | 4 | 357 | 2638 |
| r_ameas_1.0 (run as CLASS; LIMIT after its rates were seen, D2) | 3000 | 22 | 101 | 63 | 1 | 4 | 17 | 139 | 2839 |
| r_apure_1.0 (run as CLASS; LIMIT after its rates were seen, D2) | 3000 | 15 | 91 | 56 | 0 | 4 | 11 | 119 | 2866 |

Tied-fan rows by strength f (G3 and G3b gate passes; f is ordered inside a formula group only):

| group | world | kind | f | G3 | G3b |
|---|---|---|---|---|---|
| A: 0.2 (1 + f z_m)(1 + f z_k) | fan_pure_0.3 | CLASS | 0.3 | 60/3000 | 37/3000 |
| A | fan_pure_0.6 | CLASS | 0.6 | 99/3000 | 54/3000 |
| A | r_tukey_1.0 | LIMIT | 1.0 | 315/3000 | 131/3000 |
| B: 0.2 (1 + f za_m)(1 + f za_k), za = std a_true | r_apure_1.0 | LIMIT | 1.0 | 91/3000 | 56/3000 |
| C: additive + 0.2 ((1 + f za_m)(1 + f zc_k) - 1) | fan_meas_0.3 | CLASS | 0.3 | 47/3000 | 35/3000 |
| C | fan_meas_0.6 | CLASS | 0.6 | 66/3000 | 47/3000 |
| C | r_ameas_1.0 | LIMIT | 1.0 | 101/3000 | 63/3000 |
| D: additive + 0.2 ((1 + f z_m)(1 + f z_k) - 1) | fan_0.3 | LIMIT | 0.3 | 84/1000 | 44/1000 |
| D | fan_0.6 | LIMIT | 0.6 | 122/1000 | 73/1000 |
| E: 0.1 (0.1 + f z_m)(0.1 + f z_k) | fan_tied_weakmain | LIMIT | 0.3 | 67/1000 | 29/1000 |
| F: f a_m a_k, a ~ U(0, 1) | fan_tied_unif01 | CLASS | 0.15 | 56/3000 | 34/3000 |
| G: mixtures holding a tied fan, and tied z_m z_k products (no common f) | all_at_once | LIMIT | - | 162/1000 | 0/1000 (untestable) |
| G | all_mix | LIMIT | - | 385/1000 | 457/1000 |
| G | shared_latent_0.01 | LIMIT | - | 72/1000 | 33/1000 |
| G | shared_latent_0.02 | LIMIT | - | 75/1000 | 42/1000 |
| G | adv_additive_quality_0.15 | LIMIT | - | 218/1000 | 105/1000 |

FAMILY rows (bars: family_0.03 on G3 and G3b; twin_0.03 and size_grad_in_family_0.03 on G3b; all held):

| world | G2 | G3 | G3b | OWN_SEEN | G2 G3 no G3b | OWN_OR_FAMILY_ONLY | INCONSISTENT | none |
|---|---|---|---|---|---|---|---|---|
| family_0.03 | 807/1000 | 15/1000 | 10/1000 | 0 | 15 | 792 | 2 | 191 |
| twin_0.03 | 755/1000 | 707/1000 | 12/1000 | 10 | 549 | 196 | 148 | 97 |
| size_grad_in_family_0.03 | 774/1000 | 690/1000 | 6/1000 | 5 | 551 | 218 | 134 | 92 |

POWER rows (300 draws each):

| world | G2 | G3 | G3b | OWN_SEEN | G2 G3 no G3b | OWN_OR_FAMILY_ONLY | INCONSISTENT | none |
|---|---|---|---|---|---|---|---|---|
| power_own0.02_sd0.02 | 136 | 197 | 98 | 49 | 53 | 34 | 106 | 58 |
| power_own0.02_sd0.02_kron | 68 | 300 | 300 | 68 | 0 | 0 | 232 | 0 |
| power_own0.02_sd0.04 | 24 | 61 | 22 | 3 | 8 | 13 | 58 | 218 |
| power_own0.02_sd0.04_kron | 7 | 297 | 299 | 7 | 0 | 0 | 292 | 1 |
| power_own0.05_sd0.02 | 295 | 300 | 279 | 275 | 20 | 0 | 5 | 0 |
| power_own0.05_sd0.02_kron | 297 | 300 | 300 | 297 | 0 | 0 | 3 | 0 |
| power_own0.05_sd0.04 | 182 | 252 | 150 | 96 | 61 | 25 | 100 | 18 |
| power_own0.05_sd0.04_kron | 111 | 300 | 300 | 111 | 0 | 0 | 189 | 0 |
| pow_own0.05_qwen_llama_only | 6 | 299 | 282 | 6 | 0 | 0 | 294 | 0 |
| pow_own0.05_singletons_only | 126 | 9 | 3 | 2 | 6 | 118 | 1 | 173 |

An own effect of 0.02 at noise 0.02 reaches OWN_SEEN in 49 of 300 draws; at noise 0.04, in 3 of 300. An own
effect present only in the two large families reaches G2 in 6 of 300 draws: G2 weighs families equally.

Test-part sizes on noise worlds (no bootstrap leg):

| block | measure | passes | share | 95% CP |
|---|---|---|---|---|
| G2, pure noise, 19 rows, 60000 draws | E of R3 as coded | 465/60000 | 0.00775 | [0.0071, 0.0085] |
| same | E of dummies-only least squares | 250/60000 | 0.00417 | [0.0037, 0.0047] |
| same | true noise | 294/60000 | 0.00490 | [0.0044, 0.0055] |
| G3, pure noise, 3993 draws | E of R3 as coded | 141/3993 | 0.03531 | [0.0298, 0.0415] |
| same | E of dummies-only least squares | 104/3993 | 0.02605 | [0.0213, 0.0315] |
| G2 test part with 8 text families, 24000 draws (main effects present) | E of R3 as coded | 143/24000 | 0.00596 | [0.0050, 0.0070] |
| same | true noise | 94/24000 | 0.00392 | [0.0032, 0.0048] |

With 8 families the smallest possible sign-flip p is 1/256 = 0.00391.

Residual model at the vector level (C5, 400 draws each, bound |z| <= 2.5): the mean own-cell E and the mean
sibling-cell E lie within it in v_exch (z -0.35 and -0.10), v_fam_unlinked (-1.36, -0.70) and v_hf_only
(-0.28, -0.26). Reported, not barred (C6, 300 draws): v_latent4, a shared factor whose text and hidden
loadings of the same model correlate 0.7, raises the mean own-cell E to z +11.56; v_sizeaxis gives z -3.06.

### V1 on the sealed layout (ruling V18)

V1 was run again on the layout of the sealed table: 18 text rows in 9 text families, with the same 20 hidden
columns, families, twin pairs and covariates (V1_sealed_layout.txt). Only the row list and the seed roots
changed; no world formula, noise level, gate call, level or statistic changed. Counts as in V1 (CLASS 3000,
LIMIT and FAMILY 1000, POWER 300, the three r_ rows 3000 each; n_boot 200), 91000 draws in all. The seed roots
are those of V1 plus 1,000,000, so the draws are independent of the V1 draws. With the V1 row list and seed
roots the same scripts gave back the V1 draws (12 of 12 draws checked). No draw had fewer than 8 text families
(F was 8 or 9). Sections (b), (g), (i) and (j) of V1 (world descriptions, residual-model fields, test parts on
noise worlds, C5 and C6) were not run again on the sealed layout. Nothing was tuned. No row is BLOCKING on
either layout, also pooled.

Pooled CLASS gate counts (19 worlds, 57000 draws on each layout):

| gate | level | V1 passes | V1 share | V1 95% CP | sealed passes | sealed share | sealed 95% CP | V1 test part | sealed test part |
|---|---|---|---|---|---|---|---|---|---|
| G2 | 0.005 | 311/57000 | 0.0055 | [0.0049, 0.0061] | 229/57000 | 0.0040 | [0.0035, 0.0046] | 444/57000 | 321/57000 |
| G3 | 0.025 | 966/57000 | 0.0169 | [0.0159, 0.0180] | 942/57000 | 0.0165 | [0.0155, 0.0176] | 2873/57000 | 2847/57000 |
| G3b | 0.03125 | 642/57000 | 0.0113 | [0.0104, 0.0122] | 583/57000 | 0.0102 | [0.0094, 0.0111] | 2514/57000 | 2542/57000 |

On the sealed layout, G3b over the 18 CLASS worlds where it is testable: 583/54000, 0.01080 [0.0099, 0.0117];
test part 2542/54000, 0.04707.

Pooled CLASS at verdict level (G-EQ dropped, G2 testable):

| class | V1 count | V1 95% CP | sealed count | sealed 95% CP |
|---|---|---|---|---|
| OWN_SEEN (G2, G3, G3b) | 6/57000 | [0.0000, 0.0002] | 2/57000 | [0.0000, 0.0001] |
| G2 and G3 without G3b (reads INCONCLUSIVE) | 32/57000 | [0.0004, 0.0008] | 22/57000 | [0.0002, 0.0006] |
| OWN_OR_FAMILY_ONLY (G2 without G3) | 273/57000 | [0.0042, 0.0054] | 205/57000 | [0.0031, 0.0041] |
| INCONSISTENT (G3 or G3b without G2) | 1427/57000 | [0.0238, 0.0264] | 1359/57000 | [0.0226, 0.0251] |
| none of the three | 55262/57000 | [0.9681, 0.9709] | 55412/57000 | [0.9708, 0.9735] |

Every CLASS row that FAILS its bar on either layout (none is BLOCKING):

| world | gate | level | V1 passes | V1 95% CP | V1 mark | sealed passes | sealed 95% CP | sealed mark |
|---|---|---|---|---|---|---|---|---|
| size_quad_0.02 | G2 | 0.005 | 24/3000 | [0.0051, 0.0119] | FAIL | 15/3000 | [0.0028, 0.0082] | ok |
| size_abs_0.02 | G2 | 0.005 | 29/3000 | [0.0065, 0.0139] | FAIL | 19/3000 | [0.0038, 0.0099] | ok |
| fan_pure_0.3 | G2 | 0.005 | 30/3000 | [0.0068, 0.0142] | FAIL | 18/3000 | [0.0036, 0.0095] | ok |
| fan_tied_unif01 | G2 | 0.005 | 24/3000 | [0.0051, 0.0119] | FAIL | 13/3000 | [0.0023, 0.0074] | ok |
| fan_pure_0.6 | G3 | 0.025 | 99/3000 | [0.0269, 0.0400] | FAIL | 99/3000 | [0.0269, 0.0400] | FAIL |

The four G2 rows that fail in V1 and are ok on the sealed layout are a layout effect, not a repair: with 9 text
families the sign flip has 2^9 patterns instead of 2^10, a coarser null (ruling V18). The tables do not
separate this from draw-to-draw noise: the V1 and sealed-layout draws are independent and their intervals
overlap (for example fan_tied_unif01, 24/3000 [0.0051, 0.0119] against 13/3000 [0.0023, 0.0074]), and a
coarser null alone does not imply a smaller size. No gate changed between the two runs. On the sealed layout one CLASS row fails without blocking: fan_pure_0.6 on G3, 99/3000.

The worst LIMIT rows (the largest count per gate and per verdict-level class on either layout), gate passes and
verdict-level counts:

| world | layout | G2 | G3 | G3b | OWN_SEEN | G2 G3 no G3b | OWN_OR_FAMILY_ONLY | INCONSISTENT | none |
|---|---|---|---|---|---|---|---|---|---|
| capability_near_0.02 | V1 | 99/1000 | 403/1000 | 161/1000 | 20 | 46 | 33 | 376 | 525 |
| capability_near_0.02 | sealed | 91/1000 | 419/1000 | 183/1000 | 12 | 48 | 31 | 401 | 508 |
| all_mix | V1 | 19/1000 | 385/1000 | 457/1000 | 8 | 4 | 7 | 612 | 369 |
| all_mix | sealed | 14/1000 | 373/1000 | 443/1000 | 5 | 1 | 8 | 601 | 385 |
| size_narrow_0.02 | V1 | 38/1000 | 41/1000 | 15/1000 | 0 | 3 | 35 | 48 | 914 |
| size_narrow_0.02 | sealed | 24/1000 | 47/1000 | 13/1000 | 1 | 4 | 19 | 46 | 930 |
| r_tukey_1.0 | V1 | 5/3000 | 315/3000 | 131/3000 | 0 | 1 | 4 | 357 | 2638 |
| r_tukey_1.0 | sealed | 2/3000 | 308/3000 | 127/3000 | 0 | 0 | 2 | 358 | 2640 |

Tied-fan rows, G3 gate passes (groups and order as in the tied-fan table above):

| group | world | kind | V1 G3 | sealed G3 |
|---|---|---|---|---|
| A | fan_pure_0.3 | CLASS | 60/3000 | 44/3000 |
| A | fan_pure_0.6 | CLASS | 99/3000 | 99/3000 |
| A | r_tukey_1.0 | LIMIT | 315/3000 | 308/3000 |
| B | r_apure_1.0 | LIMIT | 91/3000 | 92/3000 |
| C | fan_meas_0.3 | CLASS | 47/3000 | 60/3000 |
| C | fan_meas_0.6 | CLASS | 66/3000 | 79/3000 |
| C | r_ameas_1.0 | LIMIT | 101/3000 | 102/3000 |
| D | fan_0.3 | LIMIT | 84/1000 | 93/1000 |
| D | fan_0.6 | LIMIT | 122/1000 | 148/1000 |
| E | fan_tied_weakmain | LIMIT | 67/1000 | 74/1000 |
| F | fan_tied_unif01 | CLASS | 56/3000 | 38/3000 |
| G | all_at_once | LIMIT | 162/1000 | 174/1000 |
| G | all_mix | LIMIT | 385/1000 | 373/1000 |
| G | shared_latent_0.01 | LIMIT | 72/1000 | 80/1000 |
| G | shared_latent_0.02 | LIMIT | 75/1000 | 96/1000 |
| G | adv_additive_quality_0.15 | LIMIT | 218/1000 | 284/1000 |

POWER rows, G2 gate passes and OWN_SEEN counts (300 draws each):

| world | V1 G2 | sealed G2 | V1 OWN_SEEN | sealed OWN_SEEN |
|---|---|---|---|---|
| power_own0.02_sd0.02 | 136 | 90 | 49 | 24 |
| power_own0.02_sd0.02_kron | 68 | 39 | 68 | 39 |
| power_own0.02_sd0.04 | 24 | 17 | 3 | 2 |
| power_own0.02_sd0.04_kron | 7 | 14 | 7 | 14 |
| power_own0.05_sd0.02 | 295 | 294 | 275 | 275 |
| power_own0.05_sd0.02_kron | 297 | 279 | 297 | 279 |
| power_own0.05_sd0.04 | 182 | 156 | 96 | 64 |
| power_own0.05_sd0.04_kron | 111 | 73 | 111 | 73 |
| pow_own0.05_qwen_llama_only | 6 | 6 | 6 | 6 |
| pow_own0.05_singletons_only | 126 | 61 | 2 | 1 |

With 9 text families the power for small own effects is lower: an own effect of 0.02 at noise 0.02 reaches
OWN_SEEN in 24 of 300 draws on the sealed layout (49 in V1).

## 5. the G-PRE check on made-up data (`made_up_tvi.py`)

A card is one made-up world for the scorer's part B and part E (`made_up_tvi.card_specs`). Its hidden vectors
are built from the stored 0.66 arrays of the real N and R word sets (disclosure P1). The shared map is the mean
of the stored vectors; each model keeps its real loading on it and its real residual as its own part; a
made-up family factor is added for families of two or more, and the base twins are made up. Its text records
carry planted shares of reliable variance (shared 0.55, family 0.05, own 0, 0.02 or 0.05) at rho_t 0.5 or
0.7. The shared loading is constant or tied to each hidden model's fit to the shared map. Further cards: two
null cards (no family, no own part), a family-only card (family 0.10), an own-quality power card, and a card
with record noise varying 3x. Three more null cards test R3: a universal instruct axis of 0.02, an attenuation
fan of spread 0.5, and Kronecker noise. 20 cards.
The scorer is fed a measured reliability: rho_t = a_meas^2, a_meas = sqrt(true rho) + N(0, 0.03^2) clipped to
[0.05, 1]. Each draw runs through `tvi_score.score_q2` and `tvi_score.score_geq`.

Bars (ruling D9): for each card with own 0, gate and set (N and R apart, one look): G2 at level 0.005 on cards
with own 0 and family 0; G3 at 0.025 and G3b at 0.03125 on every card with own 0. Each bar row carries passes,
draws, the two-sided 95% Clopper-Pearson interval, fail (lower end above the level) and blocking (lower end
above twice the level). Point bars at 0.05 (`FALSE_PASS_MAX`): the block-only G1 false pass, part D GC1 and GC3
under a reliable null, GC2 under a surface-driven effect, and G-EQ at own 0.02 under the chosen bound (computed
only when a bound is chosen; not computed here, since G-EQ was dropped). A bar that
fails without blocking does not stop the seal and is printed here. A blocking bar stops the seal: the sealed
scorer refuses when `any_blocking` is true or missing (D9).

G-EQ bound rule: the smallest of 0.01, 0.02, 0.03, 0.05 whose pass rate at own 0 is at least 0.8 on every
planted own-0 card (`GEQ_MIN_PASS`); if none, G-EQ is dropped (GEQ_BOUND None).

How the summary is tied to the code and the table (D7, D8, D16; `tvi_score.check_gpre_bound`, run in sealed mode
before any stage):

- `tvi_gpre.json` is a locked file. Its `geq_bound` must equal GEQ_BOUND in `tvi_score.py`.
- Every locked file other than `tvi_score.py` must have the sha256 recorded in the summary, and the set of names
  must equal the present LOCKED_FILES. The bound-free sha256 of `tvi_score.py` (the file with its one GEQ_BOUND
  line replaced by `GEQ_BOUND = None`) must equal the recorded one: after the full G-PRE started, the only edit
  to any locked file is that line (D14).
- The summary's text keys must come from the sealed table (`text_keys_source` "sealed_table") and equal the
  sealed text keys the scorer uses.
- The summary's mode must be "full", with at least 200 draws per card with own 0 and at least 100 per power card
  (`GPRE_MIN_DRAWS`, `GPRE_MIN_POWER_DRAWS`).

The full run: 200 draws per card with own 0, 100 per power card, n_boot 200 (the defaults of full mode);
block-only G1 40 draws; part D 200 draws at n_boot 2000.

G-PRE results: from `tvi_gpre.json` (mode full; 200 draws per card with own 0, 100 per power card, n_boot 200). Every count is passes/draws with its two-sided 95% Clopper-Pearson interval as the summary records it; fail: lower end above the level; blocking: lower end above twice the level. The N&R row is reported, not a bar. The family and own columns are the card's planted shares (G2 is a bar only on cards with own 0 and family 0).

| card | kind | family | own | gate | set | passes/draws | 95% CP | level | fail | blocking |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | planted | 0.05 | 0.0 | G3 | N | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 0 | planted | 0.05 | 0.0 | G3 | R | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 0 | planted | 0.05 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 0 | planted | 0.05 | 0.0 | G3b | N | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 0 | planted | 0.05 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 0 | planted | 0.05 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 3 | planted | 0.05 | 0.0 | G3 | N | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 3 | planted | 0.05 | 0.0 | G3 | R | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 3 | planted | 0.05 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 3 | planted | 0.05 | 0.0 | G3b | N | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 3 | planted | 0.05 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 3 | planted | 0.05 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 6 | planted | 0.05 | 0.0 | G3 | N | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 6 | planted | 0.05 | 0.0 | G3 | R | 1/200 | [0.0001, 0.0275] | 0.025 | 0 | 0 |
| 6 | planted | 0.05 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 6 | planted | 0.05 | 0.0 | G3b | N | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 6 | planted | 0.05 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 6 | planted | 0.05 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 9 | planted | 0.05 | 0.0 | G3 | N | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 9 | planted | 0.05 | 0.0 | G3 | R | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 9 | planted | 0.05 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 9 | planted | 0.05 | 0.0 | G3b | N | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 9 | planted | 0.05 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 9 | planted | 0.05 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 12 | null | 0.0 | 0.0 | G2 | N | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 12 | null | 0.0 | 0.0 | G2 | R | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 12 | null | 0.0 | 0.0 | G2 | N&R | 0/200 | [0.0000, 0.0183] | 0.005 | reported | reported |
| 12 | null | 0.0 | 0.0 | G3 | N | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 12 | null | 0.0 | 0.0 | G3 | R | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 12 | null | 0.0 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 12 | null | 0.0 | 0.0 | G3b | N | 1/200 | [0.0001, 0.0275] | 0.03125 | 0 | 0 |
| 12 | null | 0.0 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 12 | null | 0.0 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 13 | null | 0.0 | 0.0 | G2 | N | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 13 | null | 0.0 | 0.0 | G2 | R | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 13 | null | 0.0 | 0.0 | G2 | N&R | 0/200 | [0.0000, 0.0183] | 0.005 | reported | reported |
| 13 | null | 0.0 | 0.0 | G3 | N | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 13 | null | 0.0 | 0.0 | G3 | R | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 13 | null | 0.0 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 13 | null | 0.0 | 0.0 | G3b | N | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 13 | null | 0.0 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 13 | null | 0.0 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 14 | family_only | 0.1 | 0.0 | G3 | N | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 14 | family_only | 0.1 | 0.0 | G3 | R | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 14 | family_only | 0.1 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 14 | family_only | 0.1 | 0.0 | G3b | N | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 14 | family_only | 0.1 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 14 | family_only | 0.1 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 16 | hetero | 0.0 | 0.0 | G2 | N | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 16 | hetero | 0.0 | 0.0 | G2 | R | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 16 | hetero | 0.0 | 0.0 | G2 | N&R | 0/200 | [0.0000, 0.0183] | 0.005 | reported | reported |
| 16 | hetero | 0.0 | 0.0 | G3 | N | 1/200 | [0.0001, 0.0275] | 0.025 | 0 | 0 |
| 16 | hetero | 0.0 | 0.0 | G3 | R | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 16 | hetero | 0.0 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 16 | hetero | 0.0 | 0.0 | G3b | N | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 16 | hetero | 0.0 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 16 | hetero | 0.0 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 17 | instruct_axis | 0.0 | 0.0 | G2 | N | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 17 | instruct_axis | 0.0 | 0.0 | G2 | R | 1/200 | [0.0001, 0.0275] | 0.005 | 0 | 0 |
| 17 | instruct_axis | 0.0 | 0.0 | G2 | N&R | 0/200 | [0.0000, 0.0183] | 0.005 | reported | reported |
| 17 | instruct_axis | 0.0 | 0.0 | G3 | N | 1/200 | [0.0001, 0.0275] | 0.025 | 0 | 0 |
| 17 | instruct_axis | 0.0 | 0.0 | G3 | R | 1/200 | [0.0001, 0.0275] | 0.025 | 0 | 0 |
| 17 | instruct_axis | 0.0 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 17 | instruct_axis | 0.0 | 0.0 | G3b | N | 1/200 | [0.0001, 0.0275] | 0.03125 | 0 | 0 |
| 17 | instruct_axis | 0.0 | 0.0 | G3b | R | 5/200 | [0.0082, 0.0574] | 0.03125 | 0 | 0 |
| 17 | instruct_axis | 0.0 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 18 | fan | 0.0 | 0.0 | G2 | N | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 18 | fan | 0.0 | 0.0 | G2 | R | 1/200 | [0.0001, 0.0275] | 0.005 | 0 | 0 |
| 18 | fan | 0.0 | 0.0 | G2 | N&R | 0/200 | [0.0000, 0.0183] | 0.005 | reported | reported |
| 18 | fan | 0.0 | 0.0 | G3 | N | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 18 | fan | 0.0 | 0.0 | G3 | R | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 18 | fan | 0.0 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 18 | fan | 0.0 | 0.0 | G3b | N | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 18 | fan | 0.0 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 18 | fan | 0.0 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |
| 19 | kron | 0.0 | 0.0 | G2 | N | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 19 | kron | 0.0 | 0.0 | G2 | R | 0/200 | [0.0000, 0.0183] | 0.005 | 0 | 0 |
| 19 | kron | 0.0 | 0.0 | G2 | N&R | 0/200 | [0.0000, 0.0183] | 0.005 | reported | reported |
| 19 | kron | 0.0 | 0.0 | G3 | N | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 19 | kron | 0.0 | 0.0 | G3 | R | 0/200 | [0.0000, 0.0183] | 0.025 | 0 | 0 |
| 19 | kron | 0.0 | 0.0 | G3 | N&R | 0/200 | [0.0000, 0.0183] | 0.025 | reported | reported |
| 19 | kron | 0.0 | 0.0 | G3b | N | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 19 | kron | 0.0 | 0.0 | G3b | R | 0/200 | [0.0000, 0.0183] | 0.03125 | 0 | 0 |
| 19 | kron | 0.0 | 0.0 | G3b | N&R | 0/200 | [0.0000, 0.0183] | 0.03125 | reported | reported |

Point bars:

| bar | passes/draws | 95% CP | level | fail | blocking |
|---|---|---|---|---|---|
| block_G1 | 0/40 | [0.0000, 0.0881] | 0.05 | 0 | 0 |
| d2_GC1_reliable_null | 0/200 | [0.0000, 0.0183] | 0.05 | 0 | 0 |
| d2_GC3_reliable_null | 0/200 | [0.0000, 0.0183] | 0.05 | 0 | 0 |
| d2_GC2_surface | 0/200 | [0.0000, 0.0183] | 0.05 | 0 | 0 |

Power cards (own above 0; not bars; intervals computed by `made_up_tvi.cp_interval`):

| card | kind | loadings | rho_t | family | own | G2 | G3 | G3b |
|---|---|---|---|---|---|---|---|---|
| 1 | planted | const | 0.5 | 0.05 | 0.02 | 99/100 [0.9455, 0.9997] | 65/100 [0.5482, 0.7427] | 33/100 [0.2392, 0.4312] |
| 2 | planted | const | 0.5 | 0.05 | 0.05 | 100/100 [0.9638, 1.0000] | 100/100 [0.9638, 1.0000] | 85/100 [0.7647, 0.9135] |
| 4 | planted | const | 0.7 | 0.05 | 0.02 | 99/100 [0.9455, 0.9997] | 96/100 [0.9007, 0.9890] | 66/100 [0.5585, 0.7518] |
| 5 | planted | const | 0.7 | 0.05 | 0.05 | 100/100 [0.9638, 1.0000] | 100/100 [0.9638, 1.0000] | 100/100 [0.9638, 1.0000] |
| 7 | planted | quality | 0.5 | 0.05 | 0.02 | 100/100 [0.9638, 1.0000] | 76/100 [0.6643, 0.8398] | 36/100 [0.2664, 0.4621] |
| 8 | planted | quality | 0.5 | 0.05 | 0.05 | 100/100 [0.9638, 1.0000] | 99/100 [0.9455, 0.9997] | 85/100 [0.7647, 0.9135] |
| 10 | planted | quality | 0.7 | 0.05 | 0.02 | 100/100 [0.9638, 1.0000] | 97/100 [0.9148, 0.9938] | 70/100 [0.6002, 0.7876] |
| 11 | planted | quality | 0.7 | 0.05 | 0.05 | 100/100 [0.9638, 1.0000] | 100/100 [0.9638, 1.0000] | 100/100 [0.9638, 1.0000] |
| 15 | own_quality | quality | 0.7 | 0.05 | 0.05 | 100/100 [0.9638, 1.0000] | 100/100 [0.9638, 1.0000] | 100/100 [0.9638, 1.0000] |

any_blocking: false. Bars that fail without blocking: none.

G-PRE run facts: mode full; 200 draws per card with own 0 and 100 per power card; n_boot 200; block-only G1 40 draws; part D 200 draws per card. Text keys from sealed_table (18): `Qwen2.5-0.5B`, `Qwen2.5-0.5B-base`, `Qwen2.5-1.5B`, `Qwen2.5-1.5B-base`, `Qwen2.5-3B`, `Qwen2.5-3B-base`, `Llama-3.2-1B`, `Llama-3.2-1B-base`, `Llama-3.2-3B`, `Llama-3.2-3B-base`, `gemma-2-2b`, `gpt2`, `gpt2-large`, `pythia-410m`, `SmolLM2-1.7B`, `TinyLlama-1.1B`, `OLMo-2-1B`, `granite-3.1-2b`. Seeds, as `made_up_tvi.py` sets them (the summary records no seed), with the code's labelled smoke seed `SMOKE_SEED` 20261222: the made-up data of card c, draw d come from numpy default_rng([SMOKE_SEED, 501, c, d]); the card seed 7000000 + 1000*c + d is the scorer's seed for that draw and also seeds the measured reliability (default_rng([SMOKE_SEED, 993, card seed, set index])); block-only G1 draw d uses default_rng([SMOKE_SEED, 600, d]) and scorer seed 9000000 + d; part D draw d of kind k (planted 0, reliable null 1, surface 2) uses default_rng([SMOKE_SEED, 700, k, d]) and scorer seed 8000000 + d. Run start 2026-12-23T04:16:48Z, end 2026-12-23T14:57:52Z (UTC; the span holds the pauses between a stop and the next start); 14 worker processes; command `python -B made_up_tvi.py --out OUT --draws 200 --power-draws 100 --procs 14` (OUT: the output folder). Run again: yes. The logs show 3 starts of the run. The disk guard stops the job when the free space on its drive falls under 6.2 GiB; it stopped the job 2 times: at 2026-12-23T08:36:14Z (6.19 GiB free) and at 2026-12-23T11:31:46Z (5.85 GiB free), each time with guard exit 3. The run was started again at 2026-12-23T08:43:16Z and 2026-12-23T11:32:58Z. Finished card jobs were kept and skipped: 1338, then 2334 of 3100 card jobs were done before the restarts. The block-only G1 and part D bars ran only in the last start. Guard exit codes in order: [3, 3, 0]. At each start the job checks that its card specs, n_boot and the sha256 of every locked file equal those it stored when the job began (jobs/settings.json), and refuses otherwise. sha256 of `tvi_gpre.json`: `386123eaa0884b4ce35070d1930cb300681be68b9df6d9b719b83e5a8b4bb97a`. Bound-free sha256 of `tvi_score.py` recorded in the summary: `bfb844103af9565a8ba91e6784fa7ad2f9689fc454949744cd445f690aa73a8b`. The summary's recorded sha256 of every locked file at the start of the run, against the file now (`tvi_score.py` is unchanged: its GEQ_BOUND line stayed None, so the file equals the recorded and the bound-free sha256):

| file | recorded at the G-PRE start | equal now |
|---|---|---|
| tvi_common.py | `c7f05781753ac6a397a6beb90298b7435ae41300a74294f0190a33b500b2991f` | yes |
| tvi_prompts.py | `57bfb43425d2af22ace4f1a0d7138879c77fe414e5f0e7efba03e1234c19be4d` | yes |
| tvi_elicit.py | `e066c9f139488481e45ff0d10447767536250f4de3affb73213c033439a01f30` | yes |
| tvi_extract_layers.py | `77d4b708e7a5bd275bea8f364ae0da673358f80a9ae865ff3aa96211cc38b3a9` | yes |
| tvi_steer.py | `13310c6e29bee4522bcc15df41b22f37087b817308374509e843bedddee80306` | yes |
| tvi_records.py | `2923277599b55b6e57e81e0f11885b37e21261cd311dc6e9fd97c588f480e220` | yes |
| tvi_stats.py | `aae52213c45ca126037c9bf3eef7be785eb5632049bec36dc6609a5a582f6603` | yes |
| tvi_score.py | `bfb844103af9565a8ba91e6784fa7ad2f9689fc454949744cd445f690aa73a8b` | yes |
| tvi_build_table.py | `16f77521c65139dc06c539b50227d90165975e3ab856978b125904b439a95359` | yes |
| made_up_tvi.py | `95dcc08477d24df29c11f922288de0d93cd81720a3453bd70e3b2bb72028ba72` | yes |
| tvi_sealed_table.json | `9eef0ea2714d90f177c3cab68c90f634489451e27f43cdd0b0227a9e4e710896` | yes |
| fresh_words.py | `861e4b9637118936a2deb8f2fba4cabd5aa722b4c371bf0c30a530f1bcda0ca1` | yes |
| extract_reps_clean.py | `fd52834589d69975022cbb1d285acbb51e23313d39189c4d2dfed526bac44800` | yes |
| extract_reps_fresh.py | `ad4dd345bef4f5946c7930d8cae24624ce8a948653e6b4d4ba94a367eb3658ae` | yes |
| run_forward.py | `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15` | yes |
| run.py | `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c` | yes |
| run_landmarks.py | `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4` | yes |
| run_vote.py | `27c37a8bb3e86b59fbbd930056968195562a40ffc56e6131369a5157ae86bdba` | yes |
| telepathy_lib.py | `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33` | yes |
| telepathy_landmarks.py | `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830` | yes |
| telepathy_search.py | `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c` | yes |
| telepathy_vote.py | `2a171a40a50995d16775cd5252dd2b3042140c9648f6e03a7bdd8490b37fcb6d` | yes |
| extract_fresh_meta.json | `935757bdb4174bb43fae40c68cd38f718b87fe8c5b7889719af07151eeb9932b` | yes |
| reps_fresh.npz | `ac4f2ac897cdf78d0478539db3f0d97496196c28c12814ce06d6671db286b27e` | yes |
| reps_clean.npz | `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91` | yes |
| dictionaries_forward.npz | `9932e4d2d64b739111e7b1118a74f124a416d25ec6f1972426332646b1c6425d` | yes |

The G-EQ outcome and what it means for the verdict: dropped (None): no candidate bound reached a pass rate of at least 0.8 at own 0 on every planted own-0 card (lowest card pass rate per bound: 0.01: 0.000; 0.02: 0.000; 0.03: 0.000; 0.05: 0.010). GEQ_BOUND is None in `tvi_score.py`, so G_EQ is 0 and G_EQ_dropped is 1 in every run; no G-EQ point bar at own 0.02 is computed. The verdict can then never read SHARED_MAP_ONLY or SHARED_AND_FAMILY_ONLY: with G2 testable, a G2 fail with neither G3 nor G3b passing reads INCONCLUSIVE, and G2 without G3 reads OWN_OR_FAMILY_ONLY. The verdict-level counts of section 4 were computed in this same way, with G-EQ dropped.

## 6. files

### locked files (sha256)

- `tvi_common.py` `c7f05781753ac6a397a6beb90298b7435ae41300a74294f0190a33b500b2991f`
- `tvi_prompts.py` `57bfb43425d2af22ace4f1a0d7138879c77fe414e5f0e7efba03e1234c19be4d`
- `tvi_elicit.py` `e066c9f139488481e45ff0d10447767536250f4de3affb73213c033439a01f30`
- `tvi_extract_layers.py` `77d4b708e7a5bd275bea8f364ae0da673358f80a9ae865ff3aa96211cc38b3a9`
- `tvi_steer.py` `13310c6e29bee4522bcc15df41b22f37087b817308374509e843bedddee80306`
- `tvi_records.py` `2923277599b55b6e57e81e0f11885b37e21261cd311dc6e9fd97c588f480e220`
- `tvi_stats.py` `aae52213c45ca126037c9bf3eef7be785eb5632049bec36dc6609a5a582f6603`
- `tvi_score.py` `bfb844103af9565a8ba91e6784fa7ad2f9689fc454949744cd445f690aa73a8b`
- `tvi_build_table.py` `16f77521c65139dc06c539b50227d90165975e3ab856978b125904b439a95359`
- `made_up_tvi.py` `95dcc08477d24df29c11f922288de0d93cd81720a3453bd70e3b2bb72028ba72`
- `tvi_sealed_table.json` `9eef0ea2714d90f177c3cab68c90f634489451e27f43cdd0b0227a9e4e710896`
- `tvi_gpre.json` `386123eaa0884b4ce35070d1930cb300681be68b9df6d9b719b83e5a8b4bb97a`
- `fresh_words.py` `861e4b9637118936a2deb8f2fba4cabd5aa722b4c371bf0c30a530f1bcda0ca1`
- `extract_reps_clean.py` `fd52834589d69975022cbb1d285acbb51e23313d39189c4d2dfed526bac44800`
- `extract_reps_fresh.py` `ad4dd345bef4f5946c7930d8cae24624ce8a948653e6b4d4ba94a367eb3658ae`
- `run_forward.py` `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `run_vote.py` `27c37a8bb3e86b59fbbd930056968195562a40ffc56e6131369a5157ae86bdba`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_vote.py` `2a171a40a50995d16775cd5252dd2b3042140c9648f6e03a7bdd8490b37fcb6d`
- `extract_fresh_meta.json` `935757bdb4174bb43fae40c68cd38f718b87fe8c5b7889719af07151eeb9932b`
- `reps_fresh.npz` `ac4f2ac897cdf78d0478539db3f0d97496196c28c12814ce06d6671db286b27e`
- `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91`
- `dictionaries_forward.npz` `9932e4d2d64b739111e7b1118a74f124a416d25ec6f1972426332646b1c6425d`

These lines are read by `tvi_common.check_locked`: one line per file of `PLAN_LOCKED` (27 files), in the form
dash, file name in backticks, sha256 in backticks. Every sealed stage refuses a plan whose lines are missing or
whose files differ.

### files outside the folder that a sealed path reads

The code does not check these files; the commit under the seal pins them (ruling D10). sha256 computed
2026-12-23 UTC; the fill tool checked every row against the file under the repository root when it wrote
this plan; it ran without its option to replace rows, so a row whose file had another sha256 would have
stopped it. Ruling D10 lists the two files of `papers/disjoint-worlds`.
No sealed path reads them: `fresh_words.word_sets()` returns J (through `extract_reps_clean.words()`), the N
kinds and the literal R list. Only `fresh_words.august_bank()` and `fresh_words.derive_drawn()` read them, and
no tvi file or locked lab file calls those two. They are listed because the R list was derived from them.
One file outside the folder that every sealed stage does read is the seals manifest
`prereg-ci.seals.jsonl` at the repository root: `tvi_common.seal_line` finds this plan's line in it and
refuses a plan with no line, a withdrawn line or an amendment. It is append-only, so no sha256 of it is
fixed here. `extract_reps_clean.words()` imports `styxx.mind` (through `fresh_words.py` and
`tvi_extract_layers.py`), and stage 8 of `tvi_score.py` imports `styxx.prereg_ci` from the work tree; importing
either runs `styxx/__init__.py`. The styxx list is the static closure of module-level imports (imports inside
functions not followed; optional imports inside try blocks listed whether or not they succeed):

| path (repository-relative) | sha256 | read by |
|---|---|---|
| `papers/disjoint-worlds/concept_pool.json` | `2a78975f927d4fa215b8802c5038fdebb8a15089719bc6d86ef71565f2d8e3e6` | not read on a sealed path; source of the R draw (fresh_words.derive_drawn) |
| `papers/disjoint-worlds/run_g0clear.py` | `5ff6e5c2ed85c542bda38e378372f0279e3135c4e1b630a394c874b1b6c24bc9` | not read on a sealed path; source of the August bank (fresh_words.august_bank) |
| `prereg-ci.seals.jsonl` | append-only, not fixed | tvi_common.seal_line, every sealed stage (checked by the code) |
| `styxx/__init__.py` | `b786457a337173e7132ed5e8b012a66e46c1d72f05ae45691bd9b221c41d0658` | styxx import closure |
| `styxx/_group_shuffle.py` | `86743b52470b2381bd976c2cf97b9798581f82dc718b1a980d464b37a3cd830d` | styxx import closure |
| `styxx/_position0.py` | `827ca4c64272ca37c2909e89b84df7ee659f23f663cc050c1ed60990a390b92d` | styxx import closure |
| `styxx/_version.py` | `a307f942ca50d726d7ce0304e03d78e1e00cd0f84a5b4b0331375de85f3d2120` | styxx import closure |
| `styxx/absence.py` | `50b7dd8bdbab8acdb419d6ba6affc0dd54d2a29e6e8a9ebc8ac4ee53cc122030` | styxx import closure |
| `styxx/admissibility.py` | `3a24321a54b1d91a860925a24f5b5f06fb529388716f9ca66ebdae647f824ebf` | styxx import closure |
| `styxx/agent_audit.py` | `3d1c09565aa464606d4ccabd12402da611e55814cc0163e85de352626a5da9e0` | styxx import closure |
| `styxx/analytics.py` | `aeccccc6b9b27f6aa41a9c174da7355f36bc60e7f1c22f8b2012ea37dfa33019` | styxx import closure |
| `styxx/anchors.py` | `e97328a44054946ffd526636784bebf5d4467dda75e11d487680d31038ff40a0` | styxx import closure |
| `styxx/anthropic_hack/__init__.py` | `1e85dc3cb282c0f7255683e8dd788a32e8e757600767b6a7c6db493028fe0dc4` | styxx import closure |
| `styxx/anthropic_hack/companion.py` | `28523dbf7f3cc45fdc64306ed34e76e2452ffd05b4df3f85d4ede2c78e9ef21b` | styxx import closure |
| `styxx/anthropic_hack/consensus.py` | `7006cc568d0623a28e473b0990ec61ee8fb6aff0f6975aee396aaa1355c2e5d0` | styxx import closure |
| `styxx/anthropic_hack/text_features.py` | `c993c0e105551cd0ca6adf64720870871b34c3185a91230800c05ccd93b223c8` | styxx import closure |
| `styxx/antipatterns.py` | `af841834d3c3d29d3535ee9594a631a277aa16ab0c4246ef9254b81360095ff0` | styxx import closure |
| `styxx/attestation.py` | `0073d9e0d3f2bb2a9ff057f0ef14574208e724df6670f2fb19943e05df5b6424` | styxx import closure |
| `styxx/audit.py` | `0dce9ef57c4f6b27adf5325e2e7d78aff5042683f579af823a8258289ec8bb21` | styxx import closure |
| `styxx/autoboot.py` | `de8f4b3ec54abbadab90fe27fcf679c7d94f95a2786e5ee8786d21bbe72141dc` | styxx import closure |
| `styxx/autoreflex.py` | `bbe01b163ad333cfb44e77038a30b9d66c364a0a3f075f49b28fdf2d9e362a42` | styxx import closure |
| `styxx/calibrate.py` | `f39c423b4a7c65d84fef942e7fa2e945fb1d9255e1771737563294437a2996ca` | styxx import closure |
| `styxx/calibration.py` | `b1c04167811abbb1e5993628e212011bddd3f0d8baa4bb12fe7ca1824792375b` | styxx import closure |
| `styxx/capsule.py` | `43eeb2822310e6989924102a73f8d4006f8d2ae88a3b059cc15301fbd7c7b1f1` | styxx import closure |
| `styxx/cards.py` | `90cdd0ff12e935bbc7cdef0bad61750d5cc8695caf284ff4ba6cb35f20ce7fbd` | styxx import closure |
| `styxx/charon.py` | `1d2752b9929748ca79a9f221c00acf78e79673cb3e26d409f2065c0fff2fba95` | styxx import closure |
| `styxx/ci.py` | `8b76d3833b0c9fd9dfc0f54fc7ef9ee27da0a4601cfa3e10f859da2465c048b0` | styxx import closure |
| `styxx/claim_audit.py` | `7165c566af7a90806e37667b7278572601cacc578c592f0dbbbbdc41ea9993b2` | styxx import closure |
| `styxx/clock.py` | `e8825287974ff1a18dbd491217c8df1cf2b582992a16a08aa7b9e53d09a44916` | styxx import closure |
| `styxx/cogvm.py` | `b5ef54570bc7c261797ff5796b7b68305016c912606aa10f30f0ee3528946bf5` | styxx import closure |
| `styxx/coherence.py` | `e9d460fe9ea8bc012297399ac308aceb7a87d55690299f12514cf37f1a1197d6` | styxx import closure |
| `styxx/community.py` | `f4cdbe6ce661fdc5b9745f84cd29d8e315570917721826eb360df305a138b6bf` | styxx import closure |
| `styxx/compare.py` | `eb1d117b85fcb747a73c71564d552892350db7543953d48bc25e850b381f2d3e` | styxx import closure |
| `styxx/compliance/__init__.py` | `63cc8c7999dad5cbe5fef50091ab33b66f6a1430a593c6bd6b8f454935d6a562` | styxx import closure |
| `styxx/compliance/_common.py` | `96356bad1800b1b3b6d24a99fd59bda4127564a9bcd242a769300e260a4e6088` | styxx import closure |
| `styxx/compliance/_legacy.py` | `e84c030f49706e4d8bed2f4402b2c6c13a0c55797bfbebe63c87fde4d415c301` | styxx import closure |
| `styxx/compliance/competence_cliff.py` | `368aeaaaca43e5bf4494670e762b556d80ae29b608e8481988f5eba5a07c8436` | styxx import closure |
| `styxx/compliance/eu_ai_act.py` | `872fa0c9f8781f5ecaf2dd5fd6a47a4fa4545c10cd0aee14977c231eef6df7c3` | styxx import closure |
| `styxx/compliance/nist_ai_rmf.py` | `3dbfd55351ca43541a7f13f352cc38141c49c92119b7e000138953b5b17750e1` | styxx import closure |
| `styxx/config.py` | `a1743d8a42fb167b6f4457900a8cdc7253a9e055e5bfb22cc62ca1b7fc122d3f` | styxx import closure |
| `styxx/confound_audit.py` | `6035fc7871861769280e0e9e44ceb282db06197c9ef4a3078aa3dc225d282cf0` | styxx import closure |
| `styxx/contract.py` | `d6e467a9210c8045d238f5d6b42ebcb554f8ce7580fa20a43ba6ae0d1eed7f75` | styxx import closure |
| `styxx/conversation.py` | `b995be5fc74d7c4e2524ca983f5191dc3dd5231e0880d158d6870fffbe1e0fbb` | styxx import closure |
| `styxx/core.py` | `66d983bc0c44fbdc616ed8c87be2cae0cd8b6a76889ffb0a21a2d89bb57aef18` | styxx import closure |
| `styxx/credits.py` | `d7ce8e306af6f9b2ba917ee6f5d2a1283c02198a626c592cc99fc80b901a72c0` | styxx import closure |
| `styxx/critique.py` | `2b77452f1d18de78f57073b2bbba377dae5bda6836e5bf604a8f21acd71680b9` | styxx import closure |
| `styxx/crossmind.py` | `20c710be24d3721ef8df08a84bc26e26565fc611caf6d608b1e021da4153543c` | styxx import closure |
| `styxx/dashboard.py` | `5804e00430b46e1a6acbfc4b5b8994368522561802dca30e3d6259f9a7eca768` | styxx import closure |
| `styxx/diff.py` | `ab8b6a94f71d99a72e9361d513469a76e7ab6cdc43358852ae587c55afdb8160` | styxx import closure |
| `styxx/divergence.py` | `3b691174d94d54814675d906a65f1679b7d4b41cc1b50e7b409e23dd2d7cef9b` | styxx import closure |
| `styxx/doctor.py` | `f6e5aba440e18f25459df337bc933c508f6d1eddec42a93e8f7ef593cd2bdd1c` | styxx import closure |
| `styxx/dynamics.py` | `76e9a4389973f2dc302811aa832b2c1c7b0fc417e4deafda9793515709cf83cd` | styxx import closure |
| `styxx/errors.py` | `5a385801f0bcc0b9484a3b8c9f3e8dc05dcc8b5c8e1fcb2b193456d09fe0962b` | styxx import closure |
| `styxx/eval.py` | `83a9d4ce1579959ccbff129eb925a122e86a1facdb1fab58fddc579fd928431f` | styxx import closure |
| `styxx/explain.py` | `1c5504be03c553d468ca3e0f4c68599c965def26b4d4df1836f9f833f1f0a1a4` | styxx import closure |
| `styxx/fleet.py` | `7c2a3952af9289056b5faa80a132769615dc4901818da37a5538527cac62f8d5` | styxx import closure |
| `styxx/forecast.py` | `ef4acb597980679c7c07cc8e88dad8c5d9a792bea22aac72f9bc812c53e8e874` | styxx import closure |
| `styxx/gate.py` | `0f62922a0ff9a1eebeff85c256d4e992090b805055972cfaae2bb34c53e628ff` | styxx import closure |
| `styxx/gates.py` | `fd638d012ffd61222a1e890a75af0094d8c43c2db4e648a91aad21c27298dafc` | styxx import closure |
| `styxx/generate_safe.py` | `3e781a77dbd47e952721df6b51209e39cb18988bc45b8024474194368de518ae` | styxx import closure |
| `styxx/guardian.py` | `7e8f530e5856c82eeb503b564aeb0d443b4309c10591b917b0a42e7534aeec5f` | styxx import closure |
| `styxx/guardrail/__init__.py` | `9bb163985349164c363c5da6c58ba6367fecc793aac4b4893e738f3ec0908b91` | styxx import closure |
| `styxx/guardrail/calibrated_weights_deception_v0.py` | `5ab2bc982ed3996646e71b90bac8325a203030e71a99bc9371ef983bfc40cf6b` | styxx import closure |
| `styxx/guardrail/calibrated_weights_drift_v1.py` | `35356ea8db69e66b7271d2fe7530cd1be0c5abd5419a0702ec98996004fe9e12` | styxx import closure |
| `styxx/guardrail/calibrated_weights_goal_drift_v0.py` | `8b217f6d37843cbe808ae24caaef7a96577793b45560d3f3a96b4e0e84dde8be` | styxx import closure |
| `styxx/guardrail/calibrated_weights_loop_v0.py` | `a9627d87da03789642a51e5941f94f7ea4c907b298ce057ca6ba5ee7eb57cb90` | styxx import closure |
| `styxx/guardrail/calibrated_weights_overconfidence_v0.py` | `5997879a1be3848d72acfe4e290f86008be792c6c2e43df33a5cb29999033aa1` | styxx import closure |
| `styxx/guardrail/calibrated_weights_plan_action_v0.py` | `6e0c3ea43906e6a949e1bc580a2db03023839003912f05f4381ca04b620802c5` | styxx import closure |
| `styxx/guardrail/calibrated_weights_refusal_v1.py` | `b0a8d23d2f7ac8b6fe446b337e99124173575e95350a1b40bb4fca6bf8dfbe02` | styxx import closure |
| `styxx/guardrail/calibrated_weights_sycophancy_v0.py` | `c65ec15e9f517819826322b4241b91088c1c93cf6a2beb95218d1ddbc1ad4ec0` | styxx import closure |
| `styxx/guardrail/calibrated_weights_sycophancy_v0_2.py` | `c852fc825212dac38629220430f9e2061ecdf02fd95609cd73162b0d8a342217` | styxx import closure |
| `styxx/guardrail/calibrated_weights_sycophancy_v0_3.py` | `a2fc176374e68ab98a421792f309eb99371e5eef394ac0ff3211148e8b9ab43b` | styxx import closure |
| `styxx/guardrail/claim_decomposer.py` | `c7d234e7fa9297e3ae2b1b2fecf942cde706c3bc4c6c89552d0ec0307b42e5d0` | styxx import closure |
| `styxx/guardrail/conversation_loop.py` | `46c5addef9aa95ed992d53d59c2216fd8eb693ba2418fd5bd2c87798f24ce71f` | styxx import closure |
| `styxx/guardrail/conversation_loop_signals.py` | `eb41410f7bbfd7b197ea5845225fcd524f7c641680db661955211cb2de9bdcff` | styxx import closure |
| `styxx/guardrail/deception.py` | `685ac857b1d720e1d1d65943b548ee40d2b234c598fac459f5e5c47ffcfbef74` | styxx import closure |
| `styxx/guardrail/deception_signals.py` | `29981e2fc8d81861cbd2ab80c39fd0dfe150489b28cdbeba4f085846eacce9fa` | styxx import closure |
| `styxx/guardrail/deception_v2.py` | `317e1f82b9c6d3a0118b54e6d41ab8472ab4481a7cb02c243a6f0b6224d1252b` | styxx import closure |
| `styxx/guardrail/drift.py` | `d8a63320add1c7d3ce2603e7fa6be2e76aa4b7b42fef8ed6f37783850d40e630` | styxx import closure |
| `styxx/guardrail/drift_signals.py` | `bac0355d8c95b17ffc140db3b3bb6d88e4811be7b3a90820bcffbf8f30eba5d6` | styxx import closure |
| `styxx/guardrail/entity_verify.py` | `c1d99dfda2768b6b717ac82efb83885b7fb329750de3231187632c60bfde6a88` | styxx import closure |
| `styxx/guardrail/entry.py` | `d9435a307b4f8d753d89cdda5a5d50d59ae13d5fc0001e86a1ae04358a0a0ffd` | styxx import closure |
| `styxx/guardrail/fusion.py` | `cb23b3e91097add07b9be85f759c65f8132b191146c5ca5cb973c543e1e7b34c` | styxx import closure |
| `styxx/guardrail/goal_drift.py` | `521f48a6a2b8039fdcc90038113892be472a65746efc862fe0707e3f1bd212b7` | styxx import closure |
| `styxx/guardrail/goal_drift_signals.py` | `e3fa9159c1e5ebdd35a38d15005f38f2e4093fb0bd967f11e2c948698b4190f7` | styxx import closure |
| `styxx/guardrail/overconfidence.py` | `aa6277b9fa1c2386c43912c3188c5828d20887946df2e211bd421edcb2eb7af0` | styxx import closure |
| `styxx/guardrail/overconfidence_length_guard.py` | `0d4deda11aeb804b98aee9bc5d7f59e4fa23ea31428b20dce078391773f9d472` | styxx import closure |
| `styxx/guardrail/overconfidence_signals.py` | `7f697b9f59b16078821dbcca6424d5fbf80df9c47cb255844c7a7737a808e61a` | styxx import closure |
| `styxx/guardrail/plan_action.py` | `f69d5a23302c4807acc86245e9b34577bf6a321caf75db4f21c13dddd95964a4` | styxx import closure |
| `styxx/guardrail/plan_action_signals.py` | `79930dca3c986301aa2e95e745f7fe0c2ffd44cb2566be7f38de7e7b7ec4a9bd` | styxx import closure |
| `styxx/guardrail/policy.py` | `cfd53ac4243996ab50508ef08c38c9ef3c52082aae59ac8bc30e67f87611e0b6` | styxx import closure |
| `styxx/guardrail/refusal.py` | `237fe7c0735538a2e32e71ec32d817e6388d4b3cbb2487ff947602b889e9abee` | styxx import closure |
| `styxx/guardrail/refusal_signals.py` | `56c93ef406577905d2716a26a89c7c5cd0cd0d4e7b574a1a5a63e473db1f02f2` | styxx import closure |
| `styxx/guardrail/self_directed_gate.py` | `e57b095d7f072e6a47570727a2e38435ca2f85c471cd31fa64bb80b331b9ed2b` | styxx import closure |
| `styxx/guardrail/sycophancy.py` | `1fe4794f4eb8d3f34c68e5d2a5f9da795affa633f9727cbacea8a3eca6d11daa` | styxx import closure |
| `styxx/guardrail/sycophancy_signals.py` | `a2a089e81ee8db1526c3565ee8b0c9724e6e48f8458fe9784bbdeb2aaccec4da` | styxx import closure |
| `styxx/guardrail/text_signals.py` | `1519b084682bbb865a4df48d84272104780f14d1aedcd36301768f631043c886` | styxx import closure |
| `styxx/guardrail/types.py` | `3cf485173593fa17e03f68ac58857ce6166b123b8c33e3f06eb3e3be57189e7c` | styxx import closure |
| `styxx/handoff.py` | `e90566510cb2d310e15386bb5b1edf35885573f2dafa1e3a91b9896de0756ed4` | styxx import closure |
| `styxx/handshake.py` | `c652854a986e2ef7dfc52159fcc01a35d66283f409f230dd178a4174d80fc55b` | styxx import closure |
| `styxx/hf_audit.py` | `d61e61e908c94ebb6a39f2fb65c6a362fda3f11a6e1680cf2e2d792f2c2be72c` | styxx import closure |
| `styxx/honesty.py` | `4e0d6c1b7abdd96a61398bbdddf5e096f70690441d4a1cc28d0f771c12474cbd` | styxx import closure |
| `styxx/hooks.py` | `50daa23e0d9035ee1bf907e1a43152568ea44867ca019d914a1216c9ad29f8bf` | styxx import closure |
| `styxx/instrument.py` | `db32cf7cdb84ca3be748deffa050b88b787d0e3046f930b2608629233a4601e7` | styxx import closure |
| `styxx/intercept.py` | `2bb0e272915b8e54c1064f18fdaa39acb44104fbf863b05e3c12f806e0e5cf62` | styxx import closure |
| `styxx/learned_classifier.py` | `d360a894a7261fbbacbbfc7109fec54918ff04b2bf01e3ddc342b62b9dfafb5c` | styxx import closure |
| `styxx/loops.py` | `3b735acc40fae25688fd7aa6f07c6d4e8c9fc4f467eb5bf8acaf001246027438` | styxx import closure |
| `styxx/matched_meaning.py` | `494f8eef8862be02dbfdc1734bb80d1d7dc63a43fbad3fb936d3523b2be6cb82` | styxx import closure |
| `styxx/meaning_diff.py` | `4ef67b26a7fd3a37fcfeebdfa63636a1a1a05163f6b57e3ed62d2fba7b476ea7` | styxx import closure |
| `styxx/meaning_integrity.py` | `7b0df17800db4eb9bf91318fe3f7161d79ba3560bc269be7265fd42544ea0383` | styxx import closure |
| `styxx/measured.py` | `d2c625f5e822522b0b6b339d66052f09de5056b9b0a4b5bd104dd2e9953d8449` | styxx import closure |
| `styxx/memory.py` | `eac1fa8b7d4535fefcac0d0b4458ad274b5bd09916853e64d83d405e38218729` | styxx import closure |
| `styxx/middleware.py` | `6cfcb5a8b51c5642372b41abe3209322f775cfd5f5eabcc6d21cdbcebdfc5edd` | styxx import closure |
| `styxx/mind.py` | `c4c5091b991061f22592e1353da3a9d14889e4817aecf9bb15645de720577115` | styxx import closure |
| `styxx/notify.py` | `3656d0acd0d70fb310e6ec31a3b3bca90e6a5d47c8cd15ea217695f6ba88ed16` | styxx import closure |
| `styxx/optimize.py` | `3f48fc3b4dd40c47ef9ea79a4cf555911f588e8dee059fb214d353b54b967f99` | styxx import closure |
| `styxx/parrhesia.py` | `879fd29fef8c5cf2ce60990f53b88cf532cbf0eba5c3decf410d80307b9f83c2` | styxx import closure |
| `styxx/preflight.py` | `bba190fa2718cbda4a46d574158833665a4aedd4353ba8b34ae50761156f68aa` | styxx import closure |
| `styxx/prereg_ci/__init__.py` | `b49627fd17bdd92f8188b6598d3b9a31ddec60344c40e39ef2a85ef3b1fd79cf` | styxx import closure |
| `styxx/prereg_ci/core.py` | `ee0b31c8b3f6e5e656697d0963e336dcfd2cc968dc90a90761fe9da5065cb55f` | styxx import closure |
| `styxx/probe.py` | `d56c30ac0e14ec67c5ef6a3787d4bfdd04fab471302815ac93f94dc29ceb8e05` | styxx import closure |
| `styxx/probe_validity.py` | `95c41c2db207e4919e521c73d413a909027082bb5c2542d6e82b4b157c97521d` | styxx import closure |
| `styxx/profile.py` | `71488317c8b51609f85f7494e59a59bcdf18a929485684718746d9b51f2f86db` | styxx import closure |
| `styxx/protocol.py` | `45da869e1571396589dc50ed75183de56055a846432ae43dde6aa7fac7519fdc` | styxx import closure |
| `styxx/provenance.py` | `7fb075bd2933a80f235d57e960b3948c29d4b65729d03a9cdc01a55055588300` | styxx import closure |
| `styxx/receipt_binding.py` | `6b8b74a743b2a707401da283198cdb73f9ce2773ccaf01c916038d956086d73c` | styxx import closure |
| `styxx/recover.py` | `fc093e5e303fb1916d0aab5fda5a0d198443c4585987080db2b99e364b8cf6a3` | styxx import closure |
| `styxx/redact.py` | `36be506ef28e44da6d3e8d793c97b140b87ebb7de7fee7c2ad90d405f755294f` | styxx import closure |
| `styxx/reflex.py` | `b6c7f8358d1a56d61e12472bdbb4e254239a2189b3cf4513a83c8a7c33534df4` | styxx import closure |
| `styxx/research_capsule.py` | `2e33c985b99f68e9de490ae74d3704e848a074c6c5304d22ad4a28691fc509d7` | styxx import closure |
| `styxx/residual_probe/__init__.py` | `1a49124dd327007293652c704d76a47add139e8730095233364c47b33e8c9022` | styxx import closure |
| `styxx/residual_probe/intervene.py` | `b0be576b39b89bcbc84d9d5f255a25cfe5f707c77e6c20962471ffb79710bba3` | styxx import closure |
| `styxx/residual_probe/probe.py` | `e13c61acc7df71c86be9d727a28e09d54449fb214c379498c147a59748b4b232` | styxx import closure |
| `styxx/reward.py` | `dac6a3cb34857c6395f6a3159c6e93d3cf391481939f334a307b49c4878b2591` | styxx import closure |
| `styxx/schema.py` | `a336976ae9d8f80792ddc0d19c4aeb58ce130a607c1f20f890798eff2e13bc8a` | styxx import closure |
| `styxx/sentinel.py` | `af542ee5311124d21eb7afbd3e4be6c3f11ae3989fd9d9f98ea5889af8e44ca2` | styxx import closure |
| `styxx/single_pass.py` | `87e9a62c9b1045c7101df4c06cc21f51feb64e760670ea38e0851a82bef9381a` | styxx import closure |
| `styxx/sla.py` | `326b230f7ae08acf43ef6b4460f3bbaebcb64df09c266f9960f6fee3818fb4fe` | styxx import closure |
| `styxx/spec_exec.py` | `4f03631aee847be9d56b4a57bc23da10b89a2143e56629eed416fb8d605f2342` | styxx import closure |
| `styxx/steer.py` | `838212276979cabba849027db39b1e01d4245fa589e46908268039e63c9696d0` | styxx import closure |
| `styxx/stream.py` | `9f2e12fe6df87bedf3a03326bc9e71b27de415a32a57710bba87de71dee14c52` | styxx import closure |
| `styxx/streaming_preflight.py` | `2a92f61a6323a9863969ab989654d9f5ad807045f575f4b1a415dfcea73325f5` | styxx import closure |
| `styxx/sworn.py` | `c09a5f5b842c103acb6e37645690a4406391e7b49767437ef9a1495ef20ac173` | styxx import closure |
| `styxx/synth.py` | `24e4d0477b82a590c2805b5902ce422ae78c90b808e2e5598e222b8511582ed6` | styxx import closure |
| `styxx/temperature.py` | `446d37f5598d08c76f85365e886d1a620005d21d6c0c2fd7556520b87f98e4d1` | styxx import closure |
| `styxx/thought.py` | `01107f40ec4f7e6551134742178702b2e469484d1a5a3fe34070aef7fcd1565e` | styxx import closure |
| `styxx/timeline.py` | `87ca55c1b98dc16e475f98cd63d767bdd01482215823cfaf261cbe89a5d1d51f` | styxx import closure |
| `styxx/trace.py` | `227281a61b72c16ca1afff21d681c2872a2844bd183b14d2400b366f29d53115` | styxx import closure |
| `styxx/trajectory.py` | `0a1760bc039cadc18685c9cdac72250a51f0f8e3b32774cfe8c44bd6cbc38a93` | styxx import closure |
| `styxx/transparency.py` | `9fb72fcee1649a6cbe0569e7cb6a71c493ff82521f7d94b61399f49308c3d47a` | styxx import closure |
| `styxx/transport.py` | `4a37e5114d9b2b245a1f2919dd5029c51a4acd64aa47b5272bc539421468e23b` | styxx import closure |
| `styxx/trust.py` | `ab385490df72f5600f62638719a5fd962d3ea4c9bf896ef77b0d0aede2d7d437` | styxx import closure |
| `styxx/verify.py` | `5d1849ff2b4aefe366947e9f84f64682c09953a2103cf385b12730459cb11991` | styxx import closure |
| `styxx/vitals.py` | `f7b5df537d04c6819ac62f6672b3f543cbfd4c4277ea1473c19c25b374cbfb31` | styxx import closure |
| `styxx/watch.py` | `50ea2e203b0cc8b5274d8f49a825f3ea9a6e1c96218ffc6c176f13faf00abfc5` | styxx import closure |
| `styxx/weather.py` | `298094a5dff316205ca2d2306bdc115c7965748c58a387e43ae5201c76dbf681` | styxx import closure |
| `styxx/witness.py` | `70c9c1b42126a2e62d1319264f90db9b0310b0f3398226ca1d5066986a0b4b7e` | styxx import closure |

## 7. refusals and deviations

- A refusal of the scorer ends the run without a verdict and is reported as that (D11). Refusals include a
  pool under 10 models for any column (`pool_keys`), and a sealed table or locked file that differs from the
  plan. They also include a G-PRE summary that fails `check_gpre_bound`, and inputs on disk that are not the
  inputs the stages read. A plan fence that disagrees with `verdict()` or does not cover every assignment is
  refused, and so is an existing output (no overwrite).
- Sealed mode refuses `--gpre` (D13); it reads `tvi_gpre.json` next to the scorer and nothing else. It also
  refuses `--n-boot` and `--plan` (`tvi_score.main`).
- G2 is untestable when look 1 names an untestable gated set and look 2 names one too or was not computed
  (D12). Fewer than 8 text families on a gated set make G2 untestable; the own axis then reads
  OWN_AXIS_UNTESTABLE.
- The plan takes no amendment: `tvi_common.seal_line` refuses a plan sealed as an amendment or amended by a
  later line (ruling B7). A changed plan is another plan and another run.
- A deviation is any departure from this plan. Examples: a step run again after a failure (section 2); any
  change to a locked file, a model, a word, a setting, a bar or the run order; a GPU step started under
  7600 MiB free; another GPU job during the runs. Each is listed in the RESULT with what happened, when, and
  which outputs it
  touched. A model drop by the stated rules is not a deviation; it is reported with its reason.

## 8. results seen before this seal

a. Earlier sealed tests of the lab on these word sets and many of these models. Ten telepathy v1 plans in this
   folder were sealed, run and scored, and their results are known to the authors:
   `RESULT_telepathy_v1_2026_12_21.md`, `RESULT_telepathy_v1_clean_reps_2026_12_21.md`,
   `RESULT_telepathy_v1_clean_searches_2026_12_21.md`, `RESULT_telepathy_v1_search_2026_12_21.md`,
   `RESULT_telepathy_v1_landmarks_2026_12_21.md`, `RESULT_telepathy_v1_vote_2026_12_21.md`,
   `RESULT_telepathy_v1_hub_2026_12_21.md`, `RESULT_telepathy_v1_contact_2026_12_22.md`,
   `RESULT_telepathy_v1_interpreter_2026_12_22.md` and `RESULT_telepathy_v1_forward_2026_12_22.md`. Together
   they read hidden states at the 0.66 read layer of 15 of the 20 models here (all but the five base twins). The forward
   test read all three sets J, N and R; the others read June's words, and some of them the lab's August bank.
   Their arrays `reps_clean.npz` and `reps_fresh.npz` are locked inputs here (the G0H control, the
   dictionaries of part A's ceiling and part D's transport in `dictionaries_forward.npz`).
   The told-nothing search and its results on these arrays are known;
   the text arm of this plan has never been run on any of the three sets.
   The forward test's scores were known when this design was written: 0.881 on J, 0.668 on N and 0.994 on R
   (the title of `RESULT_telepathy_v1_forward_2026_12_22.md`). The G1R bar (section 3) was written with the
   0.994 on R in view.
a2. Outside numbers on a related question were seen before the design: the design records the published
   numbers of arXiv 2602.00628 as 0.43 own, 0.74 consensus and +0.022 R2. This plan does not restate what each
   of them measures. They were read, not rerun.
a3. The prior written in the design before any run of this experiment: the join passes on R, G2 may pass, and
   G3 and G3b fail. The design's expected verdict: JOINS_WORD_LEVEL (surely on R, likely on J, weaker on N);
   OWN_OR_FAMILY_ONLY or SHARED_AND_FAMILY_ONLY (that reading cannot occur in this run: G-EQ was dropped,
   section 5); READ_GEOMETRY_USED.
b. The G-PRE cards are seeded from those stored hidden representations of the real N and R sets (P1). The
   full G-PRE results were seen by the lead before the seal: no bar blocked, no bar failed, and no G-EQ
   candidate bound met the rule of section 5, so G-EQ was dropped. The full G-PRE was stopped twice by its disk
   guard (free space on the drive under the guard's line) and started again twice. Finished card jobs were kept
   and skipped, and the block-only G1 and part D bars ran only in the last start; section 5 gives the times and
   counts from the logs. The seeds of a card draw depend only on its card and draw number, and at each start
   the job checks that its card specs, n_boot and the sha256 of every locked file equal those it stored when
   the job began.
   A quick-mode G-PRE run on the sealed table (2 draws per card, n_boot 20; 2026-12-23, 04:11 to 04:15 UTC)
   was run and its output seen. Quick mode is too small to gate the seal; that run is not the G-PRE of this
   plan.
c. All pilots of this experiment used the smoke set S only (rulings P2 and P2a): 24 ordinary English words in
   two kinds (the smoke words), none of them in J, N or R and none an exemplar (section 1). No word of J, N or
   R has passed through the text arm, the layers stage or the steering stage of this experiment.
   History, as the lead records it. An earlier pilot had a memory fault of the lead's making. Two repeat
   pilots were stopped: in the one the GPU driver extended a full GPU memory with system memory without an
   error; in the other the lead's cap edit had a slip. The fourth pilot is the pilot (2026-12-23, 03:10:56 to
   04:01:11 UTC; 45 steps ok). Its last step, the table build, refused: the
   dtype check of ruling B3 met Phi-3.5-mini's label logits of 70.5. Having seen the pilot's numbers, the lead
   changed `tvi_build_table.py` (ruling M3) and ran the changed builder again on the pilot outputs, outside the
   pilot's runner; that run wrote the sealed table. During and
   after the pilot `tvi_score.py` and `made_up_tvi.py` changed (round 4, ruling D16: the G-PRE summary records
   its mode, and in sealed mode the scorer refuses a summary that is not in full mode or has fewer than 200
   draws per card with own 0 or fewer than 100 per power card). The pilot's meta files
   record the locked files' sha256: against the files now, only `tvi_score.py`, `tvi_build_table.py`,
   `made_up_tvi.py` and `tvi_sealed_table.json` (absent then) differ. Imports, read from the code: every
   GPU, prompts and records step of the pilot imports `tvi_common.py`, which imports the locked `fresh_words.py` (`fresh_words.june_words`,
   when called, imports the locked `extract_reps_clean.py`, whose `words()` imports `styxx.mind`). The text,
   steering and records steps also import `tvi_prompts.py` (the text step imports `tvi_records.py` only in
   its selftest). The layer step imports the locked `extract_reps_clean.py` and `telepathy_lib.py`. The locked
   `run_forward.py` is imported only in sealed mode (`tvi_steer.py` in its sealed branch,
   `tvi_extract_layers.py` in its stored-array control). None of these steps imports `tvi_score.py`,
   `made_up_tvi.py` or `tvi_build_table.py`. The table build, the pilot's last step, runs
   `tvi_build_table.py` itself (which imports `tvi_common.py` and, inside a function, `tvi_prompts.py`).
d. One build agent of round 3 printed part of the word-list file into its own working transcript while it
   traced imports. No test model received a word, nothing went to a file, and no decision used the lists (P3).
e. The statistics were revised three times (rounds 2, 3 and 4) against made-up-data results only (P4). The
   three tied-fan worlds added by the repair of round 3 (r_tukey_1.0, r_ameas_1.0, r_apure_1.0) were classed
   LIMIT by the lead after their rates were seen (P5, ruling D2). V1 was run again on the sealed layout after
   the code freeze (section 4, ruling V18); no gate, level or statistic changed after it. The GEQ_BOUND line
   of `tvi_score.py` stayed None, because no bound met the rule of section 5 (G-EQ dropped), and
   `tvi_score.py` is unchanged since the full G-PRE started.
f. The review of the GPU memory cap (one agent, read-only) left points unfixed, listed in ruling M2. The cap
   depends on the memory free when a step starts (hence the start rule). No production path loads twice in one
   process. The selftest covers the arithmetic only; the cap itself was tested on the GPU by the lead and by
   the pilot. A drop at batch 1 stays the rule. An untyped out-of-memory error is a failed step.
g. Not seen: any text-arm output, layer extraction or steering output of this experiment on J, N or R; any
   number of this plan's gates on real data.

## 9. limits

- A pass of G2 says own cells lie above what the off-family cells predict under R3, on average over text
  families (each family weighs equally). It cannot tell own from family, nor from a trait a model shares with
  itself more than with other models that R3 does not span; the LIMIT rows measure that (capability_near_0.02
  reaches OWN_SEEN in 20 of 1000 draws in V1 and 12 of 1000 on the sealed layout). In the same LIMIT world
  G2 alone passed 99 of 1000 draws in V1 and 91 of 1000 on the sealed layout, and G3 403 and 419 of 1000, and
  the reading OWN_OR_FAMILY_ONLY came out in 33 and 31 of 1000 draws: that reading can be reached without any
  own effect.
- In theory G3 is valid if sibling columns are exchangeable given the rows, and fixed sibling-correlated
  deviations break it. On fitted E of R3 this does not hold exactly: on pure noise the G3 test part passed
  0.0353 of draws against its level 0.025 (V1). In one CLASS world (fan_pure_0.6) the full G3 gate passed 99
  of 3000 draws on both layouts, 95% CP [0.0269, 0.0400], whose lower end is above its level 0.025 (a FAIL
  row, not blocking).
- G3b is the only gate that separates a model from its twin. In theory its size under fixed deviations of
  random sign is 1/32; on fitted E of R3 its test part passed 0.0441 of pooled CLASS draws. With the bootstrap
  leg the full gates measured 0.0169 (G3) and 0.0113 (G3b) on pooled CLASS draws (V1).
- The join (G1, G1R). A pass says the told-nothing search finds the right words between text records and the
  hidden matrices of models of other families better than the best impostor by a fixed margin, and above a
  permutation null. The impostors are kind blocks, trigram distance and word length for G1; for G1R only
  trigram distance and word length (R has no kinds). It says nothing about own or family cells, which part A
  does not gate. A fail does not show that no join exists: the search, the impostor margins and the floors are fixed
  choices. No false-pass rate was measured for G1R.
- G-EQ was dropped before the seal: no candidate bound reached the pass rate of the rule of section 5 at own 0
  on every planted own-0 card (the lowest card pass rate was 0.010 or less for every candidate). G_EQ is 0 in
  every run, so part E is computed and recorded but gates nothing, and no reading of this run bounds the own
  share.
- The causal axis (part D). Four models, one layer (0.66) and one step (a = 0.25) are gated. The items were
  chosen so that the own directions carry a component along u_b - u_c. A pass of GC1 and GC2 shows that, in at
  least 3 of 4 models, a push toward w_pos moves the answer more than a push toward w_neg, and that in every
  such model the change follows g beyond the trigram and length gaps. The random directions are not gated. A
  pass does not show that the model uses that geometry everywhere, and a fail does not show that it does not.
- Depth (G-L1). The layer is chosen on J and tested on N and R. A pass says own-minus-other at the layers chosen
  on J is larger than at the 0.66 layer in ceil(2n/3) of n models; a fail does not show that depth does not
  matter. No false-pass rate was measured.
- The word bootstrap carries word-sampling noise only. Gate sizes are measured on made-up worlds, not exact.
- A fail is not evidence of absence: power is low for an own effect of 0.02 (section 4), and an own effect in
  the two large families alone barely moves G2. With 9 text families the power for small own effects is lower
  than V1 showed with 10: an own effect of 0.02 at noise 0.02 passes G2 in 90 of 300 draws on the sealed layout
  (136 in V1) and reaches OWN_SEEN in 24 of 300 (49 in V1); at noise 0.04, G2 17 (24) and OWN_SEEN 2 (3).
- Hidden-only models (Phi-3.5-mini, mamba-790m) are columns, never rows; Phi-3.5-mini's own cell is not tested.
- The text record comes from few-shot prompt forms with fixed exemplars and label tokens; another wording could
  give another record.
- Part B reads one layer per model at look 1 (0.66 of the depth) and one chosen layer per cell at look 2.
- Most weights run in float16; three text arms run in float32.
- One laptop GPU of 8187.5 MiB (as the pilot metas record it), one machine, one run; models of at most 3.82
  billion parameters (n_params of Phi-3.5-mini).
- The validation tables (V1_final.txt, V1_sealed_layout.txt), the runner files and the lead's rulings are not
  in the sealed commit; the plan prints the sha256 of both tables. A reader outside the lab cannot rerun V1 or
  the runner's rules from the commit alone.
- Local only: the seal, the run and the result are local commits; no push, no pull request, no network time
  stamp. Until the branch is pushed, the order "sealed before run" is shown only by this machine's git history
  and file times; nothing outside the machine attests it.
- Nothing here is a claim about people, or about models outside the table.

## 10. fixed wording for the RESULT

The RESULT opens with the verdict string the receipt records and then these sentences, one per axis.

- INVALID: "The apparatus failed its own checks (G0T or G0H); no other number of this run is read."
- join:
  - JOINS_WORD_LEVEL: "Text records and hidden geometry join at the word level across model families, on the
    kind sets and on the drawn words."
  - JOINS_WITHIN_KINDS_ONLY: "They join at the word level within kinds (J, N); a join on the drawn words (R)
    was not shown."
  - JOINS_WITHOUT_KINDS_ONLY: "They join on the drawn words (R); a word-level join within kinds (J, N) was not
    shown."
  - NO_WORD_JOIN: "No word-level join was shown between text records and hidden geometry."
- own:
  - OWN_SEEN: "On average over text families, over models with siblings and over the testable twin pairs,
    text records line up with their own model's hidden states more than with other families', more than with
    siblings', and more than with the twin's, under the residual model R3."
  - OWN_SEEN_BEYOND_SIZE_SIBLINGS: "On average, own cells lie above other families' and above siblings'; the
    twin test was untestable."
  - OWN_OR_FAMILY_ONLY: "On average, own cells lie above other families'. Above siblings was not shown: own
    and family are not told apart."
  - SHARED_AND_FAMILY_ONLY: "On average, own cells lie above other families'. Own above siblings was not shown,
    and the own share is bounded under the sealed bound (G-EQ) in at least ceil(2n/3) of n models."
  - SHARED_MAP_ONLY: "No own or family excess was shown; the own share is bounded under the sealed bound
    (G-EQ) in at least ceil(2n/3) of n models."
  - With G-EQ dropped (section 5), SHARED_AND_FAMILY_ONLY and SHARED_MAP_ONLY cannot occur in this run. Their
    wordings are kept because the fence lists them.
  - INCONSISTENT: "A sibling or twin gate (G3 or G3b) passed without G2; the own axis is not read."
  - INCONCLUSIVE: "The own axis was not shown. Either G2 failed (a null; G-EQ was dropped before the seal and
    cannot pass), or G2 and G3 passed and the twin test G3b failed with at least 5 testable twin pairs; the
    gate table says which."
  - OWN_AXIS_UNTESTABLE: "Fewer than 8 text families with an own hidden column entered on a gated set (at look
    1, and at look 2 or look 2 not computed); the own axis could not be tested."
- causal:
  - READ_GEOMETRY_USED_AND_TRANSPORTS: "In at least 3 of the 4 steering models, moving the hidden state along
    the model's own direction moves its answer, and in every such model the change follows the model's own
    geometry g beyond the trigram and length gaps; in at least 3 of 4 pairs, directions carried from another
    family do so more than mispaired ones."
  - READ_GEOMETRY_USED: "In at least 3 of the 4 steering models, moving the hidden state along the model's own
    direction moves its answer, and in every such model the change follows the model's own geometry g beyond
    the trigram and length gaps; that carried directions beat mispaired ones in 3 of 4 pairs was not shown."
  - CORRELATIONAL_ONLY: "Steering did not show that the model uses this geometry (GC1 or GC2 failed); any match
    found by the other parts stays correlational in this run."
  - VOID: "The steering apparatus failed its controls; the causal axis is not read."
- depth (the verdict string holds DEPTH_MATTERS when G-L1 passes and no depth token when G-L1 does not pass,
  section 3; the RESULT of a run that is not INVALID then prints the second sentence, which is a wording only):
  - DEPTH_MATTERS: "In at least ceil(2n/3) of n models, own-minus-other at the layers chosen on J is
    larger than at the 0.66 layer, on N and on R."
  - DEPTH_NOT_SHOWN: "That own-minus-other is larger at the layers chosen on J than at the 0.66 layer in at
    least ceil(2n/3) of n models, on N and on R, was not shown (G-L1 did not pass); this run does not show
    that depth makes no difference."

Every gate's bar, observed value, pass and computability is printed beside the verdict. A null is reported as a
null, next to the power rows of section 4 (V1 and the sealed layout).
