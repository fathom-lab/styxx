# telepathy v1

Seven studies, and an eighth sealed and waiting on an extraction, of the lab's June "telepathy" protocol (`../PREREG_telepathy_v0_2026_06_10.md`): a new word is
sent from one language model to another as its 96 distances to the sender's anchor words, through a
dictionary found without labels.

| file | what it is |
|---|---|
| `PREREG_telepathy_v1_2026_12_21.md` | the sealed plan of the study that ran here: does the word cross or only its kind, is the wall the search or the criterion, and does a network of ten models agree on a better dictionary than pairs find |
| `telepathy_lib.py`, `run.py` | the locked code, numpy only; `run.py` re-derives June's 90 rows before it reads anything else |
| `receipt.json`, `RESULT_telepathy_v1_2026_12_21.md` | the run and what it says (added after the seal) |
| `PREREG_telepathy_v1_search_2026_12_21.md` | a third sealed plan, written after the first study ran: does a two-level search (kinds first, then words) get past the wall the first study measured |
| `telepathy_search.py`, `run_search.py`, `receipt_search.json`, `RESULT_telepathy_v1_search_2026_12_21.md` | its locked code (numpy only), the run and what it says |
| `PREREG_telepathy_v1_landmarks_2026_12_21.md` | a fourth sealed plan: a search that is told nothing about the word set, on the June words and on the larger August bank of `papers/disjoint-worlds` |
| `telepathy_landmarks.py`, `run_landmarks.py`, `receipt_landmarks.json`, `RESULT_telepathy_v1_landmarks_2026_12_21.md` | its locked code (numpy only), the run and what it says |
| `PREREG_telepathy_v1_vote_2026_12_21.md` | a fifth sealed plan: can the network of models correct its own dictionaries by vote, tell which pairings to trust, and notice a model that holds other words, with no labels |
| `telepathy_vote.py`, `run_vote.py`, `receipt_vote.json`, `RESULT_telepathy_v1_vote_2026_12_21.md` | its locked code (numpy only), the run and what it says |
| `made_up_vote.py`, `made_up_vote.txt` | the vote on made-up networks, and a dropped arm: searching again and comparing cannot tell a right dictionary from a wrong one |
| `PREREG_telepathy_v1_hub_2026_12_21.md` | a sixth sealed plan: is a crowd of models a better interlocutor than any one of them; a new model joins a hub built with no labels by models of other families |
| `telepathy_hub.py`, `run_hub.py`, `receipt_hub.json`, `RESULT_telepathy_v1_hub_2026_12_21.md` | its locked code (numpy only), the run and what it says: one gate of three passed |
| `dictionaries_landmarks.npz` | the 110 dictionaries of `receipt_landmarks.json` as the hub run found them again (keys `J|sender|receiver`, `A|sender|receiver`) |
| `made_up_hub.py`, `made_up_hub.txt` | the hub on made-up networks: a dropped way of building it, the ceiling under true dictionaries, and the build the plan uses |
| `made_up_landmarks.py`, `made_up_landmarks.txt` | that search on made-up word sets, including one with no groups, where it fails |
| `checks_after_run.py`, `checks_after_run.json` | two checks made after the search's run, outside its plan |
| `PREREG_telepathy_v1_clean_reps_2026_12_21.md` | a second sealed plan: June's gate on arrays re-extracted without the bare-word template; run once, on a machine with the ten models |
| `extract_reps_clean.py` | the locked extractor for that plan; needs torch, transformers and the ten models; never run against a model by its author; on the run machine, run on gpt2 alone as a check and then once on all ten for the receipt below |
| `reps_clean.npz`, `extract_meta.json`, `receipt_clean_reps.json`, `RESULT_telepathy_v1_clean_reps_2026_12_21.md` | that run: the clean arrays, the extraction record, the receipt and what it says (added after the seal) |
| `checks_after_clean_run.py`, `checks_after_clean_run.json` | checks made after that run, outside its plan: the differences from June's arrays, the two array files against each other, the hashes, and the two gate readings by another route (June's own code for the dictionary and top-1) |
| `PREREG_telepathy_v1_clean_searches_2026_12_21.md` | a seventh sealed plan, written after the clean re-extraction ran: do the told search, the told-nothing search, the vote, its certificate and the impostor reading hold on the clean arrays |
| `run_clean_searches.py`, `receipt_clean_searches.json`, `RESULT_telepathy_v1_clean_searches_2026_12_21.md` | its runner (the locked job functions and seeds of the June-array runs, numpy only), the run and what it says: all six gates passed |
| `PREREG_telepathy_v1_forward_2026_12_22.md` | an eighth sealed plan, a forward test, sealed before its data existed and since run. Six models of families the study never held (one is not a transformer) and two word sets this work has never read (new kinds; words drawn by seed from the lab's recorded pool), with the pass lines and a fixed impostor line written before any of it is extracted |
| `fresh_words.py` | the two new word sets and the rule that built them (locked) |
| `extract_reps_fresh.py` | the extraction for that plan (locked): the locked extractor's model loop over sixteen models and three word sets; needs torch, transformers and the models; never run against a model by its author, and the six new repositories were named from memory and are unchecked |
| `run_forward.py` | the scoring for that plan (locked, numpy only), from `reps_fresh.npz` and `extract_fresh_meta.json` |
| `reps_fresh.npz`, `extract_fresh_meta.json` | the forward test's arrays, extracted on the lab's laptop on 2026-12-22 and committed as written. Five of the six new models loaded; `deepseek-coder-1.3b` did not and was not replaced |
| `receipt_forward.json`, `dictionaries_forward.npz`, `RESULT_telepathy_v1_forward_2026_12_22.md` | the scoring run and what it says: seven gates of seven. With a new model in the pair June's words read 0.881, the new kinds 0.668, the drawn words 0.994; the fixed line tells all 320 honest pairs from all 560 impostor pairs. The pass is on five new models, not six. The RESULT was corrected on 2026-12-22 after an independent re-check (wording, and a new section on what the laptop did between the seal and the extraction); no number changed |
| `checks_after_forward.py`, `checks_after_forward.json` | after the run, not sealed: six drawn-word handshakes redone outside the runner, because every drawn-word dictionary came back fully right |
| `PREREG_telepathy_v1_contact_2026_12_22.md` | a ninth sealed plan, first contact: the two models no longer hold the same anchor words. Each holds half of them, sharing all, half or none, and nothing says which; the handshake is unchanged |
| `run_contact.py`, `receipt_contact.json`, `RESULT_telepathy_v1_contact_2026_12_22.md` | its runner (locked, numpy only, committed arrays), the run and what it says: one result gate of four. With no anchor word in common a word crosses on the August bank (0.267, chance 0.014) and not on June's short list |
| `made_up_contact.py`, `made_up_contact.txt` | first contact on made-up data before the seal, and a dropped arm: a soft coupling in place of the hard pairing |
| `PREREG_telepathy_v1_interpreter_2026_12_22.md` | a tenth sealed plan, the interpreter: sender and receiver share no anchor word and never meet; a third model that holds both lists stands between them, with or without holding the word that is sent |
| `run_interpreter.py`, `receipt_interpreter.json`, `RESULT_telepathy_v1_interpreter_2026_12_22.md` | its runner (locked, numpy only, committed arrays), the run and what it says: five gates of six. Through a blind interpreter of a third family a word crosses for every pair, 0.671 on the August bank and 0.307 on June's words; on June's words an interpreter that holds the word carries more |
| `made_up_interpreter.py`, `made_up_interpreter.txt` | made-up data before the seal: how the blind interpreter was chosen (rebuild a point in its own space, against forwarding likeness scores) |
| `PREREG_telepathy_v1_nolist_2026_12_22.md` | an eleventh sealed plan, no agreed candidate list: the receiver names a word from everything it holds (288 words on the fresh arrays, 266 on the bank), has to tell a word it holds from one it lacks, is read for the gist of a word it lacks, and is taught words by one model and tested on them by another |
| `run_nolist.py` | its runner (locked, numpy only, committed arrays; the fresh arrays' anchors are paired by the forward run's committed dictionaries) |
| `receipt_nolist.json`, `RESULT_telepathy_v1_nolist_2026_12_22.md` | its receipt and write-up: six pass lines of six. Naming among all 288 words 0.922 on the fresh arrays; a held word ranked above a missing one at 0.820 (bar 0.8; 0.705 as a yes or no at the cut the receiver can set itself); the kind of a missing word 0.714; a taught word 0.864; naming among 266 on the bank 0.571, with 12 of 32 rows under half and the bank's other readings under the fresh arrays' bars |
| `checks_after_nolist.py`, `checks_after_nolist.json` | checks written and run after that receipt, not gated: the count redone with separate arithmetic, a random dictionary (chance), the anchors of one set only, where the misses land, the open reading by word set |
| `PREREG_telepathy_v1_cloud_2026_12_22.md` | a twelfth sealed plan, first contact again with a different handshake: two models that hold no anchor word in common fit their two clouds of anchors onto each other by a rotation, with nothing paired one to one. New splits of the August bank (where the method was built on practice splits, listed in the plan) and the fifteen-model fresh arrays, which it never saw |
| `telepathy_cloud.py`, `run_cloud.py` | the cloud fit and its runner (both locked, numpy only, committed arrays) |
| `receipt_cloud.json`, `RESULT_telepathy_v1_cloud_2026_12_22.md` | its receipt and write-up: four pass lines of five. On the August bank, with no anchor word in common, 0.689 for every one of 16 pairs (lowest row 0.400) against 0.304 for the old handshake on the same splits. **On the fresh arrays, the only data the method had not been built on, it fails: 0.071 against a bar of 0.25, no better than the old handshake**, and it fails there even with one model on both sides |
| `checks_after_cloud.py`, `checks_after_cloud.json` | checks written and run after that receipt, not gated: rows run again, the receiver's anchors reordered, the bank pair by pair, where the fresh arrays fail |
| `PREREG_telepathy_v1_blend_2026_12_22.md` | a thirteenth sealed plan, several words in one message: the sender blends k words into one point and sends it as a word is sent; the receiver, told k, rebuilds the point and peels it into k of its own words. The decoder was chosen on nine models; the gated rows are the pairs among six models set aside by a seeded draw before that |
| `run_blend.py` | its runner (locked, numpy only, committed arrays) |
| `receipt_blend.json`, `RESULT_telepathy_v1_blend_2026_12_22.md` | its receipt and write-up: five pass lines of six. On the six set-aside models, 0.808 of the words of a two-word message come back (whole pair 0.673, lowest pair 0.610) and 0.589 of a four-word message; one model on both sides takes apart eight. **On the August bank it misses its bar: 0.471 against 0.5.** The blend is the lab's arithmetic on stored states; no model was run |
| `checks_after_blend.py`, `checks_after_blend.json` | checks written and run after that receipt, not gated: the count redone with separate arithmetic on new messages (0.807), a random dictionary (chance), both picks apart, what stands in for a miss, pairs by kind |
| `PREREG_telepathy_v1_own_2026_12_22.md` | a fourteenth sealed plan: a model's own state for two words. Each model reads phrases that hold two words, and the one state it formed is sent and taken apart; nobody averages anything. The gates are on the first word, the one the model has moved past, and on the whole pair |
| `extract_pairs_own.py`, `own_pairs.py` | its laptop step (fifteen models already in the cache, no downloads, needs a GPU) and the word pairs and frames both scripts read |
| `run_own.py` | its scoring, numpy only; picks the sender's reading on nine practice models and reads the gates on six set-aside ones |
| `pairs_own_word.npz`, `pairs_own_after.npz`, `extract_pairs_own_meta.json` | the states of fifteen models on 864 two-word phrases, read on the second word and on the token after both, as the laptop wrote them (one byte a value) |
| `receipt_own.json`, `RESULT_telepathy_v1_own_2026_12_24.md` | its receipt and write-up: **three result gates of five**. Between set-aside models the first word comes back 0.345 of the time (chance 0.007), **both words only 0.199, under the bar of 0.25**, and that is 0.297 of what the arithmetic mean gives (bar 0.5). At home, 0.508 of pairs are whole. It takes a map trained on the sender's own anchor pairs; without one the first word is not read |
| `checks_after_own.py`, `checks_after_own.json` | checks written and run after that receipt, not gated: the count redone by another route (the same), a map trained on shuffled pairs (chance), a random dictionary (chance), one word asked for at a time, hand-written and drawn words apart |
| `PREREG_telepathy_v1_tuned_2026_12_22.md` | sealed plan: the several-words messages again, with a receiver that measures its own crossing error in the handshake, works out by itself how many words were sent, and can listen to several senders. Set-aside models and the August bank, neither ever read by this receiver |
| `telepathy_tuned.py`, `run_tuned.py` | the receiver, and its scoring, numpy only |
| `receipt_tuned.json`, `RESULT_telepathy_v1_tuned_2026_12_23.md` | its receipt and write-up: five result gates of five. On the six set-aside models, 0.794 of the words of a four-word message come back against 0.601 by the earlier receiver on the same messages; not told how many words there are, messages of one to four words are read exactly right 0.674 of the time; the August bank reads 0.771 at two words, where the earlier receiver missed 0.5. **Those six models were already the test of the several-words study, and the messages are arithmetic on stored states** |
| `checks_after_tuned.py`, `checks_after_tuned.json` | checks run after that receipt, not gated: the receiver written again, a random dictionary (chance), what each part adds (the largest single gain is a plain setting) |
| `PREREG_telepathy_v1_phrase_2026_12_25.md` | sealed plan: the two-word study's states again, with a receiver that learns how the sender builds phrases from 576 shared ones and asks which ordered pair of words would have built the state it was sent. The sender fits nothing. The gates are on both words in order, between the six set-aside models |
| `telepathy_phrase.py`, `run_phrase.py` | the receiver, and its scoring, numpy only |
| `practice_phrase.json` | the runner's reading on the nine practice models, made before the seal |
| `receipt_phrase.json`, `RESULT_telepathy_v1_phrase_2026_12_25.md` | its receipt and write-up: **five result gates of five**. Between set-aside models both words of a phrase a model read itself come back in the right order 0.479 of the time, against 0.199 by the two-word study's reading of the same states, and 0.755 from four senders; one model reading its own states, 0.796. **Those models and phrases had been read before by the two-word study**, ordinary words read lower (0.370), and it takes 576 shared phrases |
| `checks_after_phrase.py`, `checks_after_phrase.json` | checks run after that receipt, not gated: the receiver written again (0.476), what each part carries, fewer shared phrases, and what stands in for a missed word (one of the same kind, more often than not) |
| `PREREG_telepathy_v1_sentence_2026_12_25.md` | sealed plan: a model reads "the barrel was pushed by the fox today" and sends the one state it formed; can another model say who did what to whom? Every event is told in both voices, so a receiver that goes by word order alone gets the passive the wrong way round. The nouns and sentences are new, and the gates are on six models no study in this folder has read. |
| `sentence_set.py`, `extract_sentences.py`, `telepathy_sentence.py`, `run_sentence.py` | its texts, the laptop script, the receiver and the scorer (numpy only) |
| `sentence_shared.npz`, `sentence_test.npz`, `sentence_words.npz`, `extract_sentences_meta.json` | the states of 21 models on 1,920 tellings and on single words, as the laptop wrote them (one byte a value) |
| `receipt_sentence.json`, `RESULT_telepathy_v1_sentence_2026_12_25.md` | its receipt and write-up: **four result gates of six, and it misses the one that matters most**. One other model gets both nouns in their right roles 0.237 of the time, bar 0.25; five senders together 0.599; the verb 1.000. The state marks where a noun stands and not what it does |
| `checks_after_sentence.py`, `checks_after_sentence.json` | checks run after that receipt, not gated: separate code gives the same 0.237, and with the true dictionary of anchors it would be 0.354 |
| `PREREG_telepathy_v1_vocab_2026_12_25.md` | sealed plan: the list goes from 288 words to 5,175, every other word the lab had on record, and the message is also cut to 32 bytes. The gates are on six models no study in this folder had read before the sentence plan, and one of them is on how much better than spelling the reading is |
| `vocab_set.py`, `extract_vocab.py`, `telepathy_vocab.py`, `run_vocab.py` | its words, the laptop script, the receiver and the scorer (numpy only) |
| `vocab_<model>.npz` (12), `extract_vocab_meta.json` | twelve models' distances from 5,463 words to the 288 anchors, as the laptop wrote them |
| `receipt_vocab.json`, `RESULT_telepathy_v1_vocab_2026_12_25.md` | its receipt and write-up: **six result gates of six**. A model of another family names the exact word 0.953 of the time out of 5,175 (lowest pair 0.854), and 0.605 from a 32-byte message; a receiver that knows only spelling, 0.184. **The receiver ranks words it is given; it does not produce one** |
| `checks_after_vocab.py`, `checks_after_vocab.json` | checks run after that receipt, not gated: separate code gives the same, and what the misses are (`fifth` for `fourth`, `organisation` for `organization`) |
| `PREREG_telepathy_v1_signals_2026_12_25.md` | sealed plan: nobody designs the message. Two models see the same line-ups of words, one sends strings of symbols, the other picks, and both are told right or wrong until they have a code. Does it name words that never came up, and can a third model that took no part read it, taught or cold? What learns is a small layer on each side, not the models |
| `telepathy_signals.py`, `run_signals.py` | the game and the third model's readings, and the scorer (numpy only) |
| `receipt_signals.json`, `RESULT_telepathy_v1_signals_2026_12_25.md` | its receipt and write-up: **six result gates of six**. The code names 0.685 of 192 words that never came up, and a third model shown 96 strings and no key reads 0.617 of them (chance 0.010), in 19 games of 30 at least half. **A small layer on each side learned it, not the models, and the listener knew which 96 words were meant** |
| `checks_after_signals.py`, `checks_after_signals.json` | checks run after that receipt, not gated: the game played again by separate code (0.687), and a listener cannot tell for sure when it has read a code rightly |
| `PREREG_telepathy_v1_swap_2026_12_25.md` | sealed plan: the near miss read again. The sender first sends its 5,175 words one at a time, unlabelled, and the receiver names them; then who did what to whom, each noun out of 5,175. The messages are the sentence study's, so it is a second look and not a new test |
| `telepathy_swap.py`, `run_swap.py` | the receiver and the scorer (numpy only) |
| `receipt_swap.json`, `RESULT_telepathy_v1_swap_2026_12_25.md` | its receipt and write-up: **five result gates of six**. Whole message right 0.507 from one model (bar 0.5) and 0.904 from five; without the swap 0.163. The lowest pair misses, 0.216 against 0.25. **The second model brings the names; the sentence is taken apart in the sender's own terms, and these messages had been read once before** |
| `checks_after_swap.py`, `checks_after_swap.json` | checks run after that receipt, not gated: separate code gives the same for every pair, and what is said in place of a missed noun (`rifle` for `pistol`, `clerk` for `cashier`) |
| `PREREG_telepathy_v1_scenes_2026_12_25.md` | sealed plan: the same receiver on 192 events of 96 nouns no sentence here has used, and on scenes of three nouns ("the painter pushed the bottle near the temple today"). |
| `scene_set.py`, `extract_scenes.py` | the new sentences, and the laptop step that reads them |
| `telepathy_scene.py`, `run_scenes.py` | the receiver for three nouns, and the scorer (numpy only) |
| `scene_shared.npz`, `scene_test.npz`, `extract_scenes_meta.json` | the states of twelve models on 3,072 shared scenes and on the new sentences, as the laptop wrote them (one byte a value) |
| `receipt_scenes.json`, `RESULT_telepathy_v1_scenes_2026_12_25.md` | its receipt and write-up: **six result gates of six**. New sentences whole 0.479 from one model and 0.866 from five; scenes of three nouns 0.239 and 0.783. **Not every pair can do scenes: two of the six senders are near zero alone, and the second model brings the names and does not act on the thought** |
| `PREREG_telepathy_v1_unexplained_2026_12_25.md` | sealed plan: the same new events, with the key taken away. Nobody tells the receiver what any of the sender's sentences say, or which of them it has read too. |
| `telepathy_unexplained.py`, `run_unexplained.py` | how the receiver mends the dictionary, matches the lists and teaches itself; and the scorer (numpy only) |
| `practice_unexplained.json` | its rehearsal on the older six models. It gates nothing |
| `receipt_unexplained.json`, `receipt_unexplained_said.npz`, `RESULT_telepathy_v1_unexplained_2026_12_25.md` | its receipt, what each receiver took every sentence to say, and the write-up: **six result gates of six**. New sentences whole 0.474 with nothing explained, against 0.492 when told; 0.301 with half of the sentences in common. **Four of the 30 pairs read nothing with half in common, and two models with nothing in common read nothing** |
| `checks_after_unexplained.py`, `checks_after_unexplained.json` | checks run after that receipt, not gated: the labels counted again, and every eighth message read again by separate code |
| `PREREG_telepathy_v1_retry_2026_12_25.md` | sealed plan: whole scenes of three nouns with nothing explained, by a receiver that tries up to twelve times and says whether it has understood. If not, it stays silent |
| `telepathy_retry.py`, `run_retry.py` | the attempts, the sense they are judged by, the receiver's word on itself; and the scorer (numpy only) |
| `practice_retry.json` | its rehearsal on the older six models. It gates nothing |
| `receipt_retry.json`, `receipt_retry_said.npz`, `RESULT_telepathy_v1_retry_2026_12_25.md` | its receipt, what each receiver took every scene to say, and the write-up: **five result gates of six**. Right about itself 118 times of 120, and never a false claim. **It understood 22 of 30 pairs that read the same scenes, 0.733 against a bar of 0.8; all eight it missed are to or from Qwen3-0.6B** |
| `checks_after_retry.py`, `checks_after_retry.json` | checks run after that receipt, not gated: the labels counted again, and every twelfth message read again by separate code |
| `PREREG_telepathy_v1_strangers_2026_12_26.md` | sealed plan: two models that have no sentence in common, and nothing explained. Can one work out what the other's sentences say, and then read new ones? |
| `telepathy_strangers.py`, `run_strangers.py` | how the receiver reads a stranger by its own way of reading, finds the voice inside it, pairs the two tellings of an event, and lets every part help the others; and the scorer (numpy only) |
| `practice_strangers.json` | its rehearsal on the older six models. It gates nothing |
| `receipt_strangers.json`, `receipt_strangers_said.npz`, `RESULT_telepathy_v1_strangers_2026_12_26.md` | its receipt, what each receiver took the stranger's list and the messages to say, and the write-up: **six result gates of six**. With no sentence in common, new sentences whole 0.169 from one stranger, against 0.300 when told, and 0.596 from several. **Seven of the 30 pairs were not understood, all to or from Qwen3-0.6B. The anchor words, the nouns and the verbs are the same on both sides, and every event is told in both voices** |
| `checks_after_strangers.py`, `checks_after_strangers.json` | checks run after that receipt, not gated: that the lists have nothing in common, the labels counted again, every eighth message read again by separate code, and active and passive found again |
| `PREREG_telepathy_v1_once_2026_12_26.md` | sealed plan: two models that have no sentence and no event in common, nothing explained, and every event told only once. Can one still work out what the other's sentences say, and then read new ones? |
| `telepathy_once.py`, `run_once.py` | how the receiver finds the first noun with no second telling, by the mark a noun leaves on a sentence wherever it stands; how eight readings settle the voice and the verbs together; and the scorer (numpy only) |
| `practice_once.json` | its rehearsal on the older six models. It gates nothing |
| `receipt_once.json`, `receipt_once_said.npz`, `RESULT_telepathy_v1_once_2026_12_26.md` | its receipt, what each receiver took the stranger's list and the messages to say, and the write-up: **six result gates of six**. With no event in common and none told twice, new sentences whole 0.076 from one stranger, against 0.282 when told, and 0.305 from several. **It costs a lot: less than half of what the strangers study read from one stranger. Seven of the 30 pairs were not understood, all to or from Qwen3-0.6B, and one receiver took active for passive and claimed it had understood** |
| `checks_after_once.py`, `checks_after_once.json` | checks run after that receipt, not gated: that nothing is on both lists or told twice, the labels counted again, every eighth message read again by separate code, and how alike a noun's marks are when it stands first and last |
| `PREREG_telepathy_v1_trust_2026_12_27.md` | sealed plan: when a receiver says that it has understood a stranger, or is sure of a sentence or of a new message, how often is it wrong? |
| `telepathy_trust.py`, `run_trust.py` | how the receiver settles active and passive by how strongly a sentence carries its verb, checks its first nouns with two readings that never see each other, and says what it is sure of; and the scorer (numpy only) |
| `practice_trust.json` | its rehearsal on the older six models. It gates nothing |
| `receipt_trust.json`, `receipt_trust_said.npz`, `RESULT_telepathy_v1_trust_2026_12_27.md` | its receipt, what each receiver took each list and the messages to say, and the write-up: **four result gates of five, a partial miss**. It claimed 17 lists of 60 and none was wrong, where the receiver before, held to the same line, was wrong in 15 of 46. Of the sentences it was sure of 0.192 were wrong. **Of the new messages it was sure of 0.265 were wrong, against a bar of 0.2, and it left 15 lists that were right unclaimed** |
| `checks_after_trust.py`, `checks_after_trust.json` | checks run after that receipt, not gated: that nothing is on both lists or told twice, every claim counted again, how strongly active and passive sentences carry their verb in each model, and every message it was sure of and had wrong |
| `PREREG_telepathy_v1_sure_2026_12_28.md` | sealed plan: can a receiver that hears several strangers say the same things tell how well it understands each of them, and be sure only when it should be? It asks again for the line that the trust study missed |
| `telepathy_sure.py`, `run_sure.py` | how the receiver asks the strangers about each other: how well it understands each one by how they agree, which way round their sentences are, and which new messages to be sure of; and the scorer (numpy only) |
| `practice_sure.json` | its rehearsal on the older six models, two deals. It gates nothing |
| `receipt_sure.json`, `receipt_sure_said.npz`, `RESULT_telepathy_v1_sure_2026_12_28.md` | its receipt, what each receiver took each list and the messages to say, and the write-up: **seven result gates of seven**. **Of the new messages it was sure of 0.071 were wrong, against the same bar of 0.2**, where the rule before was wrong in 0.153 on the same readings. It claimed 18 lists of 60, just at its bar, and none was wrong; 13 that were right it left unclaimed. Its own guess of how well it understands each stranger was off by 0.045 |
| `checks_after_sure.py`, `checks_after_sure.json` | checks run after that receipt, not gated: every claim and every sure message counted again, its guess worked out another way, what each part of the rule does, and every message it was sure of and had wrong |
| `PREREG_telepathy_v1_ask_2026_12_28.md` | sealed plan: "say that again?". Does a receiver that may ask for the other telling of what it is not sure of understand more, and can it be believed then? |
| `telepathy_ask.py`, `run_ask.py` | how it reads two tellings of one event as one, and the talk in which it asks; and the scorer, which goes on from the lists of `run_sure.py` (numpy only) |
| `practice_ask.json` | its rehearsal on the same practice lists. It gates nothing |
| `receipt_ask.json`, `receipt_ask_said.npz`, `RESULT_telepathy_v1_ask_2026_12_28.md` | its receipt, what was heard before and after asking, and the write-up: **every gate holds**. In seven talks the events it had whole went from 0.365 to 0.705, and those it was sure of from 0.049 to 0.350, with 0.028 of them wrong. With the answers of other events it was sure of 0.018 |
| `checks_after_ask.py`, `checks_after_ask.json` | checks run after that receipt, not gated: which event every answer belongs to, everything it was sure of counted again, what asking did event by event, and what it was sure of and had wrong |
| `PREREG_telepathy_v1_what_2026_12_28.md` | sealed plan: "the what?". Can a receiver that talks to one stranger tell which word of a new sentence it did not get, ask for that word, and have the sentence then? |
| `telepathy_what.py`, `run_what.py` | how the receiver doubts a noun, asks for it and reads the sentence again; and the scorer, which goes on from the lists of `run_sure.py` (numpy only) |
| `practice_what.json` | its rehearsal on the same practice lists. It gates nothing |
| `receipt_what.json`, `receipt_what_said.npz`, `RESULT_telepathy_v1_what_2026_12_28.md` | its receipt, what was heard, asked for and had in the end, and the write-up: **every gate holds**. Two models talk by themselves, and the events the receiver has whole go from 0.173 to 0.822 for 1.33 words asked for an event. As many words said at random give 0.618, and the right words with another sentence 0.017 |
| `checks_after_what.py`, `checks_after_what.json` | checks run after that receipt, not gated: everything counted again as text, whether it asked for the noun it had wrong, and what is still wrong in the end |
| `PREREG_telepathy_v1_room_2026_12_28.md` | sealed plan: models that say back to each other what they heard. Can each find out, by listening alone, which verbs of the others it had misunderstood, and take them right from then on? |
| `telepathy_room.py`, `run_room.py` | a round of talk, and what one listener makes of it; and the scorer, which goes on from what `run_sure.py` and `run_what.py` stored (numpy only) |
| `practice_room.json` | its rehearsal on the older six models. It gates nothing |
| `receipt_room.json`, `receipt_room_said.npz`, `RESULT_telepathy_v1_room_2026_12_28.md` | its receipt, what every listener made of every round, and the write-up: **every gate holds**. On the claimed lists verbs heard right go from 0.900 to 0.992: of 28 that were misunderstood 0.938 are mended, and no list is worse. Whole events in the talks of `what` go from 0.822 to 0.905. With the answers dealt at random 0.062 of the verbs are right. Two in a room are not enough |
| `checks_after_room.py`, `checks_after_room.json` | checks run after that receipt, not gated: everything counted again, the rounds worked out another way, and every verb that was taken for another one |
| `PREREG_telepathy_v1_telephone_2026_12_28.md` | sealed plan: six strangers in a circle, each of which understands the one before and says it again in a sentence that it has never read. Does what the first one meant come home? |
| `telepathy_telephone.py`, `run_telephone.py` | the circle, what is said and what a listener makes of it; and the game, played on a machine that has the models, with its scorer (numpy only) |
| `telephone_listeners.npz` | what each listener knows of its neighbour, as the sealed runs of `sure` and `room` had found it |
| `practice_telephone.json` | its rehearsal on the older six models, from stored states. It gates nothing |
| `PREREG_telepathy_v1_telephone_amended_2026_12_28.md`, `score_telephone.py` | its amendment, written after the game with most of the outcome seen: the sealed table looked for one number in the wrong place and could not score any game. One path is put right, no bar is changed. And the script that scores with it |
| `telephone_told.npz`, `telephone_meta.json` | the game as the laptop played it: what was said and heard at every step, and every state |
| `receipt_telephone.json`, `RESULT_telepathy_v1_telephone_2026_12_28.md` | its receipt and the write-up: **every gate holds, under that amendment**. After six steps 0.365 of the messages of known nouns are as they began, 0.708 when the listeners ask for more words, and of those that come home 0.974 were right with everyone on the way. Of any nouns 0.198 and 0.438. Most nouns are asked for and cross one by one |
| `checks_after_telephone.py`, `checks_after_telephone.json` | checks after the game, not gated: everything counted again as text, what goes wrong first, and what became of the first ten that did |
| `PREREG_telepathy_v1_nod_2026_12_29.md` | sealed plan, not run yet: a message goes from every stranger to every other one, 30 times in all. The listener says back what it understood, the speaker nods or tells it again, and what gets no nod goes round by way of somebody else. Does it come home, and do they know? |
| `telepathy_nod.py`, `run_nod.py` | the nod, going round, and the roads; and the game, played on a machine that has the models, with its scorer (numpy only) |
| `nod_listeners.npz` | what each listener knows of every speaker, both ways, as the sealed runs of `sure` and `room` had found it |
| `practice_nod.json` | its rehearsal on the older six models, from stored states with stand-ins. It gates nothing |
| `checks_after_scenes.py`, `checks_after_scenes.json` | checks run after that receipt, not gated: separate code counts both halves again, and what was said in place of a missed noun |
| `RERUN.md`, `rerun.py` | how to rerun these studies yourself: one command, no GPU, every number compared with its receipt. Outside reruns: 0 |
| `dropped_arms.py`, `dropped_arms_made_up_data.txt` | two other dictionary finders tried on made-up data only and dropped before the seal, and every made-up-data number the plan names |

## re-running the sealed study

No model and no download. About a minute and a half on one CPU core:

```
python papers/mind-instrument/telepathy-v1/run.py --out /tmp/receipt_again.json
python -m pytest tests/test_telepathy_v1.py -q
```

`run.py` refuses to overwrite `receipt.json`; give it another path. The draws are seeded, so a rerun under the
same numpy should print the same receipt apart from its timing.

## re-running the searches and the vote on the clean arrays

No model and no download. About 15 minutes on 4 CPU cores:

```
python papers/mind-instrument/telepathy-v1/run_clean_searches.py --out /tmp/receipt_clean_searches_again.json
```

## re-running first contact

No model and no download. About 25 minutes on 4 CPU cores:

```
python papers/mind-instrument/telepathy-v1/run_contact.py --out /tmp/receipt_contact_again.json
```

## re-running the interpreter

No model and no download. About an hour on 4 CPU cores; `--cache` keeps finished handshakes on disk, so a
run that is killed picks up where it stopped:

```
python papers/mind-instrument/telepathy-v1/run_interpreter.py --cache /tmp/interpreter_cache --out /tmp/receipt_interpreter_again.json
```

## running the forward test

It was run on 2026-12-22 (`RESULT_telepathy_v1_forward_2026_12_22.md`). To repeat the scoring alone, from the
committed arrays, give `run_forward.py` an `--out` path that does not exist yet. The steps as they were given:

On a machine with the models, with LF line ends kept (`git -c core.autocrlf=false`):

```
python papers/mind-instrument/telepathy-v1/extract_reps_fresh.py --check       # do the six new models load? writes nothing
python papers/mind-instrument/telepathy-v1/extract_reps_fresh.py --out DIR     # sixteen models, once
```

The check downloads the six new models (about 25 GB by the author's estimate; unchecked). At least 4 must
load; none is substituted. Copy `DIR/reps_fresh.npz` (about 30 MB) and `DIR/extract_fresh_meta.json` into
this folder and commit them as written, whatever they hold. Then, anywhere, numpy only, about an hour on 4
CPU cores:

```
python papers/mind-instrument/telepathy-v1/run_forward.py --cache /tmp/forward_cache
```

It writes `receipt_forward.json` and `dictionaries_forward.npz`. Commit both whatever the verdict.

## running the two-word study

Run once, on 2026-12-24. On the machine that holds the fifteen models, from the repository root, with LF line ends kept
(`git -c core.autocrlf=false`), nothing upgraded and nothing downloaded:

```
python papers/mind-instrument/telepathy-v1/extract_pairs_own.py --check       # opens each model, prints the projected time; writes nothing
python papers/mind-instrument/telepathy-v1/extract_pairs_own.py --out DIR     # fifteen models; the same command goes on after a stop
```

Commit `DIR/pairs_own_word.npz`, `DIR/pairs_own_after.npz` (about 23 MB each) and
`DIR/extract_pairs_own_meta.json` into this folder as written, without looking at a value in them. Then,
anywhere, numpy only:

```
python papers/mind-instrument/telepathy-v1/run_own.py
```

It writes `receipt_own.json`. Commit it whatever the verdict.

## running the second study

On a machine with the models (the two Llama-3.2 repositories and gemma-2-2b-it are gated):

```
python papers/mind-instrument/telepathy-v1/extract_reps_clean.py --out DIR --only gpt2     # a first check
python papers/mind-instrument/telepathy-v1/extract_reps_clean.py --out DIR
python papers/mind-instrument/telepathy-v1/run.py --reps DIR/reps_clean.npz --extract-meta DIR/extract_meta.json \
    --prereg papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_clean_reps_2026_12_21.md \
    --out papers/mind-instrument/telepathy-v1/receipt_clean_reps.json
```

Commit `receipt_clean_reps.json`, `extract_meta.json` and `reps_clean.npz` whatever the verdict.

It was run on 2026-12-21 (`RESULT_telepathy_v1_clean_reps_2026_12_21.md`). `run.py` refuses to write over a
file that exists (it says so only at the end of the run) and the extractor overwrites its two outputs
wherever it is pointed, so a rerun gives `--out` a path that does not exist yet and the extractor another
DIR. Given `--reps`, `run.py` does not re-derive June's rows. On Windows the checkout has to keep LF line
ends (`git -c core.autocrlf=false`): the receipts name the code by the sha256 of its bytes.
