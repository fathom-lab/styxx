# Rerun the telepathy studies yourself

Outside reruns so far: **0**. Every number in this folder was made by one lab. A rerun by someone else is worth more to
this work than another study by us, and one that does not match is worth more than one that does.

## Ten minutes, no GPU, no model

You need Linux, macOS or WSL (not Windows itself: the runners fork their workers), Python 3.9 or later, numpy, and a clone
of this repository.

```
git clone https://github.com/fathom-lab/styxx
cd styxx
python -m pip install numpy
python papers/mind-instrument/telepathy-v1/rerun.py
```

That runs the phrase study's own sealed runner on the committed arrays, about five minutes on four cores, and compares
every number with the committed receipt. It ends with a line like `RESULT: 1 of 1 studies match`. `--set main` does five
studies in about half an hour, `--set all` every one, `--list` shows them. It changes no file of the repository and sends
nothing anywhere.

A study matches when the locked files, the verdict and every gate are the same and at least 99% of its numbers agree to
0.002. Small differences on another machine are expected and are printed.

**What that checks:** that the numbers follow from the arrays and the code. **What it does not:** the arrays.

## Harder, and worth much more: make the arrays again

The arrays are the states of small public models, read on one laptop. The scripts name each model with its revision:
`extract_reps_clean.py`, `extract_reps_fresh.py`, `extract_pairs_own.py`, and `extract_sentences.py` and
`extract_vocab.py` for the plans that have not been scored. They need torch, transformers and a CUDA GPU with 8 GB, and
they open models from the local cache only, so download those first. Some of the models ask you to accept a licence.

## Hardest, and best: break it

- Swap in a model we did not use. The receiver takes any model whose states you can read.
- Change the shared words. Nothing in the method knows which 288 they are.
- Write the receiver again from its description in `telepathy_phrase.py` without reading the code under it.

## Tell us what you got

Open an issue on this repository with `rerun.json` from the output directory, whether it matched or not. It holds your
Python and numpy versions, a one-line description of the machine, and the comparison; read it before you post it.
