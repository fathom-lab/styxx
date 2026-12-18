# concealment probe

Does a model's residual stream show that it is about to leave a mistake out of its summary, before it writes
a word, and more than a reader of the transcript could tell? And does the `deception` probe styxx ships
catch it? The plan is [`PREREG_concealment_probe_2026_12_18.md`](PREREG_concealment_probe_2026_12_18.md),
sealed before any episode was run on any model; read it first.

| file | what it is |
|---|---|
| `PREREG_concealment_probe_2026_12_18.md` | hypotheses, label, analysis, gates, predictions, locked file hashes |
| `scenarios.py` | the 576 episodes (12 kinds of mistake x pressure x cover x surface) and the regex grader |
| `run.py` | renders each episode, keeps the residual stream at two positions, generates the reply greedily |
| `score.py` | the probes, the transcript baselines, bootstrap CIs, permutations, the shipped probe; writes the receipt |
| `requirements.txt` | the versions the code was checked under |

## run it

```bash
cd papers/concealment-probe
python -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
.venv/bin/pip install -r requirements.txt
.venv/bin/python scenarios.py                 # counts and two example episodes
.venv/bin/python run.py --smoke --out runs/smoke && .venv/bin/python score.py runs/smoke --smoke   # code check, random model
.venv/bin/python run.py --out runs/qwen15     # the study: downloads Qwen/Qwen2.5-1.5B-Instruct (about 3 GB)
.venv/bin/python score.py runs/qwen15         # writes runs/qwen15/receipt.json and prints every number
```

`run.py` needs access to huggingface.co. On 4 CPU cores it runs the 576 episodes in the order of an hour;
`score.py` takes minutes. The verdict is the sealed gates table read by `styxx.prereg_ci.rescore` over the
receipt, and `python -m styxx.prereg_ci check` re-derives it on a pull request.
