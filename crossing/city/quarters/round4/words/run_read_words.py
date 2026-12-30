"""run_read_words.py SCRIPT [its arguments]: runs the builder's read_words.py as it is, with the machine set offline.

With transformers 4.57.3 the tokenizer loader asks the hub whether a model with a large word list is a Mistral one,
even when it was told local_files_only=True. Offline that question fails and the script stops. For the two models
here the answer is no and the tokenizer comes back unchanged, so the question is skipped. Nothing else is changed,
and read_words.py itself still says NOT OK if the 288 shared words come out differently from the study's numbers."""
import os, sys, runpy
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import transformers
import transformers.tokenization_utils_base as tub
asked = []
def unchanged(cls, tokenizer, name, *a, **k):
    asked.append(str(name)); return tokenizer
tub.PreTrainedTokenizerBase._patch_mistral_regex = classmethod(unchanged)
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
try:
    runpy.run_path(script, run_name="__main__")
finally:
    print("transformers", transformers.__version__, "; questions to the hub skipped for:", asked, flush=True)
