"""Text arm of text-against-insides: one model per call reads forced-choice and rating answers from logits.
Loads the model once, caches each shared prefix (gemma-2 and --uncached run full ids), runs suffixes in
equal-length buckets and reads the last position through the final norm and head; writes label logsumexps,
label mass, argmax flags and a 200-prompt cache check under OUT/text/<key>/.
Modes: --smoke and --pilot (made-up words only), --prereg PATH (sealed), --selftest (CPU, made-up data).
The text dtype comes from the model table (ruling B3: float32 for gpt2, gpt2-large, pythia-410m). In sealed
mode dtype, batch and uncached come from tvi_sealed_table.json (a differing command-line value is an error),
and the tokenizer files' sha256, the snapshot id, the label rules and ids and weights_sha256 are compared with
the table before any forward pass (ruling B5), and so are the loader the table names for this dtype and the
sha256 of config.json (rulings S1, S2); the weights check comes before any output file is written (ruling S5).
meta.json records loader, loader_reason, config_sha256 and weights_sha256, and every fixed-rule event of the
run (ruling S7: an uncached run forced by the table or the model type, the cache-check switch to uncached,
each out-of-memory halving) in its events list.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tvi_common as C  # noqa: E402  sets offline mode before torch or transformers load

import argparse   # noqa: E402
import copy       # noqa: E402
import json       # noqa: E402
import tempfile   # noqa: E402
import time       # noqa: E402
import types      # noqa: E402

import numpy as np  # noqa: E402

N_COL = 7                    # lab columns: T/C use 0,1 (A,B); R uses 0..6 (digits 1..7)
CACHE_TOL = 0.05             # max abs label-margin difference, cached against uncached
CACHE_N = 200                # prompts in the cache check
INCONTEXT_N = 5              # prompts per form in the in-context label check
PILOT_BUDGET = 1000          # prompts per form group in --pilot
RULE_FORM = {"T1": "T1", "T2": "T2", "R1": "R1", "R2": "R2", "C1": "T1", "C2": "T2"}
FORM_GROUP = {"T1": "T", "T2": "T", "R1": "R", "R2": "R", "C1": "C", "C2": "C"}
PER_PROMPT = ("form", "block", "x", "a", "b", "unit")
VALID_MASS = 0.5
UNSEALED_BATCH = 32          # smoke and pilot default when --batch is not given


class Refused(C.TviError):
    """An output file already exists (exit code 2)."""


# ------------------------------------------------------------------------------------------ pure helpers

def is_rating(form_code: int) -> bool:
    return RULE_FORM[C.FORMS[int(form_code)]][0] == "R"


def prefix_key(form_code: int, block_code: int) -> str:
    """'{form}|{block}' of the cached prefix: C1/C2 use T1/T2, R forms use block '-'."""
    f = RULE_FORM[C.FORMS[int(form_code)]]
    if f[0] == "R":
        return f + "|-"
    if int(block_code) not in (0, 1):
        raise C.TviError(f"triplet prompt with block code {block_code}")
    return f"{f}|{C.BLOCKS[int(block_code)]}"


def label_ids_for(rules: dict, form_code: int) -> list:
    """The label ids of a form (one per label, distinct): 2 for T/C, 7 for R."""
    name = C.FORMS[int(form_code)]
    r = rules.get(name) or rules.get(RULE_FORM[name])
    if r is None:
        raise C.TviError(f"no label rule for form {name}")
    ids = [int(i) for i in r["label_ids"]]
    want = 7 if is_rating(form_code) else 2
    if len(ids) != want or len(set(ids)) != want:
        raise C.TviError(f"form {name}: label ids {ids} are not {want} distinct ids")
    return ids


def select_linspace(n: int, budget: int) -> np.ndarray:
    """Rows at linspace(0, n-1, budget) rounded, unique, ascending (R17)."""
    if n <= 0 or budget <= 0:
        raise C.TviError(f"cannot select {budget} of {n} prompts")
    return np.unique(np.linspace(0, n - 1, min(budget, n)).round().astype(np.int64))


def pilot_select(form: np.ndarray, budget: int) -> np.ndarray:
    """Per form group (T, R, C): budget rows at linspace over that group's rows, merged in table order."""
    groups = np.array([FORM_GROUP[C.FORMS[int(f)]] for f in form])
    keep = []
    for g in ("T", "R", "C"):
        rows = np.flatnonzero(groups == g)
        if rows.size:
            keep.append(rows[select_linspace(rows.size, budget)])
    return np.sort(np.concatenate(keep))


def subset_items(items: dict, idx: np.ndarray) -> dict:
    out = dict(items)
    for k in PER_PROMPT:
        out[k] = np.asarray(items[k])[idx]
    return out


def prompt_ids(rendered: dict, i: int) -> np.ndarray:
    off = rendered["ids_off"]
    return rendered["ids_flat"][int(off[i]):int(off[i + 1])]


def subset_rendered(rendered: dict, idx: np.ndarray) -> dict:
    """A rendered table restricted to rows idx (in that order); prefix ids and rules kept."""
    n = int(len(rendered["ids_off"]) - 1)
    seqs = [prompt_ids(rendered, int(i)) for i in idx]
    off = np.zeros(len(seqs) + 1, dtype=np.int64)
    off[1:] = np.cumsum([s.size for s in seqs])
    out = {}
    for k, v in rendered.items():
        if k in ("ids_flat", "ids_off", "token_sha256", "n_uncached"):
            continue
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
            out[k] = v[idx]
        else:
            out[k] = v
    out["ids_flat"] = np.concatenate(seqs).astype(np.int32) if seqs else np.zeros(0, np.int32)
    out["ids_off"] = off
    for k in ("prefix_len", "cached", "suffix_len", "form", "block"):
        out[k] = np.asarray(rendered[k])[idx]
    return out


def check_rendered(rendered: dict, n: int) -> None:
    """Shapes, the prefix property of cached rows and the token hash."""
    need = ("ids_flat", "ids_off", "prefix_len", "cached", "suffix_len", "prefix_ids", "rules", "form", "block")
    miss = [k for k in need if k not in rendered]
    if miss:
        raise C.TviError(f"rendered table lacks {miss}")
    off = np.asarray(rendered["ids_off"])
    if off.shape != (n + 1,) or off[0] != 0 or off[-1] != rendered["ids_flat"].size or np.any(np.diff(off) < 1):
        raise C.TviError("rendered ids_off is inconsistent with the prompt count")
    for k in ("prefix_len", "cached", "suffix_len", "form", "block"):
        if np.asarray(rendered[k]).shape != (n,):
            raise C.TviError(f"rendered {k} does not have {n} rows")
    lens = np.diff(off)
    cached = np.asarray(rendered["cached"], dtype=bool)
    pl = np.asarray(rendered["prefix_len"], dtype=np.int64)
    sl = np.asarray(rendered["suffix_len"], dtype=np.int64)
    if np.any(sl[cached] != lens[cached] - pl[cached]) or np.any(sl[cached] < 1):
        raise C.TviError("suffix_len differs from full length minus prefix length on cached rows")
    for i in np.flatnonzero(cached):
        pk = prefix_key(rendered["form"][i], rendered["block"][i])
        pre = np.asarray(rendered["prefix_ids"][pk])
        ids = prompt_ids(rendered, int(i))
        if pre.size != pl[i] or not np.array_equal(ids[:pre.size], pre):
            raise C.TviError(f"row {int(i)} is marked cached but does not start with prefix {pk}")
    if "token_sha256" in rendered:
        got = C.ids_sha256(prompt_ids(rendered, i) for i in range(n))
        if got != rendered["token_sha256"]:
            raise C.TviError("token_sha256 differs from the rendered ids")


def make_buckets(rendered: dict, use_cache: bool) -> list:
    """[(prefix key or None, P, rows)]: rows that share a cached prefix and suffix length, or (uncached)
    a full length. Rows keep table order inside a bucket; buckets appear in order of their earliest row."""
    off = np.asarray(rendered["ids_off"])
    lens = np.diff(off)
    cached = np.asarray(rendered["cached"], dtype=bool)
    groups: dict = {}
    for i in range(lens.size):
        if use_cache and cached[i]:
            pk = prefix_key(rendered["form"][i], rendered["block"][i])
            P = int(rendered["prefix_len"][i])
            k = (pk, P, int(lens[i]) - P)
        else:
            k = (None, 0, int(lens[i]))
        groups.setdefault(k, []).append(i)
    return [(k[0], k[1], np.asarray(v, dtype=np.int64)) for k, v in groups.items()]


def margins(lab: np.ndarray, form: np.ndarray) -> np.ndarray:
    """(n, 6) label margins, NaN padded: T/C col 0 = lab0 - lab1; R cols 0..5 = lab[k] - lab[0], k=1..6."""
    lab = np.asarray(lab, dtype=np.float64)
    out = np.full((lab.shape[0], 6), np.nan)
    r = np.array([is_rating(f) for f in form], dtype=bool)
    out[~r, 0] = lab[~r, 0] - lab[~r, 1]
    out[r] = lab[r, 1:7] - lab[r, :1]
    return out


def max_margin_diff(lab_a: np.ndarray, lab_b: np.ndarray, form: np.ndarray) -> float:
    d = np.abs(margins(lab_a, form) - margins(lab_b, form))
    if np.isnan(d).all():
        raise C.TviError("cache check has no margins to compare")
    if np.isnan(d[~np.isnan(margins(lab_a, form))]).any():
        raise C.TviError("cache check margins are non-finite")
    return float(np.nanmax(d))


def read_labels(logits, label_ids: list) -> dict:
    """From float32 logits (B, V) (torch): lab (B, len(ids)), logZ, mass, argmax_id, argmax_is_label,
    argmax_label (label column or -1). Computed on the logits' device; returns numpy."""
    import torch
    ids = torch.as_tensor(label_ids, dtype=torch.long, device=logits.device)
    lab = logits.index_select(1, ids)
    logz = torch.logsumexp(logits, dim=-1)
    mass = torch.exp(lab - logz[:, None]).sum(1)
    am = logits.argmax(dim=-1)
    hit = am[:, None] == ids[None, :]
    is_label = hit.any(1)
    col = torch.where(is_label, hit.float().argmax(1), torch.full_like(am, -1))
    return {"lab": lab.cpu().numpy(), "logZ": logz.cpu().numpy(), "mass": mass.cpu().numpy(),
            "argmax_id": am.cpu().numpy(), "argmax_is_label": is_label.cpu().numpy(),
            "argmax_label": col.cpu().numpy()}


# ------------------------------------------------------------------------------------------ forward passes

def _oom_types() -> tuple:
    import torch
    t = [torch.cuda.OutOfMemoryError]
    if hasattr(torch, "OutOfMemoryError") and torch.OutOfMemoryError not in t:
        t.append(torch.OutOfMemoryError)
    return tuple(t)


def _free_memory() -> None:
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _device_of(model):
    return next(model.parameters()).device


def build_prefix_cache(nh: dict, prefix: list, device):
    """DynamicCache of one shared prefix (batch 1)."""
    import torch
    from transformers import DynamicCache
    x = torch.as_tensor([list(prefix)], dtype=torch.long, device=device)
    with torch.no_grad():
        out = nh["base"](input_ids=x, past_key_values=DynamicCache(), use_cache=True)
    cache = out.past_key_values
    if not isinstance(cache, DynamicCache):
        raise C.TviError(f"prefix cache is {type(cache).__name__}, not DynamicCache")
    if int(cache.get_seq_length()) != len(prefix):
        raise C.TviError(f"prefix cache holds {int(cache.get_seq_length())} positions, prefix has {len(prefix)}")
    return cache


def forward_chunk(nh: dict, rendered: dict, rows: np.ndarray, cache, P: int, device):
    """Last-position logits float32 (B, V) of rows that share a length (and a cached prefix of P ids)."""
    import torch
    seqs = [prompt_ids(rendered, int(i)) for i in rows]
    if len({s.size for s in seqs}) != 1:
        raise C.TviError("a batch mixes sequence lengths (no padding is allowed)")
    ids = np.stack(seqs).astype(np.int64)
    B = ids.shape[0]
    with torch.no_grad():
        if cache is None:
            out = nh["base"](input_ids=torch.as_tensor(ids, device=device), use_cache=False)
        else:
            x = torch.as_tensor(ids[:, P:], device=device)
            S = x.shape[1]
            c = copy.deepcopy(cache)
            c.batch_repeat_interleave(B)
            pos = torch.arange(P, P + S, dtype=torch.long, device=device)
            out = nh["base"](input_ids=x, attention_mask=torch.ones(B, P + S, dtype=torch.long, device=device),
                             position_ids=pos[None].expand(B, -1), cache_position=pos, past_key_values=c,
                             use_cache=True)
        return C.last_logits(nh, out.last_hidden_state[:, -1])


def run_table(model, nh, rendered, rules, batch, uncached: bool, *, tag: str = "text", stats: dict | None = None,
              inject_oom: int = 0) -> dict:
    """Per-prompt arrays (lab, logZ, mass, argmax_id, argmax_is_label, argmax_label, suffix_len, ran_cached)
    aligned with the rows of rendered. rendered must carry 'form' and 'block' per row (from build_items).
    Out of memory halves the batch (kept for the rest of the call) and retries; at batch 1 the model drops.
    inject_oom > 0 raises that many made-up out-of-memory errors (checks only)."""
    import torch
    n = int(len(rendered["ids_off"]) - 1)
    check_rendered(rendered, n)
    if int(batch) < 1:
        raise C.TviError(f"batch {batch}")
    form = np.asarray(rendered["form"])
    lab = np.full((n, N_COL), np.nan, dtype=np.float32)
    logz = np.full(n, np.nan, dtype=np.float32)
    mass = np.full(n, np.nan, dtype=np.float32)
    am = np.full(n, -1, dtype=np.int32)
    is_label = np.zeros(n, dtype=bool)
    am_label = np.full(n, -1, dtype=np.int8)
    ran_cached = np.zeros(n, dtype=bool)
    filled = np.zeros(n, dtype=bool)
    st = stats if stats is not None else {}
    st.setdefault("oom_halvings", 0)
    st.setdefault("events", [])
    device = _device_of(model)
    oom = _oom_types()
    pending_oom = int(inject_oom)
    cur = int(batch)
    caches: dict = {}
    prog = C.Progress(tag, n)
    done = 0
    rule_ids = {f: label_ids_for(rules, f) for f in np.unique(form)}
    for pk, P, rows in make_buckets(rendered, not uncached):
        cache = None
        if pk is not None:
            if pk not in caches:
                caches[pk] = build_prefix_cache(nh, rendered["prefix_ids"][pk], device)
            cache = caches[pk]
        pos = 0
        while pos < rows.size:
            b = min(cur, rows.size - pos)
            chunk = rows[pos:pos + b]
            try:
                if pending_oom > 0:
                    pending_oom -= 1
                    raise oom[0]("made-up out-of-memory error (check)")
                logits = forward_chunk(nh, rendered, chunk, cache, P, device)
            except oom:
                _free_memory()
                if b == 1:
                    raise C.ModelDropped(f"out of memory at batch 1 ({tag})")
                cur = max(1, b // 2)
                st["oom_halvings"] += 1
                st["events"].append({"event": "oom_halving", "tag": tag, "from_batch": int(b), "to_batch": int(cur)})
                print(f"[{tag}] out of memory at batch {b}; retrying at {cur}", flush=True)
                continue
            bad = int((~torch.isfinite(logits)).any(1).sum())
            if bad:
                raise C.ModelDropped(f"non-finite logits in {bad} of {b} prompts ({tag})")
            for f in np.unique(form[chunk]):
                sel = np.flatnonzero(form[chunk] == f)
                ids = rule_ids[f]
                r = read_labels(logits[torch.as_tensor(sel, device=logits.device)], ids)
                rr = chunk[sel]
                lab[rr, :len(ids)] = r["lab"]
                logz[rr] = r["logZ"]
                mass[rr] = r["mass"]
                am[rr] = r["argmax_id"]
                is_label[rr] = r["argmax_is_label"]
                am_label[rr] = r["argmax_label"]
            ran_cached[chunk] = cache is not None
            filled[chunk] = True
            pos += b
            done += b
            prog.update(done)
    if not filled.all():
        raise C.TviError(f"{int((~filled).sum())} prompts were left unrun")
    st["batch_final"] = cur
    return {"lab": lab, "logZ": logz, "mass": mass, "argmax_id": am, "argmax_is_label": is_label,
            "argmax_label": am_label, "suffix_len": np.asarray(rendered["suffix_len"]).astype(np.int16),
            "ran_cached": ran_cached}


def batch_try(model, nh, rendered: dict, sizes: list, uncached: bool) -> dict:
    """Throughput and peak memory per batch size on the longest bucket's row repeated; stops at the
    earliest out-of-memory size."""
    import torch
    device = _device_of(model)
    buckets = make_buckets(rendered, not uncached)
    pk, P, rows = max(buckets, key=lambda t: len(prompt_ids(rendered, int(t[2][0]))) - t[1])
    cache = build_prefix_cache(nh, rendered["prefix_ids"][pk], device) if pk is not None else None
    cuda = device.type == "cuda"
    res, largest = [], None
    for B in sorted(int(s) for s in sizes):
        chunk = np.full(B, rows[0], dtype=np.int64)
        try:
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            forward_chunk(nh, rendered, chunk, cache, P, device)
            if cuda:
                torch.cuda.synchronize(device)
            t = time.perf_counter()
            for _ in range(2):
                forward_chunk(nh, rendered, chunk, cache, P, device)
            if cuda:
                torch.cuda.synchronize(device)
            dt = max(time.perf_counter() - t, 1e-9)
            res.append({"batch": B, "ok": True, "prompts_per_s": 2 * B / dt,
                        "peak_bytes": int(torch.cuda.max_memory_allocated(device)) if cuda else None})
            largest = B
        except _oom_types():
            _free_memory()
            res.append({"batch": B, "ok": False, "prompts_per_s": None, "peak_bytes": None})
            break
        print(f"[batch-try] batch {B}: {res[-1]['prompts_per_s']:.1f} prompts/s", flush=True)
    return {"sizes": res, "largest_ok": largest,
            "probe_len": int(len(prompt_ids(rendered, int(rows[0]))) - P), "probe_cached": pk is not None}


# ------------------------------------------------------------------------------------------ checks on text

def prompt_text(items: dict, words: list, i: int) -> str:
    f = C.FORMS[int(items["form"][i])]
    blk = int(items["block"][i])
    x, a, b = (int(items[k][i]) for k in ("x", "a", "b"))
    return (C.prefix_text(f, C.BLOCKS[blk] if blk in (0, 1) else "alpha")
            + C.suffix_text(f, words[x] if x >= 0 else "", words[a], words[b]))


def in_context_check(tok, items: dict, words: list, rendered: dict) -> int:
    """For INCONTEXT_N prompts per form: tok(text) (+ split space) equals the rendered ids, and
    tok(text + ' ' + L) equals those ids + [t_L] for every label. Stops on any failure."""
    form = np.asarray(items["form"])
    rules = rendered["rules"]
    count = 0
    for fc in np.unique(form):
        name = C.FORMS[int(fc)]
        r = rules.get(name) or rules.get(RULE_FORM[name])
        labels = C.RATING_LABELS if is_rating(fc) else C.TRIPLET_LABELS
        ids = label_ids_for(rules, fc)
        rows = np.flatnonzero(form == fc)
        for i in rows[select_linspace(rows.size, INCONTEXT_N)]:
            text = prompt_text(items, words, int(i))
            full = list(tok(text).input_ids) + ([int(r["space_id"])] if r["mode"] == "split" else [])
            got = [int(v) for v in prompt_ids(rendered, int(i))]
            if full != got:
                raise C.TviError(f"in-context check: rendered ids of row {int(i)} ({name}) differ from the text")
            for L, t in zip(labels, ids):
                if list(tok(text + " " + L).input_ids) != full + [t]:
                    raise C.TviError(f"in-context check: label {L} of row {int(i)} ({name}) is not one id "
                                     f"after the boundary")
            count += 1
    return count


# ------------------------------------------------------------------------------------------ the run

def _targets(sets: tuple) -> list:
    return (["prompt_hashes.json"] + [f"logits_{s}.npz" for s in sets]
            + ["word_tokens.npz", "cache_check.json", "meta.json", "DROPPED.json", C.DONE_NAME])


def _summary(res: dict, form: np.ndarray) -> dict:
    m = res["mass"].astype(np.float64)
    t = np.array([C.FORMS[int(f)] in ("T1", "T2") for f in form], dtype=bool)
    lab = res["lab"].astype(np.float64)
    return {"n": int(m.size), "median_mass": float(np.median(m)), "valid_rate": float(np.mean(m >= VALID_MASS)),
            "finite": bool(np.isfinite(res["logZ"]).all()),
            "argmax_is_label_rate": float(np.mean(res["argmax_is_label"])),
            "pos_A_rate": float(np.mean(lab[t, 0] > lab[t, 1])) if t.any() else None,
            "ran_cached_rate": float(np.mean(res["ran_cached"])),
            "max_abs_label_logit": float(np.nanmax(np.abs(lab))) if np.isfinite(lab).any() else None}


def run(a, load_tok=None, load_mdl=None, prompts=None) -> int:
    """One model, one mode. load_tok, load_mdl and prompts are replaceable for the made-up checks."""
    t0 = time.time()
    mode = "smoke" if a.smoke else "pilot" if a.pilot else "sealed"
    if mode == "smoke":
        if not (a.repo or a.key) or (a.repo and a.key):
            raise C.TviError("--smoke needs exactly one of --repo or --key")
        repo = a.repo or C.model(a.key).repo
        key = C.smoke_key(repo)
        mrow = C.BY_REPO.get(repo)
    else:
        if not a.key or a.repo:
            raise C.TviError(f"--{mode if mode == 'pilot' else 'prereg'} needs --key and no --repo")
        mrow = C.model(a.key)
        repo, key = mrow.repo, mrow.key
    if mrow is not None and not mrow.text_arm:
        raise C.TviError(f"{mrow.key} has no text arm (mamba is refused)")
    prereg, row = None, None
    given = {"dtype": a.dtype, "batch": a.batch, "uncached": bool(a.uncached)}
    if mode == "sealed":
        prereg = C.assert_sealed(a.prereg)
        seed = prereg["seed"]
        C.check_seed_accepted(seed)
        sets = tuple(C.SETS)
        table = C.load_sealed_table(expect_sha256=prereg["sealed_table_sha256"])
        row = C.sealed_row(table, key)
        if not row["text_arm"]:
            raise C.TviError(f"{key} has no text arm in the sealed table (hidden-only)")
        a.dtype = C.sealed_value("dtype", a.dtype, row["text_dtype"])
        a.batch = C.sealed_value("batch", a.batch, row["text_batch"])
        if a.uncached and not row["uncached"]:
            raise C.TviError("--uncached differs from the sealed table (cached text arm)")
        a.uncached = bool(row["uncached"])
        row = dict(row, _table_sha256=table["_sha256"])
    else:
        seed = C.SMOKE_SEED
        sets = ("S",)
        a.dtype = a.dtype or (mrow.text_dtype if (mrow is not None and mrow.text_dtype) else "float16")
        a.batch = UNSEALED_BATCH if a.batch is None else a.batch
    if a.batch < 1:
        raise C.TviError(f"batch {a.batch}")
    a.given = given
    a.sealed_row = row
    out_dir = C.stage_dir(a.out, "text", key)
    hit = [t for t in _targets(sets) if (out_dir / t).exists()]
    if hit:
        raise Refused(f"refusing to overwrite existing outputs in text/{key}: {hit}")
    try:
        return _run_body(a, mode, repo, key, seed, sets, prereg, out_dir, t0, load_tok, load_mdl, prompts)
    except C.ModelDropped as e:
        _record_drop(out_dir, mode, key, repo, str(e), prereg)
        raise
    except C.TviError as e:
        if "no_label_boundary" in str(e):
            _record_drop(out_dir, mode, key, repo, str(e), prereg)
            raise C.ModelDropped(f"{key} leaves the text arm: {e}")
        raise


def _record_drop(out_dir: Path, mode: str, key: str, repo: str, reason: str, prereg: dict | None = None) -> None:
    """DROPPED.json names the mode, the model and the plan sha256 (None unsealed); tvi_records accepts a
    sealed drop only with mode 'sealed' and the plan's sha256."""
    p = out_dir / "DROPPED.json"
    if not p.exists():
        C.write_json_atomic(p, {"mode": mode, "key": key, "repo": repo, "reason": reason,
                                "prereg_sha256": prereg["sha256"] if prereg else None})
    print(f"[text] {key} dropped: {reason}", flush=True)


def _run_body(a, mode, repo, key, seed, sets, prereg, out_dir, t0, load_tok, load_mdl, prompts) -> int:
    if prompts is None:
        import tvi_prompts as prompts
    tok, tok_facts = (load_tok or C.load_tokenizer)(repo)
    row = getattr(a, "sealed_row", None)
    label_rules = {f: prompts.label_rule(tok, f) for f in ("T1", "T2", "R1", "R2")}
    if mode == "sealed":
        C.check_sealed_tokenizer(row, tok_facts)
        C.check_sealed_label_rules(row, label_rules)
        print(f"[text] {key}: tokenizer files, snapshot and label rules equal the sealed table", flush=True)
    words_by_set, items_by_set, rend_by_set, sel_by_set, full_sha = {}, {}, {}, {}, {}
    for s in sets:
        if mode == "sealed":
            words = C.word_sets()[s]
        else:
            words = list(C.smoke_set()["words"])
            if words != list(C.SMOKE_WORDS) or s != "S":
                raise C.TviError("unsealed modes use the smoke set S only")
        items = prompts.build_items(s, seed)
        n_full = int(len(items["form"]))
        full_sha[s] = prompts.items_sha256(items)
        if mode == "smoke":
            sel = select_linspace(n_full, a.budget)
        elif mode == "pilot":
            sel = pilot_select(np.asarray(items["form"]), a.pilot_budget)
        else:
            sel = np.arange(n_full, dtype=np.int64)
        items_s = items if sel.size == n_full else subset_items(items, sel)
        rend = dict(prompts.render(tok, items_s, words))
        rend["form"] = np.asarray(items_s["form"])
        rend["block"] = np.asarray(items_s["block"])
        check_rendered(rend, int(sel.size))
        n_ctx = in_context_check(tok, items_s, words, rend)
        print(f"[text] {s}: {sel.size} prompts rendered, in-context label check ok on {n_ctx}", flush=True)
        words_by_set[s], items_by_set[s], rend_by_set[s], sel_by_set[s] = words, items_s, rend, sel
    prefix_len = {}
    for s in sets:
        for f, r in rend_by_set[s]["rules"].items():
            if f in label_rules and r != label_rules[f]:
                raise C.TviError(f"label rule {f} of set {s} differs from label_rule()")
        for k, v in rend_by_set[s]["prefix_ids"].items():
            if prefix_len.setdefault(k, len(v)) != len(v):
                raise C.TviError(f"prefix {k} length differs across sets")
    hashes = {"items_sha256": dict(full_sha),
              "token_sha256": {s: rend_by_set[s]["token_sha256"] for s in sets},
              "n_prompts": {s: int(sel_by_set[s].size) for s in sets},
              "n_uncached": {s: int((~np.asarray(rend_by_set[s]["cached"], dtype=bool)).sum()) for s in sets},
              "label_rules": label_rules, "prefix_len": prefix_len, "seed": int(seed),
              "prereg_sha256": prereg["sha256"] if prereg else None}
    # ruling S5: in sealed mode the loader, config and weights checks come before any file is written
    load_kw = {"sealed_row": row} if mode == "sealed" else {}
    model, model_facts = (load_mdl or C.load_model)(repo, a.device, a.dtype, **load_kw)
    if model_facts.get("model_type") == "mamba":
        raise C.TviError("mamba has no text arm (refused)")
    wsha = C.weights_sha256(model)
    if mode == "sealed":
        C.check_sealed_model(row, a.dtype, model_facts, wsha)
        print(f"[text] {key}: loader, config.json sha256 and weights_sha256 ({a.dtype}) equal the sealed table",
              flush=True)
    written = ["prompt_hashes.json"]
    C.write_json_atomic(out_dir / "prompt_hashes.json", hashes)
    nh = C.final_norm_and_head(model)
    env = C.env_facts(a.device)
    reason = ("sealed table: uncached" if (mode == "sealed" and a.uncached) else "--uncached" if a.uncached
              else "table: uncached text arm" if key in C.UNCACHED_TEXT
              else "gemma2 type" if model_facts.get("model_type") == "gemma2" else None)
    uncached = reason is not None
    stats = {"oom_halvings": 0, "events": []}
    if key in C.UNCACHED_TEXT or model_facts.get("model_type") == "gemma2":
        stats["events"].append({"event": "forced_uncached", "rule": "table: uncached text arm"
                                if key in C.UNCACHED_TEXT else "gemma2 type", "reason_used": reason})

    big = max(sets, key=lambda s: sel_by_set[s].size)
    cc = {"set": big, "indices": [], "max_abs_margin_diff": None, "ok": None, "fallback_uncached": False,
          "skipped": reason}
    if not uncached:
        rb = rend_by_set[big]
        idx = select_linspace(int(len(rb["ids_off"]) - 1), CACHE_N)
        sub = subset_rendered(rb, idx)
        r_c = run_table(model, nh, sub, rb["rules"], a.batch, False, tag="cache-check cached", stats=stats,
                        inject_oom=a.inject_oom)
        r_u = run_table(model, nh, sub, rb["rules"], a.batch, True, tag="cache-check uncached", stats=stats)
        d = max_margin_diff(r_c["lab"], r_u["lab"], sub["form"])
        ok = d <= CACHE_TOL
        cc.update({"indices": [int(i) for i in idx], "max_abs_margin_diff": d, "ok": bool(ok),
                   "fallback_uncached": not ok, "n_ran_cached": int(r_c["ran_cached"].sum())})
        print(f"[text] cache check on {idx.size} prompts: max margin diff {d:.2e} "
              f"({'ok' if ok else 'over tolerance: rerunning everything uncached'})", flush=True)
        if not ok:
            uncached, reason = True, "cache check over tolerance"
            stats["events"].append({"event": "cache_check_switch", "rule": "cache check over tolerance",
                                    "max_abs_margin_diff": d, "tolerance": CACHE_TOL})
    C.write_json_atomic(out_dir / "cache_check.json", cc)
    written.append("cache_check.json")

    pilot = None
    batch = a.batch
    if mode == "pilot":
        sizes = [int(v) for v in a.batch_try.split(",") if v.strip()]
        bt = batch_try(model, nh, rend_by_set[big], sizes, uncached)
        pilot = {"batch_try": bt}
        if bt["largest_ok"]:
            batch = bt["largest_ok"]

    import torch
    dev = _device_of(model)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    per_set = {}
    for s in sets:
        ts = time.time()
        res = run_table(model, nh, rend_by_set[s], rend_by_set[s]["rules"], batch, uncached, tag=f"text {s}",
                        stats=stats, inject_oom=a.inject_oom if (uncached or s != big) else 0)
        secs = time.time() - ts
        res["index"] = sel_by_set[s].astype(np.int32)
        C.write_npz_atomic(out_dir / f"logits_{s}.npz", **res)
        written.append(f"logits_{s}.npz")
        per_set[s] = dict(_summary(res, rend_by_set[s]["form"]), seconds=secs,
                          prompts_per_s=res["mass"].size / max(secs, 1e-9))
        print(f"[text] {s}: median mass {per_set[s]['median_mass']:.3f}, valid {per_set[s]['valid_rate']:.3f}, "
              f"{per_set[s]['prompts_per_s']:.1f} prompts/s", flush=True)
    wt = {}
    for s in sets:
        flat, off = prompts.word_tokens(tok, words_by_set[s])
        wt[f"{s}|flat"] = np.asarray(flat, dtype=np.int32)
        wt[f"{s}|off"] = np.asarray(off, dtype=np.int64)
        if wt[f"{s}|off"].shape != (len(words_by_set[s]) + 1,):
            raise C.TviError(f"word_tokens offsets of set {s} have the wrong shape")
    C.write_npz_atomic(out_dir / "word_tokens.npz", **wt)
    written.append("word_tokens.npz")
    if pilot is not None:
        pilot.update({"batch_used": batch, "per_set": per_set, "cache_check": cc,
                      "peak_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else None,
                      "finite": all(v["finite"] for v in per_set.values())})
    args_rec = {k: v for k, v in vars(a).items() if k not in ("out", "prereg", "sealed_row")}
    if pilot is not None:
        n_tot = sum(v["n"] for v in per_set.values())
        s_tot = sum(v["seconds"] for v in per_set.values())
        pilot.update({"total_prompts": n_tot, "total_seconds": s_tot,
                      "prompts_per_s": n_tot / max(s_tot, 1e-9),
                      "max_abs_label_logit": max((v["max_abs_label_logit"] for v in per_set.values()
                                                  if v["max_abs_label_logit"] is not None), default=None),
                      "label_logit_f32_bar": C.LABEL_LOGIT_F32_BAR})
    meta = {"mode": mode, "key": key, "repo": repo, "model_facts": model_facts, "tokenizer_facts": tok_facts,
            "env": env, "locked_sha256": C.locked_sha256(), "prereg": prereg, "args": args_rec,
            "dtype": a.dtype, "loader": model_facts.get("loader"), "loader_reason": model_facts.get("loader_reason"),
            "config_sha256": model_facts.get("config_sha256"),
            "weights_sha256": wsha, "label_rules": label_rules, "events": stats["events"],
            "sealed_table_sha256": row["_table_sha256"] if row else None,
            "uncached_run": uncached, "uncached_reason": reason, "fallback_uncached": cc["fallback_uncached"],
            "batch": batch, "oom_halvings": stats["oom_halvings"], "batch_final": stats.get("batch_final"),
            "per_set": per_set, "pilot": pilot, "seconds": time.time() - t0}
    if mode == "sealed":
        meta["seed"] = int(seed)
    else:
        meta["smoke_seed_label"] = C.SMOKE_SEED_LABEL
    C.write_json_atomic(out_dir / "meta.json", meta)
    written.append("meta.json")
    C.write_done(out_dir, written, extra={"mode": mode})
    print(f"[text] {key} done in {time.time() - t0:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------------------------------ selftest

class _CharTok:
    """Made-up tokenizer: one id per character (ord), optional start id 1."""

    def __init__(self, adds_bos: bool = True):
        self.adds_bos = adds_bos
        self.bos_token_id = 1 if adds_bos else None

    def __call__(self, text, add_special_tokens: bool = True):
        if isinstance(text, (list, tuple)):
            return types.SimpleNamespace(input_ids=[self(t, add_special_tokens).input_ids for t in text])
        ids = [ord(c) for c in text]
        if any(i >= 128 for i in ids):
            raise C.TviError("made-up tokenizer is ASCII only")
        if add_special_tokens and self.adds_bos:
            ids = [1] + ids
        return types.SimpleNamespace(input_ids=ids)

    def __len__(self):
        return 128


def _fake_label_rule(tok, form: str) -> dict:
    f = RULE_FORM[form]
    labels = C.RATING_LABELS if f[0] == "R" else C.TRIPLET_LABELS
    h = tok(C.LABEL_HEAD[f], add_special_tokens=False).input_ids
    es = [tok(C.LABEL_HEAD[f] + " " + L, add_special_tokens=False).input_ids for L in labels]
    if all(e == h + [e[-1]] for e in es):
        return {"form": f, "mode": "joined", "space_id": None, "label_ids": [e[-1] for e in es]}
    if all(len(e) == len(h) + 2 and e[:len(h)] == h for e in es) and len({e[-2] for e in es}) == 1:
        return {"form": f, "mode": "split", "space_id": es[0][-2], "label_ids": [e[-1] for e in es]}
    raise C.TviError("no_label_boundary")


def _fake_prompts() -> types.SimpleNamespace:
    """A made-up stand-in for tvi_prompts with the contract's interface (small S table)."""

    def build_items(set_name, seed):
        if set_name not in ("S",) + tuple(C.SETS):
            raise C.TviError("made-up prompts serve S (and J, N, R over made-up words in the sealed check)")
        g = C.rng(seed, C.SMOKE_SET_INDEX, 0)
        rows = []
        for k in range(2):
            base = 12 * k
            for x in (base, base + 1):
                y, z = base + 2 + x % 3, base + 7
                o = int(g.integers(0, 2))
                ab = (y, z) if o == 0 else (z, y)
                rows.append((0, x % 2, x, ab[0], ab[1], len(rows)))
                rows.append((1, (x + 1) % 2, x, ab[1], ab[0], len(rows)))
        for (i, j) in C.all_pairs(24)[:6]:
            rows.append((2, -1, -1, int(i), int(j), len(rows)))
            rows.append((3, -1, -1, int(j), int(i), len(rows)))
        for (i, j) in C.within_kind_pairs(24)[:2]:
            for fc in (4, 5):
                for blk in (0, 1):
                    rows.append((fc, blk, -1, int(i), int(j), len(rows)))
                    rows.append((fc, blk, -1, int(j), int(i), len(rows)))
        r = np.asarray(rows)
        return {"form": r[:, 0].astype(np.int8), "block": r[:, 1].astype(np.int8), "x": r[:, 2].astype(np.int16),
                "a": r[:, 3].astype(np.int16), "b": r[:, 4].astype(np.int16), "unit": r[:, 5].astype(np.int32),
                "triplets": np.zeros((0, 3), np.int16), "pairs": np.zeros((0, 2), np.int16),
                "cal_pairs": np.zeros((0, 2), np.int16)}

    def items_sha256(items):
        return C.array_sha256(np.stack([items[k] for k in PER_PROMPT]).astype("<i4"))

    def render(tok, items, words):
        rules = {f: _fake_label_rule(tok, f) for f in ("T1", "T2", "R1", "R2")}
        prefix_ids = {}
        for f in ("T1", "T2"):
            for blk in C.BLOCKS:
                prefix_ids[f"{f}|{blk}"] = tok(C.prefix_text(f, blk)).input_ids
        for f in ("R1", "R2"):
            prefix_ids[f"{f}|-"] = tok(C.prefix_text(f, "alpha")).input_ids
        seqs, pl, cached, sl = [], [], [], []
        for i in range(len(items["form"])):
            fc = int(items["form"][i])
            r = rules[RULE_FORM[C.FORMS[fc]]]
            full = tok(prompt_text(items, words, i)).input_ids + ([r["space_id"]] if r["mode"] == "split" else [])
            pre = prefix_ids[prefix_key(fc, int(items["block"][i]))]
            ok = full[:len(pre)] == pre
            if i % 9 == 4:            # mark a few rows uncached to exercise the mixed path
                ok = False
            seqs.append(full)
            pl.append(len(pre))
            cached.append(ok)
            sl.append(len(full) - len(pre))
        off = np.zeros(len(seqs) + 1, np.int64)
        off[1:] = np.cumsum([len(s) for s in seqs])
        return {"ids_flat": np.concatenate([np.asarray(s, np.int32) for s in seqs]), "ids_off": off,
                "prefix_len": np.asarray(pl, np.int16), "cached": np.asarray(cached, bool),
                "suffix_len": np.asarray(sl, np.int16), "prefix_ids": prefix_ids, "rules": rules,
                "token_sha256": C.ids_sha256(seqs)}

    def word_tokens(tok, words):
        a_ids = tok("a", add_special_tokens=False).input_ids
        seqs = [tok("a " + w, add_special_tokens=False).input_ids[len(a_ids):] for w in words]
        off = np.zeros(len(seqs) + 1, np.int64)
        off[1:] = np.cumsum([len(s) for s in seqs])
        return np.concatenate([np.asarray(s, np.int32) for s in seqs]), off

    return types.SimpleNamespace(build_items=build_items, items_sha256=items_sha256, render=render,
                                 word_tokens=word_tokens, label_rule=_fake_label_rule)


def _tiny_model(model_type: str):
    """A random-weight network built from a config (no weights or tokenizer read)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    torch.manual_seed(7)
    common = dict(vocab_size=128, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                  intermediate_size=64, max_position_embeddings=1024)
    kw = {"llama": dict(common, num_key_value_heads=2),
          "qwen2": dict(common, num_key_value_heads=2),
          "gpt2": dict(vocab_size=128, n_embd=32, n_layer=3, n_head=4, n_positions=1024),
          "gpt_neox": dict(common, rotary_pct=0.25),
          "granite": dict(common, num_key_value_heads=2, logits_scaling=4.0),
          "gemma2": dict(common, num_key_value_heads=2, head_dim=8, sliding_window=512)}[model_type]
    cfg = AutoConfig.for_model(model_type, **kw)
    mdl = AutoModelForCausalLM.from_config(cfg).eval()
    mdl.requires_grad_(False)
    facts = {"repo": "made-up/" + model_type, "model_type": model_type, "n_layers": 3, "hidden": 32,
             "dtype": "float32", "device": "cpu"}
    return mdl, facts


def _handmade_rendered() -> tuple:
    """Rows of T1 (joined labels), C1, R1 (split labels) with two prefixes; some rows uncached."""
    rng = np.random.default_rng(3)
    pre_t = [1] + list(rng.integers(3, 120, 9))
    pre_r = [1] + list(rng.integers(3, 120, 6))
    rules = {"T1": {"form": "T1", "mode": "joined", "space_id": None, "label_ids": [65, 66]},
             "R1": {"form": "R1", "mode": "split", "space_id": 32, "label_ids": list(range(49, 56))}}
    seqs, form, block, cached, pl = [], [], [], [], []
    for i in range(23):
        fc = (0, 4, 2)[i % 3]
        pre = pre_r if fc == 2 else pre_t
        suf = list(rng.integers(3, 120, 3 + i % 4))
        c = i % 7 != 5
        full = (pre if c else [1] + list(rng.integers(3, 120, len(pre) - 1))) + suf
        seqs.append(full)
        form.append(fc)
        block.append(-1 if fc == 2 else 0)
        cached.append(c and full[:len(pre)] == pre)
        pl.append(len(pre))
    off = np.zeros(len(seqs) + 1, np.int64)
    off[1:] = np.cumsum([len(s) for s in seqs])
    rend = {"ids_flat": np.concatenate([np.asarray(s, np.int32) for s in seqs]), "ids_off": off,
            "prefix_len": np.asarray(pl, np.int16), "cached": np.asarray(cached, bool),
            "suffix_len": np.asarray([len(s) - p for s, p in zip(seqs, pl)], np.int16),
            "prefix_ids": {"T1|alpha": pre_t, "R1|-": pre_r}, "rules": rules,
            "form": np.asarray(form, np.int8), "block": np.asarray(block, np.int8),
            "token_sha256": C.ids_sha256(seqs)}
    return rend, seqs


def _expect_fail(fn, text: str) -> None:
    try:
        fn()
    except C.TviError as e:
        if text not in str(e):
            raise C.TviError(f"expected a failure about {text!r}, got {e}")
        return
    raise C.TviError(f"expected a failure about {text!r}; none raised")


def selftest() -> int:
    import torch
    torch.set_num_threads(1)
    print("tvi_elicit selftest (CPU, made-up data, random-weight tiny networks)")
    # pure helpers
    s = select_linspace(4248, 64)
    if s[0] != 0 or s[-1] != 4247 or s.size != 64 or np.any(np.diff(s) <= 0):
        raise C.TviError("select_linspace")
    if select_linspace(10, 64).tolist() != list(range(10)):
        raise C.TviError("select_linspace with budget over n")
    fm = np.array([0] * 30 + [2] * 5 + [4] * 12, np.int8)
    ps = pilot_select(fm, 4)
    if ps.tolist() != [0, 10, 19, 29, 30, 31, 33, 34, 35, 39, 42, 46]:
        raise C.TviError(f"pilot_select gives {ps.tolist()}")
    lab = np.array([[1.0, 3.0] + [np.nan] * 5, [0, 1, 2, 3, 4, 5, 6]], np.float32)
    m = margins(lab, np.array([0, 2]))
    if m[0, 0] != -2 or not np.isnan(m[0, 1:]).all() or m[1].tolist() != [1, 2, 3, 4, 5, 6]:
        raise C.TviError("margins")
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(5, 40, generator=g)
    lg[2, 7] = 50.0
    r = read_labels(lg, [7, 9])
    ref = lg.double().numpy()
    lz = np.log(np.exp(ref).sum(1))
    if (np.abs(r["logZ"] - lz).max() > 1e-5 or np.abs(r["lab"] - ref[:, [7, 9]]).max() > 0
            or np.abs(r["mass"] - np.exp(ref[:, [7, 9]] - lz[:, None]).sum(1)).max() > 1e-5
            or r["argmax_label"][2] != 0 or not r["argmax_is_label"][2]
            or r["argmax_id"].tolist() != ref.argmax(1).tolist()):
        raise C.TviError("read_labels")
    nl = [i for i in range(5) if ref[i].argmax() not in (7, 9)]
    if any(r["argmax_label"][i] != -1 or r["argmax_is_label"][i] for i in nl):
        raise C.TviError("read_labels marks a non-label argmax as a label")
    _expect_fail(lambda: label_ids_for({"T1": {"label_ids": [5, 5]}}, 0), "distinct")
    print("pure helpers ok (linspace selection, pilot groups, margins, label reading)")

    rend, seqs = _handmade_rendered()
    bk = make_buckets(rend, True)
    rows = np.concatenate([b[2] for b in bk])
    if sorted(rows.tolist()) != list(range(len(seqs))):
        raise C.TviError("buckets do not cover every row once")
    for pk, P, rr in bk:
        if np.any(np.diff(rr) <= 0) or len({len(seqs[i]) for i in rr}) != 1:
            raise C.TviError("bucket order or lengths wrong")
        if pk is None and np.any(rend["cached"][rr]):
            raise C.TviError("cached row in an uncached bucket")
    sub = subset_rendered(rend, np.array([4, 0, 9]))
    if [list(prompt_ids(sub, i)) for i in range(3)] != [seqs[4], seqs[0], seqs[9]]:
        raise C.TviError("subset_rendered")
    bad = dict(rend, cached=np.ones(len(seqs), bool))
    _expect_fail(lambda: check_rendered(bad, len(seqs)), "")
    print(f"buckets ok: {len(bk)} buckets over {len(seqs)} rows, order kept, no mixed lengths")

    # run_table on random-weight networks: cached = uncached = causal-LM logits, batch and OOM invariant
    for mt in ("llama", "qwen2", "gpt2", "gpt_neox", "granite", "gemma2"):
        mdl, _ = _tiny_model(mt)
        nh = C.final_norm_and_head(mdl)
        with torch.no_grad():
            ref_lg = [mdl(input_ids=torch.as_tensor([sq]), use_cache=False).logits[0, -1].float() for sq in seqs]
        ref_lab = np.full((len(seqs), N_COL), np.nan)
        for i, row in enumerate(ref_lg):
            ids = label_ids_for(rend["rules"], rend["form"][i])
            ref_lab[i, :len(ids)] = row[ids].numpy()
        r_u = run_table(mdl, nh, rend, rend["rules"], 4, True, tag=f"{mt} uncached")
        runs = {"uncached": r_u}
        if mt != "gemma2":
            st = {}
            runs["cached b5"] = run_table(mdl, nh, rend, rend["rules"], 5, False, tag=f"{mt} cached", stats=st)
            runs["cached b1"] = run_table(mdl, nh, rend, rend["rules"], 1, False, tag=f"{mt} cached b1")
            st2 = {}
            runs["cached oom"] = run_table(mdl, nh, rend, rend["rules"], 8, False, tag=f"{mt} oom", stats=st2,
                                           inject_oom=1)
            if st2["oom_halvings"] != 1 or not 1 <= st2["batch_final"] < 8 or \
                    [e["event"] for e in st2["events"]] != ["oom_halving"] or \
                    st2["events"][0]["to_batch"] != st2["batch_final"]:
                raise C.TviError(f"{mt}: out-of-memory halving gave {st2}")
            if not runs["cached b5"]["ran_cached"][rend["cached"]].all() or \
                    runs["cached b5"]["ran_cached"][~rend["cached"]].any():
                raise C.TviError(f"{mt}: ran_cached flags wrong")
        for name, rr in runs.items():
            d = float(np.nanmax(np.abs(rr["lab"] - ref_lab)))
            if d > 1e-4 or not np.array_equal(np.isnan(rr["lab"]), np.isnan(ref_lab)):
                raise C.TviError(f"{mt} {name}: labels differ from causal-LM logits by {d}")
            if np.any(rr["mass"] <= 0) or np.any(rr["mass"] > 1 + 1e-5):
                raise C.TviError(f"{mt} {name}: label mass outside (0, 1]")
        print(f"run_table ok on {mt}: {', '.join(runs)} match causal-LM last logits within 1e-4")
    mdl, _ = _tiny_model("llama")
    nh = C.final_norm_and_head(mdl)
    _expect_fail(lambda: run_table(mdl, nh, rend, rend["rules"], 4, True, inject_oom=99), "out of memory at batch 1")
    print("out of memory at batch 1 drops the model: ok")

    # the whole run on made-up S prompts, a character tokenizer and a tiny network
    fp = _fake_prompts()
    with tempfile.TemporaryDirectory() as td:
        def ltok(repo):
            return _CharTok(), {"repo": repo, "adds_bos": True, "tokenizer_class": "made-up"}

        def lmdl_of(mt):
            return lambda repo, device, dtype: _tiny_model(mt)

        base = ["--out", td, "--device", "cpu", "--dtype", "float32"]
        cases = [(["--smoke", "--repo", "made-up/tiny-llama", "--budget", "40", "--batch", "6"], "llama",
                  "smoke-made-up--tiny-llama"),
                 (["--smoke", "--repo", "made-up/tiny-gpt2", "--uncached"], "gpt2",
                  "smoke-made-up--tiny-gpt2"),
                 (["--smoke", "--repo", "made-up/tiny-gemma2", "--budget", "12"], "gemma2",
                  "smoke-made-up--tiny-gemma2"),
                 (["--pilot", "--key", "gpt2", "--batch-try", "2,4,8"], "gpt2", "gpt2")]
        for argv, mt, key in cases:
            a = build_parser().parse_args(argv + base)
            run(a, load_tok=ltok, load_mdl=lmdl_of(mt), prompts=fp)
            od = C.stage_dir(td, "text", key)
            files = C.check_done(od)
            want = {"prompt_hashes.json", "logits_S.npz", "word_tokens.npz", "cache_check.json", "meta.json"}
            if set(files) != want:
                raise C.TviError(f"{key}: done marker lists {sorted(files)}")
            with np.load(od / "logits_S.npz") as z:
                n = z["lab"].shape[0]
                if z["lab"].shape != (n, 7) or z["argmax_label"].dtype != np.int8 or not np.isfinite(z["logZ"]).all():
                    raise C.TviError(f"{key}: logits file shapes or types wrong")
            meta = json.loads((od / "meta.json").read_text(encoding="ascii"))
            ev = [e["event"] for e in meta["events"]]
            if (mt == "gemma2") != ("forced_uncached" in ev) or "config_sha256" not in meta:
                raise C.TviError(f"{key}: meta events {ev} or config_sha256 wrong (ruling S7, S2)")
            code = main(argv + base, load_tok=ltok, load_mdl=lmdl_of(mt), prompts=fp)
            if code != 2:
                raise C.TviError(f"{key}: a second run returned {code}, not 2 (refused overwrite)")
            print(f"run ok: {key} ({n} prompts), second run refused with exit code 2")
        if (HERE / "tvi_prompts.py").is_file():
            import tvi_prompts
            a = build_parser().parse_args(["--smoke", "--repo", "made-up/tiny-qwen2", "--budget", "48",
                                           "--batch", "4"] + base)
            run(a, load_tok=ltok, load_mdl=lmdl_of("qwen2"), prompts=tvi_prompts)
            od = C.stage_dir(td, "text", "smoke-made-up--tiny-qwen2")
            C.check_done(od)
            with np.load(od / "logits_S.npz") as z:
                ti = z["index"]
            full_n = len(tvi_prompts.build_items("S", C.SMOKE_SEED)["form"])
            if not np.array_equal(ti, select_linspace(full_n, 48)):
                raise C.TviError("the index member differs from the smoke selection")
            print(f"run ok with tvi_prompts: {ti.size} of {full_n} S prompts")
            if (HERE / "tvi_records.py").is_file():
                import tvi_records
                rec = tvi_records.load_text(td, "smoke-made-up--tiny-qwen2")
                if int(rec["sets"]["S"]["ran"].sum()) != ti.size:
                    raise C.TviError("tvi_records.load_text does not see the rows this run wrote")
                print("tvi_records.load_text reads this run's outputs: ok")
        else:
            print("tvi_prompts.py absent: the run with the real prompt module was not checked")
        a = build_parser().parse_args(["--smoke", "--repo", "made-up/tiny-drop", "--inject-oom", "99"] + base)
        _expect_fail(lambda: run(a, load_tok=ltok, load_mdl=lmdl_of("llama"), prompts=fp), "out of memory at batch 1")
        od = C.stage_dir(td, "text", "smoke-made-up--tiny-drop")
        if not (od / "DROPPED.json").is_file() or (od / C.DONE_NAME).exists():
            raise C.TviError("a dropped model must leave DROPPED.json and no done marker")
        dj = json.loads((od / "DROPPED.json").read_text(encoding="utf-8"))
        if dj.get("mode") != "smoke" or "prereg_sha256" not in dj or dj["prereg_sha256"] is not None:
            raise C.TviError("DROPPED.json must name its mode and the plan sha256 (None unsealed)")
        with tempfile.TemporaryDirectory() as td2:
            _record_drop(Path(td2), "sealed", "gpt2", "openai-community/gpt2", "made-up", {"sha256": "c" * 64})
            if json.loads((Path(td2) / "DROPPED.json").read_text(encoding="utf-8"))["prereg_sha256"] != "c" * 64:
                raise C.TviError("a sealed DROPPED.json must carry the plan sha256")
        print("a model that runs out of memory at batch 1 is recorded as dropped (mode and plan sha256): ok")
        a = build_parser().parse_args(["--smoke", "--repo", "state-spaces/mamba-790m-hf"] + base)
        _expect_fail(lambda: run(a, load_tok=ltok, load_mdl=lmdl_of("llama"), prompts=fp), "no text arm")
        plan = Path(td) / "plan.md"
        plan.write_bytes(b"made-up plan\n")
        a = build_parser().parse_args(["--prereg", str(plan), "--key", "gpt2"] + base)
        _expect_fail(lambda: run(a, load_tok=ltok, load_mdl=lmdl_of("gpt2"), prompts=fp), "")
        print("mamba refused; an unsealed plan is refused in sealed mode: ok")
    _selftest_sealed(fp)
    print("selftest PASS")
    return 0


def _selftest_sealed(fp) -> None:
    """Sealed mode over MADE-UP words (C.word_sets replaced by w-numbered strings), a made-up seal and a
    made-up sealed table: flag, tokenizer, label-rule and weights refusals come before any forward pass; a
    matching table runs to DONE."""
    import json
    import torch
    torch.manual_seed(0)
    made = {s: [f"w{s.lower()}{i:03d}" for i in range(2 * C.NB)] for s in C.SETS}
    tsha, snap = "ab" * 32, "made-up-snapshot"
    tiny = _tiny_model("gpt2")[0]
    wsha = C.weights_sha256(tiny)
    tok0 = _CharTok()
    rules = {f: _fake_label_rule(tok0, f) for f in ("T1", "T2", "R1", "R2")}

    def table(**over):
        t = C.made_up_sealed_table()
        r = t["models"]["gpt2"]
        r.update({"tokenizer_sha256": tsha, "snapshot": snap, "label_rules": C._jsonable(rules),
                  "weights_sha256": {"float16": r["weights_sha256"]["float16"], "float32": wsha},
                  "text_batch": 4, "uncached": False})
        r.update(over)
        t["_sha256"] = "made-up"
        return t

    def ltok_ok(repo):
        return _CharTok(), {"repo": repo, "adds_bos": True, "tokenizer_class": "made-up",
                            "tokenizer_sha256": tsha, "revision": snap}

    def ltok_bad(repo):
        return _CharTok(), {"repo": repo, "adds_bos": True, "tokenizer_class": "made-up",
                            "tokenizer_sha256": "cd" * 32, "revision": snap}

    cfg_sha = table()["models"]["gpt2"]["config_sha256"]
    lm_over = {}

    def lmdl(repo, device, dtype, sealed_row=None):
        if sealed_row is None:
            raise C.TviError("a sealed run must hand its sealed row to the loader (rulings S1, S2)")
        if lm_over.get("raise"):
            raise lm_over["raise"]("made-up out of memory while loading (check)")
        m, f = _tiny_model("gpt2")
        f.update({"loader": "lean", "loader_reason": None, "config_sha256": cfg_sha})
        f.update(lm_over.get("facts", {}))
        return m, f

    def load_table(path=None, expect_sha256=None):
        if expect_sha256 != "made-up":
            raise C.TviError(f"a sealed run must compare the table with the plan line (ruling S6): {expect_sha256}")
        return cur["t"]

    saved = (C.assert_sealed, C.load_sealed_table, C.word_sets)
    cur = {"t": table()}
    C.assert_sealed = lambda path: {"path": "made-up", "sha256": "0" * 64, "seed": 4242, "line_id": "made-up",
                                    "commit": None, "sealed_table_sha256": "made-up"}
    C.load_sealed_table = load_table
    C.word_sets = lambda: {k: list(v) for k, v in made.items()}
    try:
        with tempfile.TemporaryDirectory() as td:
            n = [0]

            def go(extra, lt=ltok_ok, t=None, same=False):
                cur["t"] = t or table()
                n[0] += 0 if same else 1
                out = str(Path(td) / f"o{n[0]}")
                a = build_parser().parse_args(["--prereg", "made-up-plan", "--key", "gpt2", "--out", out,
                                               "--device", "cpu"] + extra)
                run(a, load_tok=lt, load_mdl=lmdl, prompts=fp)
                return C.stage_dir(out, "text", "gpt2")
            _expect_fail(lambda: go(["--batch", "99"]), "--batch 99 differs")
            _expect_fail(lambda: go(["--dtype", "float16"]), "--dtype 'float16' differs")
            _expect_fail(lambda: go(["--uncached"]), "--uncached differs")
            _expect_fail(lambda: go([], lt=ltok_bad), "tokenizer files sha256 differs")
            bad_rules = C._jsonable(rules)
            bad_rules["R2"]["label_ids"] = list(reversed(bad_rules["R2"]["label_ids"]))
            _expect_fail(lambda: go([], t=table(label_rules=bad_rules)), "label rule of R2 differs")
            def no_files(what):
                od_ = Path(td) / f"o{n[0]}" / "text" / "gpt2"
                left = sorted(p_.name for p_ in od_.iterdir()) if od_.is_dir() else []
                if left:
                    raise C.TviError(f"{what} left files {left} (ruling S5: no file before the checks)")
            _expect_fail(lambda: go([], t=table(weights_sha256={"float16": "0" * 64, "float32": "1" * 64})),
                         "weights_sha256 (float32)")
            no_files("a weights mismatch")
            # ruling S5: a corrected rerun into the same OUT is not refused as an overwrite
            od = go(["--batch", "4", "--dtype", "float32"], same=True)
            C.check_done(od)
            # ruling S1: a loader unlike the table's, and an out-of-memory error while loading
            lm_over["facts"] = {"loader": "standard", "loader_reason": "sealed table"}
            _expect_fail(lambda: go([]), "loaded with the standard loader")
            no_files("a loader mismatch")
            lm_over.clear()
            lm_over["raise"] = MemoryError
            try:
                go([])
                raise C.TviError("an out-of-memory error while loading did not propagate")
            except MemoryError:
                pass
            no_files("an out-of-memory error while loading (no DROPPED.json either)")
            lm_over.clear()
            # ruling S2: config.json sha256 unlike the table's
            lm_over["facts"] = {"config_sha256": "9" * 64}
            _expect_fail(lambda: go([]), "config.json sha256 differs")
            no_files("a config mismatch")
            lm_over.clear()
            od = go(["--batch", "4", "--dtype", "float32"])
            C.check_done(od)
            meta = json.loads((od / "meta.json").read_text(encoding="ascii"))
            if meta["weights_sha256"] != wsha or meta["seed"] != 4242 or meta["batch"] != 4 or \
                    meta["dtype"] != "float32" or meta["mode"] != "sealed" or meta["sealed_table_sha256"] != "made-up":
                raise C.TviError("sealed meta lacks the sealed values")
            with np.load(od / "logits_N.npz") as z:
                if not np.isfinite(z["logZ"]).all():
                    raise C.TviError("sealed made-up run gave non-finite logits")
    finally:
        C.assert_sealed, C.load_sealed_table, C.word_sets = saved
    print("sealed mode ok (made-up words, seal and table): --batch, --dtype, --uncached, tokenizer, label rule "
          "and weights refused before any forward pass; S1: a loader unlike the table's refused and an "
          "out-of-memory error while loading propagates (no drop); S2: a config unlike the table's refused; S5: "
          "none of these leaves a file and a corrected rerun into the same OUT runs; S6: the table is read with "
          "the plan's sha256; a matching table runs to DONE with the sealed values")


# ------------------------------------------------------------------------------------------ command line

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="tvi_elicit: text arm, one model per call")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="made-up smoke words, a tiny budget, any cached repo")
    mode.add_argument("--pilot", action="store_true", help="made-up smoke words on a table model")
    mode.add_argument("--prereg", default=None, metavar="PATH", help="sealed run (needs the seal)")
    mode.add_argument("--selftest", action="store_true", help="CPU, made-up data only")
    who = ap.add_mutually_exclusive_group()
    who.add_argument("--key", default=None)
    who.add_argument("--repo", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default=None, choices=("float16", "float32"),
                    help="default: the model table's text dtype (sealed: the sealed table's; must agree if given)")
    ap.add_argument("--batch", type=int, default=None,
                    help=f"default {UNSEALED_BATCH} in smoke and pilot; sealed: the sealed table's (must agree)")
    ap.add_argument("--budget", type=int, default=64, help="smoke: prompts of the S table")
    ap.add_argument("--pilot-budget", type=int, default=PILOT_BUDGET, help="pilot: prompts per form group")
    ap.add_argument("--batch-try", default="8,16,32,64", help="pilot: batch sizes to time")
    ap.add_argument("--uncached", action="store_true", help="no prefix cache (sealed: only where the table says so)")
    ap.add_argument("--inject-oom", type=int, default=0, help="smoke only: made-up out-of-memory errors")
    return ap


def main(argv=None, **inject) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.selftest:
            return selftest()
        if not a.out:
            raise C.TviError("--out is required")
        if a.inject_oom and not a.smoke and not inject:
            raise C.TviError("--inject-oom is for --smoke only")
        return run(a, **inject)
    except Refused as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    except C.TviError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
