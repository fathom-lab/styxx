"""Text against insides: seeded item lists and token-level prompt rendering (numpy and a tokenizer, no model).

Triplet, rating, calibration and D2 item lists drawn from the seal's seed; the per-model label boundary;
full ids, cached prefixes, suffix lengths, the D2 query position, word ids; list and token hashes; sidecar.
In sealed mode with --repo of a table model, the tokenizer files' sha256, the snapshot id and the label rules
are compared with tvi_sealed_table.json (ruling B5) before anything is rendered.
    python tvi_prompts.py --out OUT (--smoke | --pilot | --prereg PLAN) [--repo R]
    python tvi_prompts.py --selftest [--repos R ...]   (CPU; smoke words and index-only lists)
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tvi_common as C   # noqa: E402  sets offline mode before anything imports transformers

import argparse          # noqa: E402
import itertools         # noqa: E402
import json              # noqa: E402
import tempfile          # noqa: E402
import time              # noqa: E402

import numpy as np       # noqa: E402

# Budget arithmetic of the design, asserted on every build.
N_TRIPLETS = 5280          # 8 kinds x 12 queries x 55 option pairs
N_PAIRS = 4560             # all anchor pairs of 96
N_CAL = 528                # within-kind anchor pairs
BUDGET = {"J": 2 * N_TRIPLETS + 2 * N_PAIRS + 8 * N_CAL, "N": 2 * N_TRIPLETS + 2 * N_PAIRS + 8 * N_CAL,
          "R": 2 * N_PAIRS}
PER_QUERY = 55             # option pairs per query inside a kind of 12
ALPHA_PER_QUERY = 28       # perm < 28 -> alpha
CAL_PER_PAIR = 8           # C1, C2 x alpha, beta x two orders
D2_CANON = 660             # q in a kind of 12 x 55 (b, c) pairs
BASE_FORMS = ("T1", "T2", "R1", "R2")
SELFTEST_REPOS = ("gpt2", "HuggingFaceTB/SmolLM2-135M", "EleutherAI/pythia-14m",
                  "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "Qwen/Qwen2.5-0.5B-Instruct", "google/gemma-2-2b-it")
SIDECAR_NAME = "prompt_hashes.json"
_EFF = {"C1": "T1", "C2": "T2"}


# ------------------------------------------------------------------------------------------ item lists

def _set_info(set_name: str) -> tuple:
    """(set_index, n_anchor, has_kinds) for J, N, R, S."""
    if set_name in ("J", "N", "R"):
        return C.SET_INDEX[set_name], C.NB, C.has_kinds(set_name)
    if set_name == "S":
        return C.SMOKE_SET_INDEX, len(C.SMOKE_WORDS), True
    raise C.TviError(f"set {set_name!r}; allowed J, N, R, S")


def triplet_table(n_anchor: int) -> np.ndarray:
    """(T, 3) int16 [x, y, z], y < z: for kind, for x ascending, for (y, z) in combinations of the
    other kindmates."""
    out = []
    for blk in C.kind_blocks(n_anchor):
        for x in blk:
            mates = sorted(set(blk) - {x})
            out.extend((x, y, z) for y, z in itertools.combinations(mates, 2))
    return np.asarray(out, dtype=np.int16).reshape(-1, 3)


def build_items(set_name: str, seed: int) -> dict:
    """The prompt table of one set (contract section 4). Uses row indices only, never words."""
    si, n, kinds = _set_info(set_name)
    pairs = C.all_pairs(n)
    trip = triplet_table(n) if kinds else np.zeros((0, 3), np.int16)
    cal = C.within_kind_pairs(n) if kinds else np.zeros((0, 2), np.int16)
    T, P, Cp = len(trip), len(pairs), len(cal)
    nT, nR, nC = 2 * T, 2 * P, CAL_PER_PAIR * Cp
    N = nT + nR + nC
    form = np.empty(N, np.int8)
    block = np.empty(N, np.int8)
    x = np.empty(N, np.int16)
    a = np.empty(N, np.int16)
    b = np.empty(N, np.int16)
    unit = np.empty(N, np.int32)

    if T:
        o = C.rng(seed, si, C.STRATA["triplet_order"]).integers(0, 2, size=T)
        y, z = trip[:, 1], trip[:, 2]
        a1 = np.where(o == 0, y, z)
        b1 = np.where(o == 0, z, y)
        blk_t = np.full((T, 2), -1, np.int8)
        g1 = C.rng(seed, si, C.STRATA["exemplar_block"])
        for q in range(n):
            idx = np.flatnonzero(trip[:, 0] == q)
            if len(idx) != PER_QUERY or np.any(np.diff(idx) != 1):
                raise C.TviError(f"query {q}: {len(idx)} triplets or not contiguous")
            for w in (0, 1):
                perm = g1.permutation(PER_QUERY)
                blk_t[idx, w] = np.where(perm < ALPHA_PER_QUERY, 0, 1)
        t = np.arange(T)
        form[0:nT:2], form[1:nT:2] = C.FORM_CODE["T1"], C.FORM_CODE["T2"]
        block[0:nT:2], block[1:nT:2] = blk_t[:, 0], blk_t[:, 1]
        x[0:nT:2] = x[1:nT:2] = trip[:, 0]
        a[0:nT:2], b[0:nT:2] = a1, b1
        a[1:nT:2], b[1:nT:2] = b1, a1
        unit[0:nT:2] = unit[1:nT:2] = t

    o2 = C.rng(seed, si, C.STRATA["rating_order"]).integers(0, 2, size=P)
    i, j = pairs[:, 0], pairs[:, 1]
    ra = np.where(o2 == 0, i, j)
    rb = np.where(o2 == 0, j, i)
    s0 = nT
    form[s0:s0 + nR:2], form[s0 + 1:s0 + nR:2] = C.FORM_CODE["R1"], C.FORM_CODE["R2"]
    block[s0:s0 + nR] = -1
    x[s0:s0 + nR] = -1
    a[s0:s0 + nR:2], b[s0:s0 + nR:2] = ra, rb
    a[s0 + 1:s0 + nR:2], b[s0 + 1:s0 + nR:2] = rb, ra
    unit[s0:s0 + nR:2] = unit[s0 + 1:s0 + nR:2] = np.arange(P)

    s1 = nT + nR
    k = s1
    for c in range(Cp):
        cy, cz = int(cal[c, 0]), int(cal[c, 1])
        for fm in ("C1", "C2"):
            for bl in (0, 1):
                for oa, ob in ((cy, cz), (cz, cy)):
                    form[k], block[k], x[k], a[k], b[k], unit[k] = C.FORM_CODE[fm], bl, -1, oa, ob, c
                    k += 1
    if k != N:
        raise C.TviError(f"calibration fill ended at {k}, not {N}")
    if set_name in BUDGET:
        want_t = 0 if set_name == "R" else N_TRIPLETS
        want_c = 0 if set_name == "R" else N_CAL
        if (N, T, P, Cp) != (BUDGET[set_name], want_t, N_PAIRS, want_c):
            raise C.TviError(f"set {set_name}: sizes {(N, T, P, Cp)} differ from the design's budget")
    return {"form": form, "block": block, "x": x, "a": a, "b": b, "unit": unit,
            "triplets": trip, "pairs": pairs.astype(np.int16), "cal_pairs": cal.astype(np.int16)}


def items_sha256(items: dict) -> str:
    st = np.stack([np.asarray(items[k]).astype("<i4") for k in ("form", "block", "x", "a", "b", "unit")])
    return C.array_sha256(st.astype("<i4"))


def build_d2_items(set_name: str, seed: int, per_kind: int = C.D2_ITEMS_PER_KIND) -> np.ndarray:
    """(n_probe_kinds * per_kind, 3) int16 [q, b, c], b < c, kept in draw order. J, N: probe kinds 8-15
    (rows 96-191); S: its two kinds. R has no kinds and is refused."""
    si, n, kinds = _set_info(set_name)
    if not kinds:
        raise C.TviError(f"set {set_name} has no kinds: no D2 items")
    if not 1 <= int(per_kind) <= D2_CANON:
        raise C.TviError(f"per_kind {per_kind} outside 1..{D2_CANON}")
    blocks = [list(range(r, r + C.GROUP)) for r in range(C.NB, 2 * C.NB, C.GROUP)] if set_name != "S" \
        else C.kind_blocks(n)
    g = C.rng(seed, si, C.STRATA["d2_items"])
    out = []
    for blk in blocks:
        canon = [(q, bb, cc) for q in blk for bb, cc in itertools.combinations(sorted(set(blk) - {q}), 2)]
        if len(canon) != D2_CANON:
            raise C.TviError(f"canonical D2 list has {len(canon)} items, not {D2_CANON}")
        pick = g.choice(D2_CANON, int(per_kind), replace=False)
        out.extend(canon[int(p)] for p in pick)
    return np.asarray(out, dtype=np.int16).reshape(-1, 3)


# ------------------------------------------------------------------------------------------ tokens

def _enc(tok, text: str, specials: bool) -> list:
    return [int(t) for t in tok(text, add_special_tokens=specials).input_ids]


def _enc_many(tok, texts: list, chunk: int = 2048) -> list:
    out = []
    for s in range(0, len(texts), chunk):
        out.extend([int(t) for t in ids] for ids in tok(texts[s:s + chunk]).input_ids)
    return out


def label_rule(tok, form: str) -> dict:
    """Label boundary of one form (C1/C2 use T1/T2): joined if every 'head L' is head + [t_L], split if
    every one is head + [s, t_L] with one s; else TviError('no_label_boundary') with .detail."""
    f = _EFF.get(form, form)
    if f not in C.LABEL_HEAD:
        raise C.TviError(f"form {form!r}")
    labels = C.TRIPLET_LABELS if f in ("T1", "T2") else C.RATING_LABELS
    head = C.LABEL_HEAD[f]
    h = _enc(tok, head, False)
    es = [_enc(tok, head + " " + L, False) for L in labels]
    nh = len(h)
    if all(len(e) == nh + 1 and e[:nh] == h for e in es):
        mode, space, ids = "joined", None, [e[-1] for e in es]
    elif all(len(e) == nh + 2 and e[:nh] == h for e in es) and len({e[nh] for e in es}) == 1:
        mode, space, ids = "split", int(es[0][nh]), [e[-1] for e in es]
    else:
        err = C.TviError("no_label_boundary")
        err.detail = {"form": f, "head_ids": h, "label_ids": es}
        raise err
    if len(set(ids)) != len(ids):
        raise C.TviError(f"form {f}: label ids {ids} are not distinct")
    if space is not None and space in ids:
        raise C.TviError(f"form {f}: the split space id {space} is also a label id")
    return {"form": f, "mode": mode, "space_id": space, "label_ids": ids, "labels": list(labels)}


def _prefix_key(form_code: int, block_code: int) -> tuple:
    """(key 'form|block', effective form, block name for prefix_text)."""
    f = _EFF.get(C.FORMS[int(form_code)], C.FORMS[int(form_code)])
    if f in ("T1", "T2"):
        if int(block_code) not in (0, 1):
            raise C.TviError(f"triplet prompt with block {block_code}")
        bn = C.BLOCKS[int(block_code)]
        return f"{f}|{bn}", f, bn
    return f"{f}|-", f, "alpha"


def _check_words(items: dict, words) -> None:
    rows = np.concatenate([np.asarray(items[k]).ravel() for k in ("x", "a", "b")])
    top = int(rows.max()) if rows.size else -1
    if top >= len(words):
        raise C.TviError(f"items name row {top} but only {len(words)} words were given")
    if any((not isinstance(w, str)) or (not w) for w in words):
        raise C.TviError("words must be non-empty strings")


def full_text(items: dict, i: int, words) -> str:
    """prefix_text + suffix_text of prompt i (words bare, no quotes)."""
    fc, bc = int(items["form"][i]), int(items["block"][i])
    _, f, bn = _prefix_key(fc, bc)
    form = C.FORMS[fc]
    xi = int(items["x"][i])
    xw = words[xi] if xi >= 0 else ""
    return C.prefix_text(f, bn) + C.suffix_text(form, xw, words[int(items["a"][i])], words[int(items["b"][i])])


def render(tok, items: dict, words) -> dict:
    """Full ids per prompt (start token as the tokenizer adds it, split-mode space appended), the cached
    prefix ids per 'form|block', cached flags, prefix and suffix lengths, rules and the token hash.
    Uncached prompts get prefix_len 0 and suffix_len = full length."""
    _check_words(items, words)
    n = len(items["form"])
    keys, pkey = [], np.empty(n, np.int8)
    rules, prefix_ids, eff_of_key = {}, {}, {}
    texts = []
    for i in range(n):
        key, f, bn = _prefix_key(items["form"][i], items["block"][i])
        if key not in prefix_ids:
            prefix_ids[key] = _enc(tok, C.prefix_text(f, bn), True)
            eff_of_key[key] = f
            keys.append(key)
        if f not in rules:
            rules[f] = label_rule(tok, f)
        pkey[i] = keys.index(key)
        texts.append(full_text(items, i, words))
    ids = _enc_many(tok, texts)
    lens = np.empty(n, np.int64)
    prefix_len = np.zeros(n, np.int16)
    suffix_len = np.zeros(n, np.int16)
    cached = np.zeros(n, bool)
    full = []
    for i in range(n):
        key = keys[pkey[i]]
        r = rules[eff_of_key[key]]
        fi = ids[i] + ([r["space_id"]] if r["mode"] == "split" else [])
        pre = prefix_ids[key]
        ok = len(fi) > len(pre) and fi[:len(pre)] == pre
        if len(fi) > 32000:
            raise C.TviError(f"prompt {i} has {len(fi)} ids: beyond int16")
        cached[i] = ok
        prefix_len[i] = len(pre) if ok else 0
        suffix_len[i] = len(fi) - prefix_len[i]
        lens[i] = len(fi)
        full.append(fi)
    off = np.zeros(n + 1, np.int64)
    off[1:] = np.cumsum(lens)
    flat = np.fromiter(itertools.chain.from_iterable(full), dtype=np.int64, count=int(off[-1]))
    if flat.size and (flat.min() < 0 or flat.max() > np.iinfo(np.int32).max):
        raise C.TviError("token id outside int32")
    return {"ids_flat": flat.astype(np.int32), "ids_off": off, "prefix_len": prefix_len, "cached": cached,
            "suffix_len": suffix_len, "prefix_ids": prefix_ids, "rules": rules,
            "token_sha256": C.ids_sha256(full), "pkey": pkey, "prefix_keys": keys,
            "n_uncached": int((~cached).sum())}


def ids_of(rendered: dict, i: int) -> list:
    o = rendered["ids_off"]
    return [int(t) for t in rendered["ids_flat"][o[i]:o[i + 1]]]


def context_check(tok, items: dict, words, rendered: dict, per_form: int = 5) -> int:
    """In-context label check: tok(full_text + ' ' + L).input_ids == full_ids + [t_L] for every label, on
    per_form prompts of each form present (evenly spaced). Raises on any failure; returns the count."""
    checked = 0
    forms = np.asarray(items["form"])
    for fc in sorted(set(int(v) for v in forms)):
        idx = np.flatnonzero(forms == fc)
        pick = np.unique(np.linspace(0, len(idx) - 1, min(per_form, len(idx))).round().astype(int))
        rule = rendered["rules"][_EFF.get(C.FORMS[fc], C.FORMS[fc])]
        for p in pick:
            i = int(idx[p])
            txt = full_text(items, i, words)
            fi = ids_of(rendered, i)
            for L, t in zip(rule["labels"], rule["label_ids"]):
                got = _enc(tok, txt + " " + L, True)
                if got != fi + [t]:
                    raise C.TviError(f"in-context label check failed: form {C.FORMS[fc]} prompt {i} label {L} "
                                     f"(tail {got[-4:]} vs {(fi + [t])[-4:]})")
                checked += 1
    return checked


def word_tokens(tok, words) -> tuple:
    """(flat int32, off int64 (n+1,)): ids of w in 'a {w}' after the ids of 'a', specials off."""
    ha = _enc(tok, "a", False)
    seqs = []
    for w in words:
        e = _enc(tok, "a " + w, False)
        if e[:len(ha)] != ha or len(e) == len(ha):
            raise C.TviError(f"word ids: 'a {w}' does not start with the ids of 'a' or adds nothing")
        seqs.append(e[len(ha):])
    off = np.zeros(len(seqs) + 1, np.int64)
    off[1:] = np.cumsum([len(s) for s in seqs])
    flat = np.asarray([t for s in seqs for t in s], dtype=np.int32)
    return flat, off


def _d2_words(words, set_codes, i: int):
    if isinstance(words, dict):
        if set_codes is None:
            raise C.TviError("render_d2: words given per set code but set_codes is None")
        return words[int(set_codes[i])]
    if len(words) and isinstance(words[0], str):
        return words
    if set_codes is None:
        raise C.TviError("render_d2: nested word lists need set_codes")
    return words[int(set_codes[i])]


def render_d2(tok, d2_items: np.ndarray, words, set_codes=None) -> dict:
    """Two T1/alpha prompts per item (order 0: A=b, B=c; order 1: A=c, B=b), full ids, uncached. words is
    one list of the set's words, or a dict / sequence of lists indexed by set_codes[item]. q_pos is the
    absolute index of q's last sub-token (-1 if the prefix property fails); q_ok as contract section 4."""
    d2_items = np.asarray(d2_items)
    if d2_items.ndim != 2 or d2_items.shape[1] != 3:
        raise C.TviError(f"d2 items shape {d2_items.shape}, expected (n, 3)")
    rule = label_rule(tok, "T1")
    ptxt = C.prefix_text("T1", "alpha")
    pre = _enc(tok, ptxt, True)
    P = len(pre)
    add = [rule["space_id"]] if rule["mode"] == "split" else []
    full, item, order, q_pos, q_ok = [], [], [], [], []
    tmpl_cache: dict = {}
    for it in range(len(d2_items)):
        ws = _d2_words(words, set_codes, it)
        q, bb, cc = (int(v) for v in d2_items[it])
        wq = ws[q]
        ck = (id(ws), q)
        if ck not in tmpl_cache:
            f, o = word_tokens(tok, [wq])
            tmpl_cache[ck] = [int(t) for t in f]
        q_tmpl = tmpl_cache[ck]
        fq = _enc(tok, ptxt + " " + wq, True)
        q_ctx = fq[P:] if fq[:P] == pre and len(fq) > P else None
        for od, (A, B) in enumerate(((bb, cc), (cc, bb))):
            fi = _enc(tok, ptxt + C.suffix_text("T1", wq, ws[A], ws[B]), True) + add
            pref_ok = fi[:P] == pre
            ok = bool(pref_ok and q_ctx is not None and fi[P:P + len(q_ctx)] == q_ctx and q_ctx == q_tmpl)
            pos = P + len(q_ctx) - 1 if (pref_ok and q_ctx is not None) else -1
            full.append(fi)
            item.append(it)
            order.append(od)
            q_pos.append(pos)
            q_ok.append(ok)
    lens = [len(s) for s in full]
    off = np.zeros(len(full) + 1, np.int64)
    off[1:] = np.cumsum(lens)
    return {"ids_flat": np.asarray([t for s in full for t in s], dtype=np.int32), "ids_off": off,
            "item": np.asarray(item, np.int16), "order": np.asarray(order, np.int8),
            "q_pos": np.asarray(q_pos, np.int32), "q_ok": np.asarray(q_ok, bool), "rule": rule,
            "prefix_len": P, "token_sha256": C.ids_sha256(full)}


# ------------------------------------------------------------------------------------------ hashes, sidecar

def prompt_hashes(tok, seed: int, prereg_sha256, words_by_set: dict) -> tuple:
    """(sidecar dict, {set: {'items', 'rendered'}}). Sidecar keys as contract section 2: items_sha256,
    token_sha256, n_prompts, n_uncached (per set), label_rules (T1,T2,R1,R2), prefix_len ('form|block'),
    seed, prereg_sha256 (None in unsealed modes)."""
    rules = {f: label_rule(tok, f) for f in BASE_FORMS}
    built, out = {}, {"items_sha256": {}, "token_sha256": {}, "n_prompts": {}, "n_uncached": {}}
    plen: dict = {}
    for s, words in words_by_set.items():
        items = build_items(s, seed)
        rend = render(tok, items, words)
        for f, r in rend["rules"].items():
            if r != rules[f]:
                raise C.TviError(f"label rule of {f} differs between calls")
        for k, v in rend["prefix_ids"].items():
            if k in plen and plen[k] != len(v):
                raise C.TviError(f"prefix {k} length differs across sets")
            plen[k] = len(v)
        out["items_sha256"][s] = items_sha256(items)
        out["token_sha256"][s] = rend["token_sha256"]
        out["n_prompts"][s] = int(len(items["form"]))
        out["n_uncached"][s] = rend["n_uncached"]
        built[s] = {"items": items, "rendered": rend}
    out["label_rules"] = rules
    out["prefix_len"] = plen
    out["seed"] = int(seed)
    out["prereg_sha256"] = prereg_sha256
    return out, built


def write_sidecar(out_dir, hashes: dict) -> str:
    """Write out_dir/prompt_hashes.json (refuses overwrite); returns its sha256."""
    need = {"items_sha256", "token_sha256", "n_prompts", "n_uncached", "label_rules", "prefix_len", "seed",
            "prereg_sha256"}
    if set(hashes) != need:
        raise C.TviError(f"sidecar keys {sorted(hashes)} differ from {sorted(need)}")
    return C.write_json_atomic(Path(out_dir) / SIDECAR_NAME, hashes)


def assert_smoke_words(words) -> None:
    """Unsealed modes: stop if any word belongs to J, N or R (reads the word lists, never tokenizes them)."""
    hit = sorted(set(words) & C.all_test_words())
    if hit:
        raise C.TviError(f"unsealed mode was handed {len(hit)} test words")


# ------------------------------------------------------------------------------------------ CLI

def _ascii_tokens(tok, ids) -> str:
    return ascii(tok.convert_ids_to_tokens([int(t) for t in ids]))


def _items_arrays(items: dict, d2) -> dict:
    out = {k: np.asarray(v) for k, v in items.items()}
    if d2 is not None:
        out["d2"] = np.asarray(d2)
    return out


def run_cli(a) -> int:
    t0 = time.time()
    if a.prereg:
        info = C.assert_sealed(a.prereg)
        seed, mode, sets = info["seed"], "sealed", ("J", "N", "R")
        C.check_seed_accepted(seed)
    else:
        info, seed, mode, sets = None, C.SMOKE_SEED, ("pilot" if a.pilot else "smoke"), ("S",)
    pdir = C.stage_dir(a.out, "prompts")
    meta_sets = {}
    for s in sets:
        items = build_items(s, seed)
        d2 = build_d2_items(s, seed) if C.has_kinds(s) else None
        arrs = _items_arrays(items, d2)
        fp = pdir / f"items_{s}.npz"
        if fp.exists():
            with np.load(fp, allow_pickle=False) as z:
                if sorted(z.files) != sorted(arrs) or any(not np.array_equal(z[k], v) for k, v in arrs.items()):
                    raise C.TviError(f"refusing to overwrite existing outputs: {fp.name} differs from the rebuild")
            fsha = C.sha256_file(fp)
            print(f"[prompts] {fp.name} present and identical", flush=True)
        else:
            fsha = C.write_npz_atomic(fp, **arrs)
            print(f"[prompts] wrote {fp.name}: {len(items['form'])} prompts", flush=True)
        meta_sets[s] = {"items_sha256": items_sha256(items), "n_prompts": int(len(items["form"])),
                        "n_triplets": int(len(items["triplets"])), "n_pairs": int(len(items["pairs"])),
                        "n_cal_pairs": int(len(items["cal_pairs"])),
                        "d2_sha256": None if d2 is None else C.array_sha256(d2), "file_sha256": fsha}
    core = {"mode": mode, "seed": int(seed), "smoke_seed_label": None if info else C.SMOKE_SEED_LABEL,
            "prereg": info, "sets": meta_sets}
    mp = pdir / "items_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text(encoding="ascii"))
        if {k: old.get(k) for k in core} != json.loads(json.dumps(core)):
            raise C.TviError("refusing to overwrite existing outputs: items_meta.json differs from the rebuild")
    else:
        C.write_json_atomic(mp, dict(core, locked_sha256=C.locked_sha256(), seconds=round(time.time() - t0, 2)))
    if not a.repo:
        print(f"[prompts] done ({mode}) in {time.time() - t0:.1f}s", flush=True)
        return 0
    if info is None:
        words_by_set = {"S": list(C.SMOKE_WORDS)}
        assert_smoke_words(words_by_set["S"])
        key = C.smoke_key(a.repo)
    else:
        ws = C.word_sets()
        words_by_set = {s: ws[s] for s in sets}
        key = C.BY_REPO[a.repo].key if a.repo in C.BY_REPO else C.smoke_key(a.repo)
    kdir = pdir / key
    C.refuse_existing(kdir / SIDECAR_NAME, kdir / "meta.json", kdir / C.DONE_NAME)
    tok, tfacts = C.load_tokenizer(a.repo)
    if info is not None and a.repo in C.BY_REPO:
        row = C.sealed_row(C.load_sealed_table(expect_sha256=info["sealed_table_sha256"]), key)
        C.check_sealed_tokenizer(row, tfacts)
        if row.get("label_rules"):
            C.check_sealed_label_rules(row, {f: label_rule(tok, f) for f in BASE_FORMS if f in row["label_rules"]})
    hashes, built = prompt_hashes(tok, seed, info["sha256"] if info else None, words_by_set)
    n_ctx = sum(context_check(tok, b["items"], words_by_set[s], b["rendered"]) for s, b in built.items())
    extra = {}
    for s in sets:
        if C.has_kinds(s):
            rd = render_d2(tok, build_d2_items(s, seed), words_by_set[s])
            extra[s] = {"d2_token_sha256": rd["token_sha256"], "d2_q_ok": int(rd["q_ok"].sum()),
                        "d2_prompts": int(len(rd["q_ok"]))}
        wf, wo = word_tokens(tok, words_by_set[s])
        extra.setdefault(s, {})["word_tokens_sha256"] = C.array_sha256(wf) + ":" + C.array_sha256(wo)
    write_sidecar(kdir, hashes)
    C.write_json_atomic(kdir / "meta.json", {
        "mode": mode, "key": key, "repo": a.repo, "tokenizer_facts": tfacts, "env": C.env_facts("cpu"),
        "locked_sha256": C.locked_sha256(), "seed": int(seed) if info else None,
        "smoke_seed_label": None if info else C.SMOKE_SEED_LABEL, "prereg": info,
        "args": {"out": "<given>", "repo": a.repo, "mode": mode}, "in_context_checks": n_ctx,
        "per_set": extra, "seconds": round(time.time() - t0, 2)})
    C.write_done(kdir, [SIDECAR_NAME, "meta.json"], extra={"mode": mode})
    for s in sets:
        print(f"[prompts] {key} {s}: {hashes['n_prompts'][s]} prompts, uncached {hashes['n_uncached'][s]}, "
              f"tokens {hashes['token_sha256'][s][:12]}", flush=True)
    print(f"[prompts] done ({mode}, {key}) in {time.time() - t0:.1f}s", flush=True)
    return 0


# ------------------------------------------------------------------------------------------ selftest

def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise C.TviError(f"selftest: {msg}")


def _selftest_items() -> None:
    seed = C.SMOKE_SEED
    want = {"J": (N_TRIPLETS, N_PAIRS, N_CAL, BUDGET["J"]), "N": (N_TRIPLETS, N_PAIRS, N_CAL, BUDGET["N"]),
            "R": (0, N_PAIRS, 0, BUDGET["R"]), "S": (1320, 276, 132, 2640 + 552 + 1056)}
    shas = {}
    for s, (wt, wp, wc, wn) in want.items():
        it = build_items(s, seed)
        got = (len(it["triplets"]), len(it["pairs"]), len(it["cal_pairs"]), len(it["form"]))
        _need(got == (wt, wp, wc, wn), f"{s} sizes {got} != {(wt, wp, wc, wn)}")
        sh = items_sha256(it)
        _need(sh == items_sha256(build_items(s, seed)), f"{s} not deterministic")
        _need(sh != items_sha256(build_items(s, seed + 1)), f"{s} same list under another seed")
        shas[s] = sh
        f, bl, x, a, b, u = (it[k].astype(np.int64) for k in ("form", "block", "x", "a", "b", "unit"))
        tr, pr, cp = it["triplets"].astype(np.int64), it["pairs"].astype(np.int64), it["cal_pairs"].astype(np.int64)
        T, P = len(tr), len(pr)
        if T:
            _need(np.all(tr[:, 1] < tr[:, 2]), f"{s} triplet y >= z")
            _need(np.all(tr[:, 0] // 12 == tr[:, 1] // 12) and np.all(tr[:, 0] // 12 == tr[:, 2] // 12),
                  f"{s} triplet crosses kinds")
            _need(np.all((tr[:, 0] != tr[:, 1]) & (tr[:, 0] != tr[:, 2])), f"{s} query is an option")
            _need(len({tuple(r) for r in tr}) == T, f"{s} duplicate triplets")
            t1, t2 = slice(0, 2 * T, 2), slice(1, 2 * T, 2)
            _need(np.all(f[t1] == 0) and np.all(f[t2] == 1), f"{s} T1/T2 interleave")
            _need(np.array_equal(a[t1], b[t2]) and np.array_equal(b[t1], a[t2]), f"{s} T2 not reversed")
            _need(np.array_equal(u[t1], np.arange(T)) and np.array_equal(u[t2], np.arange(T)), f"{s} units")
            _need(np.array_equal(x[t1], tr[:, 0]), f"{s} x")
            _need(np.array_equal(np.minimum(a[t1], b[t1]), tr[:, 1]) and
                  np.array_equal(np.maximum(a[t1], b[t1]), tr[:, 2]), f"{s} options differ from the triplet")
            for w, sl in ((0, t1), (1, t2)):
                alpha = np.bincount(x[sl][bl[sl] == 0], minlength=int(tr[:, 0].max()) + 1)
                _need(np.all(alpha == ALPHA_PER_QUERY), f"{s} wording {w}: alpha count per query not 28")
            share_a = float(np.mean(a[t1] == tr[:, 1]))
        else:
            share_a = float("nan")
        rs = slice(2 * T, 2 * T + 2 * P)
        fr, ar, br, ur = f[rs], a[rs], b[rs], u[rs]
        _need(np.all(fr[0::2] == 2) and np.all(fr[1::2] == 3), f"{s} R1/R2 interleave")
        _need(np.array_equal(ar[0::2], br[1::2]) and np.array_equal(br[0::2], ar[1::2]), f"{s} R2 not reversed")
        _need(np.array_equal(np.minimum(ar[0::2], br[0::2]), pr[:, 0]) and
              np.array_equal(np.maximum(ar[0::2], br[0::2]), pr[:, 1]), f"{s} rating pair")
        _need(np.all(bl[rs] == -1) and np.all(x[rs] == -1) and np.array_equal(ur[0::2], np.arange(P)),
              f"{s} rating block/x/unit")
        cs = slice(2 * T + 2 * P, None)
        if len(cp):
            fc, bc, ac, bcc, uc = f[cs], bl[cs], a[cs], b[cs], u[cs]
            _need(np.array_equal(fc.reshape(-1, 8), np.tile([4, 4, 4, 4, 5, 5, 5, 5], (len(cp), 1))), f"{s} C forms")
            _need(np.array_equal(bc.reshape(-1, 8), np.tile([0, 0, 1, 1, 0, 0, 1, 1], (len(cp), 1))), f"{s} C blocks")
            _need(np.array_equal(ac.reshape(-1, 8)[:, 0], cp[:, 0]) and np.array_equal(bcc.reshape(-1, 8)[:, 1],
                  cp[:, 0]), f"{s} C orders")
            _need(np.all(x[cs] == -1) and np.array_equal(uc.reshape(-1, 8)[:, 0], np.arange(len(cp))), f"{s} C x/unit")
        print(f"items {s}: triplets {got[0]}, rating pairs {got[1]}, calibration pairs {got[2]}, prompts {got[3]}"
              f" (budget ok); T1 share a==y {share_a:.3f}; sha {sh[:12]}")
    _need(len(set(shas.values())) == 4, "two sets share a list")
    for s, nk in (("J", 8), ("N", 8), ("S", 2)):
        d = build_d2_items(s, C.SMOKE_SEED).astype(np.int64)
        _need(d.shape == (nk * 24, 3), f"D2 {s} shape {d.shape}")
        _need(np.all(d[:, 1] < d[:, 2]) and np.all(d[:, 0] != d[:, 1]) and np.all(d[:, 0] != d[:, 2]), f"D2 {s} order")
        _need(np.all(d[:, 0] // 12 == d[:, 1] // 12) and np.all(d[:, 0] // 12 == d[:, 2] // 12), f"D2 {s} kinds")
        if s != "S":
            _need(d.min() >= 96 and d.max() <= 191, f"D2 {s} not on probe rows")
        for k in range(nk):
            blk = d[k * 24:(k + 1) * 24]
            _need(len({tuple(r) for r in blk}) == 24 and len(set(blk[:, 0] // 12)) == 1, f"D2 {s} kind {k}")
        _need(np.array_equal(d, build_d2_items(s, C.SMOKE_SEED)), f"D2 {s} not deterministic")
        print(f"D2 items {s}: {d.shape[0]} items, rows {d.min()}..{d.max()}, sha {C.array_sha256(d.astype(np.int16))[:12]}")
    try:
        build_d2_items("R", C.SMOKE_SEED)
        raise C.TviError("selftest: D2 on R not refused")
    except C.TviError as e:
        if "not refused" in str(e):
            raise
    print("D2 on R refused: ok")


def _selftest_repo(repo: str, items: dict, words: list, d2: np.ndarray) -> None:
    t0 = time.time()
    tok, facts = C.load_tokenizer(repo)
    rules = {f: label_rule(tok, f) for f in BASE_FORMS}
    for f, r in rules.items():
        print(f"  {f}: {r['mode']:<6} space {r['space_id']} labels {r['label_ids']} "
              f"{_ascii_tokens(tok, r['label_ids'])}")
    rend = render(tok, items, words)
    n = len(items["form"])
    lens = np.diff(rend["ids_off"])
    _need(np.array_equal(lens, rend["prefix_len"].astype(np.int64) + rend["suffix_len"]), "prefix + suffix != length")
    _need(rend["token_sha256"] == render(tok, items, words)["token_sha256"], "token hash not deterministic")
    for key, pre in rend["prefix_ids"].items():
        sel = np.flatnonzero((rend["pkey"] == rend["prefix_keys"].index(key)) & rend["cached"])
        for i in sel[:50]:
            _need(ids_of(rend, int(i))[:len(pre)] == pre, f"cached prompt {i} does not start with prefix {key}")
    bos = facts["bos_id"]
    if facts["adds_bos"]:
        _need(all(ids_of(rend, i)[0] == bos for i in (0, n // 2, n - 1)), "start token missing")
    n_ctx = context_check(tok, items, words, rend)
    for fc_name in ("T1", "R1"):
        i = int(np.flatnonzero(items["form"] == C.FORM_CODE[fc_name])[0])
        fi = ids_of(rend, i)
        tail = fi[int(rend["prefix_len"][i]) - 3 if rend["cached"][i] else -16:]
        print(f"  {fc_name} prompt {i} tail (suffix_len {int(rend['suffix_len'][i])}): {_ascii_tokens(tok, tail)}")
    wf, wo = word_tokens(tok, words)
    _need(len(wo) == len(words) + 1 and wo[-1] == len(wf), "word token offsets")
    rd = render_d2(tok, d2, words)
    for k in np.flatnonzero(rd["q_ok"]):
        it = int(rd["item"][k])
        q = int(d2[it, 0])
        qid = int(wf[wo[q + 1] - 1])
        o = rd["ids_off"]
        _need(int(rd["ids_flat"][o[k] + rd["q_pos"][k]]) == qid, f"D2 prompt {k}: q_pos does not hold q's last id")
    print(f"  {repo}: snapshot {facts['revision'][:12]}, tokenizer files {facts['tokenizer_files']} sha256 "
          f"{facts['tokenizer_sha256'][:16]}")
    print(f"  {repo}: adds_bos {facts['adds_bos']}, prompts {n}, uncached {rend['n_uncached']}, "
          f"prefix lens {sorted(set(len(v) for v in rend['prefix_ids'].values()))}, in-context checks {n_ctx}, "
          f"D2 q_ok {int(rd['q_ok'].sum())}/{len(rd['q_ok'])}, tokens {rend['token_sha256'][:12]} "
          f"({time.time() - t0:.1f}s)")


def selftest(repos) -> int:
    t0 = time.time()
    print("tvi_prompts selftest (CPU; index-only lists for J, N, R; smoke words for tokenizers; no model)")
    _selftest_items()
    words = list(C.SMOKE_WORDS)
    assert_smoke_words(words)
    print(f"smoke words disjoint from the 576 test words: ok ({len(words)})")
    items = build_items("S", C.SMOKE_SEED)
    d2 = build_d2_items("S", C.SMOKE_SEED, per_kind=4)
    for r in repos:
        print(f"tokenizer {r}")
        _selftest_repo(r, items, words, d2)
    if repos:
        tok, _ = C.load_tokenizer(repos[0])
        hashes, built = prompt_hashes(tok, C.SMOKE_SEED, None, {"S": words})
        with tempfile.TemporaryDirectory() as td:
            sha = write_sidecar(td, hashes)
            back = json.loads((Path(td) / SIDECAR_NAME).read_text(encoding="ascii"))
            _need(back["token_sha256"]["S"] == built["S"]["rendered"]["token_sha256"], "sidecar read-back")
            try:
                write_sidecar(td, hashes)
                raise C.TviError("selftest: sidecar overwrite not refused")
            except C.TviError as e:
                if "not refused" in str(e):
                    raise
        print(f"sidecar ok ({repos[0]}): keys {sorted(hashes)}, sha {sha[:12]}, overwrite refused")

        class _NoBoundary:
            def __call__(self, text, add_special_tokens=True):
                class _R:
                    pass
                r = _R()
                r.input_ids = [ord(c) for c in text]
                if text.endswith(" 7"):
                    r.input_ids = r.input_ids[:-2] + [9, 8, 55]
                return r
        try:
            label_rule(_NoBoundary(), "R1")
            raise C.TviError("selftest: missing label boundary not refused")
        except C.TviError as e:
            _need(str(e) == "no_label_boundary", f"unexpected refusal {e}")
        print("no_label_boundary refusal: ok")
    print(f"selftest PASS ({time.time() - t0:.1f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tvi_prompts: item lists and token-level rendering")
    ap.add_argument("--out")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--prereg")
    g.add_argument("--selftest", action="store_true")
    ap.add_argument("--repo", default=None, help="tokenizer only; any cached repository")
    ap.add_argument("--repos", nargs="*", default=None, help="selftest tokenizers (default: six repositories)")
    ap.add_argument("--device", default="cuda", help="accepted for a uniform command line; unused")
    ap.add_argument("--dtype", default="float16", choices=("float16", "float32"), help="unused")
    a = ap.parse_args()
    try:
        if a.selftest:
            return selftest(SELFTEST_REPOS if a.repos is None else tuple(a.repos))
        if not (a.smoke or a.pilot or a.prereg):
            ap.error("give exactly one of --smoke, --pilot, --prereg (or --selftest)")
        if not a.out:
            ap.error("--out is required")
        return run_cli(a)
    except C.TviError as e:
        msg = str(e)
        print(f"FAIL: {msg}", file=sys.stderr)
        return 2 if msg.startswith("refusing to overwrite") else 1


if __name__ == "__main__":
    sys.exit(main())
