"""Text against insides, Part D (D2): w-steering of the query word for one model per call.

Per layer the model's own unit-mean states pick w_pos, w_0, w_neg among the query's non-option kindmates; a
block hook moves only the query word's last sub-token by s*a*D_l along unit(u_w - u_q), adds a direction
carried from another family through the told-nothing dictionary (ridge map) and its within-kind mispaired
control, runs 90 passes per T1 prompt and saves the A/B label logits. --selftest: CPU, made-up data only.
Steering runs in float16 (ruling B3). In sealed mode dtype, batch and the cut list come from
tvi_sealed_table.json (a differing command-line value is an error); the layers outputs of the model and of its
transport source must be sealed outputs of the same plan (revSeal-6); the tokenizer files' sha256, the snapshot
id, the T1 label rule and ids and weights_sha256 are compared with the table before any forward pass (B5), and
so are the loader the table names and config.json's sha256 (rulings S1, S2); the model is loaded and checked
before any output file is written. The table is read once and compared with the plan's line (S6).
The fresh transport search draws from its own stream [seed, 6, set, 300 + source index, target index] (B9).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tvi_common as C  # noqa: E402  must come before any torch or transformers import

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

W_NAMES = ("pos", "0", "neg")          # column order of w|j and g|j
N_PASSES = 90
SLOT_066 = C.D2_FRACS.index(C.D2_TRANSPORT_FRAC)   # 2
CUT_CHOICES = ("d2:random", "d2:layer_0.85")
OUT_FILES = ("prompt_hashes.json", "d2_items.npz", "choices.npz", "logits.npz", "passes.json", "meta.json")


class Refused(C.TviError):
    """An output already exists (exit 2)."""


# ------------------------------------------------------------------------------------------ numpy helpers

def _kindmates(row: int, n_rows: int) -> list:
    k = C.kind_of(row)
    lo = k * C.GROUP
    if lo + C.GROUP > n_rows:
        raise C.TviError(f"row {row} has no full kind block inside {n_rows} rows")
    return list(range(lo, lo + C.GROUP))


def pick_w(unit: np.ndarray, q: int, b: int, c: int) -> tuple:
    """(w_pos, w_0, w_neg, g3 float64 (3,), ok). Candidates: q's kindmates minus {q, b, c} (9), ascending.
    g(w) = ||u_w - u_c|| - ||u_w - u_b||; w_pos argmax g, w_neg argmin g, w_0 argmin |g| over the 7
    candidates other than w_pos and w_neg (ruling B9; ties: lowest row). ok iff g(w_pos) > 0 > g(w_neg)."""
    unit = np.asarray(unit, dtype=np.float64)
    q, b, c = int(q), int(b), int(c)
    mates = _kindmates(q, unit.shape[0])
    if b not in mates or c not in mates or len({q, b, c}) != 3:
        raise C.TviError(f"item ({q},{b},{c}) is not a within-kind triplet of three rows")
    cand = np.asarray([w for w in mates if w not in (q, b, c)], dtype=np.int64)
    if cand.size != C.GROUP - 3:
        raise C.TviError(f"item ({q},{b},{c}) has {cand.size} candidates, not 9")
    U = unit[cand]
    g = np.linalg.norm(U - unit[c], axis=1) - np.linalg.norm(U - unit[b], axis=1)
    if not np.all(np.isfinite(g)):
        raise C.TviError(f"non-finite g at item ({q},{b},{c})")
    ip, ineg = int(np.argmax(g)), int(np.argmin(g))
    rest = np.asarray([r for r in range(cand.size) if r not in (ip, ineg)], dtype=np.int64)
    i0 = int(rest[int(np.argmin(np.abs(g[rest])))])
    g3 = np.asarray([g[ip], g[i0], g[ineg]], dtype=np.float64)
    ok = bool(g3[0] > 0.0 > g3[2])
    return int(cand[ip]), int(cand[i0]), int(cand[ineg]), g3, ok


def _unit(v: np.ndarray, what: str) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise C.TviError(f"{what}: zero or non-finite norm")
    return v / n


def direction(unit: np.ndarray, q: int, w: int) -> np.ndarray:
    """unit(u_w - u_q), float64 (d,)."""
    unit = np.asarray(unit, dtype=np.float64)
    return _unit(unit[int(w)] - unit[int(q)], f"direction q={q} w={w}")


def _probe_pair_dists(raw: np.ndarray, probe_start: int) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    n_probe = raw.shape[0] - probe_start
    if n_probe <= 0 or n_probe % C.GROUP:
        raise C.TviError(f"raw states have {raw.shape[0]} rows; probes from {probe_start} are not kind blocks")
    pr = C.within_kind_pairs(n_probe).astype(np.int64) + probe_start
    return np.linalg.norm(raw[pr[:, 0]] - raw[pr[:, 1]], axis=1)


def step_size(raw_J: np.ndarray, raw_N: np.ndarray | None, probe_start: int = C.NB) -> float:
    """Median Euclidean distance over the within-kind probe pairs of J and N together (1,056 for 192-row
    sets). Smoke: step_size(raw_S, None, probe_start=0) uses the 132 within-kind pairs of S."""
    parts = [_probe_pair_dists(raw_J, probe_start)]
    if raw_N is not None:
        parts.append(_probe_pair_dists(raw_N, probe_start))
    d = np.concatenate(parts)
    if probe_start == C.NB and raw_N is not None and d.size != 1056:
        raise C.TviError(f"step size uses {d.size} pairs, not 1056")
    if not np.all(np.isfinite(d)):
        raise C.TviError("non-finite probe distance")
    return float(np.median(d))


def transport(Rs: np.ndarray, Rt: np.ndarray, pi: np.ndarray, us: np.ndarray, lam_frac: float = 0.1) -> np.ndarray:
    """unit(Rt[pi].T @ solve(Rs Rs^T + lam I, Rs @ us)), lam = lam_frac * mean(diag(Rs Rs^T)).
    pi[i] is the target anchor paired with source anchor i."""
    Rs = np.asarray(Rs, dtype=np.float64)
    Rt = np.asarray(Rt, dtype=np.float64)
    us = np.asarray(us, dtype=np.float64)
    pi = np.asarray(pi, dtype=np.int64)
    n = Rs.shape[0]
    if Rt.shape[0] != n or pi.shape != (n,) or us.shape != (Rs.shape[1],):
        raise C.TviError(f"transport shapes Rs {Rs.shape} Rt {Rt.shape} pi {pi.shape} us {us.shape}")
    if sorted(pi.tolist()) != list(range(n)):
        raise C.TviError("transport: pi is not a permutation")
    K = Rs @ Rs.T
    lam = lam_frac * float(np.mean(np.diag(K)))
    alpha = np.linalg.solve(K + lam * np.eye(n), Rs @ us)
    return _unit(Rt[pi].T @ alpha, "transported direction")


def within_kind_perm(g: np.random.Generator, n: int) -> np.ndarray:
    """One uniform within-kind permutation of n rows: a fresh g.permutation(12) per block, blocks in order."""
    return np.concatenate([np.asarray(blk, dtype=np.int64)[g.permutation(C.GROUP)] for blk in C.kind_blocks(n)])


def pass_table(layers: tuple, cut: tuple = ()) -> list:
    """The 90 pass descriptors in column order (contract section 4)."""
    if len(layers) != len(C.D2_FRACS):
        raise C.TviError(f"{len(layers)} D2 layers, expected {len(C.D2_FRACS)}")
    bad = [x for x in cut if x not in CUT_CHOICES]
    if bad:
        raise C.TviError(f"unknown cut {bad}; allowed {CUT_CHOICES}")
    cut_random, cut_085 = "d2:random" in cut, "d2:layer_0.85" in cut
    P = []

    def add(kind, j, w, a, s):
        frac = None if j is None else C.D2_FRACS[j]
        is_cut = (kind == "random" and cut_random) or (frac == 0.85 and kind in ("own", "random") and cut_085)
        P.append({"col": len(P), "kind": kind, "slot": j, "frac": frac,
                  "layer": None if j is None else int(layers[j]), "w": w, "a": a, "s": s, "cut": bool(is_cut)})

    add("unhooked", None, None, None, None)
    add("zero", SLOT_066, None, 0.0, None)
    for j in range(len(C.D2_FRACS)):
        for w in W_NAMES:
            for a in C.D2_STEPS:
                for s in (1, -1):
                    add("own", j, w, a, s)
    for j in range(len(C.D2_FRACS)):
        for s in (1, -1):
            add("random", j, None, C.D2_TRANSPORT_STEP, s)
    for kind in ("transport", "mispaired"):
        for w in ("pos", "neg"):
            for s in (1, -1):
                add(kind, SLOT_066, w, C.D2_TRANSPORT_STEP, s)
    if len(P) != N_PASSES:
        raise C.TviError(f"pass table has {len(P)} columns, not {N_PASSES}")
    return P


def build_deltas(passes: list, D: np.ndarray, U_own: np.ndarray, U_rand: np.ndarray,
                 U_tr: np.ndarray, U_mis: np.ndarray) -> dict:
    """col -> float32 (n_items, d) step per item, or None (unhooked, cut columns). The zero hook (a=0) gets
    an all-zero step, so GC0 runs the whole edit path (add, rescale, cast, write back), not a pass-through.
    D (4,) step sizes; U_own (4, n, 3, d); U_rand (4, n, d); U_tr, U_mis (n, 2, d) for (pos, neg)."""
    out = {}
    for p in passes:
        col, kind = p["col"], p["kind"]
        if p["cut"] or kind == "unhooked":
            out[col] = None
            continue
        if kind == "zero":
            out[col] = np.zeros(U_own.shape[1:2] + U_own.shape[3:], dtype=np.float32)
            continue
        j, scale = p["slot"], p["s"] * p["a"] * float(D[p["slot"]])
        if kind == "own":
            u = U_own[j, :, W_NAMES.index(p["w"])]
        elif kind == "random":
            u = U_rand[j]
        elif kind == "transport":
            u = U_tr[:, ("pos", "neg").index(p["w"])]
        elif kind == "mispaired":
            u = U_mis[:, ("pos", "neg").index(p["w"])]
        else:
            raise C.TviError(f"unknown pass kind {kind}")
        out[col] = (scale * u).astype(np.float32)
    return out


def margins(lab: np.ndarray, order: np.ndarray) -> np.ndarray:
    """b-label minus c-label: order 0 (A=b) lab_A - lab_B, order 1 (A=c) lab_B - lab_A."""
    m = lab[..., 0] - lab[..., 1]
    return np.where(np.asarray(order)[:, None] == 0, m, -m).astype(np.float32)


# ------------------------------------------------------------------------------------------ torch helpers

def make_hook(q_pos, delta):
    """Forward hook for C.block_for_hidden_index(model, l). Output tensor or tuple (element 0 edited, same
    structure returned). Row r, position q_pos[r]: h' = h + delta[r] in float32, rescaled to ||h||, cast
    back. delta None: pass-through, output returned untouched."""
    import torch

    def hook(module, inputs, output):
        if delta is None:
            return output
        is_tuple = isinstance(output, tuple)
        hs = output[0] if is_tuple else output
        if not torch.is_tensor(hs) or hs.dim() != 3:
            raise C.TviError(f"hooked block output is not a (B,T,d) tensor: {type(hs).__name__}")
        B, T, d = hs.shape
        if tuple(q_pos.shape) != (B,) or tuple(delta.shape) != (B, d):
            raise C.TviError(f"hook shapes: output {tuple(hs.shape)}, q_pos {tuple(q_pos.shape)}, "
                             f"delta {tuple(delta.shape)}")
        if int(q_pos.max()) >= T or int(q_pos.min()) < 0:
            raise C.TviError(f"q_pos outside the sequence of length {T}")
        rows = torch.arange(B, device=hs.device)
        qp = q_pos.to(hs.device)
        h = hs[rows, qp].float()
        new = h + delta.to(device=hs.device, dtype=torch.float32)
        nn_ = new.norm(dim=1, keepdim=True)
        if not bool(torch.all(nn_ > 0)):
            raise C.TviError("edited state has zero norm")
        new = new * (h.norm(dim=1, keepdim=True) / nn_)
        hs2 = hs.clone()
        hs2[rows, qp] = new.to(hs.dtype)
        return (hs2,) + tuple(output[1:]) if is_tuple else hs2

    return hook


def run_passes(model, nh, blocks_by_layer: dict, chunks: list, passes: list, deltas: dict,
               prompt_item: np.ndarray, q_pos: np.ndarray, label_ids: list, n_prompts: int,
               device: str, tag: str = "d2") -> tuple:
    """Run every uncut pass for every chunk. chunks: list of (prompt indices, LongTensor ids (B,T)).
    Returns lab float32 (n_prompts, 90, 2) (NaN where not run), GC0 max abs diff over full last logits
    between the zero hook and the unhooked pass, and the count of non-finite label logits."""
    import torch
    if len(label_ids) != 2:
        raise C.TviError(f"expected 2 label ids, got {label_ids}")
    lab = np.full((n_prompts, N_PASSES, 2), np.nan, dtype=np.float32)
    lid = torch.as_tensor(label_ids, dtype=torch.long, device=device)
    gc0, nonfinite = 0.0, 0
    prog = C.Progress(tag, len(chunks))
    for ci, (rows, ids) in enumerate(chunks):
        rows = np.asarray(rows, dtype=np.int64)
        ids = ids.to(device)
        qp = torch.as_tensor(q_pos[rows], dtype=torch.long, device=device)
        att = torch.ones_like(ids)
        full = {}
        for p in passes:
            if p["cut"]:
                continue
            col = p["col"]
            handle = None
            if p["kind"] != "unhooked":
                dl = deltas[col]
                dt = None if dl is None else torch.as_tensor(dl[prompt_item[rows]], dtype=torch.float32,
                                                             device=device)
                handle = blocks_by_layer[p["layer"]].register_forward_hook(make_hook(qp, dt))
            try:
                with torch.no_grad():
                    out = nh["base"](input_ids=ids, attention_mask=att, use_cache=False)
                    lg = C.last_logits(nh, out.last_hidden_state[:, -1])
            finally:
                if handle is not None:
                    handle.remove()
            if p["kind"] in ("unhooked", "zero"):
                full[p["kind"]] = lg
            v = lg[:, lid].cpu().numpy().astype(np.float32)
            nonfinite += int((~np.isfinite(v)).sum())
            lab[rows, col] = v
        if "unhooked" in full and "zero" in full:
            gc0 = max(gc0, float((full["zero"] - full["unhooked"]).abs().max()))
        prog.update(ci + 1)
    return lab, gc0, nonfinite


# ------------------------------------------------------------------------------------------ the run

def transport_seed(seed: int, si: int, src_index: int, tgt_index: int) -> list:
    """Seed list of the fresh transport search: its own offset 300 + source index (ruling B9), apart from the
    record search [seed,6,si,m,k], imputation 100+ and ceiling 200+ streams of tvi_score."""
    return [seed, C.STRATA["search"], si, 300 + int(src_index), int(tgt_index)]


def sealed_settings(a, key: str, expect_sha256: str | None = None) -> tuple:
    """(dtype, batch, cut tuple, sealed row) of a sealed run: every value from the sealed table's steer row;
    a command-line value (not None) that differs is an error (ruling B5, revSeal-4). expect_sha256 is the
    plan's line for the table (ruling S6)."""
    table = C.load_sealed_table(expect_sha256=expect_sha256)
    row = C.sealed_row(table, key)
    st = row.get("steer")
    if not isinstance(st, dict):
        raise C.TviError(f"{key} has no steer row in the sealed table")
    dtype = C.sealed_value("dtype", a.dtype, st["dtype"])
    batch = C.sealed_value("batch", a.batch, int(st["batch"]))
    given_cut = None if a.cut is None else [x for x in a.cut.split(",") if x]
    cut = C.sealed_value("cut", given_cut, list(st["cut"]))
    return dtype, batch, tuple(cut), dict(row, _table_sha256=table["_sha256"])


def check_layers_meta(lay_dir: Path, prereg: dict) -> dict:
    """revSeal-6: a layers folder read by a sealed steering run holds sealed outputs of this plan."""
    meta = json.loads((lay_dir / "meta.json").read_text(encoding="ascii"))
    if meta.get("mode") != "sealed":
        raise C.TviError(f"layers/{lay_dir.name} holds {meta.get('mode')} outputs, not sealed ones")
    if (meta.get("prereg") or {}).get("sha256") != prereg["sha256"]:
        raise C.TviError(f"layers/{lay_dir.name} names another plan sha256")
    return meta


def _npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _layers_of(lay_dir: Path, d2s: dict, sets: list) -> tuple:
    """D2 layers d2_layers(L), L from the layers stage meta.json (model_facts.n_layers); every
    <set>|unit|<l> and <set>|raw|<l> must be present."""
    meta = json.loads((lay_dir / "meta.json").read_text(encoding="ascii"))
    try:
        L = int(meta["model_facts"]["n_layers"])
    except (KeyError, TypeError, ValueError) as e:
        raise C.TviError(f"layers meta.json has no model_facts.n_layers ({type(e).__name__})")
    layers = C.d2_layers(L)
    miss = [f"{s}|{g}|{l}" for s in sets for g in ("unit", "raw") for l in layers if f"{s}|{g}|{l}" not in d2s]
    if miss:
        raise C.TviError(f"d2_states lacks {miss[:4]}")
    return layers


def _check_render(tok, r: dict, items: np.ndarray, words: list, rule: dict) -> None:
    """Re-tokenise every rendered prompt from the prompt texts and check ids, item, order and q position."""
    n = items.shape[0]
    if r["ids_off"].shape != (2 * n + 1,):
        raise C.TviError(f"render_d2 gave {r['ids_off'].shape[0] - 1} prompts for {n} items")
    want_item = np.repeat(np.arange(n), 2)
    want_order = np.tile([0, 1], n)
    if not (np.array_equal(r["item"], want_item) and np.array_equal(r["order"], want_order)):
        raise C.TviError("render_d2 prompt order is not (item, order 0, order 1)")
    split = rule["mode"] == "split"
    pre = C.prefix_text("T1", "alpha")
    a_ids = tok("a", add_special_tokens=False).input_ids
    for p in range(2 * n):
        q, b, c = (int(x) for x in items[p // 2])
        A, B = (b, c) if p % 2 == 0 else (c, b)
        text = pre + C.suffix_text("T1", words[q], words[A], words[B])
        want = list(tok(text).input_ids) + ([int(rule["space_id"])] if split else [])
        got = r["ids_flat"][r["ids_off"][p]:r["ids_off"][p + 1]].tolist()
        if got != want:
            raise C.TviError(f"prompt {p}: rendered ids differ from the re-tokenised prompt text")
        if bool(r["q_ok"][p]):
            qt = tok("a " + words[q], add_special_tokens=False).input_ids[len(a_ids):]
            qp = int(r["q_pos"][p])
            if got[qp - len(qt) + 1:qp + 1] != qt:
                raise C.TviError(f"prompt {p}: q_pos does not end the query word's ids")
        if p < 5:
            for L, tid in zip(C.TRIPLET_LABELS, rule["label_ids"]):
                if list(tok(text + " " + L).input_ids) != want + [int(tid)]:
                    raise C.TviError(f"prompt {p}: label {L} does not follow the prompt as one id in context")


def run(a) -> int:
    t0 = time.time()
    mode = "smoke" if a.smoke else ("pilot" if a.pilot else "sealed")
    prereg = None
    if mode == "sealed":
        prereg = C.assert_sealed(a.prereg)
        seed = prereg["seed"]
        C.check_seed_accepted(seed)
    else:
        seed = C.SMOKE_SEED
    if mode == "smoke":
        if not a.repo or a.key:
            raise C.TviError("--smoke needs --repo and no --key")
        repo, key = a.repo, C.smoke_key(a.repo)
        tgt = C.BY_REPO.get(repo)
    else:
        if not a.key or a.repo:
            raise C.TviError(f"--{mode} needs --key and no --repo")
        tgt = C.model(a.key)
        repo, key = tgt.repo, tgt.key
        if mode == "sealed" and not tgt.d2:
            raise C.TviError(f"{key} is not a D2 model; D2 keys are {list(C.D2_KEYS)}")
    m_index = tgt.index if tgt is not None else 0
    per_kind = a.items_per_kind if a.items_per_kind is not None else (
        C.D2_ITEMS_PER_KIND if mode == "sealed" else 4)
    if mode == "sealed" and per_kind != C.D2_ITEMS_PER_KIND:
        raise C.TviError(f"sealed mode uses {C.D2_ITEMS_PER_KIND} items per kind, not {per_kind}")
    srow = None
    if mode == "sealed":
        dtype, batch, cut, srow = sealed_settings(a, key, prereg["sealed_table_sha256"])
    else:
        dtype = a.dtype or C.STEER_DTYPE
        batch = 32 if a.batch is None else int(a.batch)
        cut = tuple(x for x in (a.cut.split(",") if a.cut else []) if x)
    if dtype not in ("float16", "float32"):
        raise C.TviError(f"dtype {dtype}: float16 or float32 only")
    if batch < 1:
        raise C.TviError(f"batch {batch}")

    out_dir = C.stage_dir(a.out, "d2", key)
    hit = [f for f in OUT_FILES + (C.DONE_NAME,) if (out_dir / f).exists()]
    if hit:
        raise Refused(f"refusing to overwrite existing outputs in d2/{key}: {hit}")

    # Sets and words. Unsealed modes use the smoke words only.
    if mode == "sealed":
        ws = C.word_sets()
        sets = [("J", C.SET_INDEX["J"], ws["J"]), ("N", C.SET_INDEX["N"], ws["N"])]
        src = C.model(tgt.transport_source)
        src_key = src.key
    else:
        sets = [("S", C.SMOKE_SET_INDEX, list(C.SMOKE_WORDS))]
        src, src_key = tgt, key
    lay_dir = C.stage_dir(a.out, "layers", key)
    C.check_done(lay_dir)
    if mode == "sealed":
        check_layers_meta(lay_dir, prereg)
    d2s = _npz(lay_dir / "d2_states.npz")
    if src_key != key:
        src_dir = C.stage_dir(a.out, "layers", src_key)
        C.check_done(src_dir)
        if mode == "sealed":
            check_layers_meta(src_dir, prereg)
        d2s_src = _npz(src_dir / "d2_states.npz")
    else:
        src_dir, d2s_src = lay_dir, d2s
    layers = _layers_of(lay_dir, d2s, [s for s, _, _ in sets])
    if tgt is not None and layers != C.d2_layers(tgt.n_layers):
        raise C.TviError(f"d2_states layers {layers} differ from d2_layers {C.d2_layers(tgt.n_layers)}")
    passes = pass_table(layers, cut)

    # Items (J then N, or S).
    import tvi_prompts as TP
    items_l, iset_l, n_anchor = [], [], None
    for s, si, words in sets:
        it = np.asarray(TP.build_d2_items(s, seed, per_kind), dtype=np.int16)
        if it.ndim != 2 or it.shape[1] != 3:
            raise C.TviError(f"build_d2_items({s}) gave shape {it.shape}")
        items_l.append(it)
        iset_l.append(np.full(it.shape[0], si, dtype=np.int8))
    items = np.concatenate(items_l)
    item_set = np.concatenate(iset_l)
    n_items = items.shape[0]
    if mode == "sealed" and n_items != 384:
        raise C.TviError(f"{n_items} D2 items, expected 384")

    # Choices per slot, step sizes, own and random directions.
    d = None
    U_own, U_rand, D = None, None, np.zeros(len(layers), dtype=np.float64)
    W = np.zeros((len(layers), n_items, 3), dtype=np.int16)
    G = np.zeros((len(layers), n_items, 3), dtype=np.float32)
    OK = np.zeros((len(layers), n_items), dtype=bool)
    for j, l in enumerate(layers):
        raws = [d2s[f"{s}|raw|{l}"] for s, _, _ in sets]
        D[j] = step_size(raws[0], raws[1], C.NB) if mode == "sealed" else step_size(raws[0], None, 0)
        if not D[j] > 0:
            raise C.TviError(f"step size at layer {l} is {D[j]}")
        for s, si, words in sets:
            unit = d2s[f"{s}|unit|{l}"].astype(np.float64)
            if unit.shape[0] != len(words):
                raise C.TviError(f"{s}|unit|{l} has {unit.shape[0]} rows, words {len(words)}")
            if d is None:
                d = unit.shape[1]
                U_own = np.zeros((len(layers), n_items, 3, d), dtype=np.float64)
                U_rand = np.zeros((len(layers), n_items, d), dtype=np.float64)
            for i in np.flatnonzero(item_set == si):
                q, b, c = (int(x) for x in items[i])
                wp, w0, wn, g3, ok = pick_w(unit, q, b, c)
                W[j, i], G[j, i], OK[j, i] = (wp, w0, wn), g3, ok
                for wi, w in enumerate((wp, w0, wn)):
                    U_own[j, i, wi] = direction(unit, q, w)
    for s, si, words in sets:
        g = C.rng(seed, si, C.STRATA["random_directions"], m_index)
        for i in np.flatnonzero(item_set == si):
            for j in range(len(layers)):
                U_rand[j, i] = _unit(g.standard_normal(d), "random direction")

    # Transport at the 0.66 slot.
    l66 = layers[SLOT_066]
    src_rl = src.read_layer if (src is not None and mode == "sealed") else l66
    pis, pis_mis, pi_source = {}, {}, {}
    U_tr = np.zeros((n_items, 2, d), dtype=np.float64)
    U_mis = np.zeros((n_items, 2, d), dtype=np.float64)
    for s, si, words in sets:
        n_anchor = C.NB if mode == "sealed" else len(words)
        if mode == "sealed":
            dfile = HERE / "dictionaries_forward.npz"
            dk = f"{s}|{src.stored_key}|{tgt.stored_key}"
            with np.load(dfile, allow_pickle=False) as z:
                pi = z[dk].astype(np.int64) if dk in z.files else None
            if pi is not None:
                pi_source[s] = "dictionaries_forward"
            else:
                import run_forward as rf
                DA = _npz(src_dir / "mats.npz")[f"{s}|all"][src.read_layer - 1].astype(np.float64)
                DB = _npz(lay_dir / "mats.npz")[f"{s}|all"][tgt.read_layer - 1].astype(np.float64)
                pi = np.asarray(rf._hidden(DA, DB, transport_seed(seed, si, src.index, tgt.index), True),
                                dtype=np.int64)
                pi_source[s] = "search"
        else:
            pi = np.arange(n_anchor, dtype=np.int64)
            pi_source[s] = "identity"
        if sorted(pi.tolist()) != list(range(n_anchor)):
            raise C.TviError(f"pi for {s} is not a permutation of {n_anchor} anchors")
        perm = within_kind_perm(C.rng(seed, si, C.STRATA["permutation"], 3, m_index), n_anchor)
        pi_mis = pi[perm]
        pis[s], pis_mis[s] = pi.astype(np.int16), pi_mis.astype(np.int16)
        Us = d2s_src[f"{s}|unit|{src_rl}"].astype(np.float64)
        Ut = d2s[f"{s}|unit|{l66}"].astype(np.float64)
        Rs, Rt = Us[:n_anchor], Ut[:n_anchor]
        for i in np.flatnonzero(item_set == si):
            q = int(items[i, 0])
            for k, wi in enumerate((0, 2)):
                us = direction(Us, q, int(W[SLOT_066, i, wi]))
                U_tr[i, k] = transport(Rs, Rt, pi, us)
                U_mis[i, k] = transport(Rs, Rt, pi_mis, us)
    deltas = build_deltas(passes, D, U_own, U_rand, U_tr, U_mis)

    # Tokenizer, rendering, checks, sidecar hashes (before any forward pass).
    tok, tok_facts = C.load_tokenizer(repo)
    if mode == "sealed":
        C.check_sealed_tokenizer(srow, tok_facts)
    rendered, p_off = [], 0
    for s, si, words in sets:
        sel = item_set == si
        r = TP.render_d2(tok, items[sel], words, np.full(int(sel.sum()), si, dtype=np.int8))
        _check_render(tok, r, items[sel].astype(np.int64), words, r["rule"])
        rendered.append((r, p_off))
        p_off += int(sel.sum())
    rule = rendered[0][0]["rule"]
    for r, _ in rendered[1:]:
        if r["rule"]["label_ids"] != rule["label_ids"] or r["rule"]["mode"] != rule["mode"]:
            raise C.TviError("label rule differs between sets")
    if mode == "sealed":
        C.check_sealed_label_rules(srow, {"T1": rule})
    seqs, prompt_item, prompt_order, q_pos, q_ok = [], [], [], [], []
    for r, off in rendered:
        for p in range(r["ids_off"].shape[0] - 1):
            seqs.append(r["ids_flat"][r["ids_off"][p]:r["ids_off"][p + 1]].astype(np.int64))
        prompt_item.append(r["item"].astype(np.int64) + off)
        prompt_order.append(r["order"].astype(np.int8))
        q_pos.append(r["q_pos"].astype(np.int32))
        q_ok.append(r["q_ok"].astype(bool))
    prompt_item = np.concatenate(prompt_item)
    prompt_order = np.concatenate(prompt_order)
    q_pos = np.concatenate(q_pos)
    q_ok = np.concatenate(q_ok)
    n_prompts = len(seqs)
    if n_prompts != 2 * n_items:
        raise C.TviError(f"{n_prompts} prompts for {n_items} items")
    # Model: loaded and checked against the sealed table before any output file is written (S1, S2, S5).
    import torch
    model, m_facts = C.load_model(repo, a.device, dtype, **({"sealed_row": srow} if mode == "sealed" else {}))
    wsha = C.weights_sha256(model)
    if mode == "sealed":
        C.check_sealed_model(srow, dtype, m_facts, wsha)
        print(f"[d2] {key}: tokenizer, T1 label rule, loader, config.json and weights_sha256 ({dtype}) equal the "
              f"sealed table", flush=True)
    L = int(m_facts["n_layers"])
    if layers != C.d2_layers(L):
        raise C.TviError(f"d2_states layers {layers} differ from d2_layers({L})")
    if int(m_facts["hidden"]) != d:
        raise C.TviError(f"state width {d} differs from the model's {m_facts['hidden']}")
    if mode == "sealed":
        if not (hasattr(model, "model") and C.block_list(model) == list(model.model.layers)):
            raise C.TviError(f"{key}: blocks are not model.model.layers")

    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {"d2_items_sha256": {s: C.array_sha256(it.astype("<i4")) for (s, _, _), it in zip(sets, items_l)},
              "token_sha256": C.ids_sha256(seqs), "n_prompts": n_prompts, "n_q_ok": int(q_ok.sum()),
              "label_rule": rule, "seed": seed if mode == "sealed" else None,
              "smoke_seed_label": None if mode == "sealed" else C.SMOKE_SEED_LABEL,
              "prereg_sha256": prereg["sha256"] if prereg else None}
    C.write_json_atomic(out_dir / "prompt_hashes.json", hashes)
    C.write_npz_atomic(out_dir / "d2_items.npz", items=items, item_set=item_set,
                       prompt_item=prompt_item.astype(np.int16), prompt_order=prompt_order, q_pos=q_pos, q_ok=q_ok)
    ch = {}
    for j in range(len(layers)):
        ch[f"w|{j}"], ch[f"g|{j}"], ch[f"ok|{j}"] = W[j], G[j], OK[j]
        ch[f"D|{j}"] = np.asarray(D[j], dtype=np.float32)
    for s in pis:
        ch[f"pi|{s}"], ch[f"pi_mis|{s}"] = pis[s], pis_mis[s]
    C.write_npz_atomic(out_dir / "choices.npz", **ch)
    C.write_json_atomic(out_dir / "passes.json", {"passes": passes, "cut": list(cut), "layers": list(layers)})
    print(f"[d2] {key}: {n_items} items, {n_prompts} prompts ({int(q_ok.sum())} with q found), "
          f"layers {layers}, D {np.round(D, 4).tolist()}, ok at 0.66 {int(OK[SLOT_066].sum())}", flush=True)

    # Passes.
    nh = C.final_norm_and_head(model)
    blocks_by_layer = {int(l): C.block_for_hidden_index(model, int(l)) for l in layers}
    lens = np.asarray([len(x) for x in seqs])
    run_rows = np.flatnonzero(q_ok)
    chunks = []
    for ln in sorted(set(lens[run_rows].tolist())):
        rows = run_rows[lens[run_rows] == ln]
        for k in range(0, rows.size, batch):
            rr = rows[k:k + batch]
            chunks.append((rr, torch.as_tensor(np.stack([seqs[r] for r in rr]), dtype=torch.long)))
    print(f"[d2] {len(chunks)} chunks, {sum(1 for p in passes if not p['cut'])} passes each", flush=True)
    lab, gc0, nonfinite = run_passes(model, nh, blocks_by_layer, chunks, passes, deltas, prompt_item, q_pos,
                                     list(rule["label_ids"]), n_prompts, a.device)
    marg = margins(lab, prompt_order)
    C.write_npz_atomic(out_dir / "logits.npz", lab=lab, margin=marg)
    meta = {"mode": mode, "key": key, "repo": repo, "model_facts": m_facts, "tokenizer_facts": tok_facts,
            "env": C.env_facts(a.device), "locked_sha256": C.locked_sha256(),
            "seed": seed if mode == "sealed" else None,
            "smoke_seed_label": None if mode == "sealed" else C.SMOKE_SEED_LABEL,
            "prereg": prereg, "args": {k: v for k, v in vars(a).items() if k not in ("out", "prereg")},
            "seconds": round(time.time() - t0, 1), "source_key": src_key, "source_read_layer": src_rl,
            "pi_source": pi_source, "layers": list(layers), "step_sizes": D.tolist(), "cut": list(cut),
            "dtype": dtype, "batch": batch, "loader": m_facts.get("loader"),
            "loader_reason": m_facts.get("loader_reason"), "config_sha256": m_facts.get("config_sha256"),
            "weights_sha256": wsha,
            "sealed_table_sha256": srow["_table_sha256"] if srow else None,
            "transport_seed_offset": 300 if mode == "sealed" else None,
            "items_per_kind": per_kind, "n_q_ok": int(q_ok.sum()),
            "ok_per_slot": [int(x) for x in OK.sum(1)], "gc0_max_abs_diff": gc0,
            "nonfinite_label_logits": nonfinite, "model_index_for_seeds": m_index,
            "dictionaries_sha256": (C.sha256_file(HERE / "dictionaries_forward.npz") if mode == "sealed" else None)}
    C.write_json_atomic(out_dir / "meta.json", meta)
    C.write_done(out_dir, list(OUT_FILES), extra={"mode": mode})
    print(f"[d2] done {key}: GC0 max diff {gc0:.3g}, non-finite {nonfinite}, {meta['seconds']} s", flush=True)
    return 0


# ------------------------------------------------------------------------------------------ selftest

def _planted_unit(g, n_rows, d):
    U = g.standard_normal((n_rows, d))
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def _selftest_sealed_helpers() -> None:
    """sealed_settings, check_layers_meta and transport_seed on a made-up sealed table and made-up metas."""
    import tempfile
    import types
    saved = C.load_sealed_table
    t = C.made_up_sealed_table()
    t["models"]["Llama-3.2-1B"]["steer"] = {"batch": 12, "cut": ["d2:random"], "dtype": "float16"}
    t["_sha256"] = "made-up"
    seen = []

    def load_table(path=None, expect_sha256=None):
        seen.append(expect_sha256)
        return t
    C.load_sealed_table = load_table
    try:
        def ns(**kw):
            return types.SimpleNamespace(**dict({"dtype": None, "batch": None, "cut": None}, **kw))
        dt, bt, cut, row = sealed_settings(ns(), "Llama-3.2-1B", "made-up")
        if (dt, bt, cut, row["_table_sha256"]) != ("float16", 12, ("d2:random",), "made-up") or seen != ["made-up"]:
            raise C.TviError("sealed_settings did not take the table's values")
        if sealed_settings(ns(dtype="float16", batch=12, cut="d2:random"), "Llama-3.2-1B")[1] != 12:
            raise C.TviError("sealed_settings refused agreeing flags")
        for kw, text in (({"batch": 32}, "--batch 32 differs"), ({"dtype": "float32"}, "--dtype 'float32' differs"),
                         ({"cut": ""}, "--cut [] differs"), ({"cut": "d2:layer_0.85"}, "--cut ['d2:layer_0.85']")):
            try:
                sealed_settings(ns(**kw), "Llama-3.2-1B")
                raise C.TviError(f"sealed_settings accepted {kw}")
            except C.TviError as e:
                if text not in str(e):
                    raise
        try:
            sealed_settings(ns(), "gpt2")
            raise C.TviError("a model without a steer row was accepted")
        except C.TviError as e:
            if "no steer row" not in str(e):
                raise
    finally:
        C.load_sealed_table = saved
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "Llama-3.2-1B"
        d.mkdir()
        pr = {"sha256": "a" * 64}
        for meta, text in (({"mode": "pilot", "prereg": None}, "pilot outputs"),
                           ({"mode": "sealed", "prereg": {"sha256": "b" * 64}}, "another plan"),
                           ({"mode": "sealed", "prereg": pr}, None)):
            (d / "meta.json").write_text(json.dumps(meta), encoding="ascii")
            try:
                check_layers_meta(d, pr)
                if text is not None:
                    raise C.TviError(f"check_layers_meta accepted {meta}")
            except C.TviError as e:
                if text is None or text not in str(e):
                    raise
    if transport_seed(7, 1, 2, 6) != [7, C.STRATA["search"], 1, 302, 6]:
        raise C.TviError("transport seed")
    print("sealed helpers ok: dtype, batch and cut from the table (differing flags refused); a pilot or "
          "other-plan layers folder refused; transport seed offset 300 + source index")


def _selftest_numpy() -> None:
    g = np.random.default_rng(12345)
    d = 16
    # pick_w: q=100, b=101, c=102 in probe kind 8 (rows 96-107); plant w=105 near b, w=104 near c.
    U = _planted_unit(g, 192, d)
    q, b, c = 100, 101, 102
    U[105] = _unit(U[b] + 0.01 * g.standard_normal(d), "t")
    U[104] = _unit(U[c] + 0.01 * g.standard_normal(d), "t")
    wp, w0, wn, g3, ok = pick_w(U, q, b, c)
    if (wp, wn) != (105, 104) or not ok or not (g3[0] > 0 > g3[2]) or abs(g3[1]) > min(abs(g3[0]), abs(g3[2])):
        raise C.TviError(f"pick_w planted answer missed: {wp, w0, wn, g3, ok}")
    cand = [w for w in range(96, 108) if w not in (q, b, c)]
    gg = {w: np.linalg.norm(U[w] - U[c]) - np.linalg.norm(U[w] - U[b]) for w in cand}
    if w0 != min([w for w in cand if w not in (wp, wn)], key=lambda w: (abs(gg[w]), w)):
        raise C.TviError("pick_w w_0 is not argmin |g| over the 7 other candidates")
    # ruling B9: the only positive candidate has the smallest |g|; w_0 must still differ from w_pos and w_neg
    U4 = U.copy()
    for w in cand:
        U4[w] = _unit(U[c] + 0.05 * g.standard_normal(d), "t")
    U4[103] = _unit(0.52 * U[b] + 0.48 * U[c], "t")
    g4 = {w: np.linalg.norm(U4[w] - U4[c]) - np.linalg.norm(U4[w] - U4[b]) for w in cand}
    if not (g4[103] > 0 and all(g4[w] < 0 for w in cand if w != 103)
            and min(cand, key=lambda w: (abs(g4[w]), w)) == 103):
        raise C.TviError("selftest set-up: 103 is not the only positive candidate with the smallest |g|")
    wp4, w04, wn4, g34, ok4 = pick_w(U4, q, b, c)
    want0 = min([w for w in cand if w not in (wp4, wn4)], key=lambda w: (abs(g4[w]), w))
    if wp4 != 103 or w04 in (wp4, wn4) or w04 != want0 or not ok4:
        raise C.TviError(f"pick_w w_0 rule (B9) broken: {wp4, w04, wn4}")
    # ties: two identical best rows -> lowest row
    U2 = U.copy()
    U2[103] = U2[105]
    if pick_w(U2, q, b, c)[0] != 103:
        raise C.TviError("pick_w tie not broken to the lowest row")
    # not ok: every candidate nearer b than c
    U3 = U.copy()
    for w in cand:
        U3[w] = _unit(U3[b] + 0.05 * g.standard_normal(d), "t")
    if pick_w(U3, q, b, c)[4]:
        raise C.TviError("pick_w ok without a negative g")
    for bad in ((100, 101, 120), (100, 100, 101)):
        try:
            pick_w(U, *bad)
            raise AssertionError("bad item accepted")
        except C.TviError:
            pass
    print("pick_w ok: planted w_pos 105, w_neg 104, w_0 argmin |g| over the other 7 (also when the only positive "
          "candidate has the smallest |g|), ties lowest row, ok flag, bad items refused")
    _selftest_sealed_helpers()
    # direction
    u = direction(U, q, 105)
    if abs(np.linalg.norm(u) - 1) > 1e-12 or np.dot(u, U[105] - U[q]) <= 0:
        raise C.TviError("direction not the unit vector toward w")
    # step size: J probe kinds have pairwise distance 1, N 3; anchors far away -> median 2.0
    raws = []
    for r in (1.0, 3.0):
        R = 50.0 * g.standard_normal((192, 40))
        for k in range(8):
            for t in range(12):
                v = np.zeros(40)
                v[t] = r / np.sqrt(2)
                R[96 + 12 * k + t] = v + 7.0 * k
        raws.append(R)
    D = step_size(raws[0], raws[1])
    if abs(D - 2.0) > 1e-9 or abs(step_size(raws[0], None) - 1.0) > 1e-9:
        raise C.TviError(f"step size {D}, expected 2.0")
    S = np.zeros((24, 40))
    S[:12, :12] = np.eye(12) * (2.0 / np.sqrt(2))
    S[12:, 12:24] = np.eye(12) * (2.0 / np.sqrt(2))
    if abs(step_size(S, None, 0) - 2.0) > 1e-9:
        raise C.TviError("smoke step size wrong")
    print(f"step_size ok: planted median {D:.3f} over 1056 probe pairs (anchors ignored), smoke 132 pairs")
    # transport: Rs = c * orthonormal columns, Rt[pi[i]] = Rs[i] @ M -> u_t = unit(M^T us) exactly.
    ds, dt = 24, 32
    Q, _ = np.linalg.qr(g.standard_normal((96, ds)))
    Rs = 3.0 * Q
    M = g.standard_normal((ds, dt))
    pi = g.permutation(96)
    Rt = np.zeros((96, dt))
    Rt[pi] = Rs @ M
    us = _unit(g.standard_normal(ds), "t")
    ut = transport(Rs, Rt, pi, us)
    want = _unit(M.T @ us, "t")
    cos = float(ut @ want)
    cos_id = float(transport(Rs, Rt, np.arange(96), us) @ want)
    perm = within_kind_perm(np.random.default_rng(7), 96)
    cos_mis = float(transport(Rs, Rt, pi[perm], us) @ want)
    if cos < 1 - 1e-9 or cos_id > 0.6 or cos_mis > cos - 0.05:
        raise C.TviError(f"transport planted map: cos {cos}, identity pi {cos_id}, mispaired {cos_mis}")
    print(f"transport ok: planted map cos {cos:.9f}; wrong pi {cos_id:.3f}; within-kind mispaired {cos_mis:.3f}")
    # within-kind permutation
    p1, p2 = within_kind_perm(np.random.default_rng(3), 96), within_kind_perm(np.random.default_rng(3), 96)
    if not np.array_equal(p1, p2) or sorted(p1.tolist()) != list(range(96)) or \
            any(C.kind_of(p1[i]) != C.kind_of(i) for i in range(96)) or np.array_equal(p1, np.arange(96)):
        raise C.TviError("within-kind permutation wrong")
    if sorted(within_kind_perm(np.random.default_rng(3), 24).tolist()) != list(range(24)):
        raise C.TviError("smoke within-kind permutation wrong")
    print("within_kind_perm ok: deterministic, kind kept, word moved")
    # pass table
    P = pass_table((7, 14, 18, 23))
    kinds = [p["kind"] for p in P]
    if (kinds[0], kinds[1]) != ("unhooked", "zero") or kinds[2:74] != ["own"] * 72 or \
            kinds[74:82] != ["random"] * 8 or kinds[82:86] != ["transport"] * 4 or kinds[86:90] != ["mispaired"] * 4:
        raise C.TviError("pass table order wrong")
    if (P[2]["frac"], P[2]["w"], P[2]["a"], P[2]["s"]) != (0.25, "pos", 0.125, 1) or P[3]["s"] != -1 or \
            P[73]["frac"] != 0.85 or P[73]["w"] != "neg" or P[73]["a"] != 0.5 or P[1]["layer"] != 18:
        raise C.TviError("pass table descriptors wrong")
    Pc = pass_table((7, 14, 18, 23), ("d2:random", "d2:layer_0.85"))
    n_cut = sum(p["cut"] for p in Pc)
    if n_cut != 18 + 8 or any(p["cut"] for p in Pc if p["kind"] in ("unhooked", "zero", "transport", "mispaired")):
        raise C.TviError(f"cut columns wrong: {n_cut}")
    print("pass_table ok: 90 columns in contract order; cuts d2:random and d2:layer_0.85 mark 26 columns")
    # deltas and margins
    n = 3
    U_own = g.standard_normal((4, n, 3, d))
    U_rand = g.standard_normal((4, n, d))
    U_tr = g.standard_normal((n, 2, d))
    U_mis = g.standard_normal((n, 2, d))
    Dv = np.asarray([1.0, 2.0, 3.0, 4.0])
    dl = build_deltas(P, Dv, U_own, U_rand, U_tr, U_mis)
    if dl[0] is not None or dl[1] is None or dl[1].shape != (n, d) or np.any(dl[1] != 0):
        raise C.TviError("unhooked column must have no delta; zero column an all-zero (n, d) delta")
    if not np.allclose(dl[2], 0.125 * 1.0 * U_own[0, :, 0]) or not np.allclose(dl[3], -0.125 * U_own[0, :, 0]):
        raise C.TviError("own delta wrong")
    if not np.allclose(dl[81], -0.25 * 4.0 * U_rand[3]) or not np.allclose(dl[84], 0.25 * 3.0 * U_tr[:, 1]):
        raise C.TviError("random or transport delta wrong")
    if not np.allclose(dl[89], -0.25 * 3.0 * U_mis[:, 1]):
        raise C.TviError("mispaired delta wrong")
    lab = np.asarray([[[2.0, 1.0]], [[2.0, 1.0]]])
    if margins(lab, np.asarray([0, 1])).ravel().tolist() != [1.0, -1.0]:
        raise C.TviError("margin sign wrong")
    print("build_deltas and margins ok: s*a*D_l*u per column; b-label minus c-label in both orders")


def _selftest_torch() -> None:
    import torch
    torch.manual_seed(0)

    class Blk(torch.nn.Module):
        def __init__(self, d, tup):
            super().__init__()
            self.lin, self.tup = torch.nn.Linear(d, d), tup

        def forward(self, x):
            y = x + torch.tanh(self.lin(x))
            return (y, "extra") if self.tup else y

    for tup in (False, True):
        for dt, tol in ((torch.float32, 1e-5), (torch.float16, 2e-2)):
            blk = Blk(8, tup).to(dt)
            x = torch.randn(3, 5, 8).to(dt)
            with torch.no_grad():
                base = blk(x)
                base_h = base[0] if tup else base
                qp = torch.tensor([1, 4, 0])
                h0 = blk.register_forward_hook(make_hook(qp, None))
                same = blk(x)
                h0.remove()
                delta = torch.randn(3, 8)
                h1 = blk.register_forward_hook(make_hook(qp, delta))
                ed = blk(x)
                h1.remove()
            same_h = same[0] if tup else same
            ed_h = ed[0] if tup else ed
            if tup and (not isinstance(ed, tuple) or ed[1] != "extra" or len(ed) != 2):
                raise C.TviError("hook did not keep the tuple structure")
            if not torch.equal(same_h, base_h):
                raise C.TviError("delta None is not an exact pass-through")
            mask = torch.zeros(3, 5, dtype=torch.bool)
            mask[torch.arange(3), qp] = True
            if not torch.equal(ed_h[~mask], base_h[~mask]):
                raise C.TviError("hook changed a position other than q_pos")
            h = base_h[mask].float()
            want = h + delta
            want = want * (h.norm(dim=1, keepdim=True) / want.norm(dim=1, keepdim=True))
            if float((ed_h[mask].float() - want).abs().max()) > tol or ed_h.dtype != dt:
                raise C.TviError("hook edit is not h + delta rescaled to ||h||")
            if float((ed_h[mask].float().norm(dim=1) - h.norm(dim=1)).abs().max()) > 10 * tol:
                raise C.TviError("hook does not keep the norm")
    print("make_hook ok on toy blocks: tensor and tuple outputs, float32 and float16, pass-through exact, "
          "only q_pos edited, norm kept")
    # Tiny random-weight networks built from configs (no weights read), as tvi_common's archcheck.
    from transformers import AutoConfig, AutoModelForCausalLM
    cfgs = {"llama": dict(vocab_size=64, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                          intermediate_size=64, max_position_embeddings=64, num_key_value_heads=2),
            "gpt2": dict(vocab_size=64, n_embd=32, n_layer=4, n_head=4, n_positions=64)}
    for mt, kw in cfgs.items():
        mdl = AutoModelForCausalLM.from_config(AutoConfig.for_model(mt, **kw)).eval()
        nh = C.final_norm_and_head(mdl)
        layers = (1, 2, 2, 3)
        blocks = {l: C.block_for_hidden_index(mdl, l) for l in layers}
        n_items, d, T = 3, 32, 9
        seqs = torch.randint(3, 64, (2 * n_items, T))
        q_pos = np.asarray([3, 3, 5, 5, 2, 2], dtype=np.int32)
        prompt_item = np.repeat(np.arange(n_items), 2)
        g = np.random.default_rng(1)
        P = pass_table(layers, ("d2:layer_0.85",))
        dl = build_deltas(P, np.ones(4), g.standard_normal((4, n_items, 3, d)), g.standard_normal((4, n_items, d)),
                          g.standard_normal((n_items, 2, d)), g.standard_normal((n_items, 2, d)))
        chunks = [(np.asarray([0, 1, 2, 3]), seqs[:4]), (np.asarray([4, 5]), seqs[4:])]
        lab, gc0, nf = run_passes(mdl, nh, blocks, chunks, P, dl, prompt_item, q_pos, [5, 6], 2 * n_items,
                                  "cpu", tag="selftest")
        cut_cols = [p["col"] for p in P if p["cut"]]
        run_cols = [p["col"] for p in P if not p["cut"]]
        if gc0 != 0.0 or nf or not np.all(np.isnan(lab[:, cut_cols])) or not np.all(np.isfinite(lab[:, run_cols])):
            raise C.TviError(f"{mt}: run_passes GC0 {gc0}, non-finite {nf}, cut columns not NaN")
        if not np.array_equal(lab[:, 0], lab[:, 1]):
            raise C.TviError(f"{mt}: zero hook changed label logits")
        own_run = [p["col"] for p in P if p["kind"] == "own" and not p["cut"]]
        moved = np.abs(lab[:, own_run] - lab[:, [0]]).max()
        if not moved > 1e-4:
            raise C.TviError(f"{mt}: steering moved nothing ({moved})")
        # The hook at hidden index l edits block (l - offset)'s output, which equals the unhooked
        # hidden_states[l], at q_pos only; a probe hook registered after it sees the edited output, and the
        # next index changes at q_pos and later, never before. (transformers 4.57 llama records
        # hidden_states before user hooks replace the output, so the probe, not hidden_states[l], is read.)
        ids = seqs[:2]
        qp = torch.as_tensor(q_pos[:2], dtype=torch.long)
        cap = {}

        def probe(module, inputs, output):
            cap["out"] = (output[0] if isinstance(output, tuple) else output).detach().clone()

        with torch.no_grad():
            ref = mdl(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            hk = blocks[2].register_forward_hook(make_hook(qp, torch.ones(2, d)))
            pk = blocks[2].register_forward_hook(probe)
            try:
                ed = mdl(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            finally:
                hk.remove()
                pk.remove()
        if not torch.equal(ref[1], ed[1]):
            raise C.TviError(f"{mt}: hidden index 1 changed by a hook at index 2")
        diff = (cap["out"] - ref[2]).abs().amax(-1)
        if not (bool(torch.all(diff[torch.arange(2), qp] > 0)) and int((diff > 0).sum()) == 2):
            raise C.TviError(f"{mt}: hook at index 2 did not edit the block output at q_pos only")
        d3 = (ed[3] - ref[3]).abs().amax(-1)
        if not (torch.equal(ed[3][:, :3], ref[3][:, :3]) and bool(torch.all(d3[torch.arange(2), qp] > 0))):
            raise C.TviError(f"{mt}: downstream index 3 not changed at q_pos only from q_pos on")
        print(f"{mt}: run_passes ok (GC0 diff 0, {len(cut_cols)} cut columns NaN), hook at index 2 edits "
              f"its block output at q_pos only, index 3 moves from q_pos on")


def selftest() -> int:
    print("tvi_steer selftest (CPU, made-up data, no model weights read)")
    _selftest_numpy()
    _selftest_torch()
    print("selftest PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tvi_steer: Part D (D2) w-steering, one model per call")
    ap.add_argument("--out")
    ap.add_argument("--key")
    ap.add_argument("--repo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default=None, choices=("float16", "float32"),
                    help=f"default {C.STEER_DTYPE}; sealed: the sealed table's (must agree if given)")
    ap.add_argument("--batch", type=int, default=None, help="default 32; sealed: the sealed table's (must agree)")
    ap.add_argument("--cut", default=None, help="comma list; sealed: the sealed table's (must agree if given)")
    ap.add_argument("--items-per-kind", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--prereg", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    try:
        if a.selftest:
            return selftest()
        if sum([a.smoke, a.pilot, a.prereg is not None]) != 1:
            ap.error("give exactly one of --smoke, --pilot, --prereg PATH")
        if not a.out:
            ap.error("--out is required")
        if a.batch is not None and a.batch < 1:
            ap.error("--batch must be positive")
        return run(a)
    except Refused as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    except C.TviError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
