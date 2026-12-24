"""Text against insides: every-layer hidden extraction for one model (extract_reps_clean conventions).

Templates 1-7, batch 1, default special tokens, last position, each state float32 and unit-normalised;
hidden indices 1..L-1; anchor matrices (all, t123, t4567) in the telepathy_lib.profiles frame; read-layer
states, a repeat pass, D2 unit and raw states; the stored-array control (G0H) through run_forward.load().
Modes: --smoke (any cached repo, smoke words), --pilot (table model, smoke words), --prereg (sealed), --selftest.
Layers run in float16 (ruling B3). In sealed mode the dtype comes from tvi_sealed_table.json (a differing
--dtype is an error) and the tokenizer files' sha256, the snapshot id and weights_sha256 are compared with the
table before any forward pass (ruling B5), and so are the loader the table names and config.json's sha256
(rulings S1, S2). meta.json records loader, loader_reason, config_sha256 and weights_sha256.
"""
from __future__ import annotations

import tvi_common as C   # before any torch import: sets offline mode for transformers

import argparse          # noqa: E402
import sys               # noqa: E402
import tempfile          # noqa: E402
import time              # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np       # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import extract_reps_clean as ext   # noqa: E402  locked; numpy only at module level
import telepathy_lib as lib        # noqa: E402  locked

TEMPLATES = list(ext.TEMPLATES[1:])          # the seven context templates; the bare word is dropped
GROUPS = {"all": (0, 7), "t123": (0, 3), "t4567": (3, 7)}   # slices into TEMPLATES
GROUP_NAMES = ("all", "t123", "t4567")
CONTROL_MIN_COS = 0.999
REPEAT_ROWS = 24
MAMBA_USABLE = 47
N_WORDS = 2 * C.NB                           # 192 rows per sealed set

MATS = "mats.npz"
STATES_READ = "states_read.npz"
D2_STATES = "d2_states.npz"
MATS_SHA = "mats_sha256.json"
META = "meta.json"


# ------------------------------------------------------------------------------------------ extraction

def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        raise C.TviError("model has no parameters to read a device from")


def extract(model, tok, words: list, info: dict | None = None, progress=None) -> tuple:
    """(unit_mean, half123, half4567, raw_mean), each float32 (L-1, n, d); row l-1 is hidden index l.

    One forward pass per word and template (batch 1, tok(text) with default special tokens,
    use_cache=False, output_hidden_states=True); the last position of hidden_states[1..L-1], cast to
    float32 and unit-normalised as the locked extractor does (norm + 1e-9) before averaging. raw_mean
    averages the un-normalised states. Means are not re-normalised. Fills info (if given) with token facts.
    """
    import torch
    if not words or not all(isinstance(w, str) and w for w in words):
        raise C.TviError("extract needs a non-empty list of non-empty words")
    L = int(model.config.num_hidden_layers)
    n_idx = L - 1
    if n_idx < 1:
        raise C.TviError(f"model has {L} layers; no usable hidden index")
    dev = _model_device(model)
    bos = getattr(tok, "bos_token_id", None)
    n = len(words)
    unit_mean = half123 = half4567 = raw_mean = None
    n_inputs = first_is_bos = one_token = 0
    with torch.no_grad():
        for wi, w in enumerate(words):
            units, raws = [], []
            for t in TEMPLATES:
                ids = tok(t.format(w=w), return_tensors="pt").input_ids
                if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
                    raise C.TviError(f"tokenizer returned ids of shape {tuple(ids.shape)} for a template")
                n_inputs += 1
                one_token += int(ids.shape[1] == 1)
                first_is_bos += int(bos is not None and int(ids[0, 0]) == bos)
                out = model(input_ids=ids.to(dev), output_hidden_states=True, use_cache=False)
                hs = out.hidden_states
                if hs is None or len(hs) != L + 1:
                    raise C.TviError(f"hidden_states has {None if hs is None else len(hs)} entries, "
                                     f"expected {L + 1}")
                h = torch.stack([hs[l][0, -1] for l in range(1, L)]).float().cpu().numpy()
                if not np.isfinite(h).all():
                    bad = sorted({int(r) + 1 for r in np.argwhere(~np.isfinite(h))[:, 0]})
                    raise C.ModelDropped(f"non-finite hidden states at indices {bad[:10]} (word row {wi})")
                u = np.empty_like(h)
                for r in range(n_idx):
                    nr = float(np.linalg.norm(h[r]))
                    u[r] = h[r] / (nr + 1e-9)
                units.append(u)
                raws.append(h)
            U = np.stack(units)                  # (7, n_idx, d) float32
            Rw = np.stack(raws)
            if unit_mean is None:
                d = U.shape[2]
                unit_mean, half123, half4567, raw_mean = (np.zeros((n_idx, n, d), dtype=np.float32)
                                                          for _ in range(4))
            unit_mean[:, wi] = U[slice(*GROUPS["all"])].mean(0)
            half123[:, wi] = U[slice(*GROUPS["t123"])].mean(0)
            half4567[:, wi] = U[slice(*GROUPS["t4567"])].mean(0)
            raw_mean[:, wi] = Rw.mean(0)
            if progress is not None:
                progress(wi + 1)
    if info is not None:
        info.update({"n_inputs": n_inputs, "start_token_on_every_input": bool(first_is_bos == n_inputs),
                     "one_token_inputs": one_token, "hidden_states_entries": L + 1, "usable_indices": n_idx})
    return unit_mean, half123, half4567, raw_mean


def anchor_mats(states: np.ndarray) -> np.ndarray:
    """float32 (n_idx, A, A): per hidden index, telepathy_lib.profiles(x.astype(float64))[0].

    states: (n_idx, 192, d) for a sealed set (A = 96 anchors) or (n_idx, 24, d) for the smoke set (A = 24,
    every row an anchor). Only anchor rows are passed: profiles centres on the anchor mean and its anchor
    table never reads the probe rows, so the table is the one the full 192 rows give (selftest checks).
    """
    if states.ndim != 3:
        raise C.TviError(f"anchor_mats needs (n_idx, words, d), got {states.shape}")
    nw = states.shape[1]
    if nw == N_WORDS:
        na = C.NB
    elif nw == len(C.SMOKE_WORDS):
        na = nw
    else:
        raise C.TviError(f"anchor_mats needs 192 or 24 word rows, got {nw}")
    out = np.empty((states.shape[0], na, na), dtype=np.float32)
    for i in range(states.shape[0]):
        D = lib.profiles(states[i, :na].astype(np.float64))[0]
        if D.shape != (na, na) or not np.isfinite(D).all():
            raise C.TviError(f"anchor table at row {i} is not a finite {na}x{na} matrix")
        out[i] = D.astype(np.float32)
    return out


def row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise C.TviError(f"row_cos needs equal 2-d shapes, got {a.shape} and {b.shape}")
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return (a * b).sum(1)


def control(states: np.ndarray, ref: np.ndarray, bar: float = CONTROL_MIN_COS) -> dict:
    """Per-word cosine of states against a reference (stored arrays or a repeat pass)."""
    cos = row_cos(states, ref)
    return {"n": int(cos.size), "min_cos": float(cos.min()), "median_cos": float(np.median(cos)),
            "rows_below_bar": int((cos < bar).sum()), "bar": bar, "ok": bool(cos.min() >= bar)}


def max_offdiag_cos(x: np.ndarray) -> dict:
    """Largest cosine between two different words' rows (a collapse diagnostic) and the pair."""
    x = np.asarray(x, dtype=np.float64)
    u = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    G = u @ u.T
    np.fill_diagonal(G, -np.inf)
    i, j = np.unravel_index(int(np.argmax(G)), G.shape)
    return {"max_cos": float(G[i, j]), "rows": [int(min(i, j)), int(max(i, j))]}


# ------------------------------------------------------------------------------------------ one model

def compute(model, tok, sets: dict, read_layer: int, d2_on: bool, repeat_set: str, tag: str) -> dict:
    """Runs extract over every set's words in one pass, a repeat pass, and builds every output array.

    sets: name -> word list (192 words per sealed set, the 24 smoke words for S), in output order.
    """
    L = int(model.config.num_hidden_layers)
    n_idx = L - 1
    if not 1 <= read_layer <= n_idx:
        raise C.TviError(f"read layer {read_layer} outside 1..{n_idx}")
    if model.config.model_type == "mamba" and L == MAMBA_USABLE + 1 and n_idx != MAMBA_USABLE:
        raise C.TviError("mamba usable index count is not 47")
    d2l = C.d2_layers(L) if d2_on else ()
    for l in d2l:
        if not 1 <= l <= n_idx:
            raise C.TviError(f"D2 layer {l} outside 1..{n_idx} for L={L}")
    names = list(sets)
    sizes = {s: len(sets[s]) for s in names}
    for s in names:
        if sizes[s] not in (N_WORDS, len(C.SMOKE_WORDS)):
            raise C.TviError(f"set {s} has {sizes[s]} words; 192 or 24 expected")
    if repeat_set not in sets:
        raise C.TviError(f"repeat set {repeat_set} not among {names}")
    words = [w for s in names for w in sets[s]]
    rep_words = sets[repeat_set][:REPEAT_ROWS]
    total = len(words) + len(rep_words)
    prog = C.Progress(tag, total)
    info: dict = {}
    t0 = time.time()
    um, h1, h2, rm = extract(model, tok, words, info=info, progress=prog.update)
    rinfo: dict = {}
    rum = extract(model, tok, rep_words, info=rinfo,
                  progress=lambda k: prog.update(len(words) + k))[0]
    secs = time.time() - t0
    mats, read, d2s, sha, diag = {}, {}, {}, {}, {"sets": {}}
    off = 0
    for s in names:
        rows = slice(off, off + sizes[s])
        off += sizes[s]
        for g, arr in zip(GROUP_NAMES, (um, h1, h2)):
            st = arr[:, rows]
            M = anchor_mats(st)
            mats[f"{s}|{g}"] = M
            for l in range(1, L):
                sha[f"{s}|{g}|{l}"] = C.array_sha256(M[l - 1])
            read[f"{s}|{g}"] = np.ascontiguousarray(st[read_layer - 1], dtype=np.float32)
        diag["sets"][s] = {"read_layer_max_offdiag_cos": max_offdiag_cos(read[f"{s}|all"]),
                           "t123_vs_t4567_read_layer": control(read[f"{s}|t123"], read[f"{s}|t4567"])}
        if d2_on and s in d2_sets_for(names):
            for l in d2l:
                d2s[f"{s}|unit|{l}"] = np.ascontiguousarray(um[l - 1, rows], dtype=np.float32)
                d2s[f"{s}|raw|{l}"] = np.ascontiguousarray(rm[l - 1, rows], dtype=np.float32)
    rep = np.ascontiguousarray(rum[read_layer - 1], dtype=np.float32)
    read[f"repeat|{repeat_set}|all"] = rep
    diag["repeat"] = control(rep, read[f"{repeat_set}|all"][:len(rep_words)])
    diag["token_facts"] = info
    diag["usable_indices"] = n_idx
    diag["read_layer"] = read_layer
    diag["d2_layers"] = list(d2l)
    diag["forward_seconds"] = round(secs, 3)
    if model.config.model_type == "mamba":
        diag["mamba_usable_count"] = n_idx
    return {"mats": mats, "read": read, "d2": d2s, "sha": sha, "diag": diag, "L": L}


def d2_sets_for(names: list) -> tuple:
    """D2 states are kept for J and N (sealed) or S (smoke)."""
    return ("S",) if names == ["S"] else ("J", "N")


def stored_control(read: dict, stored_key: str, sets: tuple = C.SETS) -> dict:
    """G0H control: states_read '<set>|all' against run_forward.load() for a stored model, per set.
    Stops (before anything is written) if the stored arrays cannot be read; a cosine under the bar is
    recorded, not fatal here: scorer stage 2 decides the gate."""
    import run_forward
    reps, _, ctl = run_forward.load()
    out = {"load_control": {k: ctl[k] for k in ("old_models_present", "n_new_models", "inputs_ok")}}
    for s in sets:
        if stored_key not in reps.get(s, {}):
            raise C.TviError(f"run_forward.load() holds no {s} array for {stored_key}")
        ref = np.asarray(reps[s][stored_key], dtype=np.float64)
        if ref.shape != read[f"{s}|all"].shape:
            raise C.TviError(f"stored {s}|{stored_key} shape {ref.shape} differs from {read[f'{s}|all'].shape}")
        out[s] = control(read[f"{s}|all"], ref)
    out["ok"] = bool(all(out[s]["ok"] for s in sets))
    return out


def targets(d2_on: bool) -> list:
    return [MATS, STATES_READ] + ([D2_STATES] if d2_on else []) + [MATS_SHA, META]


def write_stage(out_dir: Path, res: dict, meta: dict, mode: str) -> dict:
    """Writes the arrays, the sha map, meta.json and DONE.json; refuses any existing target."""
    d2_on = bool(res["d2"])
    files = targets(d2_on)
    C.refuse_existing(*[out_dir / f for f in files + [C.DONE_NAME]])
    out_dir.mkdir(parents=True, exist_ok=True)
    shas = {MATS: C.write_npz_atomic(out_dir / MATS, **res["mats"]),
            STATES_READ: C.write_npz_atomic(out_dir / STATES_READ, **res["read"])}
    if d2_on:
        shas[D2_STATES] = C.write_npz_atomic(out_dir / D2_STATES, **res["d2"])
    shas[MATS_SHA] = C.write_json_atomic(out_dir / MATS_SHA, res["sha"])
    shas[META] = C.write_json_atomic(out_dir / META, meta)
    C.write_done(out_dir, files, extra={"mode": mode})
    got = C.check_done(out_dir)
    for f, h in shas.items():
        if got.get(f) != h:
            raise C.TviError(f"{f}: sha256 in DONE.json differs from the written file")
    return got


# ------------------------------------------------------------------------------------------ command line

def _repo_top() -> Path | None:
    for p in [HERE] + list(HERE.parents):
        if (p / C.SEALS_MANIFEST).is_file():
            return p
    return None


def check_out_outside_repo(out: Path) -> None:
    o = out.resolve()
    top = _repo_top() or HERE
    try:
        o.relative_to(top.resolve())
    except ValueError:
        return
    raise C.TviError("--out lies inside the repository work tree; give a folder outside it")


def guard_unsealed(words: list) -> None:
    """Unsealed modes may never pass a word of J, N or R to a model."""
    bad = sorted(set(words) & C.all_test_words())
    if bad:
        raise C.TviError(f"unsealed mode holds {len(bad)} test words; refusing")


def _clean_args(a) -> dict:
    out = {}
    for k, v in vars(a).items():
        out[k] = Path(v).name if (k in ("out", "prereg", "scratch") and v) else v
    return out


def parse(argv=None):
    ap = argparse.ArgumentParser(description="tvi_extract_layers: every-layer hidden extraction, one model")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default=None, choices=("float16", "float32"),
                    help=f"default {C.LAYERS_DTYPE}; sealed: the sealed table's (must agree if given)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--prereg", default=None, metavar="PATH")
    g.add_argument("--selftest", action="store_true")
    k = ap.add_mutually_exclusive_group()
    k.add_argument("--key", default=None)
    k.add_argument("--repo", default=None)
    ap.add_argument("--d2-states", action="store_true", help="keep D2 states (automatic for D2 keys and smoke)")
    ap.add_argument("--scratch", default=None, help="selftest only: folder for its made-up outputs")
    return ap.parse_args(argv)


def resolve(a) -> dict:
    """Mode, key, repo, table row, seed and the word sets of one invocation."""
    if a.selftest:
        return {"mode": "selftest"}
    if not a.out:
        raise C.TviError("--out is required")
    if not (a.smoke or a.pilot or a.prereg):
        raise C.TviError("give exactly one of --smoke, --pilot, --prereg PATH")
    if a.smoke:
        if a.repo:
            repo = a.repo
        elif a.key:
            repo = C.model(a.key).repo
        else:
            raise C.TviError("--smoke needs --repo (or --key)")
        row = C.BY_REPO.get(repo)
        key, mode = C.smoke_key(repo), "smoke"
    else:
        if not a.key:
            raise C.TviError("--pilot and --prereg need --key")
        row = C.model(a.key)
        repo = row.repo
        mode = "pilot" if a.pilot else "sealed"
        key = row.key   # a pilot uses its own --out folder, and tvi_steer reads layers/<key> in every mode
    r = {"mode": mode, "key": key, "repo": repo, "row": row, "prereg": None, "seed": None, "sealed_row": None}
    if mode == "sealed":
        info = C.assert_sealed(a.prereg)
        C.check_seed_accepted(info["seed"])
        r["prereg"], r["seed"] = info, info["seed"]
        table = C.load_sealed_table(expect_sha256=info["sealed_table_sha256"])
        srow = C.sealed_row(table, key)
        r["dtype"] = C.sealed_value("dtype", a.dtype, srow["layers_dtype"])
        r["sealed_row"] = dict(srow, _table_sha256=table["_sha256"])
        w = C.word_sets()
        r["sets"] = {s: w[s] for s in C.SETS}
        r["repeat_set"] = "N"
    else:
        s = C.smoke_set()
        guard_unsealed(s["words"])
        r["sets"] = {"S": list(s["words"])}
        r["repeat_set"] = "S"
        r["dtype"] = a.dtype or C.LAYERS_DTYPE
    r["d2_on"] = bool(a.d2_states or mode == "smoke" or (row is not None and row.d2))
    return r


def run(a, load_tok=None, load_mdl=None) -> int:
    """One model, one mode. load_tok and load_mdl are replaceable for the made-up checks."""
    t0 = time.time()
    r = resolve(a)
    out_dir = C.stage_dir(a.out, "layers", r["key"])
    check_out_outside_repo(Path(a.out))
    hit = [f for f in targets(r["d2_on"]) + [C.DONE_NAME] if (out_dir / f).exists()]
    if hit:
        print(f"FAIL: refusing to overwrite existing outputs in layers/{r['key']}: {hit}", file=sys.stderr)
        return 2
    env = C.env_facts(a.device)
    tok, tfacts = (load_tok or C.load_tokenizer)(r["repo"])
    srow = r["sealed_row"]
    if r["mode"] == "sealed":
        C.check_sealed_tokenizer(srow, tfacts)
    load_kw = {"sealed_row": srow} if r["mode"] == "sealed" else {}
    model, mfacts = (load_mdl or C.load_model)(r["repo"], a.device, r["dtype"], **load_kw)
    wsha = C.weights_sha256(model)
    if r["mode"] == "sealed":
        C.check_sealed_model(srow, r["dtype"], mfacts, wsha)
        print(f"[layers {r['key']}] tokenizer files, snapshot, loader, config.json and weights_sha256 "
              f"({r['dtype']}) equal the sealed table", flush=True)
    read_layer = r["row"].read_layer if (r["row"] is not None and r["mode"] != "smoke") else mfacts["read_layer"]
    if r["row"] is not None and r["row"].model_type == "mamba" and mfacts["n_layers"] - 1 != MAMBA_USABLE:
        raise C.TviError("mamba usable index count is not 47")
    print(f"[layers {r['key']}] mode {r['mode']}  L {mfacts['n_layers']}  read {read_layer}  "
          f"sets {list(r['sets'])}  d2 {r['d2_on']}  {r['dtype']} on {a.device}", flush=True)
    res = compute(model, tok, r["sets"], read_layer, r["d2_on"], r["repeat_set"], f"layers {r['key']}")
    diag = res["diag"]
    if r["mode"] == "sealed" and r["row"].stored_key:
        diag["g0h_stored_control"] = stored_control(res["read"], r["row"].stored_key)
    else:
        diag["g0h_stored_control"] = {"skipped": "no stored arrays for this key" if r["mode"] == "sealed"
                                      else "unsealed mode: smoke words have no stored arrays"}
    meta = {"mode": r["mode"], "key": r["key"], "repo": r["repo"], "model_facts": mfacts,
            "tokenizer_facts": tfacts, "env": env, "locked_sha256": C.locked_sha256(),
            "templates": TEMPLATES, "groups": {g: TEMPLATES[slice(*GROUPS[g])] for g in GROUP_NAMES},
            "word_sets_sha256": {s: C.fw.sha(ws) for s, ws in r["sets"].items()},
            "prereg": r["prereg"], "args": _clean_args(a), "diagnostics": diag,
            "dtype": r["dtype"], "loader": mfacts.get("loader"), "loader_reason": mfacts.get("loader_reason"),
            "config_sha256": mfacts.get("config_sha256"), "weights_sha256": wsha,
            "sealed_table_sha256": srow["_table_sha256"] if srow else None,
            "seconds": round(time.time() - t0, 3)}
    if r["mode"] == "sealed":
        meta["seed"] = r["seed"]
    else:
        meta["smoke_seed_label"] = C.SMOKE_SEED_LABEL
    write_stage(out_dir, res, meta, r["mode"])
    rep = diag["repeat"]
    g0h = diag["g0h_stored_control"]
    print(f"[layers {r['key']}] repeat min cos {rep['min_cos']:.6f} ok {rep['ok']}  "
          f"stored control {g0h.get('ok', 'skipped')}  -> layers/{r['key']}", flush=True)
    if not rep["ok"] or g0h.get("ok") is False:
        print(f"[layers {r['key']}] WARNING: a control is below {CONTROL_MIN_COS}; stage 2 will fail G0H",
              flush=True)
    return 0


# ------------------------------------------------------------------------------------------ selftest

class _Cfg:
    def __init__(self, L: int, mt: str):
        self.num_hidden_layers, self.model_type = L, mt


class _Out:
    def __init__(self, hs):
        self.hidden_states = hs


def _fake_parts(L: int = 5, d: int = 16, V: int = 97, bos: int | None = 1, mt: str = "llama",
                bad_index: int | None = None, n_hidden: int | None = None, seed: int = 3):
    """A made-up tokenizer and a made-up stack of layers with the forward interface extract() reads."""
    import torch

    class Tok:
        bos_token_id = bos

        def __call__(self, text, return_tensors=None):
            ids = ([bos] if bos is not None else []) + [2 + (sum(map(ord, p)) * 7 + len(p)) % (V - 2)
                                                         for p in text.split(" ")]
            t = torch.tensor([ids], dtype=torch.long)
            return type("Enc", (), {"input_ids": t})()

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.config = _Cfg(L, mt)
            self.emb = torch.nn.Parameter(torch.randn(V, d, generator=g))
            self.w = torch.nn.Parameter(torch.randn(L, d, d, generator=g) / d ** 0.5)

        def forward(self, input_ids, output_hidden_states=False, use_cache=None):
            if not output_hidden_states or use_cache is not False:
                raise C.TviError("extract must ask for hidden states without a cache")
            h = self.emb[input_ids]
            hs = [h]
            for l in range(L):
                ctx = torch.cumsum(h, 1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1)
                h = h + torch.tanh(ctx @ self.w[l]) * (1.0 + l)
                if bad_index is not None and l + 1 == bad_index:
                    h = h * float("nan")
                hs.append(h)
            return _Out(tuple(hs[:n_hidden] if n_hidden else hs))

    return Net().eval(), Tok()


def _reference(model, tok, words):
    """Direct recomputation of extract() for the made-up net, one state at a time, locked expressions."""
    import torch
    L = model.config.num_hidden_layers
    per = []
    with torch.no_grad():
        for w in words:
            rows = []
            for t in TEMPLATES:
                hs = model(input_ids=tok(t.format(w=w), return_tensors="pt").input_ids,
                           output_hidden_states=True, use_cache=False).hidden_states
                rows.append([hs[l][0, -1].float().cpu().numpy() for l in range(1, L)])
            per.append(rows)
    raw = np.asarray(per, dtype=np.float32)                   # (n, 7, L-1, d)
    unit = np.empty_like(raw)
    for i in np.ndindex(raw.shape[:3]):
        n = float(np.linalg.norm(raw[i]))
        unit[i] = raw[i] / (n + 1e-9)
    tr = lambda x: np.transpose(x, (1, 0, 2))                 # noqa: E731
    return (tr(unit.mean(1)), tr(unit[:, :3].mean(1)), tr(unit[:, 3:].mean(1)), tr(raw.mean(1)))


def _expect_fail(fn, text: str, exc=C.TviError) -> None:
    try:
        fn()
    except exc as e:
        if text not in str(e):
            raise C.TviError(f"expected a failure naming {text!r}, got {e}")
        return
    raise C.TviError(f"expected a failure naming {text!r}; nothing was raised")


def _selftest_sealed() -> None:
    """Sealed mode over MADE-UP words (C.word_sets replaced), a made-up seal, a made-up sealed table and the
    made-up net: --dtype, tokenizer and weights refusals come before any forward pass; a matching table runs
    to DONE and meta.json carries the sealed values."""
    import json
    key = "Qwen2.5-0.5B-base"                  # no stored arrays, no D2: the made-up net needs neither
    L = C.BY_KEY[key].n_layers
    made = {s: [f"w{s.lower()}{i:03d}" for i in range(N_WORDS)] for s in C.SETS}
    net, tok = _fake_parts(L=L, d=8)
    wsha = C.weights_sha256(net)
    tsha, snap = "ab" * 32, "made-up-snapshot"

    def table(w=wsha):
        t = C.made_up_sealed_table()
        t["models"][key].update({"tokenizer_sha256": tsha, "snapshot": snap,
                                 "weights_sha256": dict(t["models"][key]["weights_sha256"], float16=w)})
        t["_sha256"] = "made-up"
        return t

    def lt(sha):
        return lambda repo: (tok, {"repo": repo, "revision": snap, "tokenizer_sha256": sha})

    cfg_sha = table()["models"][key]["config_sha256"]
    over = {}

    def lm(repo, device, dtype, sealed_row=None):
        if sealed_row is None:
            raise C.TviError("a sealed run must hand its sealed row to the loader (rulings S1, S2)")
        if over.get("raise"):
            raise over["raise"]("made-up out of memory while loading (check)")
        f = {"n_layers": L, "read_layer": C.BY_KEY[key].read_layer, "loader": "lean", "loader_reason": None,
             "dtype": dtype, "config_sha256": cfg_sha}
        f.update(over.get("facts", {}))
        return net, f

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
            def go(extra, tsh=tsha, t=None, sub="o"):
                cur["t"] = t or table()
                a = parse(["--prereg", "made-up-plan", "--key", key, "--out", str(Path(td) / sub),
                           "--device", "cpu"] + extra)
                return run(a, load_tok=lt(tsh), load_mdl=lm)
            _expect_fail(lambda: go(["--dtype", "float32"]), "--dtype 'float32' differs")
            _expect_fail(lambda: go([], tsh="cd" * 32), "tokenizer files sha256 differs")
            _expect_fail(lambda: go([], t=table("0" * 64)), "weights_sha256 (float16)")
            over["facts"] = {"loader": "standard", "loader_reason": "sealed table"}
            _expect_fail(lambda: go([]), "loaded with the standard loader")
            over["facts"] = {"config_sha256": "9" * 64}
            _expect_fail(lambda: go([]), "config.json sha256 differs")
            over.clear()
            over["raise"] = MemoryError
            try:
                go([])
                raise C.TviError("an out-of-memory error while loading did not propagate (ruling S1)")
            except MemoryError:
                pass
            over.clear()
            od = Path(td) / "o" / "layers" / key
            if od.exists() and any(od.iterdir()):
                raise C.TviError("a sealed refusal left layer outputs")
            if go(["--dtype", "float16"]) != 0:
                raise C.TviError("sealed made-up run did not finish")
            C.check_done(od)
            meta = json.loads((od / META).read_text(encoding="ascii"))
            if (meta["weights_sha256"], meta["dtype"], meta["seed"], meta["mode"], meta["sealed_table_sha256"]) != \
                    (wsha, "float16", 4242, "sealed", "made-up"):
                raise C.TviError("sealed meta lacks the sealed values")
    finally:
        C.assert_sealed, C.load_sealed_table, C.word_sets = saved
    print("sealed mode ok (made-up words, seal, table and net): --dtype, tokenizer, weights, a loader unlike the "
          "table's (S1) and a config unlike the table's (S2) refused before any forward pass, an out-of-memory "
          "error while loading propagates (S1), the table is read with the plan's sha256 (S6); a matching table "
          "runs to DONE with the sealed values")


def selftest(scratch: str | None) -> int:
    print("tvi_extract_layers selftest (CPU, made-up data, no language model)")
    if TEMPLATES != ext.TEMPLATES[1:] or len(TEMPLATES) != 7 or TEMPLATES[0] != "a {w}":
        raise C.TviError("templates differ from extract_reps_clean.TEMPLATES[1:]")
    print(f"templates ok: 7, groups {[TEMPLATES[slice(*GROUPS[g])] for g in ('t123',)]} + 4")
    g = np.random.default_rng(11)

    # anchor_mats against the locked profiles on all 192 rows; 24-row smoke frame; float32, symmetric
    X = g.standard_normal((3, 192, 20)).astype(np.float32) + 0.5
    M = anchor_mats(X)
    for i in range(3):
        full = lib.profiles(X[i].astype(np.float64))[0].astype(np.float32)
        if not np.array_equal(M[i], full):
            raise C.TviError("anchor_mats differs from profiles on the full 192 rows")
    if M.dtype != np.float32 or M.shape != (3, 96, 96) or not np.allclose(M, M.transpose(0, 2, 1)) \
            or float(np.abs(np.diagonal(M, axis1=1, axis2=2)).max()) > 1e-4:
        raise C.TviError("anchor_mats shape, dtype, symmetry or diagonal wrong")
    S = g.standard_normal((2, 24, 20))
    Ms = anchor_mats(S)
    if Ms.shape != (2, 24, 24) or not np.array_equal(Ms[1], lib.profiles(S[1])[0].astype(np.float32)):
        raise C.TviError("anchor_mats smoke frame wrong")
    _expect_fail(lambda: anchor_mats(g.standard_normal((1, 50, 4))), "192 or 24")
    print("anchor_mats ok: equals profiles(192 rows)[0] exactly; smoke 24x24; float32 symmetric zero diagonal")

    # control and diagnostics
    A = g.standard_normal((30, 8))
    c1 = control(A, A * 3.0)
    c2 = control(A, A + 0.5 * g.standard_normal(A.shape))
    if not c1["ok"] or c1["min_cos"] < 0.999999 or c2["ok"] or c2["rows_below_bar"] < 1:
        raise C.TviError("control does not separate a copy from a perturbed copy")
    B = A.copy()
    B[7] = B[3] * 2.0
    if max_offdiag_cos(B)["rows"] != [3, 7]:
        raise C.TviError("max_offdiag_cos misses a duplicated row")
    print(f"control ok: copy min cos {c1['min_cos']:.6f}; perturbed {c2['rows_below_bar']} rows below bar")

    # extract on a made-up net against a direct recomputation
    import torch
    torch.manual_seed(0)
    words = list(C.SMOKE_WORDS[:5])
    net, tok = _fake_parts()
    info: dict = {}
    got = extract(net, tok, words, info=info)
    want = _reference(net, tok, words)
    for nm, x, y in zip(("unit_mean", "half123", "half4567", "raw_mean"), got, want):
        if x.dtype != np.float32 or x.shape != (4, 5, 16):
            raise C.TviError(f"{nm}: dtype {x.dtype} shape {x.shape}")
        diff = float(np.abs(x - y).max())
        if diff > 1e-6:
            raise C.TviError(f"{nm} differs from the direct recomputation by {diff}")
    if not np.allclose(got[0], (3 * got[1] + 4 * got[2]) / 7, atol=1e-6):
        raise C.TviError("unit_mean is not the template-weighted mean of the halves")
    if not info["start_token_on_every_input"] or info["n_inputs"] != 35 or info["usable_indices"] != 4:
        raise C.TviError(f"token facts wrong: {info}")
    print(f"extract ok: 4 arrays equal a direct recomputation (indices 1..L-1, 7 templates); {info}")
    netb, tokb = _fake_parts(bad_index=2)
    _expect_fail(lambda: extract(netb, tokb, words[:1]), "non-finite hidden states at indices [2", C.ModelDropped)
    netc, tokc = _fake_parts(n_hidden=4)
    _expect_fail(lambda: extract(netc, tokc, words[:1]), "expected 6")
    print("extract refusals ok: non-finite state -> ModelDropped naming the index; wrong hidden count -> stop")

    # unsealed guard
    guard_unsealed(list(C.SMOKE_WORDS))
    jw = C.word_sets()["J"][0]
    _expect_fail(lambda: guard_unsealed(list(C.SMOKE_WORDS) + [jw]), "test words")
    _expect_fail(lambda: check_out_outside_repo(HERE / "x"), "inside the repository")
    print("guards ok: smoke words pass, a test word is refused, --out inside the work tree is refused")

    # G0H plumbing on the stored arrays themselves (numpy only, no model): a copy passes, noise fails
    import run_forward
    reps = run_forward.load()[0]
    key = C.BY_KEY["gpt2"].stored_key
    same = {f"{s}|all": np.asarray(reps[s][key], dtype=np.float32) for s in C.SETS}
    ok = stored_control(same, key)
    noisy = {k_: v + 0.5 * np.abs(v).mean() * g.standard_normal(v.shape).astype(np.float32)
             for k_, v in same.items()}
    bad = stored_control(noisy, key)
    if not ok["ok"] or bad["ok"] or any(ok[s]["n"] != 192 for s in C.SETS):
        raise C.TviError("stored_control does not pass a copy of the stored arrays or fail a noisy one")
    _expect_fail(lambda: stored_control(same, "no-such-model"), "holds no J array")
    print(f"stored control ok: copy of stored {key} passes on J, N, R; noisy copy fails "
          f"(min cos {min(bad[s]['min_cos'] for s in C.SETS):.3f}); unknown key stops")

    # the whole stage on the made-up net (smoke shape: S words, D2 on) into a scratch folder
    def stage(root: Path) -> None:
        net2, tok2 = _fake_parts(L=12, d=24, mt="llama")
        sets = {"S": list(C.SMOKE_WORDS)}
        res = compute(net2, tok2, sets, read_layer=7, d2_on=True, repeat_set="S", tag="selftest")
        out_dir = C.stage_dir(root, "layers", "selftest-made-up")
        meta = {"mode": "selftest", "key": "selftest-made-up", "diagnostics": res["diag"]}
        files = write_stage(out_dir, res, meta, "selftest")
        with np.load(out_dir / MATS) as z:
            if sorted(z.files) != sorted(f"S|{g_}" for g_ in GROUP_NAMES) or z["S|all"].shape != (11, 24, 24):
                raise C.TviError(f"mats.npz members or shapes wrong: {z.files}")
        with np.load(out_dir / STATES_READ) as z:
            if z["repeat|S|all"].shape != (24, 24) or z["S|t123"].shape != (24, 24):
                raise C.TviError("states_read.npz shapes wrong")
            if not np.array_equal(z["repeat|S|all"], z["S|all"]):
                raise C.TviError("repeat pass differs from the main pass on a deterministic net")
        with np.load(out_dir / D2_STATES) as z:
            want_keys = sorted(f"S|{k_}|{l}" for k_ in ("unit", "raw") for l in C.d2_layers(12))
            if sorted(z.files) != want_keys:
                raise C.TviError(f"d2_states members wrong: {z.files}")
        sha = __import__("json").loads((out_dir / MATS_SHA).read_text(encoding="ascii"))
        if len(sha) != 3 * 11 or sha["S|all|7"] != C.array_sha256(res["mats"]["S|all"][6]):
            raise C.TviError("mats_sha256.json wrong")
        if not res["diag"]["repeat"]["ok"]:
            raise C.TviError("repeat control failed on a deterministic net")
        _expect_fail(lambda: write_stage(out_dir, res, meta, "selftest"), "refusing to overwrite")
        print(f"stage ok: {sorted(files)} written, DONE verified, overwrite refused; "
              f"d2 layers {res['diag']['d2_layers']}")

    _selftest_sealed()

    if scratch:
        root = Path(scratch) / f"run_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}"
        if root.exists():
            raise C.TviError(f"scratch run folder {root.name} exists")
        stage(root)
    else:
        with tempfile.TemporaryDirectory() as td:
            stage(Path(td))
    print("selftest PASS")
    return 0


def main(argv=None) -> int:
    a = parse(argv)
    try:
        if a.selftest:
            return selftest(a.scratch)
        return run(a)
    except C.TviError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
