"""Text against insides: build the sealed per-model table tvi_sealed_table.json (ruling B5).

Reads the pilot outputs (made-up smoke words only) of tvi_elicit (text/<key>), tvi_extract_layers
(layers/<key>) and tvi_steer (d2/<key>), loads every tokenizer (offline, no model), and writes per model:
text_arm, text dtype, layers dtype, text batch, uncached, loader per dtype, weights_sha256 per dtype used,
config_sha256 (the sha256 of the snapshot's config.json bytes, ruling S2), snapshot id, the tokenizer files'
sha256, the label rule and ids per form, the pilot's label mass, speed and
cache-check difference, and for the four steering models the cut list, batch and dtype. In sealed mode every
GPU script takes its values from this table and compares the hashes and label rules before any forward pass.

Rules applied here (rulings B3, B4):
  - text dtype comes from the model table. A float16 text arm whose pilot label logits exceed 64 in size is
    refused; a float32 text arm stays float32 whatever the pilot measured (ruling M3).
  - Phi-3.5-mini keeps its text arm only if its uncached pilot ran at least 1000 made-up prompts at 50
    prompts a second or more; otherwise (or if its text pilot was dropped) it is hidden-only and the text
    models are 18. This rule is applied before the dtype rule above (ruling M3). The memory rules are the
    lead's to watch during the pilot; this script cannot see them.
  - --cut takes a prefix of tvi_common.CUT_ORDER: "text:K" makes K hidden-only, "d2:..." goes to the steer
    rows' cut list.
A later --pilot-out folder wins over an earlier one for the same stage and model (printed and recorded), except
for the text pilot of an OPTIONAL_TEXT model (Phi-3.5-mini): it is tried once, and more than one pilot folder
holding its text pilot (DONE or DROPPED) is refused (ruling S4).

    python tvi_build_table.py --pilot-out OUT [--pilot-out OUT2 ...] [--cut LIST] [--table PATH]
    python tvi_build_table.py --selftest          CPU, made-up pilot outputs, no tokenizer or model read
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tvi_common as C  # noqa: E402  sets offline mode before transformers loads

import argparse  # noqa: E402
import json      # noqa: E402
import tempfile  # noqa: E402

BASE_FORMS = ("T1", "T2", "R1", "R2")
if BASE_FORMS != C.TABLE_FORMS:
    raise C.TviError(f"BASE_FORMS {BASE_FORMS} differ from the forms the sealed-table reader checks {C.TABLE_FORMS}")


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _need(meta: dict, path: str, where: str):
    cur = meta
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise C.TviError(f"{where}: meta.json has no {path} (rerun this pilot with the current code)")
        cur = cur[part]
    return cur


def find_stage(outs: list, stage: str, key: str) -> tuple:
    """(status, folder, index) for one stage and model over the pilot folders; the last folder holding the
    model wins. status: 'done' (DONE.json verified, pilot mode), 'dropped' (DROPPED.json, no DONE.json) or
    'missing'."""
    found = None
    if stage == "text" and key in C.OPTIONAL_TEXT:
        held = [i for i, out in enumerate(outs) if (C.stage_dir(out, stage, key) / C.DONE_NAME).is_file()
                or (C.stage_dir(out, stage, key) / "DROPPED.json").is_file()]
        if len(held) > 1:
            raise C.TviError(f"text/{key}: pilot folders {held} each hold a text pilot; ruling S4 allows one text "
                             f"pilot of an optional text model")
    for i, out in enumerate(outs):
        d = C.stage_dir(out, stage, key)
        if (d / C.DONE_NAME).is_file() or (d / "DROPPED.json").is_file():
            if found is not None:
                print(f"[table] {stage}/{key}: pilot folder {i} replaces folder {found[2]}", flush=True)
            found = ("done" if (d / C.DONE_NAME).is_file() else "dropped", d, i)
    if found is None:
        return "missing", None, None
    status, d, i = found
    if status == "done":
        C.check_done(d)
        meta = _read_json(d / "meta.json")
        if meta.get("mode") != "pilot":
            raise C.TviError(f"{stage}/{key}: outputs are mode {meta.get('mode')}, not pilot")
        if meta.get("smoke_seed_label") != C.SMOKE_SEED_LABEL:
            raise C.TviError(f"{stage}/{key}: outputs carry no smoke seed label (made-up words only)")
    return status, d, i


def _rules_now(tok, label_rule_fn, forms) -> dict:
    return {f: C._jsonable(label_rule_fn(tok, f)) for f in forms}


def build(outs: list, cut: list, load_tok=None, label_rule_fn=None) -> dict:
    """The table as a dict (not written). load_tok and label_rule_fn are replaceable for the made-up checks."""
    if list(cut) != list(C.CUT_ORDER[:len(cut)]):
        raise C.TviError(f"--cut {cut} is not a prefix of the cut order {list(C.CUT_ORDER)}")
    if label_rule_fn is None:
        import tvi_prompts
        label_rule_fn = tvi_prompts.label_rule
    load_tok = load_tok or C.load_tokenizer
    d2_cut = [c for c in cut if c.startswith("d2:")]
    models, sources = {}, {}
    for m in C.MODELS:
        k = m.key
        src = {}
        # layers: every model
        st, d, i = find_stage(outs, "layers", k)
        if st != "done":
            raise C.TviError(f"layers/{k}: no finished pilot ({st})")
        lm = _read_json(d / "meta.json")
        src["layers"] = {"pilot_out": i, "meta_sha256": C.sha256_file(d / "meta.json")}
        if list(_need(lm, "word_sets_sha256", f"layers/{k}")) != ["S"]:
            raise C.TviError(f"layers/{k}: the pilot did not run on the smoke set alone")
        if _need(lm, "dtype", f"layers/{k}") != C.LAYERS_DTYPE:
            raise C.TviError(f"layers/{k}: pilot dtype {lm['dtype']}, the layers dtype is {C.LAYERS_DTYPE}")
        wsha = {C.LAYERS_DTYPE: _need(lm, "weights_sha256", f"layers/{k}")}
        loader = {C.LAYERS_DTYPE: {"loader": _need(lm, "loader", f"layers/{k}"),
                                   "reason": lm.get("loader_reason")}}
        csha = _need(lm, "model_facts.config_sha256", f"layers/{k}")
        tsha = _need(lm, "tokenizer_facts.tokenizer_sha256", f"layers/{k}")
        snap = _need(lm, "tokenizer_facts.revision", f"layers/{k}")
        if lm.get("model_facts", {}).get("revision", snap) != snap:
            raise C.TviError(f"layers/{k}: model and tokenizer snapshots differ")
        tok, tf = load_tok(m.repo)
        if tf.get("tokenizer_sha256") != tsha or tf.get("revision") != snap:
            raise C.TviError(f"{k}: the tokenizer now differs from the one the layers pilot used")
        text_arm = bool(m.text_arm) and f"text:{k}" not in cut
        hidden_reason = None if text_arm else ("model table: no text arm" if not m.text_arm else "cut")
        rules = _rules_now(tok, label_rule_fn, BASE_FORMS) if (m.text_arm or m.d2) else None
        text_batch, uncached, pilot_text = None, None, None
        if text_arm:
            st, d, i = find_stage(outs, "text", k)
            if st == "dropped":
                why = _read_json(d / "DROPPED.json").get("reason")
                if k in C.OPTIONAL_TEXT:
                    text_arm, hidden_reason = False, f"text pilot dropped: {why}"
                else:
                    raise C.TviError(f"text/{k}: the pilot dropped the model ({why}); rerun it or cut it")
            elif st == "missing":
                raise C.TviError(f"text/{k}: no text pilot")
        if text_arm:
            tm = _read_json(d / "meta.json")
            ph = _read_json(d / "prompt_hashes.json")
            src["text"] = {"pilot_out": i, "meta_sha256": C.sha256_file(d / "meta.json")}
            where = f"text/{k}"
            if ph.get("seed") != C.SMOKE_SEED or sorted(ph.get("items_sha256", {})) != ["S"]:
                raise C.TviError(f"{where}: the pilot did not run on the smoke set alone")
            tdt = _need(tm, "dtype", where)
            if tdt != m.text_dtype:
                raise C.TviError(f"{where}: pilot ran in {tdt}; the model table's text dtype is {m.text_dtype}")
            pil = _need(tm, "pilot", where)
            mx = _need(pil, "max_abs_label_logit", where)
            if mx is None:
                raise C.TviError(f"{where}: the pilot recorded no finite label logit")
            want = "float32" if float(mx) > C.LABEL_LOGIT_F32_BAR else "float16"
            b3_error = None
            # ruling M3: only the unsafe direction is refused (a float16 text arm over the bar); a model the
            # model table runs in float32 stays float32 whatever its pilot logits
            if want == "float32" and m.text_dtype != "float32":
                b3_error = (f"{where}: label logits reach {float(mx):.1f} (bar {C.LABEL_LOGIT_F32_BAR}), so "
                            f"ruling B3 gives {want}; the model table says {m.text_dtype}: the lead decides")
                if k not in C.OPTIONAL_TEXT:      # ruling M3: an optional text model meets ruling B4 before this
                    raise C.TviError(b3_error)
            if _need(tm, "tokenizer_facts.tokenizer_sha256", where) != tsha or \
                    _need(tm, "tokenizer_facts.revision", where) != snap:
                raise C.TviError(f"{where}: tokenizer differs from the layers pilot's")
            if _need(tm, "model_facts.config_sha256", where) != csha:
                raise C.TviError(f"{where}: config.json sha256 differs from the layers pilot's")
            th = _need(tm, "weights_sha256", where)
            if tdt in wsha and wsha[tdt] != th:
                raise C.TviError(f"{where}: weights_sha256 ({tdt}) differs from the layers pilot's")
            wsha[tdt] = th
            loader[tdt] = {"loader": _need(tm, "loader", where), "reason": tm.get("loader_reason")}
            if C._jsonable(ph.get("label_rules")) != rules:
                raise C.TviError(f"{where}: the pilot's label rules differ from the tokenizer's now")
            fin = _need(tm, "batch_final", where)
            text_batch = int(fin if fin is not None else _need(tm, "batch", where))
            uncached = bool(_need(tm, "uncached_run", where))
            cc = _need(pil, "cache_check", where)
            pilot_text = {"median_mass": {s: v["median_mass"] for s, v in pil["per_set"].items()},
                          "valid_rate": {s: v["valid_rate"] for s, v in pil["per_set"].items()},
                          "total_prompts": int(_need(pil, "total_prompts", where)),
                          "prompts_per_s": float(_need(pil, "prompts_per_s", where)),
                          "cache_check_max_abs_margin_diff": cc.get("max_abs_margin_diff"),
                          "cache_check_skipped": cc.get("skipped"), "max_abs_label_logit": float(mx),
                          "oom_halvings": tm.get("oom_halvings"), "batch_try": pil.get("batch_try")}
            if k in C.OPTIONAL_TEXT:
                ok = (uncached and pilot_text["total_prompts"] >= C.PHI_MIN_PROMPTS
                      and pilot_text["prompts_per_s"] >= C.PHI_MIN_PROMPTS_PER_S)
                print(f"[table] {k}: uncached {uncached}, {pilot_text['total_prompts']} prompts at "
                      f"{pilot_text['prompts_per_s']:.1f}/s -> {'text model' if ok else 'hidden-only'}", flush=True)
                if ok and b3_error is not None:
                    raise C.TviError(b3_error)
                if not ok:
                    text_arm = False
                    hidden_reason = (f"ruling B4: uncached {uncached}, {pilot_text['total_prompts']} prompts at "
                                     f"{pilot_text['prompts_per_s']:.1f} per second"
                                     + ("" if b3_error is None else f"; label logits reached {float(mx):.1f}"))
                    text_batch, uncached = None, None
                    del wsha[tdt]
                    del loader[tdt]
                    if tdt == C.LAYERS_DTYPE:
                        wsha[tdt] = th
                        loader[tdt] = {"loader": _need(lm, "loader", f"layers/{k}"),
                                       "reason": lm.get("loader_reason")}
        steer = None
        if m.d2:
            st, d, i = find_stage(outs, "d2", k)
            if st != "done":
                raise C.TviError(f"d2/{k}: no finished steering pilot ({st})")
            dm = _read_json(d / "meta.json")
            dh = _read_json(d / "prompt_hashes.json")
            where = f"d2/{k}"
            src["d2"] = {"pilot_out": i, "meta_sha256": C.sha256_file(d / "meta.json")}
            if _need(dm, "dtype", where) != C.STEER_DTYPE:
                raise C.TviError(f"{where}: pilot dtype {dm['dtype']}, steering runs in {C.STEER_DTYPE}")
            if _need(dm, "model_facts.config_sha256", where) != csha:
                raise C.TviError(f"{where}: config.json sha256 differs from the layers pilot's")
            if _need(dm, "weights_sha256", where) != wsha[C.LAYERS_DTYPE]:
                raise C.TviError(f"{where}: weights_sha256 differs from the layers pilot's")
            if _need(dm, "tokenizer_facts.tokenizer_sha256", where) != tsha:
                raise C.TviError(f"{where}: tokenizer differs from the layers pilot's")
            if C._jsonable(dh.get("label_rule")) != rules["T1"]:
                raise C.TviError(f"{where}: the pilot's T1 label rule differs from the tokenizer's now")
            steer = {"batch": int(_need(dm, "batch", where)), "cut": list(d2_cut), "dtype": C.STEER_DTYPE,
                     "pilot_seconds": dm.get("seconds"), "pilot_n_prompts": dh.get("n_prompts"),
                     "pilot_gc0_max_abs_diff": dm.get("gc0_max_abs_diff")}
        models[k] = {"key": k, "repo": m.repo, "text_arm": text_arm, "hidden_only_reason": hidden_reason,
                     "text_dtype": m.text_dtype if text_arm else None, "layers_dtype": C.LAYERS_DTYPE,
                     "text_batch": text_batch, "uncached": uncached, "loader": loader, "weights_sha256": wsha,
                     "config_sha256": csha, "snapshot": snap, "tokenizer_sha256": tsha,
                     "tokenizer_files": tf.get("tokenizer_files"),
                     "label_rules": rules if (text_arm or m.d2) else None,
                     "label_ids": ({f: r["label_ids"] for f, r in rules.items()} if (text_arm or m.d2) else None),
                     "pilot_text": pilot_text, "steer": steer}
        sources[k] = src
    table = {"version": C.SEALED_TABLE_VERSION, "made_up_words_only": True, "cut": list(cut),
             "rules": {"label_logit_f32_bar": C.LABEL_LOGIT_F32_BAR, "text_f32": list(C.TEXT_F32),
                       "phi_min_prompts": C.PHI_MIN_PROMPTS, "phi_min_prompts_per_s": C.PHI_MIN_PROMPTS_PER_S,
                       "layers_dtype": C.LAYERS_DTYPE, "steer_dtype": C.STEER_DTYPE},
             "text_keys": [k for k in C.KEYS if models[k]["text_arm"]], "models": models, "sources": sources}
    return table


def write_table(table: dict, path: Path) -> str:
    """Write (refusing an existing file), read back through load_sealed_table, return the file's sha256."""
    sha = C.write_json_atomic(path, table)
    got = C.load_sealed_table(path)
    if got["_sha256"] != sha:
        raise C.TviError("the table did not read back as written")
    return sha


# ------------------------------------------------------------------------------------------ selftest

def _made_up_outs(root: Path, slow_phi: bool = False, f32_logit: float = 90.0, bad_weights: str | None = None,
                  drop: str | None = None, skip: str | None = None, bad_config: str | None = None,
                  no_config: bool = False, only: tuple | None = None, phi_logit: float = 30.0,
                  f16_logit: float = 30.0) -> None:
    """Pilot outputs for all 20 models with made-up hashes, as the three GPU scripts write them. only: write
    only these stages (a second pilot folder)."""
    for m in C.MODELS:
        k = m.key
        cfg = C.sha256_bytes(("cfg" + k).encode("ascii"))
        mf = {} if no_config else {"config_sha256": cfg}
        tsha = C.sha256_bytes(("tok" + k).encode("ascii"))
        tf = {"repo": m.repo, "revision": "snap-" + k[:4], "tokenizer_sha256": tsha, "tokenizer_files": ["x"]}
        w16 = C.sha256_bytes(("w16" + k).encode("ascii"))
        if only is None:
            lay = C.stage_dir(root, "layers", k)
            C.write_json_atomic(lay / "meta.json", {
                "mode": "pilot", "smoke_seed_label": C.SMOKE_SEED_LABEL, "word_sets_sha256": {"S": "0" * 64},
                "dtype": "float16", "weights_sha256": w16, "loader": "standard" if k == "mamba-790m" else "lean",
                "loader_reason": "lean refused: made-up" if k == "mamba-790m" else None, "tokenizer_facts": tf,
                "model_facts": dict(mf, revision=tf["revision"])})
            C.write_done(lay, ["meta.json"])
        if m.text_arm and k != skip and (only is None or ("text", k) in only):
            td = C.stage_dir(root, "text", k)
            if k == drop:
                C.write_json_atomic(td / "DROPPED.json", {"mode": "pilot", "key": k, "reason": "made-up drop"})
            else:
                th = w16 if m.text_dtype == "float16" else C.sha256_bytes(("w32" + k).encode("ascii"))
                if k == bad_weights:
                    th = "e" * 64
                mx = f32_logit if m.text_dtype == "float32" else (phi_logit if k == "Phi-3.5-mini" else f16_logit)
                n, sec = (3000, 30.0) if not (k == "Phi-3.5-mini" and slow_phi) else (3000, 100.0)
                C.write_json_atomic(td / "prompt_hashes.json", {
                    "items_sha256": {"S": "1" * 64}, "seed": C.SMOKE_SEED, "label_rules": _fake_rules(None)})
                C.write_json_atomic(td / "meta.json", {
                    "mode": "pilot", "smoke_seed_label": C.SMOKE_SEED_LABEL, "dtype": m.text_dtype,
                    "model_facts": dict(mf, config_sha256="c" * 64) if k == bad_config else mf,
                    "weights_sha256": th, "loader": "lean", "loader_reason": None, "tokenizer_facts": tf,
                    "batch": 64, "batch_final": 32 if k == "gpt2-large" else 64,
                    "uncached_run": k in ("gemma-2-2b", "Phi-3.5-mini"), "oom_halvings": 0,
                    "pilot": {"max_abs_label_logit": mx, "total_prompts": n, "total_seconds": sec,
                              "prompts_per_s": n / sec, "per_set": {"S": {"median_mass": 0.9, "valid_rate": 0.99}},
                              "cache_check": {"max_abs_margin_diff": 0.01, "skipped": None},
                              "batch_try": {"largest_ok": 64}}})
                C.write_done(td, ["prompt_hashes.json", "meta.json"])
        if m.d2 and only is None:
            dd = C.stage_dir(root, "d2", k)
            C.write_json_atomic(dd / "prompt_hashes.json", {"label_rule": _fake_rules(None)["T1"], "n_prompts": 64})
            C.write_json_atomic(dd / "meta.json", {
                "mode": "pilot", "smoke_seed_label": C.SMOKE_SEED_LABEL, "dtype": "float16", "batch": 16,
                "model_facts": mf, "weights_sha256": w16, "tokenizer_facts": tf, "seconds": 12.0,
                "gc0_max_abs_diff": 0.0})
            C.write_done(dd, ["prompt_hashes.json", "meta.json"])


def _fake_rules(tok) -> dict:
    return {f: {"form": f, "mode": "joined", "space_id": None,
                "label_ids": [65, 66] if f[0] == "T" else list(range(49, 56)),
                "labels": list(C.TRIPLET_LABELS if f[0] == "T" else C.RATING_LABELS)} for f in BASE_FORMS}


def _fake_load_tok(repo: str) -> tuple:
    k = C.BY_REPO[repo].key
    return None, {"repo": repo, "revision": "snap-" + k[:4],
                  "tokenizer_sha256": C.sha256_bytes(("tok" + k).encode("ascii")), "tokenizer_files": ["x"]}


def _expect(fn, text: str) -> None:
    try:
        fn()
    except C.TviError as e:
        if text not in str(e):
            raise C.TviError(f"expected a refusal with {text!r}, got {e}")
        return
    raise C.TviError(f"expected a refusal with {text!r}, nothing was raised")


def selftest() -> int:
    print("tvi_build_table selftest (CPU, made-up pilot outputs; no tokenizer or model read)")

    def lr(tok, f):
        return _fake_rules(tok)[f]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a = root / "a"
        _made_up_outs(a)
        t = build([a], [], load_tok=_fake_load_tok, label_rule_fn=lr)
        sha = write_table(t, root / C.SEALED_TABLE_NAME)
        got = C.load_sealed_table(root / C.SEALED_TABLE_NAME)
        tk = C.sealed_text_keys(got)
        g = got["models"]
        if len(tk) != 19 or g["gpt2"]["text_dtype"] != "float32" or g["Qwen2.5-3B"]["text_dtype"] != "float16" \
                or set(g["gpt2"]["weights_sha256"]) != {"float16", "float32"} or g["gpt2-large"]["text_batch"] != 32 \
                or not g["gemma-2-2b"]["uncached"] or g["mamba-790m"]["loader"]["float16"]["loader"] != "standard" \
                or g["Llama-3.2-1B"]["steer"]["batch"] != 16 or g["mamba-790m"]["label_rules"] is not None:
            raise C.TviError("built table values wrong")
        print(f"table ok: 19 text models, float32 text for {list(C.TEXT_F32)}, loader and hashes per dtype, "
              f"steer rows for {list(C.D2_KEYS)}; sha {sha[:12]}")
        _expect(lambda: write_table(t, root / C.SEALED_TABLE_NAME), "refusing to overwrite")
        b = root / "b"
        _made_up_outs(b, slow_phi=True)
        t2 = build([b], ["d2:random", "d2:layer_0.85"], load_tok=_fake_load_tok, label_rule_fn=lr)
        write_table(t2, root / "t2.json")
        g2 = C.load_sealed_table(root / "t2.json")
        if len(C.sealed_text_keys(g2)) != 18 or g2["models"]["Phi-3.5-mini"]["text_arm"] or \
                g2["models"]["granite-3.1-2b"]["steer"]["cut"] != ["d2:random", "d2:layer_0.85"]:
            raise C.TviError("slow Phi or the d2 cut not applied")
        print("Phi at 30 prompts/s becomes hidden-only (18 text models); d2 cuts reach the steer rows: ok")
        hp = root / "hp"
        _made_up_outs(hp, slow_phi=True, phi_logit=70.5)
        t2b = build([hp], [], load_tok=_fake_load_tok, label_rule_fn=lr)
        if t2b["models"]["Phi-3.5-mini"]["text_arm"] or \
                "label logits reached 70.5" not in str(t2b["models"]["Phi-3.5-mini"]):
            raise C.TviError("a slow Phi with label logits over the bar must become hidden-only (ruling M3)")
        hq = root / "hq"
        _made_up_outs(hq, phi_logit=70.5)
        _expect(lambda: build([hq], [], load_tok=_fake_load_tok, label_rule_fn=lr), "the lead decides")
        print("ruling M3: a slow Phi over the logit bar is hidden-only; a fast one over the bar is refused: ok")
        c = root / "c"
        _made_up_outs(c, drop="Phi-3.5-mini")
        t3 = build([c], [], load_tok=_fake_load_tok, label_rule_fn=lr)
        if t3["models"]["Phi-3.5-mini"]["text_arm"]:
            raise C.TviError("a dropped Phi pilot kept its text arm")
        # ruling S4: a second Phi text pilot is refused, a DROPPED one counts too; other models: later folder wins
        _expect(lambda: build([b, a], [], load_tok=_fake_load_tok, label_rule_fn=lr), "ruling S4 allows one")
        _expect(lambda: build([a, c], [], load_tok=_fake_load_tok, label_rule_fn=lr), "ruling S4 allows one")
        g2nd = root / "g2"
        _made_up_outs(g2nd, only=(("text", "gpt2"), ("text", "Phi-3.5-mini")))
        _expect(lambda: build([a, g2nd], [], load_tok=_fake_load_tok, label_rule_fn=lr), "ruling S4 allows one")
        g3rd = root / "g3"
        _made_up_outs(g3rd, only=(("text", "gpt2"),))
        t4 = build([a, g3rd], [], load_tok=_fake_load_tok, label_rule_fn=lr)
        if t4["sources"]["gpt2"]["text"]["pilot_out"] != 1 or t4["sources"]["Phi-3.5-mini"]["text"]["pilot_out"] != 0:
            raise C.TviError("the later pilot folder did not win for a required text model")
        if g["gpt2"]["config_sha256"] != C.sha256_bytes(b"cfggpt2"):
            raise C.TviError("config_sha256 not carried into the table")
        print("dropped Phi pilot -> hidden-only; a second Phi text pilot (done or dropped) refused (S4); a later "
              "pilot folder replaces an earlier one for a required model; config_sha256 in every row (S2): ok")
        d = root / "d"
        _made_up_outs(d, f32_logit=40.0)
        t_low = build([d], [], load_tok=_fake_load_tok, label_rule_fn=lr)
        if any(t_low["models"][k]["text_dtype"] != "float32" for k in C.TEXT_F32):
            raise C.TviError("a float32 text model with pilot logits under the bar must stay float32 (M3)")
        d = root / "d0"
        _made_up_outs(d, f16_logit=70.5)
        _expect(lambda: build([d], [], load_tok=_fake_load_tok, label_rule_fn=lr), "ruling B3 gives float32")
        e = root / "e"
        _made_up_outs(e, bad_weights="Qwen2.5-0.5B")
        _expect(lambda: build([e], [], load_tok=_fake_load_tok, label_rule_fn=lr), "weights_sha256 (float16) differs")
        f = root / "f"
        _made_up_outs(f, drop="gpt2")
        _expect(lambda: build([f], [], load_tok=_fake_load_tok, label_rule_fn=lr), "the pilot dropped the model")
        t5 = build([f], ["d2:random", "d2:layer_0.85", "text:Phi-3.5-mini", "text:gemma-2-2b", "text:gpt2"],
                   load_tok=_fake_load_tok, label_rule_fn=lr)
        if len(t5["text_keys"]) != 16:
            raise C.TviError("text cuts not applied")
        cf = root / "cf"
        _made_up_outs(cf, bad_config="Qwen2.5-1.5B")
        _expect(lambda: build([cf], [], load_tok=_fake_load_tok, label_rule_fn=lr), "config.json sha256 differs")
        nc = root / "nc"
        _made_up_outs(nc, no_config=True)
        _expect(lambda: build([nc], [], load_tok=_fake_load_tok, label_rule_fn=lr), "no model_facts.config_sha256")
        h = root / "h"
        _made_up_outs(h, skip="OLMo-2-1B")
        _expect(lambda: build([h], [], load_tok=_fake_load_tok, label_rule_fn=lr), "text/OLMo-2-1B: no text pilot")
        _expect(lambda: build([a], ["text:gpt2"], load_tok=_fake_load_tok, label_rule_fn=lr), "not a prefix")

        def lr_bad(tok, f_):
            r = _fake_rules(tok)[f_]
            return dict(r, label_ids=[70, 71]) if f_ == "T2" else r
        _expect(lambda: build([a], [], load_tok=_fake_load_tok, label_rule_fn=lr_bad), "label rules differ")

        def lt_bad(repo):
            x = _fake_load_tok(repo)
            return x[0], dict(x[1], tokenizer_sha256="f" * 64)
        _expect(lambda: build([a], [], load_tok=lt_bad, label_rule_fn=lr), "tokenizer now differs")
        lm = C.stage_dir(a, "layers", "gpt2") / "meta.json"
        meta = _read_json(lm)
        meta["mode"] = "sealed"
        lm.write_text(json.dumps(meta), encoding="ascii")
        _expect(lambda: build([a], [], load_tok=_fake_load_tok, label_rule_fn=lr), "sha256 differs from DONE.json")
    print("refusals ok: B3 dtype disagreement, weights mismatch, a config.json sha256 differing between stages or "
          "missing (S2), a dropped required model (cut instead works), a missing pilot, a cut out of order, label "
          "rules or tokenizer changed since the pilot, an edited meta")
    print("selftest PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tvi_build_table: the sealed per-model table from pilot outputs")
    ap.add_argument("--pilot-out", action="append", default=None, metavar="OUT",
                    help="a pilot OUT folder (text/, layers/, d2/); repeatable, a later one wins per stage and model")
    ap.add_argument("--cut", default="", help="comma list, a prefix of the cut order")
    ap.add_argument("--table", default=None, help=f"output path (default: {C.SEALED_TABLE_NAME} in this folder)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    try:
        if a.selftest:
            return selftest()
        if not a.pilot_out:
            ap.error("give --pilot-out OUT (or --selftest)")
        cut = [x for x in a.cut.split(",") if x]
        table = build([Path(p) for p in a.pilot_out], cut)
        path = Path(a.table) if a.table else HERE / C.SEALED_TABLE_NAME
        sha = write_table(table, path)
        print(f"[table] {path.name}: {len(table['text_keys'])} text models, cut {cut}, sha256 {sha}", flush=True)
        for k, r in table["models"].items():
            print(f"[table] {k:<19} text {'y' if r['text_arm'] else 'n'} {r['text_dtype'] or '-':<8} "
                  f"batch {r['text_batch']} uncached {r['uncached']} loader "
                  f"{','.join(v['loader'] for v in r['loader'].values())} steer "
                  f"{r['steer']['batch'] if r['steer'] else '-'}", flush=True)
        return 0
    except C.TviError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2 if str(e).startswith("refusing to overwrite") else 1


if __name__ == "__main__":
    sys.exit(main())
