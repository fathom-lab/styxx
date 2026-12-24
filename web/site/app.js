/* styxx site. Everything here is local to this page:
 *   1. copy buttons on the install commands;
 *   2. the crossing: the river under the logo, drawn in text. It carries the claims of the built
 *      example across, and marks each with the verdict the port of the gate returns for it;
 *   3. the playground, which hands the two text boxes to the JavaScript port of the diff gate
 *      (diffgate.js, copied at build time from web/gate/diffgate.js) and prints what it returns;
 *   4. the receipt drawer: tap a dotted number to see the line of the repository it was copied from;
 *   5. the rail and the progress line, which show how far down the page you are;
 *   6. sections easing in as they come into view.
 * It sends nothing. The only request it makes is for receipts.json, from this same site. */
"use strict";

/* The crossing as a function of time: claims [{kind, verdict}] -> rows of [text, tone] segments.
 * It touches no page, so a terminal can print a frame of it (see web/site/README.md). */
const CROSS_MARK = { VERIFIED: "ok", CONTRADICTED: "CONTRADICTED", UNCHECKABLE: "?" };
const CROSS_TONE = { VERIFIED: "ok", CONTRADICTED: "bad", UNCHECKABLE: "unk" };

function crossingWater(x, y, t) {
  const v = Math.sin(x * 0.19 - t * 0.9 + y * 1.3) + Math.sin(x * 0.07 - t * 0.35 + y * 0.6) +
    Math.sin((x + y * 4) * 0.11 - t * 0.2);
  return v > 2.1 ? "≈" : v > 1.35 ? "~" : v > 1.05 ? "·" : " ";
}

function crossingFrame(t, cols, claims, ripples) {
  const rows = 3 + claims.length * 2;
  const gate = Math.floor(cols / 2) - 1;
  const rings = (ripples || []).filter((r) => t - r.t >= 0 && t - r.t < 2.6);
  const grid = [];
  for (let y = 0; y < rows; y++) {
    const cells = new Array(cols);
    for (let x = 0; x < cols; x++) {
      if (y < 2) { cells[x] = [" ", null]; continue; }
      let cell = [crossingWater(x, y, t), "w"];
      for (const r of rings) {                                           // a touch on the water spreads as a ring
        const far = Math.hypot(x - r.x, (y - r.y) * 2.1), edge = (t - r.t) * 11;
        if (Math.abs(far - edge) < 1.1) cell = [far < edge ? "~" : "≈", "rip"];
      }
      cells[x] = cell;
    }
    grid.push(cells);
  }
  const put = (y, x, text, tone) => {
    for (let i = 0; i < text.length; i++) {
      const c = x + i;
      if (c >= 0 && c < cols) grid[y][c] = [text[i], tone];
    }
  };
  const near = "the claim", far = "the evidence", mid = "the gate";
  put(0, 1, near, "lab");
  put(0, cols - far.length - 1, far, "lab");
  if (cols >= near.length + far.length + mid.length + 8) put(0, gate + 1 - Math.floor(mid.length / 2), mid, "gate");
  for (let x = 0; x < cols; x++) grid[1][x] = ["─", "rule"];
  const hit = new Array(rows).fill(false);

  claims.forEach((c, i) => {
    const y = 3 + i * 2;
    const mark = CROSS_MARK[c.verdict] || "?";
    const kind = String(c.kind);
    const lap = cols + kind.length + mark.length + 8;
    const speed = 5.2 + (i % 3) * 0.9;
    const head = Math.floor((t * speed + i * lap * 0.37) % lap);       // the column after the label's last letter
    const start = head - kind.length;
    if (start > gate + 1) {                                              // past the gate: the mark comes out after it
      const x0 = start - mark.length - 1;
      put(y, x0 - 1, " ".repeat(head - x0 + 2), null);
      put(y, x0, mark, CROSS_TONE[c.verdict] || "unk");
      put(y, start, kind, "done");
      hit[y] = x0 <= gate + 2;
    } else {
      put(y, start - 1, " ".repeat(kind.length + 2), null);
      put(y, start, kind, "claim");
      hit[y] = head > gate;                                              // the label is under the gate now
    }
  });
  // the gate stands in front of everything that passes it
  for (let y = 1; y < rows; y++) {
    const tone = hit[y] ? "hit" : "gate";
    grid[y][gate] = ["X", tone];
    grid[y][gate + 1] = ["X", tone];
  }

  return grid.map((cells) => {
    const segs = [];
    for (const [ch, tone] of cells) {
      const last = segs[segs.length - 1];
      if (last && last[1] === tone) last[0] += ch; else segs.push([ch, tone]);
    }
    return segs;
  });
}

if (typeof module !== "undefined" && module.exports) module.exports = { crossingFrame };

if (typeof document !== "undefined") (function () {
  const $ = (id) => document.getElementById(id);
  const REPO = "https://github.com/fathom-lab/styxx/blob/main/";
  const calm = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const gateOf = () => {
    const G = globalThis.styxxDiffgateJS;
    return G && typeof G.gateDiffText === "function" ? G : null;
  };
  document.documentElement.classList.add("js");

  /* 1. copy */
  document.querySelectorAll(".cmd[data-copy]").forEach((box) => {
    const btn = box.querySelector(".copy");
    if (!btn) return;
    btn.addEventListener("click", () => {
      const done = (word) => { btn.textContent = word; setTimeout(() => { btn.textContent = "copy"; }, 1400); };
      try {
        navigator.clipboard.writeText(box.dataset.copy).then(() => done("copied"), () => done("select it"));
      } catch (e) { done("select it"); }
    });
  });

  const summary = $("summary"), diff = $("diff"), out = $("out"), run = $("run"), reset = $("reset");

  /* 2. the crossing */
  const scene = $("scene");
  if (scene && summary && diff) {
    let claims = null;
    try {
      const G = gateOf();
      if (G) claims = G.gateDiffText(summary.value, diff.value).claims.map((c) => ({ kind: c.kind, verdict: c.verdict }));
    } catch (e) { claims = null; }

    if (claims && claims.length) {
      const probe = document.createElement("span");
      probe.textContent = "XXXXXXXXXXXXXXXXXXXX";
      let cols = 0, timer = null, seen = true, t0 = Date.now(), wide = 0;
      const ripples = [];

      const measure = () => {
        scene.replaceChildren(probe);
        const w = probe.getBoundingClientRect().width / 20;
        wide = w;
        const room = scene.clientWidth;
        cols = w > 0 && room > 0 ? Math.max(30, Math.min(160, Math.floor(room / w))) : 0;
      };
      const draw = () => {
        if (!cols) return;
        const t = calm ? 6.5 : (Date.now() - t0) / 1000;
        const frag = document.createDocumentFragment();
        crossingFrame(t, cols, claims, ripples).forEach((segs, i) => {
          if (i) frag.append("\n");
          for (const [text, tone] of segs) {
            if (!tone) { frag.append(text); continue; }
            const s = document.createElement("span");
            s.className = "s-" + tone;
            s.textContent = text;
            frag.append(s);
          }
        });
        scene.replaceChildren(frag);
      };
      const tick = () => {
        const want = seen && !document.hidden && !calm;
        if (want && !timer) timer = setInterval(draw, 90);
        if (!want && timer) { clearInterval(timer); timer = null; }
      };
      const fit = () => { measure(); draw(); };

      fit();
      if (cols) {
        scene.classList.add("live");
        addEventListener("resize", fit);
        document.addEventListener("visibilitychange", tick);
        if (typeof IntersectionObserver === "function") {
          new IntersectionObserver((es) => { seen = es[es.length - 1].isIntersecting; tick(); }).observe(scene);
        }
        tick();
        scene.addEventListener("pointerdown", (e) => {
          if (calm || !wide) return;
          const box = scene.getBoundingClientRect();
          const rows = 3 + claims.length * 2;
          ripples.push({ x: (e.clientX - box.left) / wide, y: (e.clientY - box.top) / (box.height / rows), t: (Date.now() - t0) / 1000 });
          if (ripples.length > 6) ripples.shift();
        });
      }
    }
  }

  /* 3. the playground */
  if (summary && diff && out && run && reset) {
    const built = { summary: summary.value, diff: diff.value, out: out.cloneNode(true) };
    const MARK = { VERIFIED: "[ok ]", CONTRADICTED: "[CONTRADICTED]", UNCHECKABLE: "[ ? ]" };
    const TONE = { VERIFIED: "ok", CONTRADICTED: "bad", UNCHECKABLE: "unk" };
    const PRESET = {
      built: built.summary,
      backed: "Modified src/retry.py. Modified config/settings.yml. Created tests/test_retry.py. Adds function retry_once. Added 1 test. 3 files changed.",
      withheld: "Tightened the retry logic. Deleted config/settings.yml. Adds class RetryPolicy. 2 files changed.",
      prose: "Made the retry path sturdier and tidied the settings. Should be good to merge.",
    };

    const el = (tag, cls, text) => {
      const n = document.createElement(tag);
      if (cls) n.className = cls;
      if (text !== undefined) n.textContent = text;
      return n;
    };
    const note = (text, tone) => el("div", "ln note" + (tone ? " " + tone : ""), text);
    const show = (rows) => {
      out.classList.remove("fresh");
      out.replaceChildren(...rows);
      void out.offsetWidth;
      out.classList.add("fresh");
    };

    const read = () => {
      const G = gateOf();
      if (!G) {
        show([note("the gate did not load in this browser. run it yourself:  pip install styxx && python -m styxx.diffgate --demo", "unk")]);
        return;
      }
      let g;
      try { g = G.gateDiffText(summary.value, diff.value); }
      catch (e) { show([note("the gate stopped on this input: " + String(e && e.message || e), "bad")]); return; }

      const rows = [];
      if (!summary.value.trim()) rows.push(note("the summary is empty, so there is nothing to read."));
      for (const c of g.claims) {
        const row = el("div", "ln");
        const body = el("span", "body");
        if (c.text) body.append(el("span", "said", String(c.text)));
        body.append(el("span", "why", String(c.why)));
        row.append(el("span", TONE[c.verdict], MARK[c.verdict]), " ", el("span", "k", String(c.kind)), " ", body);
        rows.push(row);
      }
      for (const s of g.uncovered_texts || []) {
        const row = el("div", "ln unread");
        const body = el("span", "body");
        body.append(el("span", "said", String(s)));
        row.append(el("span", "", "(not read)"), " ", el("span", "k", ""), " ", body);
        rows.push(row);
      }
      if (!g.measured) rows.push(note("UNMEASURED  this gate did not run: " + g.why_unmeasured, "unk"));
      const nc = g.claims.filter((c) => c.verdict === "CONTRADICTED").length;
      const nu = g.claims.filter((c) => c.verdict === "UNCHECKABLE").length;
      rows.push(el("div", "ln sum" + (g.verdict === "PASS" ? " ok" : " bad"), g.verdict + "  claims=" + g.claims.length +
        " contradicted=" + nc + " uncheckable=" + nu + " uncovered_sentences=" + g.uncovered_sentences));
      if (g.sentences_total) {
        rows.push(note("never read: " + g.uncovered_sentences + " of " + g.sentences_total +
          " sentences — prose outside the closed template set is not judged"));
      }
      if (!g.claims.length) rows.push(note("no diff-shaped claims found — silence is scope, not weakness"));
      show(rows);
    };

    run.addEventListener("click", read);

    const chips = Array.from(document.querySelectorAll("#presets .chip"));
    const light = (name) => chips.forEach((c) => c.classList.toggle("on", c.dataset.preset === name));
    const putBack = () => {
      summary.value = built.summary;
      diff.value = built.diff;
      out.classList.remove("fresh");
      out.replaceChildren(...Array.from(built.out.cloneNode(true).childNodes));
      light("built");
    };
    reset.addEventListener("click", putBack);

    const presets = $("presets");
    if (presets && gateOf()) {
      presets.hidden = false;
      chips.forEach((chip) => chip.addEventListener("click", () => {
        const name = chip.dataset.preset;
        if (name === "built") { putBack(); return; }
        summary.value = PRESET[name];
        diff.value = built.diff;
        light(name);
        read();
      }));
    }

    const keyRun = (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") read(); };
    summary.addEventListener("keydown", keyRun);
    diff.addEventListener("keydown", keyRun);
    summary.addEventListener("input", () => light(""));
  }

  /* 3b. the toy: a word sent as distances, on made-up points. It is not the lab's code. */
  const toy = $("toy"), toyOut = $("toy-out"), toyWords = $("toy-words");
  if (toy && toyOut && toyWords) {
    const WORDS = ["river", "coin", "ferry", "lamp", "salt", "glass", "wolf", "thread", "harbor", "bell", "moss", "ink"];
    const ANCHORS = 12, DIM = 24;
    const rng = (seed) => () => {                       // a small seeded generator, so the toy repeats itself
      seed = (seed + 0x6D2B79F5) | 0;
      let v = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      v = (v + Math.imul(v ^ (v >>> 7), 61 | v)) ^ v;
      return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
    };
    const gauss = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185307179586 * r());
    const cloud = (r, rows) => Array.from({ length: rows }, () => Array.from({ length: DIM }, () => gauss(r)));
    const total = ANCHORS + WORDS.length;
    const sender = cloud(rng(11), total);
    const spin = (() => {                               // a rotation: the receiver's axes are not the sender's
      const m = cloud(rng(23), DIM);
      for (let i = 0; i < DIM; i++) {
        for (let j = 0; j < i; j++) {
          let dot = 0;
          for (let k = 0; k < DIM; k++) dot += m[i][k] * m[j][k];
          for (let k = 0; k < DIM; k++) m[i][k] -= dot * m[j][k];
        }
        const len = Math.hypot(...m[i]);
        for (let k = 0; k < DIM; k++) m[i][k] /= len;
      }
      return m;
    })();
    const NOISE = { same: 0, near: 0.45, far: 1.3 };
    const receiverFor = (gap) => {
      if (gap === "none") return cloud(rng(47), total);
      const r = rng(31), s = NOISE[gap];
      return sender.map((row) => spin.map((axis) => {
        let v = 0;
        for (let k = 0; k < DIM; k++) v += row[k] * axis[k];
        return 1.7 * v + s * gauss(r);
      }));
    };
    const profiles = (pts) => {                         // each word as its distances to the anchors
      const mean = Array.from({ length: DIM }, (_, k) => pts.slice(0, ANCHORS).reduce((a, row) => a + row[k], 0) / ANCHORS);
      const unit = pts.map((row) => {
        const c = row.map((v, k) => v - mean[k]);
        const len = Math.hypot(...c) || 1;
        return c.map((v) => v / len);
      });
      return unit.slice(ANCHORS).map((w) => unit.slice(0, ANCHORS).map((a) => Math.hypot(...w.map((v, k) => v - a[k]))));
    };
    const fit = (x, y) => {
      const n = x.length, mx = x.reduce((a, b) => a + b, 0) / n, my = y.reduce((a, b) => a + b, 0) / n;
      let sxy = 0, sxx = 0, syy = 0;
      for (let i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; syy += (y[i] - my) ** 2; }
      return sxy / Math.sqrt(sxx * syy || 1);
    };
    const shuffled = (() => {
      const r = rng(59), order = Array.from({ length: ANCHORS }, (_, i) => i);
      for (let i = ANCHORS - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
      return order;
    })();

    const state = { word: 2, gap: "same", dict: "right" };
    const line = (label, parts) => {
      const row = document.createElement("div");
      row.className = "ln toyln";
      const l = document.createElement("span");
      l.textContent = label;
      const body = document.createElement("span");
      body.className = "body";
      for (const [text, cls] of parts) {
        const s = document.createElement("span");
        if (cls) s.className = cls;
        if (cls === "bars") for (const h of text) { const b = document.createElement("i"); b.className = "h" + h; s.append(b); }
        else s.textContent = text;
        body.append(s, " ");
      }
      row.append(l, " ", body);
      return row;
    };
    const play = () => {
      const message = profiles(sender)[state.word];
      const heard = state.dict === "right" ? message : shuffled.map((i) => message[i]);
      const scored = profiles(receiverFor(state.gap)).map((p, i) => [fit(heard, p), i]).sort((a, b) => b[0] - a[0]);
      const lo = Math.min(...message), hi = Math.max(...message);
      const heights = message.map((v) => 1 + Math.round(7 * (v - lo) / (hi - lo || 1)));
      const right = scored[0][1] === state.word;
      const rows = [
        line("sender", [["holds", "why"], ["\u201c" + WORDS[state.word] + "\u201d", "k"], ["and keeps it.", "why"]]),
        line("message", [[heights, "bars"], ["its distances to the anchor words, and nothing else", "why"]]),
        line("receiver", [["picks", "why"], ["\u201c" + WORDS[scored[0][1]] + "\u201d", "k"], ["fit " + scored[0][0].toFixed(2), "why"],
          [right ? "the word crossed" : "missed: the sender held \u201c" + WORDS[state.word] + "\u201d", right ? "ok" : "bad"]]),
        line("", [["then", "why"], ["\u201c" + WORDS[scored[1][1]] + "\u201d", "why"], ["fit " + scored[1][0].toFixed(2), "why"]]),
        line("", [["then", "why"], ["\u201c" + WORDS[scored[2][1]] + "\u201d", "why"], ["fit " + scored[2][0].toFixed(2), "why"]]),
      ];
      toyOut.classList.remove("fresh");
      toyOut.replaceChildren(...rows);
      void toyOut.offsetWidth;
      toyOut.classList.add("fresh");
    };
    const group = (box, key, attr) => {
      const chips = Array.from(box.querySelectorAll(".chip"));
      chips.forEach((chip) => chip.addEventListener("click", () => {
        state[key] = attr === "word" ? Number(chip.dataset.word) : chip.dataset[attr];
        chips.forEach((c) => c.classList.toggle("on", c === chip));
        play();
      }));
    };
    WORDS.forEach((w, i) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip" + (i === state.word ? " on" : "");
      chip.dataset.word = String(i);
      chip.textContent = w;
      toyWords.append(chip);
    });
    group(toyWords, "word", "word");
    group($("toy-gap"), "gap", "gap");
    group($("toy-dict"), "dict", "dict");
    toy.hidden = false;
    play();
  }

  /* 4. receipts */
  const drawer = $("drawer"), dLink = $("drawer-link"), dQuote = $("drawer-quote"), dClose = $("drawer-close");
  if (drawer && dLink && dQuote && dClose) {
    let receipts = null;
    const load = () => receipts
      ? Promise.resolve(receipts)
      : fetch("receipts.json").then((r) => r.json()).then((j) => (receipts = j));
    const open = (key) => load().then((all) => {
      const r = all[key];
      if (!r) return;
      dLink.textContent = r.file;
      dLink.href = REPO + r.file;
      dQuote.textContent = r.quote;
      drawer.hidden = false;
    }).catch(() => { /* no receipts file: the number stays a number */ });

    document.querySelectorAll(".n[data-r]").forEach((n) => {
      n.tabIndex = 0;
      n.setAttribute("role", "button");
      n.setAttribute("aria-label", n.textContent + ", show the line this was copied from");
      n.addEventListener("click", () => open(n.dataset.r));
      n.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(n.dataset.r); } });
    });
    dClose.addEventListener("click", () => { drawer.hidden = true; });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") drawer.hidden = true; });
  }

  /* 5. the rail and the progress line */
  const rail = $("rail"), prog = $("prog");
  const stops = rail ? Array.from(rail.querySelectorAll("a")).map((a) => [a, $(a.getAttribute("href").slice(1))]).filter((p) => p[1]) : [];
  let queued = false;
  const place = () => {
    queued = false;
    const doc = document.documentElement;
    const span = doc.scrollHeight - innerHeight;
    const p = span > 0 ? Math.min(1, Math.max(0, scrollY / span)) : 0;
    if (prog) prog.style.transform = "scaleX(" + p.toFixed(4) + ")";
    if (rail) rail.style.setProperty("--at", (p * 100).toFixed(2) + "%");
    let here = null;
    for (const [a, target] of stops) {
      if (target.getBoundingClientRect().top <= innerHeight * 0.4) here = a;
    }
    for (const [a] of stops) a.classList.toggle("here", a === here);
  };
  const ask = () => { if (!queued) { queued = true; requestAnimationFrame(place); } };
  if (rail || prog) {
    addEventListener("scroll", ask, { passive: true });
    addEventListener("resize", ask);
    place();
  }

  /* 6. easing in */
  const easing = Array.from(document.querySelectorAll(".rv, .open"));
  if (calm || typeof IntersectionObserver !== "function") {
    easing.forEach((n) => n.classList.add("on"));
  } else {
    let heard = false;
    const io = new IntersectionObserver((es) => {
      heard = true;
      for (const e of es) if (e.isIntersecting) { e.target.classList.add("on"); io.unobserve(e.target); }
    }, { rootMargin: "0px 0px -8% 0px" });
    easing.forEach((n) => io.observe(n));
    // if the observer never reports, nothing may stay hidden
    setTimeout(() => { if (!heard) easing.forEach((n) => n.classList.add("on")); }, 1500);
  }
})();
