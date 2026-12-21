/* styxx site. Three small things, all local to this page:
 *   1. copy buttons on the install commands;
 *   2. the playground, which hands the two text boxes to the JavaScript port of the diff gate
 *      (diffgate.js, copied at build time from web/gate/diffgate.js) and prints what it returns;
 *   3. the receipt drawer: tap a dotted number to see the line of the repository it was copied from.
 * It sends nothing. The only request it makes is for receipts.json, from this same site. */
"use strict";

(function () {
  const $ = (id) => document.getElementById(id);
  const REPO = "https://github.com/fathom-lab/styxx/blob/main/";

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

  /* 2. the playground */
  const summary = $("summary"), diff = $("diff"), out = $("out"), run = $("run"), reset = $("reset");
  if (summary && diff && out && run && reset) {
    const built = { summary: summary.value, diff: diff.value, out: out.cloneNode(true) };
    const MARK = { VERIFIED: "[ok ]", CONTRADICTED: "[CONTRADICTED]", UNCHECKABLE: "[ ? ]" };
    const TONE = { VERIFIED: "ok", CONTRADICTED: "bad", UNCHECKABLE: "unk" };

    const row = (cls, parts) => {
      const div = document.createElement("div");
      div.className = cls;
      for (const [text, tone] of parts) {
        if (tone === null) { div.append(text); continue; }
        const s = document.createElement("span");
        if (tone) s.className = tone;
        s.textContent = text;
        div.append(s, " ");
      }
      return div;
    };
    const note = (text, tone) => row("ln note" + (tone ? " " + tone : ""), [[text, null]]);

    const show = (rows) => { out.replaceChildren(...rows); };

    run.addEventListener("click", () => {
      const G = globalThis.styxxDiffgateJS;
      if (!G || typeof G.gateDiffText !== "function") {
        show([note("the gate did not load in this browser. run it yourself:  pip install styxx && python -m styxx.diffgate --demo", "unk")]);
        return;
      }
      let g;
      try { g = G.gateDiffText(summary.value, diff.value); }
      catch (e) { show([note("the gate stopped on this input: " + String(e && e.message || e), "bad")]); return; }

      const rows = [];
      if (!summary.value.trim()) rows.push(note("the summary is empty, so there is nothing to read."));
      for (const c of g.claims) {
        rows.push(row("ln", [[MARK[c.verdict], TONE[c.verdict]], [String(c.kind), "k"], [String(c.why), "why"]]));
      }
      if (!g.measured) rows.push(note("UNMEASURED  this gate did not run: " + g.why_unmeasured, "unk"));
      const nc = g.claims.filter((c) => c.verdict === "CONTRADICTED").length;
      const nu = g.claims.filter((c) => c.verdict === "UNCHECKABLE").length;
      rows.push(row("ln sum" + (g.verdict === "PASS" ? "" : " bad"), [[g.verdict + "  claims=" + g.claims.length +
        " contradicted=" + nc + " uncheckable=" + nu + " uncovered_sentences=" + g.uncovered_sentences, null]]));
      if (g.sentences_total) {
        rows.push(note("never read: " + g.uncovered_sentences + " of " + g.sentences_total +
          " sentences — prose outside the closed template set is not judged"));
      }
      if (!g.claims.length) rows.push(note("no diff-shaped claims found — silence is scope, not weakness"));
      show(rows);
    });

    reset.addEventListener("click", () => {
      summary.value = built.summary;
      diff.value = built.diff;
      out.replaceChildren(...Array.from(built.out.cloneNode(true).childNodes));
    });

    const keyRun = (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") run.click(); };
    summary.addEventListener("keydown", keyRun);
    diff.addEventListener("keydown", keyRun);
  }

  /* 3. receipts */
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

    document.querySelectorAll(".n[data-r]").forEach((el) => {
      el.tabIndex = 0;
      el.setAttribute("role", "button");
      el.setAttribute("aria-label", el.textContent + ", show the line this was copied from");
      el.addEventListener("click", () => open(el.dataset.r));
      el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(el.dataset.r); } });
    });
    dClose.addEventListener("click", () => { drawer.hidden = true; });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") drawer.hidden = true; });
  }
})();
