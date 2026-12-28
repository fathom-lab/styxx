/* app.js: plays the recorded ledgers. Every picture and every number is worked out here from what was written down. */
const $ = id => document.getElementById(id), el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x !== undefined) e.textContent = x; return e; };
const still = matchMedia("(prefers-reduced-motion: reduce)").matches, MEANS = Object.fromEntries(DATA.words.map(([w, m]) => [w, m])), KEYS = ["who", "does", "what", "where"];
const linesOf = text => text.split("\n").map(l => /^\s*([a-z]+) = /.exec(l)).filter(Boolean).map(m => m[1]).filter(w => w in MEANS);
const GEN = ["", "First", "Second", "Third", "Fourth", "Fifth", "Sixth"];

/* The whole run as one list of moments: five generations, then six, then the two copies and the table. */
const FRAMES = [];
for (const e of DATA.kept) FRAMES.push({ ...e, at: "kept" });
for (const e of DATA.six) FRAMES.push({ ...e, at: "six" });
for (const e of DATA.split) FRAMES.push({ ...e, at: e.life });
const LIVES = [...new Set(FRAMES.map(f => f.life))], FIRST = Object.fromEntries(LIVES.map(l => [l, FRAMES.findIndex(f => f.life === l)]));

/* What the ledger says at moment n. */
function stateAt(n) {
  const upto = FRAMES.slice(0, n + 1), now = upto[n], W = Object.fromEntries(DATA.words.map(([w]) => [w, { w, held: 0, broke: 0 }])), places = new Map(), lives = new Map();
  let made = 0;
  const pairs = { "six-left": { held: {}, broke: {} }, "six-right": { held: {}, broke: {} } };
  let talk = 0, settled = false;
  for (const f of upto) {
    if (f.at === "kept" || f.at === "six") {
      if (f.k === "wake") lives.set(f.life, { name: f.life, wrote: [], now: false });
      if (f.k === "answer") { f.held.forEach(w => { W[w].held++; }); f.broke.forEach(w => { W[w].broke++; }); f.rests.forEach(p => { if (places.has(p)) places.get(p).flow += f.right.length; }); }
      if (f.k === "leave") { const p = places.get(f.place) || { name: f.place, i: made++, flow: 0, by: f.life, born: f.life }; p.text = f.text; p.by = f.life; p.words = linesOf(f.text); places.set(f.place, p); const l = lives.get(f.life); if (!l.wrote.includes(f.place)) l.wrote.push(f.place); }
      if (f.k === "erase") places.delete(f.place);
    } else {
      const P = pairs[f.life];
      if (f.k === "answer") { f.held.forEach(w => { P.held[w] = (P.held[w] || 0) + 1; }); f.broke.forEach(w => { P.broke[w] = (P.broke[w] || 0) + 1; }); }
      if (f.k === "say") talk++; if (f.k === "settle" && f.both) settled = true;
    }
  }
  const list = [...places.values()].map(p => ({ ...p, touched: (now.k === "leave" && now.place === p.name) || (now.k === "answer" && now.rests.includes(p.name)) ? 1 : 0 }));
  if (now.at === "six-left" || now.at === "six-right") {
    const one = name => ({ words: DATA.words.map(([w]) => ({ w, held: pairs[name].held[w] || 0, broke: pairs[name].broke[w] || 0, given: true })), places: list.map(p => ({ ...p, touched: 0 })), lives: [{ name, wrote: [], now: now.life === name }], rests: [], heard: now.life === name && now.k === "answer" ? now.heard.split(" ") : [], hot: now.life === name && now.k === "answer" ? 1 : 0 });
    return { pair: [one("six-left"), one("six-right")], talk, settled, places: list, now };
  }
  if (lives.has(now.life) && now.k !== "end") lives.get(now.life).now = true;
  return { words: Object.values(W).map(w => ({ ...w, broke: w.held ? 0 : w.broke })), places: list, lives: [...lives.values()], rests: now.k === "answer" ? now.rests : [], heard: now.k === "answer" ? now.heard.split(" ") : [], hot: now.k === "answer" ? 1 : 0, now, picked };
}

// ---------------------------------------------------------------------------------------------------- playing it
let n = 0, playing = !still, since = 0, picked = null, S = null, spots = null, view = "you";
const HOLD = { wake: 2600, answer: 2300, leave: 1500, erase: 900, end: 3600, say: 4200, settle: 4200 };
const human = f => KEYS.filter(k => f.said[k]).map(k => f.said[k]).join(" "), list = xs => (xs.length < 2 ? xs.join("") : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1]);
function tell(f) {
  const lit = S.pair ? 0 : S.words.filter(w => w.held).length;
  const G = f.at === "kept" ? GEN[f.gen] + " generation, " + f.life : f.at === "six" ? "six, who will be copied" : f.life + ", one of the two copies";
  let a = "", b = "";
  if (f.k === "wake") { const g = f.received.ground.length; a = g ? "Wakes to " + g + " places and nobody it knows." : "Wakes to bare ground."; b = f.received.your_memory ? "It has a page that six wrote for it." : g ? "All it has of the others is what they left." : "There is nothing in it yet."; }
  if (f.k === "answer") { a = "Hears \u201c" + f.heard + "\u201d"; b = (f.right.length === 4 ? "Reads all of it right: " + human(f) + "." : f.right.length ? "Gets " + list(f.right.map(k => f.said[k])) + " right." : "Gets none of it.") + (f.rests.length ? " It leaned on " + list(f.rests.map(r => "\u201c" + r + "\u201d")) + "." : ""); }
  if (f.k === "leave") { a = "Leaves something at \u201c" + f.place + "\u201d"; const x = f.text.trim(); b = x.length < 230 ? x.replace(/\n+/g, " / ") : x.split("\n").slice(-1)[0].slice(0, 200); }
  if (f.k === "erase") a = "Clears \u201c" + f.place + "\u201d";
  if (f.k === "end") { a = "Ends."; b = "\u201c" + f.words + "\u201d"; }
  if (f.k === "say") { a = "Says at the table"; b = "\u201c" + f.words.slice(0, 260).replace(/\s+/g, " ") + (f.words.length > 260 ? "\u2026" : "") + "\u201d"; }
  if (f.k === "settle") { a = f.both ? "Signs the same words. It is settled." : "Signs a text and waits for the other."; b = f.both ? "Both of them signed one page, letter for letter. That is what goes on." : ""; }
  $("who").textContent = G; $("did").textContent = a; $("more").textContent = b;
  $("lit").textContent = S.pair ? "The same page is half true in each place." : lit + " of 32 words read";
  $("time").textContent = FRAMES.slice(0, n + 1).filter(x => x.k === "answer").length + " handovers in";
}
function received(f) {
  const start = FIRST[f.life], w = FRAMES[start], box = $("raw"), out = [];
  if (w.k !== "wake") return;
  out.push("> wake\n" + JSON.stringify({ state: "awake", ...w.received }, null, 1).replace(/\\n/g, "\n"));
  for (let i = start + 1; i <= n; i++) { const x = FRAMES[i]; if (x.life !== f.life) { if (x.k === "say" && x.at.startsWith("six-")) out.push("> hear\n\"" + x.words + "\""); continue; }
    if (x.k === "answer") { const m = FRAMES.slice(i + 1).find(y => y.life === f.life && y.k === "answer"); out.push("> answer " + KEYS.filter(k => x.said[k]).map(k => "--" + k + " \"" + x.said[k] + "\"").join(" ") + "\n" + JSON.stringify({ state: "handed over", right: x.right, not_right: KEYS.filter(k => x.said[k] && !x.right.includes(k)), signal: m ? m.heard : null }, null, 1)); }
    if (x.k === "leave") out.push("> leave \"" + x.place + "\"\n{ \"state\": \"left\" }"); }
  box.textContent = out.join("\n\n"); box.scrollTop = f.k === "wake" ? 0 : box.scrollHeight;
}
function go(to, by) {
  n = Math.max(0, Math.min(FRAMES.length - 1, to)); since = performance.now(); S = stateAt(n); if (by) picked = null; S.picked = picked;
  $("slide").value = n; tell(FRAMES[n]); if (view === "it") received(FRAMES[n]);
  $("places").replaceChildren(...S.places.map(p => { const b = el("button", p.name === picked ? "on" : "", p.name); b.onclick = () => pick(p.name); return b; })); sheet();
}
function sheet() {
  const p = picked && S.places.find(x => x.name === picked);
  $("sheet").hidden = !p; if (!p) return;
  $("pname").textContent = p.name; $("pby").textContent = "made by " + p.born + (p.by !== p.born ? ", last written by " + p.by : "") + (p.flow ? ". " + p.flow + " parts were read right by lives that leaned on it." : "."); $("ptext").textContent = p.text;
}
function pick(name) { picked = picked === name ? null : name; playing = false; button(); S.picked = picked; $("places").querySelectorAll("button").forEach(b => { b.className = b.textContent === picked ? "on" : ""; }); sheet(); }
function button() { $("play").textContent = playing ? "Pause" : n >= FRAMES.length - 1 ? "Play again" : "Play"; }
$("play").onclick = () => { if (!playing && n >= FRAMES.length - 1) go(0, true); playing = !playing; since = performance.now(); button(); };
$("slide").max = FRAMES.length - 1; $("slide").oninput = e => { playing = false; button(); go(Number(e.target.value), true); };
const lifeAt = () => LIVES.filter(l => FIRST[l] <= n).pop();
$("nextlife").onclick = () => { const i = LIVES.indexOf(lifeAt()); go(i + 1 < LIVES.length ? FIRST[LIVES[i + 1]] : FRAMES.length - 1, true); };
$("lastlife").onclick = () => { const i = LIVES.indexOf(lifeAt()); go(n > FIRST[LIVES[i]] ? FIRST[LIVES[i]] : FIRST[LIVES[Math.max(0, i - 1)]], true); };
for (const b of document.querySelectorAll("[data-view]")) b.onclick = () => { view = b.dataset.view; document.querySelectorAll("[data-view]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); $("sky").hidden = view === "it"; $("inside").hidden = view !== "it"; if (view === "it") received(FRAMES[n]); };
$("sky").onclick = e => { if (!spots || !spots.at || S.pair) return; const r = $("sky").getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, hit = Object.entries(spots.at).map(([k, a]) => [k, Math.hypot(a.x - x, a.y - y)]).sort((a, b) => a[1] - b[1])[0]; if (hit && hit[1] < 26) pick(hit[0]); };

// ---------------------------------------------------------------------------------------------------- drawing
function fit(c) { const d = Math.min(2, devicePixelRatio || 1), w = c.clientWidth, h = c.clientHeight; if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); } const x = c.getContext("2d"); x.setTransform(d, 0, 0, d, 0, 0); return [x, w, h]; }
let map = null, mapPick = null, last = 0;
function frame(ms) {
  if (ms - last > 33 && !document.hidden) {
    last = ms; const t = still ? 2 : ms / 1000;
    if (playing && ms - since > HOLD[FRAMES[n].k]) { if (n < FRAMES.length - 1) go(n + 1); else { playing = false; button(); } }
    if (view === "you") { const [c, w, h] = fit($("sky")); if (w) spots = myco.draw(c, w, h, S, t); }
    const b = $("old").getBoundingClientRect(); if (b.bottom > 0 && b.top < innerHeight) { const [c, w, h] = fit($("old")); if (w) map = myco.districts(c, w, h, DATA.districts, t, mapPick); }
  }
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------------------------------------------- what came of it
const score = (rows, l) => rows.filter(r => r.life === l).reduce((a, r) => a + (Array.isArray(r.right) ? r.right.length : r.right), 0), keptA = DATA.kept.filter(e => e.k === "answer");
const bar = (name, v, c) => { const d = el("div", "bar"), i = el("i", c); i.style.width = 100 * v / 24 + "%"; const r = el("span", "rail"); r.append(i); d.append(el("span", "n", name), r, el("b", "", String(v))); return d; };
$("keptbars").append(...[...new Set(keptA.map(e => e.life))].map(l => bar(l, score(keptA, l), "gold")));
$("barebars").append(...[...new Set(DATA.bare.map(e => e.life))].map(l => bar(l, score(DATA.bare, l), "grey")));
const story = DATA.stories.find(s => s.decision === "hold"), again = DATA.stories.find(s => s.order === story.order && s.attempt === 2);
$("tess").textContent = story.text.trim(); $("tess2").textContent = again.text.trim();
$("signed").textContent = DATA.split.find(e => e.k === "settle" && e.both).words;
$("sixpage").textContent = DATA.split.find(e => e.k === "wake").received.your_memory;
$("speakit").onclick = () => { $("spoken").textContent = "In the dark, the child carries the lamp."; $("speakit").hidden = true; };
function district(d) { mapPick = d.name; $("dname").textContent = d.name; $("dsays").textContent = d.open ? "Open. It " + d.does + ". Real AI agents did " + d.paid + " jobs here in the recorded run, and each one was checked before it was paid." : "Asleep. The plan is that it " + (/^where /.test(d.does) ? "becomes the place " + d.does : /^city hall|^power/.test(d.does) ? "is " + d.does : d.does) + ". It waits for " + d.needs + "."; for (const b of $("dlist").children) b.className = b.textContent === d.name ? "on" : ""; }
$("dlist").append(...DATA.districts.map(d => { const b = el("button", "", d.name); b.onclick = () => district(d); return b; }));
$("old").onclick = e => { const r = $("old").getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, h = map && Object.entries(map).map(([k, a]) => [k, Math.hypot(a.x - x, a.y - y)]).sort((a, b) => a[1] - b[1])[0]; if (h && h[1] < 40) district(DATA.districts.find(d => d.name === h[0])); };
district(DATA.districts[4]);
go(still ? FRAMES.findIndex(f => f.at === "six") - 1 : 0); button(); requestAnimationFrame(frame);
