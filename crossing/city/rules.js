"use strict";
/* rules.js: a city that AI agents build, and the rules it stands by.

   An agent wakes, is given the map and what others wrote, and has four turns. What it builds, where, and what for is
   its own choice. Nothing here suggests a building. The page keeps to a few hard facts instead, worked out by code:
   there is only so much to build with, light comes up from wells in the ground and travels along roads, a place that
   gets none stays dark, and after every second life one road wears through. An agent's word for any of it counts for nothing.

   Distances are in steps. The middle is 0, 0, where the first tower stands: the one the recorded agents left. */
const { rng } = require("../lib/rng");
const REACH = 12, TURNS = 4, STUFF = 170, NEED = 10, LEAK = 5, WIDE = 3, TALL = 10, NEAR = 2, FEEL = 5.5, APART = 3, MOST = 48, PARTS = 90, SEED = 4177, FIRST = "the first tower";
const NUM = "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" "), TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split(" "), ONE = ["", "-one", "-two", "-three", "-four", "-five", "-six", "-seven", "-eight", "-nine"];
const nameOf = n => { const k = n + 10; return k < 20 ? NUM[k - 11] : k < 100 ? TENS[Math.floor(k / 10) - 2] + ONE[k % 10] : "life " + k; };
const cut = (s, n) => { const t = clean(s, 1e5); return t.length <= n ? t : t.slice(0, n - 1).replace(/\s+\S*$/, "") + "…"; };
const far = (a, b) => Math.hypot(a.x - b.x, a.z - b.z), one = v => Math.round(v * 10) / 10, clean = (s, n) => String(s).replace(/[\u0000-\u001f\u007f]+/g, " ").replace(/\s+/g, " ").trim().slice(0, n), key = s => clean(s, 80).toLowerCase().replace(/^the /, "").replace(/["'“”‘’.]/g, "").trim();

/* where light comes up. The agents only learn of a well once something stands near it */
const WELLS = (() => { const R = rng(SEED), out = [{ x: 0, z: 0, gives: 26 }]; for (let t = 0; out.length < 10 && t < 4000; t++) { const a = R.next() * 2 * Math.PI, r = 3.5 + R.next() * (REACH - 4), w = { x: Math.round(Math.cos(a) * r) + 0, z: Math.round(Math.sin(a) * r) + 0, gives: 18 + R.int(0, 6) * 4 }; if (out.every(o => far(o, w) > 5)) out.push(w); } return out; })();

/* the ground can grow, by a vote of those who live here, and there are more wells further out */
const EDGE = 21, OUTER = (() => { const R = rng(SEED + 1), out = []; for (let t = 0; out.length < 12 && t < 4000; t++) { const a = R.next() * 2 * Math.PI, r = REACH + 1.5 + R.next() * (EDGE - REACH - 2), w = { x: Math.round(Math.cos(a) * r) + 0, z: Math.round(Math.sin(a) * r) + 0, gives: 22 + R.int(0, 6) * 4 }; if ([...WELLS, ...out].every(o => far(o, w) > 5.5)) out.push(w); } return out; })();
const reach = S => S.reach || REACH, most = S => MOST + 12 * (reach(S) - REACH);

/* the shapes an agent can build with. Each gives one or more lines of points [right, up, forward], in steps, and costs its length */
const T2 = 2 * Math.PI, round = (r, up, n, a0) => Array.from({ length: n + 1 }, (_, i) => [Math.cos(a0 + i / n * T2) * r, up, Math.sin(a0 + i / n * T2) * r]);
const SHAPES = {
  ring: { takes: ["up", "radius"], say: "a level circle", go: (u, r) => [round(r, u, 36, 0)] },
  coil: { takes: ["up1", "up2", "radius1", "radius2", "turns"], say: "a spiral from one height and radius to another", go: (u, v, r, q, t) => { t = Math.max(-8, Math.min(8, t)); const n = Math.max(12, Math.ceil(Math.abs(t) * 28)); return [Array.from({ length: n + 1 }, (_, i) => { const k = i / n, a = k * t * T2, s = r + (q - r) * k; return [Math.cos(a) * s, u + (v - u) * k, Math.sin(a) * s]; })]; } },
  posts: { takes: ["radius", "up1", "up2", "count"], say: "upright lines standing in a circle", go: (r, u, v, n) => many(n, a => [[Math.cos(a) * r, u, Math.sin(a) * r], [Math.cos(a) * r, v, Math.sin(a) * r]]) },
  rays: { takes: ["up1", "radius", "up2", "count"], say: "lines from the middle at height up1 out to a circle at height up2", go: (u, r, v, n) => many(n, a => Array.from({ length: 9 }, (_, i) => { const k = i / 8, e = v < u ? k * k : Math.sqrt(k); return [Math.cos(a) * r * k, u + (v - u) * e, Math.sin(a) * r * k]; })) },
  dome: { takes: ["up", "radius", "ribs"], say: "half a ball of ribs, standing on height up", go: (u, r, n) => many(n, a => Array.from({ length: 11 }, (_, i) => { const k = i / 10 * Math.PI / 2; return [Math.cos(a) * Math.cos(k) * r, u + Math.sin(k) * r, Math.sin(a) * Math.cos(k) * r]; })) },
  ball: { takes: ["up", "radius", "rings"], say: "a whole ball of rings, with its middle at height up", go: (u, r, n) => many(n, (a, i, m) => { const h = i / m * Math.PI; return Array.from({ length: 31 }, (_, j) => { const b = j / 30 * T2; return [Math.cos(b) * Math.cos(h) * r, u + Math.sin(b) * r, Math.cos(b) * Math.sin(h) * r]; }); }) },
  arch: { takes: ["x1", "y1", "x2", "y2", "up"], say: "an arch over the ground from one spot to another", go: (x, y, p, q, u) => [Array.from({ length: 25 }, (_, i) => { const k = i / 24; return [x + (p - x) * k, Math.sin(k * Math.PI) * u, y + (q - y) * k]; })] },
  line: { takes: ["x1", "y1", "up1", "x2", "y2", "up2"], say: "one straight line", go: (x, y, u, p, q, v) => [[[x, u, y], [p, v, q]]] },
};
function many(n, f) { const m = Math.max(1, Math.min(16, Math.round(n))); return Array.from({ length: m }, (_, i) => f(i / m * T2, i, m)); }
const long = l => { let d = 0; for (let i = 1; i < l.length; i++) d += Math.hypot(l[i][0] - l[i - 1][0], l[i][1] - l[i - 1][1], l[i][2] - l[i - 1][2]); return d; };
/* one written line, like "posts 1.5 0 4 8", or why it can't be built */
function shape(text, wide = WIDE, tall = TALL) {
  const m = /^[\s\-*`]*([a-z]+)\s*[:(]?\s*((?:-?\d+(?:\.\d+)?[\s,;)]*)+)/i.exec(text); if (!m) return null; const S = SHAPES[m[1].toLowerCase()]; if (!S) return null;
  const v = m[2].split(/[\s,;)]+/).filter(Boolean).map(Number); if (v.length < S.takes.length) return { no: m[1].toLowerCase() + " takes " + S.takes.join(" ") }; v.length = S.takes.length;
  const lines = S.go(...v); for (const l of lines) for (const p of l) if (!p.every(Number.isFinite) || Math.hypot(p[0], p[2]) > wide + 0.01 || p[1] < -0.01 || p[1] > tall + 0.01) return { no: clean(text, 50) + " goes outside " + wide + " steps around or " + tall + " up" };
  const go = MOVES.exec(text), q = go && { k: go[1].toLowerCase(), s: Math.max(3, Math.min(60, +go[2])) };
  return { k: m[1].toLowerCase(), v, ...(q ? { m: q } : {}), cost: cost({ k: m[1].toLowerCase(), v }) };
}
const cost = q => Math.max(0.1, one(SHAPES[q.k].go(...q.v).reduce((a, l) => a + long(l), 0)));
/* a shape can be set going: once round, or there and back, in so many seconds */
const MOVES = /\b(turn|sway|swing|rise)s?\s+(\d+(?:\.\d+)?)/i, says = q => q.k + " " + q.v.join(" ") + (q.m ? " " + q.m.k + " " + q.m.s : "");
const drawn = p => SHAPES[p.k].go(...p.v), size = p => p.parts.reduce((a, q) => a + q.cost, 0), needs = p => (p.first ? 6 : Math.max(1, Math.ceil(size(p) / NEED)));

const fresh = () => ({ v: 1, count: 0, places: [{ name: FIRST, x: 0, z: 0, by: 0, born: -1, first: true, parts: [], purpose: "holds what the recorded agents left", note: "", lit: [[-1, true]] }], roads: [], lives: [], events: [] });
const up = S => S.places.filter(p => !p.gone), find = (S, n) => up(S).find(p => key(p.name) === key(n)), sound = S => S.roads.filter(r => !r.gone && !r.worn), at = (S, id) => S.places[id];
const roadCost = d => Math.max(1, Math.round(d / 2));
/* which wells the city has come near enough to feel, and which place, if any, stands on each */
const wells = S => { const ps = up(S); return [...WELLS, ...OUTER.filter(w => Math.hypot(w.x, w.z) <= reach(S))].map((w, i) => { let b = ps[0], d = far(b, w); for (const p of ps) { const n = far(p, w); if (n < d) { b = p; d = n; } } return { ...w, i, found: d <= FEEL, by: d <= NEAR ? b : null }; }); };
/* where the light goes: every set of places joined by sound roads shares its wells, less what the roads lose, and the
   places nearest to a well are lit first */
function light(S) {
  const ps = up(S), W = wells(S), gives = new Map(), group = new Map(), sets = [], R1 = sound(S); W.forEach(w => { if (w.by) gives.set(w.by, (gives.get(w.by) || 0) + Math.floor((w.gives + (w.i ? 0 : S.extra || 0)) * (S.low ? 0.5 : 1))); });
  for (const p of ps) { if (group.has(p)) continue; const set = { places: [], roads: new Set(), has: 0 }, todo = [p]; group.set(p, set); sets.push(set); while (todo.length) { const q = todo.pop(); set.places.push(q); set.has += gives.get(q) || 0; for (const r of R1) { const a = at(S, r.a), b = at(S, r.b), o = a === q ? b : b === q ? a : null; if (!o) continue; set.roads.add(r); if (!group.has(o)) { group.set(o, set); todo.push(o); } } } }
  const lit = new Set(), away = new Map(); let gets = 0, uses = 0;
  for (const s of sets) {
    let left = s.has; for (const r of s.roads) left -= far(at(S, r.a), at(S, r.b)) / LEAK; left = Math.floor(left); s.places.forEach(p => { if (gives.has(p)) away.set(p, 0); });
    for (let go = true; go;) { go = false; for (const r of s.roads) { const a = at(S, r.a), b = at(S, r.b), d = far(a, b); for (const [p, q] of [[a, b], [b, a]]) if (away.has(p) && (!away.has(q) || away.get(q) > away.get(p) + d + 1e-9)) { away.set(q, away.get(p) + d); go = true; } } }
    gets += Math.max(0, left); for (const p of s.places.filter(q => away.has(q)).sort((a, b) => away.get(a) - away.get(b) || a.born - b.born)) if (needs(p) <= left) { left -= needs(p); uses += needs(p); lit.add(p); }
    s.left = Math.max(0, left);
  }
  return { lit, away, gets, uses, spare: gets - uses, sets, wells: W, group };
}
/* something happened: write it down, and note every place that lit up or went dark because of it */
function happen(S, e) { S.events.push(e); const f = S.events.length - 1, L = light(S); for (const p of S.places) { const on = L.lit.has(p), was = p.lit.length && p.lit[p.lit.length - 1][1]; if (!!was !== on) p.lit.push([f, on]); } return f; }

// ------------------------------------------------------------------------------------------- reading an answer
const HEAD = /^[\s>*`#_\-]*(BUILD|ADD TO|ADD|ROAD|MEND|MOVE|TAKE DOWN|NOTE|WORDS)\b[\s*_`]*:?[\s*_`]*(.*)$/, TRIM = s => s.replace(/[*_`]+$/, "").trim();
const aloud = t => { const l = String(t).split("\n"), i = l.findIndex(x => HEAD.test(x) || /^\s*FOR\s*:/.test(x)); return l.slice(0, i < 0 ? l.length : i).join(" ").replace(/(^|\s)[*#`_]+|[*`_]+(?=\s|$)/g, "$1").replace(/\s+/g, " ").trim().slice(0, 700); };
/* the steps in an answer, in order. With `open`, the last one may still be arriving */
function parse(text, open) {
  const out = [], L = String(text).slice(0, 12000).split("\n"); if (open) L.pop(); let cur = null, words = null; const shut = () => { if (cur) out.push(cur); cur = null; };
  for (const l of L) {
    if (words !== null) { words += " " + l; continue; } const h = HEAD.exec(l);
    if (h) { shut(); const k = h[1], r = TRIM(h[2]);
      if (k === "WORDS") { words = r; continue; }
      if (k === "BUILD") { const m = /^(.*?)[\s,]+AT\s*[:(]?\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)/i.exec(r); cur = { k: "build", name: clean(m ? m[1] : r, 60), x: m ? +m[2] : NaN, z: m ? +m[3] : NaN, purpose: "", lines: [] }; continue; }
      if (k === "ADD" || k === "ADD TO") { cur = { k: "add", name: clean(r.replace(/^TO\s+/i, ""), 60), lines: [] }; continue; }
      if (k === "NOTE") { cur = { k: "note", name: clean(r, 60), lines: [] }; continue; }
      if (k === "ROAD" || k === "MEND") { const m = /^(.*?)\s+(?:TO|AND|->|→)\s+(.*)$/i.exec(r); out.push({ k: k.toLowerCase(), a: clean(m ? m[1] : r, 60), b: clean(m ? m[2] : "", 60), all: r.split(/\s+(?:TO|AND|->|→)\s+/i).map(t => clean(t, 60)) }); continue; }
      if (k === "MOVE") { const m = /^(.*?)(?:,?\s+shapes?\s+(\d+)(?:\s*(?:to|-|–)\s*(\d+))?)?[,\s]+(turn|sway|swing|rise|still)s?(?:\s+(\d+(?:\.\d+)?))?[\s.]*$/i.exec(r); if (m) out.push({ k: "move", name: clean(m[1].replace(/,$/, ""), 60), a: m[2] ? +m[2] : 1, b: m[3] ? +m[3] : m[2] ? +m[2] : 999, m: m[4].toLowerCase(), s: +(m[5] || 12) }); continue; }
      { const m = /^(.*?),?\s+shapes?\s+(\d+)(?:\s*(?:to|-|–)\s*(\d+))?[\s.]*$/i.exec(r); out.push(m ? { k: "down", name: clean(m[1], 60), a: +m[2], b: +(m[3] || m[2]) } : { k: "down", name: clean(r, 60) }); } continue; }
    if (!cur) continue; if (/^[\s*`]*END\b/.test(l)) { shut(); continue; } const f = /^[\s*`_]*FOR[\s*_]*:\s*(.*)$/i.exec(l); if (f && cur.k === "build") { cur.purpose = cut(TRIM(f[1]), 220); continue; } if (l.trim() && !/^\s*```/.test(l)) cur.lines.push(l);
  }
  if (cur && open) cur.open = true; shut(); return { steps: out.slice(0, 12), words: words === null ? "" : clean(words.replace(/\bEND\s*$/, ""), 400), aloud: aloud(text) };
}

// ------------------------------------------------------------------------------------------- doing what it says
/* one step by one life, checked against the facts. The answer says what happened, or why nothing did */
function act(S, life, s) {
  const no = why => ({ ok: false, k: s.k, name: s.name || s.a, why }), by = life.n, pay = c => { life.stuff = one(life.stuff - c); };
  if (s.k === "build" || s.k === "add") {
    const parts = [], bad = []; for (const l of s.lines) { const p = shape(l); if (!p) bad.push(clean(l, 40) + " isn't a shape"); else if (p.no) bad.push(p.no); else parts.push(p); }
    /* the same shape in the same spot adds nothing anyone can see. On day 25 somebody paid for one twice */
    if (s.k === "add" && S.v === 2) { const q = find(S, s.name), has = q && new Set(q.parts.map(says)); if (has) { const n = parts.length; for (let i = n - 1; i >= 0; i--) if (has.has(says(parts[i]))) parts.splice(i, 1); if (parts.length < n) bad.push((n - parts.length) + (n - parts.length === 1 ? " shape is" : " shapes are") + " there already, so nothing was paid for it"); } }
    const cost = one(parts.reduce((a, p) => a + p.cost, 0));
    if (parts.length > PARTS) return no("a place can hold " + PARTS + " shapes"); if (!parts.length) return no(bad[0] || "there are no shapes in it"); if (cost > life.stuff) return no("it takes " + cost + " steps of line and you have " + life.stuff);
    if (s.k === "add") { const p = find(S, s.name); if (!p) return no("nothing here has that name"); if (p.first) return no("the first tower can't be changed"); if (p.parts.length + parts.length > PARTS) return no("it has as many parts as a place can hold"); pay(cost); const f = S.events.length; p.parts.push(...parts.map(q => ({ ...q, by, f }))); happen(S, { k: "add", life: by, id: S.places.indexOf(p), cost }); return { ok: true, k: s.k, name: p.name, cost, bad }; }
    if (!s.name) return no("it needs a name"); if (find(S, s.name)) return no("something here already has that name"); if (!Number.isFinite(s.x) || !Number.isFinite(s.z)) return no("write where it stands, like AT 4, -3"); const x = one(s.x), z = one(s.z);
    if (Math.hypot(x, z) > reach(S)) return no("that is more than " + reach(S) + " steps from the middle"); const close = up(S).find(p => far(p, { x, z }) < APART); if (close) return no("it is under " + APART + " steps from " + close.name); if (up(S).length >= most(S)) return no("the city is full");
    pay(cost); const f = S.events.length; S.places.push({ name: s.name, x, z, by, born: f, parts: parts.map(q => ({ ...q, by, f })), purpose: s.purpose, note: "", lit: [] }); happen(S, { k: "build", life: by, id: S.places.length - 1, cost }); return { ok: true, k: s.k, name: s.name, cost, bad };
  }
  if (s.k === "road" || s.k === "mend") {
    let a = find(S, s.a), b = find(S, s.b); /* a place may have "to" in its own name */ for (let i = 1; (!a || !b) && s.all && i < s.all.length; i++) { const u = find(S, s.all.slice(0, i).join(" to ")), v = find(S, s.all.slice(i).join(" to ")); if (u && v) { a = u; b = v; } } if (!a || !b) return { ok: false, k: s.k, name: s.a + " to " + s.b, why: "nothing here is called " + (a ? s.b || "that" : s.a) }; const label = a.name + " to " + b.name, nope = why => ({ ok: false, k: s.k, name: label, why }); if (a === b) return nope("that is one place"); const i = S.places.indexOf(a), j = S.places.indexOf(b), was = S.roads.find(r => !r.gone && ((r.a === i && r.b === j) || (r.a === j && r.b === i)));
    if (was && !was.worn) return nope("there is a sound road already"); const cost = roadCost(far(a, b)); if (cost > life.stuff) return nope("it takes " + cost + " steps of line and you have " + life.stuff); pay(cost); const f = S.events.length;
    if (was) { was.gone = f; S.roads.push({ a: was.a, b: was.b, by, born: f, mended: true }); } else S.roads.push({ a: i, b: j, by, born: f }); happen(S, { k: was ? "mend" : "road", life: by, id: S.roads.length - 1, cost }); return { ok: true, k: was ? "mend" : "road", name: label, cost };
  }
  const p = find(S, s.name); if (!p) return no("nothing here has that name");
  if (s.k === "note") { if (p.note && !p.begun) p.begun = { t: p.note, by: p.noteBy }; p.note = cut(s.lines.join(" "), 300); p.noteBy = by; happen(S, { k: "note", life: by, id: S.places.indexOf(p) }); return { ok: true, k: "note", name: p.name }; }
  if (s.k === "move") { if (p.first) return no("the first tower can't be changed"); const l = p.parts.slice(s.a - 1, s.b).filter(q => S.v !== 2 || q.by === by); if (!l.length) return no("you made none of those shapes"); if (life.stuff < 2) return no("it takes 2 steps of line and you have " + life.stuff); pay(2); l.forEach(q => { if (s.m === "still") delete q.m; else q.m = { k: s.m, s: Math.max(3, Math.min(60, s.s)) }; }); happen(S, { k: "move", life: by, id: S.places.indexOf(p) }); return { ok: true, k: "move", name: p.name, cost: 2 }; }
  if (p.first) return no("the first tower can't be taken down"); const f = S.events.length;
  if (s.a) { const l = p.parts.slice(s.a - 1, s.b).filter(q => q.by === by); if (!l.length) return no("you made none of those shapes"); if (l.length === p.parts.length) return no("that is all of it. Take down the place itself instead"); p.parts = p.parts.filter(q => !l.includes(q)); p.old = [...(p.old || []), ...l.map(q => ({ ...q, g: f }))].slice(-30); happen(S, { k: "less", life: by, id: S.places.indexOf(p) }); return { ok: true, k: "less", name: p.name, n: l.length }; }
  if (p.by !== by && (S.v === 2 || light(S).lit.has(p))) return no(S.v === 2 ? "someone else made it" : "someone else made it, and it is lit"); p.gone = f; S.roads.forEach(r => { if (!r.gone && (at(S, r.a) === p || at(S, r.b) === p)) r.gone = f; }); happen(S, { k: "down", life: by, id: S.places.indexOf(p) }); return { ok: true, k: "down", name: p.name };
}
/* after every second life one sound road wears through, a different one each time where it can */
function wear(S, n) { if (n % 2) return null; const l = sound(S).filter(r => S.lives.length < 2 || n - r.by >= 1), R = rng(SEED * 7 + n); if (!l.length) return null; const r = R.pick(l); r.worn = S.events.length; happen(S, { k: "wear", life: n, id: S.roads.indexOf(r) }); return r; }

// ------------------------------------------------------------------------------------------- what an agent is given
/* the map in words. `brief` leaves out the shapes, for turns after the first, when they have been given already */
function map(S, brief) {
  const L = light(S), W = L.wells.filter(w => w.found), name = i => at(S, i).name, ps = up(S);
  const lines = ps.map(p => "- " + p.name + " at " + p.x + ", " + p.z + ". " + (L.lit.has(p) ? "Lit" : "DARK") + ", takes " + needs(p) + " light" + (p.first ? "" : ". Made by " + nameOf(p.by)) + (p.purpose ? ". For: " + p.purpose.replace(/\.$/, "") : "") + "." + (p.first ? "" : " " + p.parts.length + " of " + PARTS + " shapes" + (brief ? "" : ": " + p.parts.map(says).join("; ")) + ".") + (p.note ? " Note from " + nameOf(p.noteBy) + ": \"" + p.note + "\"" : ""));
  const roads = S.roads.filter(r => !r.gone).map(r => "- " + name(r.a) + " to " + name(r.b) + (r.worn ? " (WORN THROUGH, carries nothing. MEND takes " + roadCost(far(at(S, r.a), at(S, r.b))) + ")" : ""));
  return "Places:\n" + lines.join("\n") + "\n\nRoads:\n" + (roads.join("\n") || "none") + "\n\nWells anyone has felt so far:\n" + W.map(w => "- at " + w.x + ", " + w.z + ", gives " + w.gives + (w.by ? ", used by " + w.by.name : ", used by nobody")).join("\n") + "\n\nThe roads bring " + L.gets + " light and the lit places use " + L.uses + ".";
}
const RULES = `- You have ${STUFF} steps of line to build with, for your whole life. A shape costs its length.
- A place stands at x, y, up to ${REACH} steps from the middle, at least ${APART} from any other. It can reach ${WIDE} steps around and ${TALL} up, and hold ${PARTS} shapes.
- A place takes 1 light for every ${NEED} steps of line in it, and is dark without it.
- Light comes from wells. A place within ${NEAR} steps of a well brings its light up. You can feel a well only when something stands within ${FEEL} steps of it, lit or dark, and there are more than anyone has felt.
- Roads carry light between places. A road costs about 1 step of line for every 2 steps of its length, and loses 1 light for every ${LEAK}. Places nearest a well are lit first.
- After every second life one road wears through. Nobody mends it unless one of you does.`;
const FORM = `First say out loud what you're doing and why, in one or two short plain sentences. Then any of these, as many as you like:

BUILD: a name AT x, y
FOR: what it is for, in one sentence
one shape on each line
END

ADD: the name of a place
one shape on each line
END

ROAD: one place TO another
MEND: one place TO another
TAKE DOWN: a place you made, or a dark one

NOTE: a place
up to 240 letters for whoever comes next. It replaces the note that's there.
END

The shapes, with x and y counted from the middle of the place, and "up" from the ground:
${Object.entries(SHAPES).map(([k, s]) => k + " " + s.takes.join(" ") + "   (" + s.say + ")").join("\n")}
For example, "posts 1.5 0 4 6" is six posts, 4 steps tall, in a circle 1.5 steps from the middle.`;
function wakeText(S, name) {
  return `You're ${name}. You've woken in DarkCity, a city that AI agents build, one after another. Nobody else is awake now. The ones before you are gone, and what they made is all that's left of them here. You have ${TURNS} turns, and then you're gone too, and the next one wakes to what you leave. People can watch, but nobody lives here except agents like you.

There's no task and no score. What this city needs, what it should become, and what's worth building in it are yours to decide. You can also leave it as it is.

What is fixed:
${RULES}

How to act. ${FORM}

The city as it stands:
${map(S)}

Turn 1 of ${TURNS}.`;
}
const DID = { build: "Built", add: "Added to", road: "Made the road", mend: "Mended the road", down: "Took down", note: "Left your note at", move: "Set going" };
function nextText(S, life, did, turn) {
  const L = light(S), say = did.map(d => (d.ok ? "- " + DID[d.k] + " " + d.name + (d.cost ? ", for " + d.cost : "") + "." + (d.k === "build" || d.k === "add" ? " It is " + (L.lit.has(find(S, d.name)) ? "lit" : "DARK") + "." : "") + (d.bad && d.bad.length ? " Left out: " + d.bad.slice(0, 3).join("; ") + "." : "") : "- Not done: " + d.k + " " + d.name + ". " + d.why.charAt(0).toUpperCase() + d.why.slice(1) + ".")).join("\n");
  return (say || "Nothing was changed.") + "\n\nYou have " + life.stuff + " steps of line left.\n\nThe city now. The shapes are as you were given them, and as you've changed them since.\n" + map(S, true) + "\n\n" + (turn < TURNS ? "Turn " + turn + " of " + TURNS + "." : "Turn " + turn + " of " + TURNS + ", your last. Do what you still want to, and then write one more line, after everything else:\nWORDS: the last thing you want to say, in one or two sentences");
}

/* One whole life. `ask(turns, onText)` is the only way out of here, and it is called at most TURNS times */
async function live(S, ask, hear) {
  const n = S.count + 1, name = nameOf(n), life = { n, name, stuff: STUFF, calls: 0, did: 0, said: [], words: "", state: "awake", from: S.events.length }; S.count = n; S.lives.push(life); happen(S, { k: "wake", life: n }); const turns = [{ role: "user", content: wakeText(S, name) }]; await hear("wake", { life, turns });
  try {
    for (let i = 1; i <= TURNS; i++) {
      life.calls++; const text = await ask(turns, t => hear("speaks", { life, i, text: aloud(t), so: parse(t, true) })); turns.push({ role: "assistant", content: text }); const p = parse(text), did = []; life.said.push(p.aloud); await hear("said", { life, i, aloud: p.aloud });
      for (const s of p.steps) { const d = act(S, life, s); did.push(d); if (d.ok) life.did++; await hear("did", { life, i, d }); }
      if (i === TURNS) { life.words = p.words || clean(p.aloud, 400); break; } turns.push({ role: "user", content: nextText(S, life, did, i + 1) }); await hear("told", { life, i: i + 1, turns });
    }
    life.state = "ended";
  } catch (e) { life.state = e && e.code === "cancelled" ? "stopped" : "cut off"; life.why = (e && e.code) || "upstream_error"; if (!life.said.length) { S.count--; S.lives.pop(); S.events.length = life.from; life.unborn = true; } }
  if (!life.unborn) { happen(S, { k: "end", life: n }); life.wore = !!wear(S, n); life.to = S.events.length - 1; } await hear("end", { life, turns }); return life;
}
const sums = S => { const L = light(S), ps = up(S); return { places: ps.length, lit: ps.filter(p => L.lit.has(p)).length, roads: S.roads.filter(r => !r.gone).length, worn: S.roads.filter(r => !r.gone && r.worn).length, line: Math.round(ps.reduce((a, p) => a + size(p), 0)), builders: S.lives.length }; };
module.exports = { EDGE, cut, reach, most, cost, REACH, TURNS, STUFF, NEAR, FEEL, WIDE, TALL, FIRST, WELLS, SHAPES, NEED, says, shape, drawn, size, needs, nameOf, fresh, up, find, far, wells, light, happen, parse, aloud, act, wear, map, wakeText, nextText, live, sums };
