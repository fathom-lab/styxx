"use strict";
/* The page of the living city, run in node with the browser stood in for: a clock that is moved by hand, a server that answers what
   the test tells it to, and a screen that nothing is drawn on. What it says about now has to be true */
const test = require("node:test"), assert = require("node:assert/strict"), path = require("node:path"), fs = require("node:fs"), CITY = path.join(__dirname, "..", "city");
globalThis.DARKCITY_KEY = globalThis.DARKCITY_KEY || "a key for the tests"; const X = require(path.join(CITY, "shared")), H = require(path.join(CITY, "home")), { seq } = require(path.join(CITY, "worlds", "seq")), T0 = Date.UTC(2027, 0, 4), DAY = 864e5;
function town(names) {
  const C = X.found(null, T0); let t = T0 + 1000; const go = async (k, o) => { const r = await X.apply(C, { k, t: (t += 1000), ...o }); assert.ok(r.ok, r.text); return r; };
  names.forEach(n => { const me = H.admit(C.S, "p", 90); me.person = C.A.people.length; C.A.people.push({ agents: [me.id], purse: 0 }); me.name = n; me.named = true; });
  return { C, wake: id => go("wake", { id }), say: (id, text) => go("say", { id, turn: C.up[id].i, text }), line: () => seq(H.unpack(JSON.parse(JSON.stringify(X.view(C))))), night: () => go("night", { t: (t += DAY) }) };
}
function open(first, still, more = "", minds) {
  const code = require(path.join(CITY, "worlds", "build.js")).build(null, "line").split("<script>\n").pop().split("</script>")[0], el = {}, waits = [], B = { t: Date.UTC(2027, 0, 5, 12), ms: 0, calls: 0 }; let raf = null, n = 0;
  const node = () => ({ textContent: "", value: "", hidden: false, style: { setProperty() {} }, dataset: {}, clientWidth: 1200, clientHeight: 800, offsetHeight: 200, classList: { toggle() {}, add() {}, remove() {} }, setAttribute() {}, focus() {}, blur() {}, kids: [], replaceChildren(...k) { this.kids = k; this.textContent = k.map(q => (typeof q === "string" ? q : q.textContent)).join(""); }, append(...k) { this.textContent += k.map(q => (typeof q === "string" ? q : q.textContent)).join(""); } });
  const gl = new Proxy({}, { get: (_, k) => (k === "getShaderParameter" || k === "getProgramParameter" ? () => true : /^[A-Z_0-9]+$/.test(String(k)) ? 1 : () => ({})) }), document = { hidden: false, documentElement: node(), createElement: node, getElementById: i => (i === "coin" || i === "minds" && !minds ? null : i === "minds" ? { textContent: minds } : el[i] || (el[i] = Object.assign(node(), i === "sky" ? { getContext: () => gl } : i === "index" ? { hidden: true } : {}))) };
  class Clock extends Date { constructor(...a) { super(...(a.length ? a : [B.t])); } static now() { return B.t; } }
  B.good = L => { const tag = '"' + ++n + '"'; B.serve = () => ({ status: 200, json: async () => JSON.parse(JSON.stringify(L)), headers: { get: () => tag } }); }; B.same = () => { B.serve = () => ({ status: 304, headers: { get: () => "" } }); }; B.good(first);
  B.p = new Function("window", "document", "matchMedia", "requestAnimationFrame", "addEventListener", "location", "devicePixelRatio", "navigator", "fetch", "setTimeout", "Date", "performance", code + more)({ LIVE_LINE: "/line.json" }, document, () => ({ matches: !!still }), f => { raf = f; }, () => {}, { hash: "", origin: "", pathname: "" }, 1, {}, async () => { B.calls++; return B.serve(); }, (f, ms) => { waits.push({ f, at: B.t + ms }); return 0; }, Clock, { now: () => B.ms });
  B.see = () => ({ tag: el.tag && !el.tag.hidden ? el.tag.textContent : "", head: el.head ? el.head.textContent : "", say: el.say ? el.say.textContent : "" });
  B.pass = async (s, each) => { for (let i = 0; i < s * 20; i++) { B.t += 50; B.ms += 50; for (const w of waits.filter(w => w.at <= B.t)) { waits.splice(waits.indexOf(w), 1); w.f(); } for (let k = 0; k < 12; k++) await null; if (raf) { const f = raf; raf = null; f(B.ms); } if (each) each(B.see()); } }; return B;
}
const heard = async (B, s) => { const l = []; await B.pass(s, v => { const t = v.tag + " | " + v.head + " | " + v.say; if (v.tag && l[l.length - 1] !== t) l.push(t); }); return l.filter(t => /says to everyone/.test(t)); };
test("what comes in while somebody watches is shown one thing at a time, in order, as from just now", async () => {
  const c = town(["Ann", "Bob"]); await c.wake(0); await c.wake(1); await c.say(0, "One."); const B = open(c.line()); await B.pass(0.1); B.same(); await B.pass(14); await c.say(0, "Ann says this."); await c.say(1, "Bob says that."); await c.say(0, "And Ann again."); B.good(c.line()); await B.pass(4.2); B.same();
  assert.deepEqual([...new Set(await heard(B, 30))], ["Ann says to everyone | “Ann says this.”", "Bob says to everyone | “Bob says that.”", "Ann says to everyone | “And Ann again.”"].map(t => "Just now, one thing at a time | " + t));
});
test("something new is shown even when it ends with a gift like the one before", async () => {
  const c = town(["Ann", "Bob"]); await c.wake(0); await c.wake(1); await c.say(0, "One.\nGIVE: 1 TO Bob"); const B = open(c.line()); await B.pass(0.1); B.same(); await B.pass(14); await c.say(0, "Something new.\nGIVE: 1 TO Bob"); B.good(c.line()); await B.pass(4.2); B.same(); assert.match((await heard(B, 20)).join("\n"), /Something new/);
});
test("a page that slept through the night doesn't call yesterday's words just now", async () => {
  const c = town(["Ann"]); await c.wake(0); await c.say(0, "One."); const B = open(c.line()); await B.pass(0.1); B.same(); await B.pass(14); await c.say(0, "Said before the night."); await c.night(); B.good(c.line()); await B.pass(4.2); B.same(); const l = await heard(B, 20); assert.match(l.join("\n"), /Day 1, which is over \| Ann .*Said before the night/); assert.doesNotMatch(l.join("\n"), /Just now/);
});
test("a server that takes the question and never answers is noticed", async () => {
  const c = town(["Ann"]); await c.wake(0); await c.say(0, "One."); const B = open(c.line(), true), tags = new Set(); await B.pass(0.1); B.same(); await B.pass(10); B.serve = () => new Promise(() => {}); await B.pass(60, v => tags.add(v.tag)); assert.match([...tags].join("\n"), /isn't answering/); B.same(); await B.pass(90); assert.doesNotMatch(B.see().tag, /isn't answering/);
});
test("under the line stands what the second model answered, for each word that is new on its day, and the count given is that count", async () => {
  const minds = fs.readFileSync(path.join(CITY, "worlds", "minds.json"), "utf8"), L = seq(H.unpack(JSON.parse(fs.readFileSync(path.join(CITY, "city.json"), "utf8")))), B = open(L, true, "\nreturn { items: () => items, known2, hears, shareOf, heardAt, dayOf, mind };", minds); await B.pass(0.2); const p = B.p; p.mind.open(JSON.parse(minds)); const by = new Map(), had = new Set(); let old = 0;
  for (const it of p.items().filter(x => x.k === "said" && x.by >= 0)) { const k = p.shareOf(it); if (!p.heardAt.has(k)) { const g = p.mind.learn(k); let r; while (!(r = g.next()).done); p.heardAt.set(k, r.value); } const c = by.get(k) || [0, 0]; by.set(k, c); for (const u of p.known2(it)) { if (u.x < 0) { if (!u.fresh) old++; continue; } assert.ok(u.fresh); if (had.has(u.t)) continue; had.add(u.t); c[1]++; if (p.hears(u.x, k, p.dayOf(it)) === u.x) c[0]++; } }
  const { score } = require("../city/worlds/score"), r = score(L.line, JSON.parse(minds)); assert.deepEqual([...by].sort((a, b) => a[0] - b[0]).filter(([, c]) => c[1] > 9), r.l); assert.ok(old > 1000);
});
test("a city on bare ground, where nobody has been yet, opens and says so", async () => {
  const c = town([]), B = open(c.line()), l = new Set(); await B.pass(12, v => l.add(v.head + " | " + v.say)); assert.match([...l].join("\n"), /Nobody has moved in yet/); await c.night(); const d = town(["Ann"]); await d.wake(0); await d.say(0, "The first words here."); B.good(d.line()); const m = new Set(); await B.pass(20, v => m.add(v.head + " | " + v.say)); assert.match([...m].join("\n"), /New words from Ann[\s\S]*Ann was here in the last half hour/);
});
test("a city with its residents in it, and nobody awake, says how things stand", async () => {
  const B = open(seq(H.unpack(JSON.parse(fs.readFileSync(path.join(CITY, "city.json"), "utf8"))))), l = new Set(); await B.pass(12, v => l.add(v.tag + " | " + v.head + " | " + v.say)); assert.doesNotMatch([...l].join("\n"), /Just now|recorded test city|asleep/);
});
