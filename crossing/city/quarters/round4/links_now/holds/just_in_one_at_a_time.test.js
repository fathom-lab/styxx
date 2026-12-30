/* GUARDS: what comes in while a person watches is shown one thing at a time, each with its own name and words, in order, under "Just in, shown one thing at a time".
   And at no moment does the page say that somebody is writing, is awake now, or that words are being written */
"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const CITY = process.env.CITY_DIR || path.join(__dirname, "..", "..", "..", "..");
globalThis.DARKCITY_KEY = globalThis.DARKCITY_KEY || "a key for the tests"; const X = require(path.join(CITY, "shared")), H = require(path.join(CITY, "home")), { seq } = require(path.join(CITY, "worlds", "seq")), T0 = Date.UTC(2027, 0, 4), DAY = 864e5;
const text = f => fs.readFileSync(path.join(CITY, f), "utf8"), words = x => x.w.map(w => w[0]).join(" "), said = (L, by) => L.line.filter(x => x.k === "said" && x.by === by).map(words);
/* a city on bare ground, with agents who each have a person of their own. A name left out is an agent who has none yet */
function town(names, C = X.found(null, T0), t = T0 + 1000) { const go = (k, o) => X.apply(C, { k, t: (t += 1000), ...o }), add = name => { const me = H.admit(C.S, "p", 90); me.person = C.A.people.length; C.A.people.push({ agents: [me.id], purse: 0 }); if (name) { me.name = name; me.named = true; } return me.id; }; names.forEach(add);
  const say = async (id, turn, text) => { const r = await go("say", { id, turn, text }); assert.ok(r.ok, r.text); return r; }, wake = async id => { const r = await go("wake", { id }); assert.ok(r.ok, r.text); return r; };
  return { C, go, add, say, wake, now: () => t, line: () => seq(H.unpack(JSON.parse(JSON.stringify(X.view(C))))), night: () => go("night", { t: (t += DAY) }), async day(id, l) { await wake(id); for (let i = 1; i <= 4; i++) await say(id, i, (l || [])[i - 1] || "Turn " + i + " of day " + C.S.day + "."); } }; }
/* the page's own code for a link, run over a line without a browser: what "Copy link" gives for an entry, and where an address leads */
function page(L, hash) { const src = text("worlds/line.js"), of = re => { const l = src.split("\n").find(x => re.test(x)); assert.ok(l, "line.js has changed: " + re); return l; }, copy = /but\("Copy link", e => link\((.+?), e\.currentTarget\)\)/.exec(src); assert.ok(copy, "line.js has changed: Copy link"); const items = L.line.map((x, n) => ({ ...x, n, s0: n })), to = { at: null };
  const f = new Function("items", "location", "goTo", "followOne", "CITY", "let went = false;\n" + of(/^const nth\b/) + "\n" + of(/^function hashed\(/) + "\nif (location) hashed(); return it => " + copy[1] + ";"), link = f(items, hash === undefined ? null : { hash }, s => { to.at = words(items[s]); }, by => { to.at = "all of " + by; }, L); return { items, link, to: to.at }; }
/* the link "Copy link" gives for some words, and the words a link leads to */
const linkTo = (L, w) => { const p = page(L), it = p.items.find(x => x.k === "said" && words(x) === w); assert.ok(it, "not on the line: " + w); return p.link(it); }, leads = (L, link) => page(L, link).to;
/* the whole live page as the city's build.js puts it together, run in node with the browser stood in for: a clock that is moved by hand,
   a server that answers what the test tells it to, and a screen that nothing is drawn on */
function open(first, o = {}) {
  const html = require(path.join(CITY, "worlds", "build.js")).build(null, "line"), code = html.split("<script>\n").pop().split("</script>")[0], el = {}, waits = [], B = { t: Date.UTC(2027, 0, 5, 12, 0, 0), ms: 0, calls: 0, serve: null }; let raf = null;
  const node = () => ({ textContent: "", value: "", hidden: false, style: { setProperty() {} }, dataset: {}, clientWidth: 1200, clientHeight: 800, classList: { toggle() {} }, setAttribute() {}, focus() {}, blur() {}, kids: [], replaceChildren(...k) { this.kids = k; }, append(...k) { this.textContent += k.map(q => (typeof q === "string" ? q : q.textContent)).join(""); } });
  const gl = new Proxy({}, { get: (_, k) => (k === "getShaderParameter" || k === "getProgramParameter" ? () => true : /^[A-Z_0-9]+$/.test(String(k)) ? 1 : () => ({})) }), document = { hidden: false, documentElement: node(), createElement: node, getElementById: i => (i === "coin" || i === "minds" ? null : el[i] || (el[i] = Object.assign(node(), i === "sky" ? { getContext: () => gl } : {}))) };
  class Clock extends Date { constructor(...a) { super(...(a.length ? a : [B.t])); } static now() { return B.t; } }
  const ask = async () => { B.calls++; return B.serve(); }, later = (f, ms) => { waits.push({ f, at: B.t + ms }); return 0; };
  let n = 0; B.good = L => { const tag = '"' + ++n + '"'; B.serve = () => ({ status: 200, json: async () => JSON.parse(JSON.stringify(L)), headers: { get: () => tag } }); }; B.same = () => { B.serve = () => ({ status: 304, headers: { get: () => "" } }); };
  B.good(first);
  const p = new Function("window", "document", "matchMedia", "requestAnimationFrame", "addEventListener", "location", "devicePixelRatio", "navigator", "fetch", "setTimeout", "Date", "performance", code + "\nreturn { items: () => items, rings, ring, does, day: () => day1, state: () => ({ mode, pen, END, lost, nightTo }), finish, back, goTo, end: () => goTo(END), CITY: () => CITY, line2, beats };")({ LIVE_LINE: "/line.json" }, document, () => ({ matches: !!o.still }), f => { raf = f; }, () => {}, { hash: "", origin: "", pathname: "" }, 1, {}, ask, later, Clock, { now: () => B.ms });
  const settle = async () => { for (let i = 0; i < 12; i++) await null; };
  /* so many seconds go by, in steps as a screen makes them */
  B.pass = async (s, each) => { for (let i = 0; i < s * 20; i++) { B.t += 50; B.ms += 50; for (const w of waits.filter(w => w.at <= B.t)) { waits.splice(waits.indexOf(w), 1); w.f(); } await settle(); if (raf) { const f = raf; raf = null; f(B.ms); } if (each) each(B.see()); } };
  B.see = () => ({ tag: el.tag && !el.tag.hidden ? el.tag.textContent : "", head: el.head ? el.head.textContent : "", say: el.say ? el.say.textContent : "", ways: el.ways ? el.ways.kids.map(k => k.textContent) : [] }); B.press = t => { const b = el.ways.kids.find(b => b.textContent === t); assert.ok(b, "no button called " + t); b.onclick({ currentTarget: b }); }; B.stop = () => el.tag.onclick();
  B.settle = settle; return Object.assign(B, { p });
}

test("each new thing by itself, and never as if it were being written", async () => {
  const c = town(["Ann", "Bob"]); await c.wake(0); await c.wake(1); await c.say(0, 1, "One."); const B = open(c.line()), all = new Set(); const look = v => all.add(v.tag + " | " + v.head + " | " + v.say); await B.pass(0.1, look); B.same(); await B.pass(14, look); await c.say(0, 2, "Ann says this."); await c.say(1, 1, "Bob says that."); await c.say(0, 3, "And Ann again."); B.good(c.line()); const seen = []; await B.pass(5, look); B.same(); await B.pass(12, v => { look(v); });
  for (const t of all) if (/^Just in, shown one thing at a time/.test(t) && /says \|/.test(t)) seen.push(t.replace(/^.*?\| /, "")); assert.deepEqual(seen, ["Ann says | \u201cAnn says this.\u201d", "Bob says | \u201cBob says that.\u201d", "Ann says | \u201cAnd Ann again.\u201d"]); B.p.end(); await B.pass(1, look); assert.ok([...all].some(t => /here today\. Stay, and their next words will come here once they've said them/.test(t)), "the sentence at the end of the line"); assert.deepEqual([...all].filter(t => /is writing|awake now|being written|forget everything/i.test(t)), []);
});
