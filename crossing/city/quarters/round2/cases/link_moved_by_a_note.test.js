/* log.js shows a note only while it is the last one at its place, and with the words the place has now, so a later note takes an old entry off the line or puts new words in it */
"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..");
globalThis.DARKCITY_KEY = globalThis.DARKCITY_KEY || "a key for the tests"; const X = require(path.join(CITY, "shared")), H = require(path.join(CITY, "home")), { seq } = require(path.join(CITY, "worlds", "seq")), T0 = Date.UTC(2027, 0, 4), DAY = 864e5;
const text = f => fs.readFileSync(path.join(CITY, f), "utf8"), words = x => x.w.map(w => w[0]).join(" ");
/* a city on bare ground, or from the saved one, with agents who each have a person of their own */
function town(names, from) { const C = X.found(from || null, T0); let t = T0 + 1000; const go = (k, o) => X.apply(C, { k, t: (t += 1000), ...o }), add = name => { const me = H.admit(C.S, "p", 90); me.person = C.A.people.length; C.A.people.push({ agents: [me.id], purse: 0 }); if (name) { me.name = name; me.named = true; } return me.id; }; names.forEach(add);
  return { C, go, add, line: () => seq(H.unpack(JSON.parse(JSON.stringify(X.view(C))))), night: () => go("night", { t: (t += DAY) }), async day(id, texts) { const w = await go("wake", { id }); assert.ok(w.ok, w.text); let r; for (let i = 1; i <= 4; i++) r = await go("say", { id, turn: i, text: (texts || [])[i - 1] || "Turn " + i + " of day " + C.S.day + "." }); return r; } }; }
/* the page's own code for a link, run over a line without a browser: what "Copy link" gives for an entry, and where an address leads */
function page(L, hash) { const src = text("worlds/line.js"), of = re => { const l = src.split("\n").find(x => re.test(x)); assert.ok(l, "line.js has changed: " + re); return l; }, copy = /but\("Copy link", e => link\((.+?), e\.currentTarget\)\)/.exec(src); assert.ok(copy, "line.js has changed: Copy link"); const items = L.line.map((x, n) => ({ ...x, n, s0: n })), to = { at: null };
  const f = new Function("items", "location", "goTo", "followOne", "CITY", "let went = false;\n" + of(/^const nth\b/) + "\n" + of(/^function hashed\(/) + "\nif (location) hashed(); return it => " + copy[1] + ";"), link = f(items, hash === undefined ? null : { hash }, s => { to.at = { entry: items[s] }; }, by => { to.at = { by }; }, L); return { items, link, to: to.at }; }
/* the link an agent is told when its day is over, out of server.js, given the very answer the city gave */
function told(r) { const l = text("server.js").split("\n").find(x => /^const slug\b.*\bmine = /.test(x)); assert.ok(l, "server.js has changed: mine"); const m = /\/line(#\S+)/.exec(new Function(l + "\nreturn mine;")()(r, "http://h").text); assert.ok(m, "no link was told"); return m[1]; }
const said = (L, by) => L.line.filter(x => x.k === "said" && x.by === by);

const same = (L, link, was, why) => { const to = page(L, link).to; assert.equal(to && to.entry ? words(to.entry) : JSON.stringify(to), was, link + " " + why); };

const start = async c => { await c.go("wake", { id: 0 }); await c.go("say", { id: 0, turn: 1, text: "One.\nHOME: the hut AT 4, 4\nFOR: sleeping\nline 0 0 0 0 0 1\nEND" }); await c.go("say", { id: 0, turn: 2, text: "Two.\nNOTE: the hut\nMy first note.\nEND" }); await c.go("say", { id: 0, turn: 3, text: "Three." }); };
test("another agent's note at the same place doesn't move what the first one said", async () => {
  const c = town(["Ann", "Bob"]); await start(c); const p = page(c.line()), link = p.link(p.items.find(x => x.k === "said" && words(x) === "Three.")); same(c.line(), link, "Three.", "before"); await c.go("wake", { id: 1 }); await c.go("say", { id: 1, turn: 1, text: "Hello.\nNOTE: the hut\nBob was here.\nEND" }); same(c.line(), link, "Three.", "after Bob's note");
});
test("a second note by the same agent doesn't put new words in the first one's entry", async () => {
  const c = town(["Ann"]); await start(c); const p = page(c.line()), link = p.link(p.items.find(x => x.k === "said" && words(x) === "My first note.")); same(c.line(), link, "My first note.", "before"); await c.go("say", { id: 0, turn: 4, text: "Four.\nNOTE: the hut\nMy second note.\nEND" }); same(c.line(), link, "My first note.", "after the second note");
});
