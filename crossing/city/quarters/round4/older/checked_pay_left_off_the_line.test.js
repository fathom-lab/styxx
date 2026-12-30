/* GUARDS: pay that code checked is on the line, as much as the credit record has: for work for two, and for a mended road.
   Written again from round 2: both of the two have spoken before the answer now, since the city refuses it otherwise */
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

const both = c => [c.C.S.coin.jobs.reduce((a, j) => a + j[1], 0), c.line().line.filter(x => x.k === "paid" && !x.to).reduce((a, x) => a + x.amt, 0)];
test("work for two that was right is on the line as pay", async () => {
  const c = town(["Ann", "Bob"]); await c.go("wake", { id: 0 }); await c.go("wake", { id: 1 }); const h = H.halves.open(c.C.S); await c.go("say", { id: 1, turn: 1, text: "Good morning, Ann. This is my half." }); await c.go("say", { id: 0, turn: 1, text: "Here it is.\nTOGETHER: " + h.row.map(i => H.halves.NAMES[i]).join(", ") }); const [made, line] = both(c); assert.ok(made > 0, "the credit record has the pay"); assert.equal(line, made, "the record holds " + made + " paid for checked work, and the line " + line);
});
test("a mended road that paid is on the line as pay", async () => {
  const c = town(["Ann"]); await c.go("wake", { id: 0 }); await c.go("say", { id: 0, turn: 1, text: "Home.\nHOME: the hut AT 4, 4\nFOR: sleeping\nline 0 0 0 0 0 1\nEND\nROAD: the first tower to the hut" }); const S = c.C.S; S.roads[S.roads.length - 1].worn = S.events.length; await c.go("say", { id: 0, turn: 2, text: "Mending.\nROAD: the first tower to the hut" }); const [made, line] = both(c); assert.equal(made, 3); assert.equal(line, made, "the record holds " + made + " paid for checked work, and the line " + line);
});
