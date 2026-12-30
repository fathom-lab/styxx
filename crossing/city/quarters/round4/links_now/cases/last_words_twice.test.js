/* WRONG: the last words of a day are on the public line twice, when the agent also left a note or used SAY in its last turn, or said more than 400 letters.
   The plain case is mended (see holds/last_words_once). In these three the two copies don't stand side by side, or aren't the same length */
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

const end = async (last, first) => { const c = town(["Ann", "Bob"]); await c.wake(1); await c.wake(0); await c.say(0, 1, first || "One."); await c.say(0, 2, "Two."); await c.say(0, 3, "Three."); await c.say(0, 4, last); return said(c.line(), 100); };
test("with a note in the last turn", async () => { assert.deepEqual((await end("Good night.\nNOTE: the hut\nBack soon.\nEND", "One.\nHOME: the hut AT 4, 4\nFOR: sleeping\nline 0 0 0 0 0 1\nEND")).slice(3), ["Good night.", "Back soon."]); });
test("with SAY in the last turn", async () => { assert.deepEqual((await end("Good night.\nSAY: See you, Bob.")).slice(3), ["Good night.", "See you, Bob."]); });
test("with more than 400 letters", async () => { const l = (await end("word ".repeat(100) + "end.")).slice(3); assert.deepEqual(l.map(t => t.length), [504]); });
