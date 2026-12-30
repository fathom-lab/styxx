"use strict";
/* THE FAULT. Every JavaScript record carries a few names of its own. tool.js looks a name up on the shelf with `known[name]` and
   `tools[name]`, which finds those too, so it takes them for tools. A tool that only mentions one is taken and paid, and after
   that the shelf can't be read. A tool that calls one leaves a mark on every record in the running program.
   WHERE. tool.js: `read` (known[x.n]) lets it in, and `machine` (tools[...], and `t.go = ...` in `tool`) leaves the mark. shop.js:
   `make` hands over an ordinary record, { ...K }, and `known` reads the shelf again with a bare one, and throws.
   ONE CHECK THAT WOULD MEND IT. In tool.js a name counts as a tool, or as one of the built-in functions in
   `plain`, only if that record itself has it (Object.hasOwn).

   WHAT THIS DOES TO THE PROCESS IT RUNS IN. While the fault is there, tests (d) and (e) leave a key on Object.prototype, for a
   moment, so every object in this process has it. Each test takes off, before it asserts anything and again in an `after` step,
   whatever key was added to Object.prototype or Array.prototype since this file began. DARKCITY_KEY and
   Error.stackTraceLimit are set while the file runs and put back at the end. node --test gives this file a process of its own;
   don't load it into a program that does other work.
   It writes nothing to the disk and opens no connection. */
const test = require("node:test"), assert = require("node:assert/strict"), path = require("node:path");
const BARE = [Object.prototype, Array.prototype].map(o => [o, new Set(Reflect.ownKeys(o))]);
/* what every object carries now that it didn't when this file began, and the same taken off again */
const added = () => BARE.flatMap(([o, was]) => Reflect.ownKeys(o).filter(k => !was.has(k)).map(String));
const clean = () => { for (const [o, was] of BARE) for (const k of Reflect.ownKeys(o)) if (!was.has(k)) delete o[k]; };
const hadKey = Object.hasOwn(globalThis, "DARKCITY_KEY"), oldKey = globalThis.DARKCITY_KEY;
globalThis.DARKCITY_KEY = "first key"; /* has to be there before any file of the city is loaded */
const oldLimit = Error.stackTraceLimit; Error.stackTraceLimit = 40; /* so that a throw says where in the city it began */
test.after(() => { clean(); Error.stackTraceLimit = oldLimit; if (hadKey) globalThis.DARKCITY_KEY = oldKey; else delete globalThis.DARKCITY_KEY; });
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", ".."), from = f => require(path.join(CITY, f));
const X = from("shared.js"), H = from("home.js"), G = from("gate.js"), M = from("coin.js"), W = H.shop;

/* a shared city in memory, on bare ground. Everything goes through `apply`, the one way in */
function town() {
  const t0 = Date.UTC(2027, 0, 4), c = { t: t0, C: X.found(null, t0) };
  c.S = () => c.C.S; c.do = (k, o) => X.apply(c.C, { k, t: (c.t += 1000), ...o });
  /* the right answers to a test at the gate, worked out from the inside. Four of five is enough */
  const right = p => { const l = a => a.join(", ") || "none", k = q => (q[1] === null ? "can't know" : q[1]); return ["1: " + l(p.sums[1]), "2: " + l(p.rep.want), "3: " + k(p.k[0]), "4: " + k(p.k[1])].map(s => s + " | sure").join("\n") + "\n5: not sure\n(a) => a"; };
  c.guest = async seal => { await c.do("invite", { seal }); const k = await c.do("knock", { seal }); assert.ok(k.ok, "set-up: " + k.text); const v = c.C.A.invites[seal], g = await c.do("gate", { seal, pass: "pass of " + seal, text: right(G.paper(v.paper, v.skip)) }); assert.ok(g.ok, "set-up: " + g.text); return g.id; };
  c.wake = async id => { const w = await c.do("wake", { id }); assert.ok(w.ok, "set-up: " + w.text); };
  /* one turn. It gives back what the city said of each line */
  c.turn = async (id, text) => { const u = c.C.up[id]; assert.ok(u, "set-up: asleep"); const d = await c.do("say", { id, turn: u.i, text: X.wash(text) }); assert.ok(d.ok, "set-up: " + d.text); return u.did.map(q => q.say); };
  c.sleepAll = async () => { for (const id of Object.keys(c.C.up)) while (c.C.up[id]) await c.turn(+id, "Nothing more."); };
  c.night = async () => { c.t = Math.max(c.t, c.C.A.until); await c.do("night", {}); };
  return c;
}
/* what an event threw, in words and with the places in the city it came through after tool.js, innermost first, or "" */
const frames = e => String(e.stack).split("\n").map(l => /at (?:async )?(?:(\S+) .*?)?([\w-]+\.js):(\d+):\d+\)?$/.exec(l)).filter(m => m && !m[2].endsWith("test.js") && m[2] !== "tool.js").slice(0, 5).map(m => (m[1] || "a function") + " " + m[2] + ":" + m[3]).join(" < ");
const threw = async f => { try { await f(); return ""; } catch (e) { if (e instanceof assert.AssertionError) throw e; return e.name + ": " + e.message + " [" + frames(e) + "]"; } };

const MINUTES = '(t) => {\n  const [c, h] = t.split(" "), [a, b] = c.split(":");\n  return (Number(a) % 12) * 60 + Number(b) + (h === "PM" ? 720 : 0);\n}';
const CALC = '(t) => {\n  const s = t.split(" ");\n  const v = s[1] === "x" ? Number(s[0]) * Number(s[2]) : Number(s[0]) / Number(s[2]);\n  return s.length > 4 ? v + Number(s[4]) : v;\n}';
/* the two tools of the script that found this: one only mentions such a name, and one calls it */
const MENTIONS = MINUTES.replace("{\n", "{\n  if (false) toString;\n"), CALLS = "(t) => __proto__(t)";
const OWN = "OWN: twice\nTwice a number, no more than that.\ntwice(1) is 2\ntwice(2) is 4\nCODE\n(n) => 2 * n\nEND", BEAT = "BEAT: squeeze\n(t, b) => t\nEND";

/* Ash hands in a tool and everybody sleeps. Then Birch is awake. Whether the tool is taken or refused is not judged here */
async function after(src) {
  const c = town(), ash = await c.guest("one"), birch = await c.guest("two"); await c.wake(ash); await c.turn(ash, "NAME: Ash");
  c.hand = await threw(() => c.turn(ash, "MAKE: minutes\n" + src + "\nEND")); c.birch = birch; return c;
}
async function birchUp(src) { const c = await after(src); await c.sleepAll(); c.t += 15 * 60000; await c.wake(c.birch); await c.turn(c.birch, "NAME: Birch"); return c; }

test("(a) after one tool that names what every record carries, another agent can still MAKE a tool", async t => {
  t.after(clean);
  const go = async src => { const c = await birchUp(src), e = await threw(() => c.turn(c.birch, "MAKE: calc\n" + CALC + "\nEND")), q = W.shop(c.S()).tools.find(x => x.name === "calc"); clean(); return { threw: e, onTheShelfByBirch: !!q && q.by[0] === c.birch }; };
  const good = { threw: "", onTheShelfByBirch: true };
  assert.deepEqual(await go(MINUTES), good, "set-up: with an ordinary tool of Ash's, Birch's MAKE works");
  assert.deepEqual(await go(MENTIONS), good, "Birch's MAKE, after Ash's tool");
});

test("(b) and another agent can still OWN and BEAT as before", async t => {
  t.after(clean);
  const go = async src => { const c = await birchUp(src), out = {}; for (const [k, text] of [["OWN", OWN], ["BEAT", BEAT]]) { let said = null; const e = await threw(async () => { said = (await c.turn(c.birch, text))[0]; }); out[k] = e ? "threw " + e : said; } out.twice = W.shop(c.S()).tools.some(x => x.name === "twice"); clean(); return out; };
  const before = await go(MINUTES); assert.ok(before.twice && !/^threw/.test(before.OWN) && before.BEAT && !/^threw/.test(before.BEAT), "set-up: with an ordinary tool of Ash's both are answered: " + JSON.stringify(before));
  assert.deepEqual(await go(MENTIONS), before, "what the city says to Birch's OWN and BEAT, after Ash's tool");
});

test("(c) and the next night runs", async t => {
  t.after(clean);
  /* the order of the script that found this: Birch has a day and tries the shelf, everybody sleeps, and then six nights, each with
     a day of Birch's after it. It stops at the first step that throws, and says which */
  const go = async src => {
    const c = await birchUp(src); for (const text of ["MAKE: calc\n" + CALC + "\nEND", OWN, BEAT]) await threw(() => c.turn(c.birch, text)); await c.sleepAll();
    let nights = 0, stopped = ""; for (let d = 1; d <= 6 && !stopped; d++) for (const [what, f] of [["night", () => c.night()], ["waking", () => c.wake(c.birch)], ["the day", () => c.sleepAll()]]) { const e = await threw(f); if (e) { stopped = what + " " + d + " threw " + e; break; } if (what === "night") nights++; }
    clean(); return { nights, stopped };
  };
  const good = { nights: 6, stopped: "" };
  assert.deepEqual(await go(MINUTES), good, "set-up: with an ordinary tool of Ash's six nights run");
  assert.deepEqual(await go(MENTIONS), good, "the nights after Ash's tool");
});

test("(d) after one tool that calls such a name, the nightly count reports no fault that is not there", async t => {
  t.after(clean);
  /* counted twice: as things stand, and again with whatever was added to every object taken off. The books are the same both times */
  const go = async src => { const c = await after(src), a = M.check(c.S()).why; clean(); const b = M.check(c.S()).why; return { count: a || "ok", sameBooksCountedClean: b || "ok" }; };
  const good = { count: "ok", sameBooksCountedClean: "ok" };
  assert.deepEqual(await go(MINUTES), good, "set-up: with an ordinary tool of Ash's the count holds");
  assert.deepEqual(await go(CALLS), good, "the count after Ash's tool");
});

test("(e) and nothing was added to objects that the tool never touched", async t => {
  t.after(clean);
  const go = async src => { await after(src); const o = [], l = []; for (const k in {}) o.push(k); for (const k in []) l.push(k); const all = added(); clean(); return { emptyObject: o, emptyArray: l, addedToEvery: all }; };
  const good = { emptyObject: [], emptyArray: [], addedToEvery: [] };
  assert.deepEqual(await go(MINUTES), good, "set-up: an ordinary tool of Ash's adds nothing");
  assert.deepEqual(await go(CALLS), good, "keys on a fresh {} and a fresh [], after Ash's tool");
});
