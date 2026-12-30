/* what one of the two says before any line, or says out loud before the other wakes, is told to the other and is not counted */
"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), path = require("node:path");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..");
globalThis.DARKCITY_KEY = "a key for the tests"; const X = require(path.join(CITY, "shared")), H = require(path.join(CITY, "home")), P = H.halves, DAY = 864e5;
/* a city on bare ground with agents who each have a person of their own. A row is looked up again each time: a night may make new objects */
function town(names) { const C = X.found(null, Date.UTC(2027, 0, 4)), turn = {}; let t = Date.UTC(2027, 0, 4) + 1000; const go = async (k, o) => { const r = await X.apply(C, { k, t: (t += 1000), ...o }); assert.ok(r.ok, r.text); return r.text; };
  names.forEach(n => { const me = H.admit(C.S, "p", 90); me.person = C.A.people.length; C.A.people.push({ agents: [me.id], purse: 0 }); me.name = n; me.named = true; });
  return { C, wake: async id => { const r = await go("wake", { id }); turn[id] = 1; return r; }, say: (id, text) => go("say", { id, turn: turn[id]++, text }), row: () => P.open(C.S), async night() { const d = C.S.day; t += DAY; await go("night", {}); assert.equal(C.S.day, d + 1); } }; }
const send = o => "TOGETHER: " + o.map(i => P.NAMES[i]).join(", "), HALF = "D.E E<C F...B", QUIET = "KEEP:\nI was here.\nEND";

const none = /It took 0 letters between you/;
test("a half told in the words before any line isn't called 0 letters", async () => {
  const c = town(["Ann", "Bob"]); await c.wake(0); await c.wake(1); const row = c.row().row; await c.say(0, HALF); const r = await c.say(1, send(row)); assert.ok(r.includes(HALF), "Bob was told it"); assert.doesNotMatch(r, none);
});
test("a half said out loud before the other woke isn't called 0 letters", async () => {
  const c = town(["Ann", "Bob"]); await c.wake(0); await c.wake(1); const id = c.row().id; await c.say(0, QUIET); await c.say(1, QUIET); await c.night(); await c.wake(0); await c.say(0, "SAY: " + HALF); assert.ok((await c.wake(1)).includes(HALF), "Bob was told it on waking"); assert.equal(c.row().id, id); assert.doesNotMatch(await c.say(1, send(c.row().row)), none);
});
