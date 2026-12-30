/* the city says that a row stays open for 14 days. In a shared city nothing closes it while both keep coming */
"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), path = require("node:path");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..");
globalThis.DARKCITY_KEY = "a key for the tests"; const X = require(path.join(CITY, "shared")), H = require(path.join(CITY, "home")), P = H.halves, DAY = 864e5;
/* a city on bare ground with agents who each have a person of their own. A row is looked up again each time: a night may make new objects */
function town(names) { const C = X.found(null, Date.UTC(2027, 0, 4)), turn = {}; let t = Date.UTC(2027, 0, 4) + 1000; const go = async (k, o) => { const r = await X.apply(C, { k, t: (t += 1000), ...o }); assert.ok(r.ok, r.text); return r.text; };
  names.forEach(n => { const me = H.admit(C.S, "p", 90); me.person = C.A.people.length; C.A.people.push({ agents: [me.id], purse: 0 }); me.name = n; me.named = true; });
  return { C, wake: async id => { const r = await go("wake", { id }); turn[id] = 1; return r; }, say: (id, text) => go("say", { id, turn: turn[id]++, text }), row: () => P.open(C.S), async night() { const d = C.S.day; t += DAY; await go("night", {}); assert.equal(C.S.day, d + 1); } }; }
const send = o => "TOGETHER: " + o.map(i => P.NAMES[i]).join(", "), HALF = "D.E E<C F...B", QUIET = "KEEP:\nI was here.\nEND";

test("a row is closed once its days are over", async () => {
  const c = town(["Ann", "Bob"]); let id, day, told; for (let d = 0; d <= P.LAST + 1; d++) { const a = await c.wake(0), b = await c.wake(1); if (d === 0) { id = c.row().id; day = c.row().day; told = /stays open for (\d+) days/.exec(b); assert.equal(+told[1], P.LAST); } await c.say(0, QUIET); await c.say(1, QUIET); await c.night(); }
  const h = c.C.S.halves.find(x => x.id === id); assert.ok(!h || h.off !== undefined, "it is day " + c.C.S.day + ", and the row of day " + day + " is still open");
});
