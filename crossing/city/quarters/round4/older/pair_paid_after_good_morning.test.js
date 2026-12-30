/* WRONG IN THE CITY: Ann and Bob are both paid for a row that Ann worked out alone. Bob had said "Good morning." each day and nothing else, and
   nobody wrote a letter. The city says that neither half is enough, and refuses a guess only while the other has said no word at all */
"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), path = require("node:path");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..");
globalThis.DARKCITY_KEY = "key 24"; const X = require(path.join(CITY, "shared")), H = require(path.join(CITY, "home")), P = H.halves, DAY = 864e5;
/* a city on bare ground with agents who each have a person of their own. A row is looked up again each time: a night may make new objects */
function town(names) { const C = X.found(null, Date.UTC(2027, 0, 4)), turn = {}; let t = Date.UTC(2027, 0, 4) + 1000; const go = async (k, o) => { const r = await X.apply(C, { k, t: (t += 1000), ...o }); assert.ok(r.ok, r.text); return r.text; };
  names.forEach(n => { const me = H.admit(C.S, "p", 90); me.person = C.A.people.length; C.A.people.push({ agents: [me.id], purse: 0 }); me.name = n; me.named = true; });
  return { C, wake: async id => { const r = await go("wake", { id }); turn[id] = 1; return r; }, say: (id, text) => go("say", { id, turn: turn[id]++, text }), row: () => P.open(C.S), async night() { const d = C.S.day; t += DAY; await go("night", {}); assert.equal(C.S.day, d + 1); } }; }
const send = o => "TOGETHER: " + o.map(i => P.NAMES[i]).join(", "), HALF = "D.E E<C F...B", QUIET = "KEEP:\nI was here.\nEND";

test("a row isn't paid when all that the other said was good morning", async () => {
  const c = town(["Ann", "Bob"]); let id, F, paid = null; for (let d = 0; d < P.LAST && !paid; d++) { await c.wake(0); await c.wake(1); await c.say(1, "Good morning."); const h = c.row(); if (d === 0) { assert.ok(h, "there is a row"); id = h.id; F = P.fits(h.n, P.mine(h, 0), 1e4); assert.ok(F.length > 1, "Ann's half alone leaves more than one order"); } if (!h || h.id !== id || !F[d]) break;
    paid = /Right\. You and Bob get (\d+) each/.exec(await c.say(0, send(F[d]))); await c.say(1, QUIET); if (!paid) await c.night(); }
  assert.equal(paid && +paid[1], null, "on day " + c.C.S.day + " both were paid " + (paid && paid[1]) + ", and all that Bob had said was good morning");
});
