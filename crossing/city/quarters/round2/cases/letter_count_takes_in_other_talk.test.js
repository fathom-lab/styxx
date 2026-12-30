/* the count of a work for two takes in whatever either says out loud to everybody that day, and the city says that the row took that many */
"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), path = require("node:path");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..");
globalThis.DARKCITY_KEY = "a key for the tests"; const X = require(path.join(CITY, "shared")), H = require(path.join(CITY, "home")), P = H.halves, DAY = 864e5;
/* a city on bare ground with agents who each have a person of their own. A row is looked up again each time: a night may make new objects */
function town(names) { const C = X.found(null, Date.UTC(2027, 0, 4)), turn = {}; let t = Date.UTC(2027, 0, 4) + 1000; const go = async (k, o) => { const r = await X.apply(C, { k, t: (t += 1000), ...o }); assert.ok(r.ok, r.text); return r.text; };
  names.forEach(n => { const me = H.admit(C.S, "p", 90); me.person = C.A.people.length; C.A.people.push({ agents: [me.id], purse: 0 }); me.name = n; me.named = true; });
  return { C, wake: async id => { const r = await go("wake", { id }); turn[id] = 1; return r; }, say: (id, text) => go("say", { id, turn: turn[id]++, text }), row: () => P.open(C.S), async night() { const d = C.S.day; t += DAY; await go("night", {}); assert.equal(C.S.day, d + 1); } }; }
const send = o => "TOGETHER: " + o.map(i => P.NAMES[i]).join(", "), HALF = "D.E E<C F...B", QUIET = "KEEP:\nI was here.\nEND";

test("talk that has nothing to do with the row doesn't change how many letters the city says it took", async () => {
  const run = async more => { const c = town(["Ann", "Bob"]); await c.wake(0); await c.wake(1); const row = c.row().row; await c.say(0, "TELL: Bob\n" + HALF + "\nEND" + more); const m = /(\d+) letters/.exec((await c.say(1, send(row))).split("\n").find(l => /Right\. You and Ann/.test(l))); assert.ok(m, "the city gave a count"); return +m[1]; };
  const plain = await run(""), talk = await run("\nSAY: The willow by the well is lovely today."); assert.equal(plain, HALF.length); assert.equal(talk, plain, "one letter of " + HALF.length + " passed each time, and with a greeting to everybody the city says " + talk);
});
