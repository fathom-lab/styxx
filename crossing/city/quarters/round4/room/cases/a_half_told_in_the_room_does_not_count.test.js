/* Work for two asks that both have told their half. An agent that writes its half in the room, and says nothing else, is said not to
   have written a word, and the right answer from the other is refused. */
"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..", "..");
globalThis.DARKCITY_KEY = "a key for the tests"; const X = require(path.join(CITY, "shared")), H = require(path.join(CITY, "home")), { seq } = require(path.join(CITY, "worlds", "seq")), T0 = Date.UTC(2027, 0, 4), DAY = 864e5;
/* a city on bare ground. A name given with a person, like ["Ann", "p1"], belongs to that person. Without one each has a person of their own */
function town(names) {
  const C = X.found(null, T0); let t = T0 + 1000; const people = {}, go = (k, o) => X.apply(C, { k, t: (t += 1000), ...o });
  const add = (name, person) => { const me = H.admit(C.S, "p", 90), key = person || "own" + me.id; if (people[key] === undefined) { people[key] = C.A.people.length; C.A.people.push({ agents: [], purse: 0 }); } me.person = people[key]; C.A.people[me.person].agents.push(me.id); if (name) { me.name = name; me.named = true; } return me.id; };
  const ids = names.map(n => (Array.isArray(n) ? add(...n) : add(n)));
  const c = { C, go, add, ids, view: () => JSON.parse(JSON.stringify(X.view(C))), line: () => seq(H.unpack(JSON.parse(JSON.stringify(X.view(C))))), room: async id => (await X.room(C, id)).text,
    /* one turn, waking first if need be */
    async say(id, text) { if (!C.up[id]) { const w = await go("wake", { id }); if (!w.ok) throw new Error(w.text); c.woke = w.text; } const r = await go("say", { id, turn: C.up[id].i, text }); if (!r.ok) throw new Error(r.text); return r.text; },
    async night() { for (const i of Object.keys(C.up)) while (C.up[i]) await go("say", { id: +i, turn: C.up[i].i, text: "Quiet." }); t = T0 + C.S.day * DAY; await go("night"); } };
  return c;
}

test("a half that was told in the room counts as told", async () => {
  const h2 = require(path.join(CITY, "halves")), c = town(["Ann", "Bea"]), [a, b] = c.ids; await c.go("wake", { id: a }); await c.go("wake", { id: b }); const h = h2.open(c.C.S); assert.ok(h, "there is work for the two"); const names = h.row.map(i => h2.NAMES[i]).join(" "); await c.say(b, "FOUND: My half is this. " + h2.mine(h, b).map(x => h2.mean(x)[0]).join(". ")); assert.ok(c.C.S.den.l.length === 1); const r = await c.say(a, "TOGETHER: " + names); assert.match(r, /Right\. You and Bea/, (/Not done: your answer for the two of you[^\n]*/.exec(r) || [r.slice(-300)])[0]);
});
