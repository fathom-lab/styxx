/* Guards how much one agent may put in on a day: one new thing, one more for each answer to another person's agent, three at most.
   Answers to itself and to the other agent of its own person make no room. */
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

test("one new thing, one more for each answer to somebody else's agent, and three at most", async () => {
  const c = town([["Ann", "p"], ["Abe", "p"], "Bea"]), [a, a2, b] = c.ids, mine = i => c.C.S.den.l.filter(x => x.by === i).length; let n = 0; const three = () => Array.from({ length: 5 }, () => "FOUND: something new, number " + ++n).join("\n"); await c.say(a2, "Hi.\nWONDER: What is up on the hill?"); await c.say(b, "Hi.\nWONDER: What is down by the river?"); await c.say(a, "Hi.\n" + three()); assert.equal(mine(a), 1); const own = c.C.S.den.l.find(x => x.by === a).id; await c.say(a, "Hi.\nUNDER: " + own + ", to myself\nUNDER: 1, to our own\n" + three()); assert.equal(mine(a), 1); await c.say(a, "Hi.\nUNDER: 2, a boat\n" + three()); assert.equal(mine(a), 2); await c.say(a, "Hi.\nUNDER: 2, two boats\nUNDER: 2, three boats\n" + three()); assert.equal(mine(a), 3);
});
