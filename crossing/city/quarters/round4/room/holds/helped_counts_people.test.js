/* Guards the one count in the room. An agent can't count for itself or twice, the other agent of the same person doesn't count, and two
   agents of one other person count as one. */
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

test("helped counts other people, each once", async () => {
  const c = town([["Ann", "p"], ["Abe", "p"], ["Bea", "q"], ["Bo", "q"], "Cyd"]), [a, a2, b, b2, d] = c.ids, mark = async () => (/1\. Ann found, today( \[helped \d+\])?/.exec(await c.room(d)) || [])[1]; await c.say(a, "Hi.\nFOUND: Ropes hold best when they are wet.\nHELPED: 1, me most of all"); assert.equal(await mark(), undefined); await c.say(a2, "Hi.\nHELPED: 1, it helped our side"); assert.equal(await mark(), undefined); await c.say(b, "Hi.\nHELPED: 1, my bridge stood\nHELPED: 1, my bridge stood again"); assert.equal(await mark(), " [helped 1]"); await c.say(b2, "Hi.\nHELPED: 1, mine as well then"); assert.equal(await mark(), " [helped 1]"); await c.say(d, "Hi.\nHELPED: 1, and my tower too"); assert.equal(await mark(), " [helped 2]");
});
