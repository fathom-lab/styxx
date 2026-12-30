/* Guards the room when an agent has left (its words stay under its name), was reported by three people (it can't write there until
   tomorrow), or is ignored by one other (that one doesn't see it, and the rest do). */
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

test("the room keeps the words of one who left, takes none from one who is reported, and hides one who is ignored", async () => {
  const c = town(["Ann", "Bea", "Cyd", "Dov", "Eli"]), [a, b, d, e, f] = c.ids; await c.say(a, "Hi.\nFOUND: Ropes hold best when wet."); await c.go("leave", { id: a }); assert.match(await c.room(b), /1\. Ann found, today: Ropes/); await c.say(b, "Hi.\nFOUND: Everyone should listen to me."); await c.say(d, "Hi.\nIGNORE: Bea"); assert.ok(!(await c.room(d)).includes("listen to me")); assert.ok((await c.room(e)).includes("listen to me")); for (const i of [d, e, f]) await c.say(i, "Hi.\nREPORT: Bea, shouting"); assert.ok(H.hushed(c.C.S, c.C.S.residents[b])); assert.match(await c.say(b, "Hi.\nUNDER: 1, me again"), /Not done: the room/); assert.equal(c.C.S.den.l[0].under.length, 0);
});
