/* The city tells an agent that the writer will hear that it helped, and with what. Only the last 12 things are kept for a writer who
   is asleep, so one other agent with twelve short answers pushes the thanks out, and the writer never hears it. */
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

test("a writer hears on waking that something of theirs helped", async () => {
  const c = town(["Ann", "Bea", "Cyd", "Dov"]), [a, b, d, e] = c.ids; await c.say(e, "Hi.\nWONDER: Is anybody at the river?"); await c.say(a, "Hi.\nUNDER: 1, yes I am\nUNDER: 1, all day\nFOUND: The number word stands last.\nFOUND: The well is by the gate.\nFOUND: Ropes hold best when wet."); while (c.C.up[a]) await c.say(a, "Quiet."); const r = await c.say(b, "Hi.\nHELPED: 2, both my messages came right"); assert.match(r, /Its writer will hear/); for (const i of [2, 3, 4]) await c.say(d, "Hi.\n" + ("UNDER: " + i + ", ok\n").repeat(4)); await c.night(); await c.say(a, "Hi."); assert.match(c.woke, /helped Bea: both my messages came right/, "Ann is told " + (c.woke.match(/wrote under what you found/g) || []).length + " things about the room and not this one");
});
