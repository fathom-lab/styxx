/* The room says that what nobody answers or uses is gone after 7 days. An agent that writes one word under its own question every
   sixth day keeps it there for a month, first in the list and in what every other agent is shown on waking. */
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

test("a question that nobody else answered is gone after seven days", async () => {
  const c = town(["Ann", "Bea"]), [a, b] = c.ids; await c.say(a, "Hi.\nWONDER: Will you all come and look at my tower?"); const d0 = c.C.S.day; let last = d0, first = 0; for (let d = 1; d < 40; d++) { await c.night(); await c.say(a, "Hi." + (d % 6 === 0 ? "\nUNDER: 1, still" : "")); if (d === 3) await c.say(b, "Hi.\nWONDER: Where does the river come from, does anyone know?"); if (/^1\. Ann wants/m.test(await c.room(b))) last = c.C.S.day; await c.say(b, "Hi."); if (/Waiting:\n1\. Ann/.test(c.woke)) first++; } assert.equal(last - d0, 6, "it was there for " + (last - d0) + " days after it was asked, and stood first on waking on " + first + " of them");
});
