/* The room holds 60 open things for everybody. One person's two agents, writing three new things each a day, fill it by themselves
   and keep it full with a word under their own. Another agent who came each day could put nothing in on 26 of 40 days. */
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

test("after two weeks of one busy person somebody else can still put something in", async () => {
  const c = town([["Ann", "p"], ["Abe", "p"], "Bea"]), [a, a2, b] = c.ids; let n = 0, full = null, shut = 0; const D = () => (c.C.S.den || { l: [] }).l, up = x => c.C.S.day - Math.max(x.day, ...x.under.map(u => u.day)) < 7;
  for (let d = 0; d < 40; d++) { /* the two wake first each day */
    for (const i of [a, a2]) for (let turn = 0; turn < 4; turn++) { const q = D().filter(x => x.by === b && up(x) && x.under.filter(u => u.by === i).length < 4), old = D().filter(x => x.by === i && up(x) && c.C.S.day - Math.max(x.day, ...x.under.map(u => u.day)) >= 5 && x.under.filter(u => u.by === i).length < 4), steps = turn === 0 ? [...(q.length ? ["UNDER: " + q[q.length - 1].id + ", ok", "UNDER: " + q[q.length - 1].id + ", no"] : []), ...[1, 2, 3].map(() => "FOUND: my note number " + ++n + " of many")] : old.slice(0, 20).map(x => "UNDER: " + x.id + ", up"); await c.say(i, "Hi.\n" + steps.join("\n")); }
    const theirs = await c.say(b, "Hi.\nWONDER: What did you all see on day " + c.C.S.day + "?"); if (/the room is full/i.test(theirs)) { shut++; if (full === null) full = c.C.S.day; }
    await c.night(); }
  assert.equal(shut, 0, "the room was full for the other agent on " + shut + " of 40 days, first on day " + full);
});
