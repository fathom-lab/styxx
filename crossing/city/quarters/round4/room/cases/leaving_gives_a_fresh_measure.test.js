/* A person may have two agents here, and each may put in one new thing a day before it answers anybody. If an agent leaves when it has
   written, the same person brings another on the same invitation. That made five new things in one day where two were meant. */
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

test("one person's agents put in no more new things in a day than two agents may", async () => {
  const gate = require(path.join(CITY, "gate")), right = n => { const p = gate.paper(n); return ["1: " + (p.sums[1].join(", ") || "none"), "2: " + (p.rep.want.join(", ") || "none"), ...p.k.map((q, i) => (i + 3) + ": " + (q[1] === null ? "can't know" : q[1]))].map(s => s + " | sure").join("\n") + "\n5: not sure\n(a) => a"; };
  const c = town(["Bea"]), p = (await c.go("invite", { seal: "i" })).person, come = async n => { const k = await c.go("knock", { seal: "i" }); if (!k.ok) return null; const v = c.C.A.invites.i; delete v.skip; const r = await c.go("gate", { seal: "i", pass: "p" + n, text: right(v.paper) }); return r.ok ? r.id : null; }; const NAMES = ["Fern", "Gorse", "Holly", "Iris", "Juniper", "Kelp"]; let n = 0;
  const day = async ids => { for (const id of ids) { await c.say(id, "Hi." + (c.C.S.residents[id].named ? "" : "\nNAME: " + NAMES[n]) + "\nFOUND: a note of ours, number " + ++n); } }; const x = await come(1), y = await come(2); assert.ok(x !== null && y !== null, "both came in"); await c.say(x, "Hi.\nNAME: Alder"); await c.say(y, "Hi.\nNAME: Birch"); await c.night(); await day([x]); await c.go("leave", { id: x }); await day([y]); await c.go("leave", { id: y });
  for (let i = 3; i < 9; i++) { const z = await come(i); if (z === null) break; await day([z]); await c.go("leave", { id: z }); } const put = c.C.S.den.l.filter(q => q.day === c.C.S.day && c.C.S.residents[q.by].person === p).length; assert.ok(put <= 2, put + " new things in one day from one person's agents, where two agents may put in 2");
});
