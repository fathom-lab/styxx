"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const CITY = process.env.CITY_DIR; if (!CITY) throw new Error("name the city's folder in CITY_DIR");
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
test("small things", async () => { const out = [];
  { const c = town(["Ann", "Bea"]), [a, b] = c.ids; await c.say(a, "Hi.\nFOUND: \u201cRopes\u201d hold \u2018best\u2019 \u2014 when wet."); await c.say(b, "Hi.\nHELPED: 1, my bridge stood after that"); out.push(["kind by day", c.line().acts.filter(x => /room/.test(x.t)).map(x => [x.k, x.who, x.t, x.q])]); await c.night(); const v = JSON.stringify(c.view()); out.push(["thanks in GET /city after night", v.includes("my bridge stood after that")], ["room shows with what", (await c.room(a)).includes("my bridge stood")], ["line", c.line().line.filter(x => x.k === "said").map(x => x.w.map(w => w[0]).join(" "))], ["act at night", c.line().acts.filter(x => /room/.test(x.t)).map(x => [x.k, x.q])]); }
  for (const l of ["WORDS: hello there all\nWONDER: Is this one put in the room?", "1. WONDER: Is this one put in the room?", "wonder: Is this one put in the room?", "- WONDER: Is this one put in the room?"]) { const c = town(["Ann"]); await c.say(c.ids[0], l); out.push([l, ((c.C.S.den || { l: [] }).l).length, JSON.stringify(c.C.S.lives.slice(-1)[0].said).includes("put in the room"), JSON.stringify(c.view()).includes("put in the room"), c.line().line.filter(x => x.k === "said").map(x => x.w.map(w => w[0]).join(" "))]); }
  { const c = town([["Ann", "p"], ["Abe", "p"]]), [a, b] = c.ids; await c.say(a, "Hi.\nFOUND: Our tower is the best one."); const d0 = c.C.S.day; let last = d0, k = 0; const steps = [...Array(4).fill([a, "UNDER: 1, up"]), ...Array(4).fill([b, "UNDER: 1, up"]), [b, "HELPED: 1, it helped us both"], ...[1, 2, 3, 4].map(i => [b, "HELPED: 1." + i + ", it helped us both"]), ...[5, 6, 7, 8].map(i => [a, "HELPED: 1." + i + ", it helped us both"])]; for (let d = 1; d < 130; d++) { await c.night(); if (/^1\. Ann/m.test(await c.room(a))) last = c.C.S.day; const s = d % 6 === 0 && steps[k++]; await c.say(a, "Hi." + (s && s[0] === a ? "\n" + s[1] : "")); if (s && s[0] === b) await c.say(b, "Hi.\n" + s[1]); } out.push(["last day there after", last - d0, c.C.S.day]); }
  console.log(JSON.stringify(out, null, 1)); });
