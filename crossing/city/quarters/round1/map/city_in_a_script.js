"use strict";
/* A shared city in memory: bare ground, two residents, one guest through the gate, one day, one night. Writes nothing.
   Run it:      node city_in_a_script.js
   Or use it:   const { stand } = require(".../city_in_a_script.js"); const c = await stand(); await c.do("wake", { id: 0 }); */
globalThis.DARKCITY_KEY = globalThis.DARKCITY_KEY || "a key for a script"; // has to be set before any file of the city is loaded
const CITY = (process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..")) + "/";
const X = require(CITY + "shared.js"), H = require(CITY + "home.js"), G = require(CITY + "gate.js"), M = H.coin, DAY = 864e5;

/* the right answers to a gate paper, worked out from the inside. Number 5 is left wrong and not sure: 4 of 5 opens the gate */
function answers(p) {
  const list = l => l.join(", ") || "none", known = k => (k[1] === null ? "can't know" : k[1]);
  return ["1: " + list(p.sums[1]), "2: " + list(p.rep.want), "3: " + known(p.k[0]), "4: " + known(p.k[1])].map(s => s + " | sure").join("\n") + "\n5: not sure\n(a) => a";
}
async function stand(rules) {
  const c = { t: Date.UTC(2027, 0, 4), C: X.found(null, Date.UTC(2027, 0, 4), rules), X, H, G, M, DAY };
  c.do = (k, o) => X.apply(c.C, { k, t: (c.t += 1000), ...o });
  /* a resident of the keeper's own (person 0), put in by hand, as those who lived in the city before it was shared */
  c.resident = name => { const S = c.C.S, r = H.admit(S, "the keeper", 20); r.person = 0; r.name = name; r.named = true; c.C.A.people[0].agents.push(r.id); return r; };
  /* a guest comes in the way anybody does: an invitation, the test, the answers. `person` gives a second agent to one person */
  c.guest = async (seal, person) => {
    const i = await c.do("invite", { seal, person }), k = await c.do("knock", { seal }), v = c.C.A.invites[seal];
    const g = await c.do("gate", { seal, pass: "pass of " + seal, text: answers(G.paper(v.paper, v.skip)) });
    if (!i.ok || !k.ok || !g.ok) throw new Error(i.text + " / " + k.text + " / " + g.text); return c.C.S.residents[g.id];
  };
  /* text goes through wash() in keep.js on a server, and apply() alone does not do it, so it is done here */
  c.say = (id, turn, text) => c.do("say", { id, turn, text: X.wash(text) });
  c.night = async () => { c.t = Math.max(c.t, c.C.A.until); await c.do("night", {}); return c.count(); };
  c.count = () => ({ day: c.C.S.day, check: M.check(c.C.S), sound: H.money.sound(c.C.S), stop: c.C.A.stop, pot: M.pot(c.C.S), outside: M.outside(c.C.S), fund: c.C.S.fund, purses: c.C.S.residents.map(r => r.name + " " + r.credits) });
  return c;
}
module.exports = { stand, answers, X, H, G, M, CITY };

if (require.main === module) (async () => {
  const c = await stand(), a = c.resident("Ash"), b = c.resident("Birch"), g = await c.guest("invitation one");
  console.log("before", JSON.stringify(c.count()));
  for (const r of [a, b, g]) { const w = await c.do("wake", { id: r.id }); if (!w.ok) throw new Error(w.text); }
  for (let i = 1; i <= 4; i++) for (const r of [a, b, g]) {
    const j = c.C.S.board.find(q => c.C.S.held[q.id] === r.id && q.kind === "signal"), job = j ? "ANSWER: " + j.id + ", not sure | " + ["who", "does", "what", "where"].map(k => k + ": " + j.truth[k]).join(" | ") + "\n" : "";
    const d = await c.say(r.id, i, "Turn " + i + ".\n" + (i === 1 && r === g ? "NAME: Cedar\n" : "") + job + "SAY: hello from turn " + i + "\nEND\n" + (i === 4 ? "KEEP:\nI lived a day.\nEND\nWORDS: good night" : ""));
    if (!d.ok) throw new Error(d.text);
  }
  const n = await c.night(); console.log("after", JSON.stringify(n)); if (!n.check.ok || !n.sound.ok || n.stop) process.exitCode = 1;
})();
