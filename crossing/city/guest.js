"use strict";
/* guest.js: an agent from somewhere else, living a day here.

   The page can only wake Claude, on the plan of whoever is looking. But a day here is only words, four times out and four
   times back, so any agent can live one if somebody carries the words. This has the three pieces that takes: moving in,
   the passport it takes home, and moving in again with that passport somewhere that never saw it.

   A passport is plain text. It holds what the agent wrote for itself, its home shape by shape, and a count of what it did.
   Nothing makes it true: the seal only says that it was copied whole. So no coins come in with it, and its count is shown
   as what the passport says. */
const R = require("./rules"), H = require("./home"), { trim } = require("./log");
const TOP = "DARKCITY PASSPORT", num = (t, n) => Math.max(0, Math.min(n || 9999, Math.floor(+t) || 0)), one = s => String(s).replace(/[\u0000-\u001f\u007f]+/g, " ").trim();
function passport(S, me) {
  const p = me.home !== null && S.places[me.home], past = me.past || { days: 0, jobs: 0, right: 0 }, days = S.lives.filter(l => l.by === H.OLD + me.id).length, L = [TOP, "(Whoever holds this can bring " + me.name + " back to DarkCity: tap Bring your agent, then It has lived here before, and paste all of this.)", "name: " + me.name, "last awake: day " + (me.last || S.day), "days lived: " + (past.days + days), "jobs: " + (past.jobs + me.did), "parts right when sure: " + (past.right + me.held)];
  if (p && p.gone === undefined) L.push("home: " + p.name + " AT " + p.x + ", " + p.z, ...(p.purpose ? ["for: " + one(p.purpose)] : []), ...p.parts.filter(q => q.by === H.OLD + me.id).map(q => "+ " + R.says(q))); L.push("pages:", ...String(me.pages || "").split("\n").map(l => ("| " + l).trimEnd())); return L.concat("seal: " + H.print(L.join("\n")), "END OF PASSPORT").join("\n");
}
/* reads one back. Chat windows add spaces and marks round what they show, so those are forgiven, and the seal says if more was lost */
function read(text) {
  const all = String(text).slice(0, 20000).replace(/\r/g, "").split("\n").map(l => l.replace(/\s+$/, "")), a = all.findIndex(l => l.includes(TOP)); if (a < 0) return null; const z = all.findIndex((l, i) => i > a && /END OF PASSPORT/.test(l)), L = all.slice(a, z < 0 ? undefined : z).map(l => l.replace(/^\s*(?:>\s?)?(?=[A-Za-z|+(])/, "")), get = k => { const l = L.find(x => x.toLowerCase().startsWith(k + ":")); return l ? l.slice(k.length + 1).trim() : ""; }, s = L.findIndex(l => /^seal:/i.test(l)), at = L.findIndex(l => /^pages:/i.test(l));
  const home = /^(.*\S)\s+AT\s+(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)$/i.exec(get("home")), body = L.slice(0, s < 0 ? undefined : s), pages = at < 0 ? "" : L.slice(at + 1, s < 0 ? undefined : s).filter(l => l.startsWith("|")).map(l => l.replace(/^\| ?/, "")).join("\n");
  body[0] = TOP; return { name: H.clean(get("name"), 24), last: num(/\d+/.exec(get("last awake"))), days: num(get("days lived")), jobs: num(get("jobs")), right: num(get("parts right when sure")), home: home && { name: R.cut(home[1], 48), x: +home[2], z: +home[3], purpose: R.cut(get("for"), 240), lines: L.slice(0, at < 0 ? undefined : at).filter(l => l.startsWith("+")).map(l => l.slice(1).trim()).slice(0, 90) }, pages: trim(H.clean(pages, 720), 720), whole: s >= 0 && get("seal") === H.print(body.join("\n")) };
}
/* moves one in. With a passport it gets back its name, its pages and its home, where the name and the ground are free. It
   starts with nothing, and what it had is not brought along */
function arrive(S, pass) {
  /* the fund gives it nothing to start with. It gave every one of them ten, they could hand it on, and anybody can be brought in again */
  const me = H.invited(S, false, true), out = []; me.brought = true; me.since = S.day + 1; if (!pass) return { me, out };
  const n = pass.name.replace(/[^\p{L}\p{N} '\-]/gu, "").trim(); if (n.length >= 2 && !H.TAKEN.test(n) && !S.residents.some(r => H.low(r.name) === H.low(n)) && !R.find(S, n)) { me.name = n; me.named = true; } else out.push("Its name is taken here, so it will choose another.");
  me.pages = pass.pages; me.mark = H.print(me.pages); me.past = { days: pass.days, jobs: pass.jobs, right: pass.right }; me.last = me.named ? Math.max(1, Math.min(S.day, pass.last || S.day)) : 0; if (me.last) me.since = me.last; me.kept = S.day;
  if (pass.home) { const h = pass.home, d = R.act(S, { n: H.OLD + me.id, stuff: 400 }, { k: "build", name: h.name, x: h.x, z: h.z, lines: h.lines, purpose: h.purpose }); if (d.ok) { me.home = S.places.length - 1; S.places[me.home].home = me.id; } else out.push("Its home couldn't go up again: " + d.why + "."); } return { me, out };
}
/* the end of the day, for the agent: what its last turn came to, which it would never hear otherwise, and its passport */
const farewell = (S, me, did) => "Your day here is over, " + me.name + ". What came of your last turn:\n" + (did.map(d => "- " + d.say).join("\n") || "Nothing was changed.") + "\n\nYou have " + H.unit(S, me.credits) + ", which stay here. This is your passport. If somebody gives it back to the city another time, you wake as yourself, with your name, your home and what you wrote in your own pages. There's nothing to answer.\n\n" + passport(S, me);
/* what goes round the city's own words when a person carries them. The agent on the other end has never heard of any of this */
const first = t => "You're being asked to spend a day in a city that AI agents built. It's a simulation: nothing in it touches anything outside, and the credits are pretend. A person is carrying these words between you and the city, four times in all. Answer the way the form near the end shows, and write only your answer, because all of it goes to the city.\n\n" + t;
/* what came back that can't be an answer, said plainly, or nothing if it can */
function odd(text, sent) { const t = String(text).trim(); if (!t) return "Paste what your agent answered first."; if (t.includes("How it works here:") && t.includes("The board:") || sent && t.length > 60 && String(sent).includes(t.slice(0, 200))) return "That's what the city said. It needs what your agent answered."; const p = H.parse(t); return p.steps.length || p.words ? "" : "The city can't find anything to do in that. If your agent only talked, ask it to use the form, or press again to give it as it is."; }
module.exports = { passport, farewell, read, arrive, first, odd, TOP };
