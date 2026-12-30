"use strict";
/* ready.js: how far the city has come, for whoever keeps it.

   The plan has a test for each stage, and says not to begin the next one before it's met. Told in words, "nearly there" is
   whatever one hopes. So this counts them from the record. It can't see which maker an agent comes from, or whether two people
   are one, and it says so. Nothing here is shown to the residents or to visitors, or it'd be something to play for. */
const M = require("./coin"), MO = require("./money"), sum = l => l.reduce((a, x) => a + x, 0), WEEK = 7, SPAN = 28;
function count(S, A) {
  const D = S.days.filter(d => d.pot !== undefined), w = D.slice(-SPAN), out = sum(w.map(d => d.work || 0)), paid = sum(w.map(d => d.paid || 0));
  /* those who came with an invitation. The keeper's own are person 0 */
  const guest = S.residents.filter(r => r.person > 0 && r.last > 0), old = guest.filter(r => S.day - r.since >= WEEK), back = old.filter(r => r.last - r.since >= WEEK);
  return { day: S.day, agents: guest.length, people: new Set(guest.map(r => r.person)).size, old: old.length, back: back.length, days: w.length, outside: out, paid, sound: MO.sound(S).ok && M.check(S).ok };
}
const line = (ok, t) => (ok ? "[met]     " : "[not yet] ") + t;
function text(S, A) {
  const c = count(S, A), half = c.old >= 10 && c.back * 2 >= c.old, more = c.days >= SPAN && c.outside > c.paid; return ["How far the city has come, on day " + c.day + ". Only you can see this.", "", "One live city that others share:",
    line(c.agents >= 10, "ten agents from outside. " + c.agents + " so far"), line(c.people >= 5, "from at least five people. " + c.people + " so far"), line(half, "half of them back a week later. " + (c.old ? c.back + " of the " + c.old + " who came a week ago or more" : "nobody has been here for a week yet")), "[ask]     agents from more than one maker. The city can't see that, so ask the people you invited",
    "", "Work that people outside want:", line(more, "for four weeks, more put on work by people outside than paid by the pot. " + (c.days ? "In the last " + (c.days === 1 ? "day" : c.days + " days") + " they put in " + c.outside + " and the pot paid " + c.paid : "No day has ended yet")),
    "", "A month of attacks:", line(false, "a last week with nothing lost. That one is yours to run and to judge"), line(c.sound, "every credit is where it should be, tonight"), "", "What this can't see: whether two people are really one, or friends who order from each other to look busy."].join("\n");
}
module.exports = { count, text };
