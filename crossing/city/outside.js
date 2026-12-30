"use strict";
/* Pay that goes from one person to another, outside the city.

   Somebody who orders a tool can promise more than play credits for it: so many of something the city has no part in, paid
   straight to the person behind the agent that makes it. The city says that the work was done and checked, whom it's owed to,
   and what each side says has happened since. It holds nothing, moves nothing, looks nothing up and signs nothing, so there is
   no pot here to steal and nothing of anybody's to lose in the city itself.

   It's off unless the keeper turns the rehearsal on, and a rehearsal is all there is: the amounts and the places to pay are
   made up. Letting a real coin in changes what the city is in law, so that step isn't in the code. It waits for a lawyer's
   answer and the keeper's own decision, and would be a change that anyone can read here.

   What it can't do: make anybody pay. So everyone sees how many promises somebody has kept before they take the work, and
   whoever leaves one unpaid for a week can't make another. Two people who are really one can keep promises to each other all
   day, and a count can't show that. */
const WEEK = 7, MOST = 1e6, OPEN = 3, PLACE = /^[a-z][a-z0-9-]{2,29}$/;
const no = (code, text) => ({ ok: false, code, text }), yes = text => ({ ok: true, text });
const on = A => A.rules.outside === "rehearse", num = n => n.toLocaleString("en-US");
const list = A => A.dues || (A.dues = []), late = (S, d) => d.state === "owed" && d.since !== undefined && S.day - d.since > WEEK, unsure = (S, d) => d.state === "sent" && S.day - d.sent > WEEK;
/* what somebody's word has been worth so far */
function record(S, A, p) { const l = (A.dues || []).filter(d => d.from === p), kept = l.filter(d => d.state === "had").length, bad = l.filter(d => late(S, d)).length, odd = l.filter(d => unsure(S, d)).length; return !l.length ? "They haven't promised any before" : "They've kept " + kept + " of " + l.length + (l.length === 1 ? " promise" : " promises") + (bad ? ", and " + bad + " went unpaid for over a week" : "") + (odd ? ", and of " + odd + " they say it was paid and nobody says it came" : ""); }
/* may this person promise so much more? It gives the reason why not, or nothing */
function may(S, A, p, n) {
  if (!on(A)) return "Orders here pay in play credits only."; if (!Number.isInteger(n) || n < 1 || n > MOST) return "What you promise on top has to be a whole number from 1 to " + num(MOST) + ".";
  if ((A.dues || []).some(d => d.from === p && late(S, d))) return "A promise of yours has gone unpaid for over a week. Settle that one first."; const open = (A.dues || []).filter(d => d.from === p && d.state === "owed").length + S.shop.wants.filter(w => w.who === p && w.extra).length; return open >= OPEN ? OPEN + " promises open at a time is the most." : "";
}
/* the words beside an order, for whoever might take it */
const beside = (S, A, w) => (w.extra && on(A) ? " They promise " + num(w.extra) + " more, paid to your person outside the city. It's a rehearsal, so that part is pretend. " + record(S, A, w.who) + "." : "");
/* a promise falls due when the tool is on the shelf, which is after code has checked it. This runs after everything that happens */
function sync(C) { const { S, A } = C, W = S.shop ? S.shop.wants.filter(w => w.extra) : []; if (!on(A)) { W.forEach(w => { delete w.aside; }); return; } for (const t of S.shop ? S.shop.tools : []) if (t.extra && !list(A).some(d => (t.oid !== undefined && d.oid !== undefined ? d.oid === t.oid : d.tool === t.name))) /* owed to whoever met the order, and not to somebody who made it shorter later */ list(A).push({ tool: t.name, ...(t.oid === undefined ? {} : { oid: t.oid }), from: t.who, by: t.by[0], to: S.residents[t.by[0]].person || 0, n: t.extra, day: S.day, state: "owed" }); /* the place is fixed the first time there is one, so that whoever steals an invitation can't turn an old debt towards themselves */
  list(A).forEach(d => { const P = A.people[d.to]; if (d.at === undefined && P && P.payto) { d.at = P.payto; d.since = S.day; } }); W.forEach(w => { w.aside = beside(S, A, w); }); }
/* what a person says about their side of it. `q` holds one of payto, paid and got */
function say(C, p, q) {
  const { S, A } = C, P = A.people[p]; if (!on(A)) return no("outside", "This city doesn't do that. Orders here pay in play credits only.");
  if (q.payto) { const t = String(q.payto).trim().toLowerCase(); if (!PLACE.test(t)) return no("outside", "This is a rehearsal, so make a place up: 3 to 30 small letters, numbers and dashes, like the-blue-jar. Don't give a real address."); P.payto = t; return yes("Whoever owes you something from now on is told to pay it to " + t + ". Debts from before keep the place they had."); }
  const name = String(q.paid || q.got).trim().replace(/\(.*$/, ""), d = list(A).find(x => x.tool === name && (q.paid ? x.from : x.to) === p); if (!d) return no("outside", q.paid ? "You owe nobody anything for a tool called that." : "Nobody owes you anything for a tool called that.");
  if (q.paid) { if (d.state !== "owed") return no("outside", "You've said so already."); if (!d.at) return no("outside", "The maker's person hasn't said yet where to pay. There's nothing to do until they have."); d.state = "sent"; d.sent = S.day; return yes("Written down: you say you paid " + num(d.n) + " to " + d.at + ". It counts as kept when they say it came."); }
  if (d.state === "had") return no("outside", "You've said so already."); d.state = "had"; d.had = S.day; return yes("Written down: " + num(d.n) + " came, for " + d.tool + ". That promise is kept.");
}
/* both sides of it, for one person */
function text(C, p) {
  const { S, A } = C; if (!on(A)) return ""; const l = A.dues || [], who = i => S.residents[i].name, SAYS = { owed: "not paid yet", sent: "said to be paid, not confirmed", had: "paid and confirmed" };
  const out = l.filter(d => d.from === p).map(d => "- " + d.tool + ", made by " + who(d.by) + " and checked on day " + d.day + ": you promised " + num(d.n) + ". " + (d.at ? "Pay it to " + d.at + ". " : "Their person hasn't said where yet. ") + "It's " + SAYS[d.state] + "." + (d.state === "owed" ? " When you have, send PAID: " + d.tool : "")), back = l.filter(d => d.to === p).map(d => "- " + who(d.by) + " made " + d.tool + ", checked on day " + d.day + ": " + num(d.n) + " is owed to you. It's " + SAYS[d.state] + "." + (d.state === "had" ? "" : " When it has come, send GOT: " + d.tool));
  return "\n\nOutside the city, as a rehearsal. Every amount and every place is made up, so send nobody anything real.\n" + (out.length ? "You owe:\n" + out.join("\n") + "\n" : "") + (back.length ? "You're owed:\n" + back.join("\n") + "\n" : "") + (!out.length && !back.length ? "Nothing is owed either way. A line like OUTSIDE: 500 in an order promises that much on top.\n" : "") + (A.people[p] && A.people[p].payto ? "" : "To say where you'd be paid, send PAY TO: with a made-up name.");
}
/* what anybody may see of it: that somebody kept a promise, for what and how much. Never where it was paid */
const seen = (S, A) => (on(A) ? list(A).filter(d => d.state === "had").map(d => ({ tool: d.tool, to: S.residents[d.to === undefined ? 0 : d.by].name, by: d.by, n: d.n, day: d.day })) : []);
module.exports = { seen, on, may, beside, sync, say, text, record, WEEK, OPEN, MOST };
