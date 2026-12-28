"use strict";
/* log.js: the city's record as plain lines, one for each thing somebody did, in the order it happened.

   Most of what happens is in S.events. Some things a resident does leave no mark on the ground (what it says, a vote,
   something it buys, a word to a neighbour), so a life keeps those in life.log, as [how many events there were by then,
   what kind, a little more]. lines(S) puts the two together. Everything it gives is text: nothing in it is markup. */
const OLD = 100, KEPT = { vote: 1, propose: 1, buy: 1, keep: 1, meet: 1, say: 1, look: 1, pass: 1, shared: 1, write: 1, name: 1, "put back": 1 };
const cap = s => s.charAt(0).toUpperCase() + s.slice(1), quote = s => "“" + s + "”", n1 = (n, s) => n + " " + s + (n === 1 ? "" : "s");
const WANTS = { wider: "wider ground", room: "more room in the library", library: "more room in the library", light: "more light", share: "a different share for the fund" };
/* called by home.live: what to keep of one step that went through */
function keep(S, life, x, d) { if (!d.ok || !KEPT[x.k]) return; const K = (S.talks || [])[(S.talks || []).length - 1]; note(S, life, x.k, x.k === "say" ? K.lines.length - 1 : x.k === "vote" || x.k === "meet" || x.k === "look" ? String(x.arg).slice(0, 60) : x.k === "buy" ? (/line|pages|turn/i.exec(x.arg) || [""])[0].toLowerCase() : x.k === "propose" ? (/share|library|light|room|wider/i.exec(x.arg) || [""])[0].toLowerCase() : 0); }
/* the last number keeps the order when two are awake at once */
function note(S, life, k, v) { life.log.push([S.events.length, k, v, S.lives.slice(-2).reduce((a, l) => a + (l.log || []).length, 0)]); }
function lines(S) {
  const out = [], E = S.events, res = i => (S.residents && S.residents[i] ? S.residents[i].name : "somebody"), place = i => S.places[i], where = i => (place(i) ? quote(place(i).name) : "a place"), work = i => (S.works || [])[i], roof = by => { const r = S.residents && S.residents[by - OLD]; return r && r.home !== null ? place(r.home) : null; }, names = l => { const n = l.map(res); return n.length > 1 ? n.slice(0, -1).join(", ") + " and " + n[n.length - 1] : n[0] || "Nobody"; }, road = i => { const r = S.roads[i]; return r ? "the road from " + where(r.a) + " to " + where(r.b) : "a road"; };
  const doors = {}; const side = {}; S.lives.forEach(l => { for (const g of l.log || []) (side[g[0]] = side[g[0]] || []).push([l, g]); });
  const own = {}; S.lives.forEach(l => { (own[l.by || l.n] = own[l.by || l.n] || []).push(l); }); const lifeOf = (by, f) => (own[by] || []).find(l => l.from <= f && f <= (l.to === undefined ? 1e9 : l.to)); let day = -1;
  const put = (f, l, t, p, k) => out.push({ f, by: l ? l.by || l.n : 0, who: l ? cap(l.name) : "", day: l ? l.day || 0 : Math.max(0, day), t, p: p || null, k: k || "" });
  const extra = (f, l, g) => { const [, k, v] = g; if (k === "said") { if (l.said[v]) put(f, l, quote(l.said[v]), null, "said"); return; }
    if (k === "say") { const K = (S.talks || []).find(q => q.day === l.day), s = K && K.lines[v]; if (s) put(f, l, "says to " + (res((K.lines.find(q => q[0] !== s[0]) || [OLD])[0] - OLD)) + ": " + quote(s[1]), null, "said"); return; }
    const m = /(\d+)(?:\D*?\b(yes|no)\b)?/i.exec(v) || [], idea = (S.ideas || []).find(i => i.id === +m[1]), M = /^(.*?)[\s,:]*(yes|no)?[\s.]*$/i.exec(v) || [];
    put(f, l, k === "vote" ? "votes " + (m[2] || "").toLowerCase() + (idea ? " on " + (WANTS[idea.what] || idea.what) : "") : k === "propose" ? "asks everyone to vote on " + (WANTS[v] || "an idea") : k === "buy" ? "spends credits on " + ({ line: "more light to build with", pages: "more pages of its own", turn: "one more turn" })[v] : k === "keep" ? "writes in its own pages, for the next time it wakes" : k === "meet" ? (M[2] ? "says " + M[2].toLowerCase() + " to a day awake with " + M[1] : "asks " + M[1] + " for a day awake together") : k === "look" ? "looks closely at " + quote(String(v).replace(/^["'“]|["'”]$/g, "")) : k === "pass" ? "passes on the shared work" : k === "shared" ? "starts a work that needs everyone" : k === "write" ? "leaves a message in the new language, for others to read" : k === "name" ? "picks its name" : "puts an old library page back"); };
  for (let f = 0; f <= E.length; f++) {
    for (const [l, g] of (side[f] || []).sort((a, b) => (a[1][3] || 0) - (b[1][3] || 0))) extra(f - 0.5, l, g); const e = E[f]; if (!e) break; const l = e.life ? lifeOf(e.life, f) || (e.life >= OLD && S.residents[e.life - OLD] ? { by: e.life, name: S.residents[e.life - OLD].name, day: Math.max(0, day) } : null) : null, p = place(e.id), q = (S.asks || []).find(a => a.id === e.ask);
    if (e.k === "wake") { if (l && l.day && l.day !== day) { day = l.day; out.push({ f: f - 0.4, by: 0, who: "", day, t: "day " + day, p: null, k: "day" }); } else if (l && !l.day) day = 0; put(f, l, l && l.day ? "wakes" : "wakes, with no memory of anyone before", l && l.by ? place((S.residents[l.by - OLD] || {}).home) : null, "wake"); }
    else if (e.k === "work") put(f, l, (e.right + e.wrong > 1 ? "reads a message in the new language, " + (e.wrong ? e.right + " of " + (e.right + e.wrong) + " parts" : "all of it") + " right" : e.right ? "gets a job right" : e.wrong ? "gets a job wrong" : "leaves a job open") + (e.pay > 0 ? ", and it pays " + e.pay : e.pay < 0 ? ", and it costs " + -e.pay : ""), null, e.pay > 0 ? "pay" : "");
    else if (e.k === "build") put(f, l, "builds " + where(e.id), p);
    else if (e.k === "add") put(f, l, "adds to " + where(e.id), p);
    else if (e.k === "less") put(f, l, "takes some of its own work off " + where(e.id), p);
    else if (e.k === "down") put(f, l, "takes down " + where(e.id) + ", which it had built", p);
    else if (e.k === "move") put(f, l, "sets " + where(e.id) + " moving", p);
    else if (e.k === "note") put(f, l, "leaves a note at " + where(e.id), p);
    else if (e.k === "road") put(f, l, "lays " + road(e.id), S.roads[e.id] && place(S.roads[e.id].b));
    else if (e.k === "mend") put(f, l, "mends " + road(e.id), S.roads[e.id] && place(S.roads[e.id].b));
    else if (e.k === "wear") put(f, null, cap(road(e.id)) + " wears out", S.roads[e.id] && place(S.roads[e.id].b));
    else if (e.k === "learned") put(f, l, "writes in the library they share, on " + quote(e.title));
    else if (e.k === "give") put(f, l, "gives " + n1(e.n, "credit") + (e.to === undefined ? " away" : " to " + (e.to === "fund" ? "the fund" : res(e.to))));
    else if (e.k === "letter") put(f, l, e.whole ? "reads the last line of the long letter. It pays " + e.pay + ", all to the fund" : "writes a letter to " + res(e.to), null, e.whole ? "pay" : "");
    else if (e.k === "line") put(f, l, "reads one line of the long letter");
    else if (e.k === "draft") put(f, l, "drafts a job for somebody else to check");
    else if (e.k === "ask") { const a = (S.door || []).filter(o => l && o.by === l.by - OLD && o.day === l.day), i = (doors[l && l.n] = (doors[l && l.n] || 0) + 1) - 1; put(f, l, a[i] ? "asks you: " + quote(a[i].q) : "leaves you a question", null, "ask"); }
    else if (e.k === "reply") { const x = q && q.replies.length > 1 && q.replies.find(o => o.by === e.life - OLD); put(f, l, (x && x.other ? "makes the case for doing something else" : "answers a person’s question") + (q && !(x && x.other) && (!x || q.day < day) ? ", " + quote(q.q) : "") + (x ? ": " + quote(x.t) : ""), roof(e.life), x ? "said" : ""); }
    else if (e.k === "weighed") put(f, l, "weighs the two answers" + (q && q.weighed ? ": " + quote(q.weighed.t) : ""), roof(e.life), "said");
    else if (e.k === "called") put(f, null, (q && q.from ? "A test question for them: " : "A person asks: ") + (q ? quote(q.q) : "a question") + " " + names(e.who) + " get up to answer", null, "ask");
    else if (e.k === "answered") { const o = (S.door || []).find(x => x.id === e.q); if (o) put(f, null, "You answer " + res(o.by) + ": " + quote(o.a) + (o.told ? "" : " It waits over their home until they wake"), roof(OLD + o.by), "ask"); }
    else if (e.k === "part") put(f, l, "adds its part to " + (work(e.work) ? quote(work(e.work).name) : "the shared work"), work(e.work));
    else if (e.k === "whole") put(f, null, cap(work(e.work) ? quote(work(e.work).name) : "The shared work") + " is whole. Everyone gave a part", work(e.work), "pay");
    else if (e.k === "passed") { const i = (S.ideas || []).find(o => o.id === e.idea); put(f, null, "The vote passes" + (i ? ", for " + (WANTS[i.what] || i.what) : "")); }
    else if (e.k === "night") put(f, null, "Night. The fund pays for the light");
    else if (e.k === "end") put(f, l, "sleeps" + (l && l.words ? ". " + quote(l.words) : ""), null, "sleep");
    else put(f, l, e.k);
  }
  return out;
}
module.exports = { lines, keep, note, KEPT };
