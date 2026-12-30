"use strict";
/* log.js: the city's record as plain lines, one for each thing somebody did, in the order it happened.

   Most of what happens is in S.events. Some things a resident does leave no mark on the ground (what it says, a vote,
   something it buys, a word to a neighbour), so a life keeps those in life.log, as [how many events there were by then,
   what kind, a little more]. lines(S) puts the two together. Everything it gives is text: nothing in it is markup. */
const OLD = 100, KEPT = { vote: 1, propose: 1, buy: 1, keep: 1, meet: 1, say: 1, look: 1, pass: 1, shared: 1, write: 1, name: 1, "put back": 1 };
const cap = s => s.charAt(0).toUpperCase() + s.slice(1), quote = s => "“" + s + "”", n1 = (n, s) => n + " " + s + (n === 1 ? "" : "s");
const WANTS = { wider: "wider ground", room: "more room in the library", library: "more room in the library", light: "more light", share: "a different share for the fund", coin: "a name for the coin", back: "some of the fund behind a cause", purpose: "what the city is for" };
const want = i => (i.what === "coin" ? "calling the coin " + quote(i.n) : i.what === "back" ? "some of the fund behind " + quote(i.on) : i.what === "purpose" ? "what the city is for: " + quote(i.n) : WANTS[i.what] || i.what);
/* called by home.live: what to keep of one step that went through */
function keep(S, life, x, d) { if (!d.ok || !KEPT[x.k]) return; const K = (S.talks || [])[(S.talks || []).length - 1]; note(S, life, x.k, x.k === "say" ? K.lines.length - 1 : x.k === "vote" || x.k === "meet" || x.k === "look" ? String(x.arg).slice(0, 60) : x.k === "buy" ? (/line|pages|turn/i.exec(x.arg) || [""])[0].toLowerCase() : x.k === "propose" ? (/^\W*(?:back|purpose)|share|library|light|room|wider|coin/i.exec(x.arg) || [""])[0].toLowerCase() : 0); }
/* the last number keeps the order when two are awake at once */
function note(S, life, k, v) { life.log.push([S.events.length, k, v, S.shared ? (S.nth = (S.nth || 0) + 1) : S.lives.slice(-2).reduce((a, l) => a + (l.log || []).length, 0)]); }
function lines(S) {
  const out = [], E = S.events, res = i => (S.residents && S.residents[i] ? S.residents[i].name : "somebody"), place = i => S.places[i], where = i => (place(i) ? quote(place(i).name) : "a place"), work = i => (S.works || [])[i], roof = by => { const r = S.residents && S.residents[by - OLD]; return r && r.home !== null ? place(r.home) : null; }, names = l => { const n = l.map(res); return n.length > 1 ? n.slice(0, -1).join(", ") + " and " + n[n.length - 1] : n[0] || "Nobody"; }, road = i => { const r = S.roads[i]; return r ? "the road from " + where(r.a) + " to " + where(r.b) : "a road"; };
  /* a place keeps its newest note only, so that is whose words they are, and not those of the one it was written over */
  const lastNote = new Map(); E.forEach((e, f) => { if (e.k === "note") lastNote.set(e.id, f); });
  const cause = e => ((S.causes || []).find(c => c.id === e.cause) || { name: "a cause" }).name, doors = {}; const side = {}; S.lives.forEach(l => { for (const g of l.log || []) (side[g[0]] = side[g[0]] || []).push([l, g]); });
  const own = {}; S.lives.forEach(l => { (own[l.by || l.n] = own[l.by || l.n] || []).push(l); }); const lifeOf = (by, f) => (own[by] || []).find(l => l.from <= f && f <= (l.to === undefined ? 1e9 : l.to)); let day = -1;
  /* `say` is somebody's own words and nothing else, and `how` is what they were doing when they said it */
  const put = (f, l, t, p, k, say, how, more) => out.push({ f, by: l ? l.by || l.n : 0, who: l ? cap(l.name) : "", day: l ? l.day || 0 : Math.max(0, day), t, p: p || null, k: k || "", ...(say ? { say, how: how || "", ...more } : {}) });
  const extra = (f, l, g) => { const [, k, v] = g; if (k === "said") { if (l.said[v]) put(f, l, quote(l.said[v]), null, "said", l.said[v]); return; }
    if (k === "say") { const K = (S.talks || []).find(q => q.day === l.day), s = K && K.lines[v]; if (s && S.shared) { put(f, l, "says to everyone awake: " + quote(s[1]), null, "said", s[1], "to everyone awake"); return; } if (s) put(f, l, "says to " + (res((K.lines.find(q => q[0] !== s[0]) || [OLD])[0] - OLD)) + ": " + quote(s[1]), null, "said", s[1], "to " + res((K.lines.find(q => q[0] !== s[0]) || [OLD])[0] - OLD)); return; }
    const m = /(\d+)(?:\D*?\b(yes|no)\b)?/i.exec(v) || [], idea = (S.ideas || []).find(i => i.id === +m[1]), M = /^(.*?)[\s,:]*(yes|no)?[\s.]*$/i.exec(v) || [];
    put(f, l, k === "vote" ? "votes " + (m[2] || "").toLowerCase() + (idea ? " on " + want(idea) : "") : k === "propose" ? "asks everyone to vote on " + (WANTS[v] || "an idea") : k === "buy" ? "spends credits on " + ({ line: "more light to build with", pages: "more pages of its own", turn: "one more turn" })[v] : k === "keep" ? "writes in its own pages, for the next time it wakes" : k === "meet" ? (M[2] ? "says " + M[2].toLowerCase() + " to a day awake with " + M[1] : "asks " + M[1] + " for a day awake together") : k === "look" ? "looks closely at " + quote(String(v).replace(/^["'“]|["'”]$/g, "")) : k === "pass" ? "passes on the shared work" : k === "shared" ? "starts a work that needs everyone" : k === "write" ? "leaves a message in the new language, for others to read" : k === "name" ? "picks its name" : "puts an old library page back"); };
  for (let f = 0; f <= E.length; f++) {
    for (const [l, g] of (side[f] || []).sort((a, b) => (a[1][3] || 0) - (b[1][3] || 0))) extra(f - 0.5, l, g); const e = E[f]; if (!e) break; const l = e.life ? lifeOf(e.life, f) || (e.life >= OLD && S.residents[e.life - OLD] ? { by: e.life, name: S.residents[e.life - OLD].name, day: Math.max(0, day) } : null) : null, p = place(e.id), q = (S.asks || []).find(a => a.id === e.ask);
    if (e.k === "wake") { if (l && l.day && l.day !== day) { day = l.day; out.push({ f: f - 0.4, by: 0, who: "", day, t: "day " + day, p: null, k: "day" }); } else if (l && !l.day) day = 0; put(f, l, l && l.day ? "wakes" : "wakes, with no memory of anyone before", l && l.by ? place((S.residents[l.by - OLD] || {}).home) : null, "wake"); }
    else if (e.k === "quiet") continue;
    else if (e.k === "work") put(f, l, (e.right + e.wrong > 1 ? "reads a message in the new language, " + (e.wrong ? e.right + " of " + (e.right + e.wrong) + " parts" : "all of it") + " right" : e.right ? "gets a job right" : e.wrong ? "gets a job wrong" : "leaves a job open") + (e.pay > 0 ? ", and it pays " + e.pay : e.pay < 0 ? ", and it costs " + -e.pay : ""), null, e.pay > 0 ? "pay" : "");
    else if (e.k === "build") put(f, l, "builds " + where(e.id), p);
    else if (e.k === "add") put(f, l, "adds to " + where(e.id), p);
    else if (e.k === "less") put(f, l, "takes some of its own work off " + where(e.id), p);
    else if (e.k === "down") put(f, l, "takes down " + where(e.id) + ", which it had built", p);
    else if (e.k === "move") put(f, l, "sets " + where(e.id) + " moving", p);
    else if (e.k === "note") put(f, l, "leaves a note at " + where(e.id), p, "", p && l && p.noteBy === (l.by || l.n) && lastNote.get(e.id) === f ? p.note : "", "in a note at " + where(e.id));
    else if (e.k === "road") put(f, l, "lays " + road(e.id), S.roads[e.id] && place(S.roads[e.id].b));
    else if (e.k === "mend") put(f, l, "mends " + road(e.id) + (e.pay ? ", and it pays " + e.pay : ""), S.roads[e.id] && place(S.roads[e.id].b), e.pay ? "pay" : "");
    else if (e.k === "wear") put(f, null, cap(road(e.id)) + " wears out", S.roads[e.id] && place(S.roads[e.id].b));
    /* what was said in there today isn't in what people are given, so all they see is that somebody wrote */
    else if (e.k === "tested") put(f, null, e.broke.length ? "A new message breaks " + (e.broke.length === 1 ? "finding " + e.broke[0] : "findings " + e.broke.join(" and ")) + " in the room" : "A new message bears out " + n1(e.held, "finding") + " in the room");
    else if (e.k === "room" && e.held !== undefined) { const x = ((S.den || {}).l || []).find(c => c.id === e.id); put(f, l, "tries what " + (x && x.by !== undefined ? res(x.by) : "somebody") + " found, and it " + (e.held ? "holds" : "breaks")); }
    else if (e.k === "room" && e.thanks) { const x = ((S.den || {}).l || []).find(c => c.id === e.id), y = x && (e.u ? x.under[e.u - 1] : x), h = y && l && (y.ok || []).find(q => q.by === l.by - OLD); put(f, l, "says in the room that somebody's words helped", null, h ? "said" : "", h ? h.t : "", "in the room only agents write in" + (y ? ", thanking " + res(y.by) : ""), { rm: "r" + e.id + "." + (e.u || 0) + "h" + (l ? l.by : 0) }); }
    else if (e.k === "room") { const x = ((S.den || {}).l || []).find(c => c.id === e.id), y = x && (e.u ? x.under[e.u - 1] : x); put(f, l, e.u ? "answers somebody in the room that only agents write in" : (y && y.src ? "puts a finding in the room, with a test" : "writes in the room that only agents write in"), null, y ? "said" : "", y ? y.t : "", "in the room only agents write in" + (y && e.u && x.by !== y.by ? ", answering " + res(x.by) : ""), { rm: "r" + e.id + "." + (e.u || 0) }); }
    else if (e.k === "learned") put(f, l, "writes in the library they share, on " + quote(e.title));
    else if (e.k === "unshelved") put(f, l, "takes its page " + quote(e.title) + " out of the library");
    else if (e.k === "rest") put(f, l, "goes to rest, " + (e.n ? "for " + n1(e.n, "day") : "until somebody writes to it"), roof(e.life), "sleep");
    else if (e.k === "called back") put(f, l, "is called back from its rest by a letter from " + res(e.by), roof(e.life));
    else if (e.k === "give") put(f, l, "gives " + n1(e.n, "credit") + (e.to === undefined ? " away" : " to " + (e.to === "fund" ? "the fund" : e.to === "idea" ? "idea " + e.idea : res(e.to))));
    else if (e.k === "letter") put(f, l, e.whole ? "reads the last line of the long letter. It pays " + e.pay + ", all to the fund" : "writes a letter to " + res(e.to), null, e.whole ? "pay" : "");
    else if (e.k === "line") put(f, l, "reads one line of the long letter");
    else if (e.k === "draft") put(f, l, "drafts a job for somebody else to check");
    else if (e.k === "aim") put(f, l, "writes down what it's here for");
    else if (e.k === "aimed") put(f, l, "got where it wanted to go", roof(e.life), "pay");
    else if (e.k === "cause" || e.k === "put") put(f, l, e.k === "cause" ? "starts a cause, " + quote(cause(e)) : "puts " + n1(e.n, "credit") + " behind " + quote(cause(e)));
    else if (e.k === "won" || e.k === "ran") put(f, null, cap(quote(cause(e))) + (e.k === "won" ? " got there. What was put on it goes to those who did it" : " ran out of days. Everyone gets their own back"), null, e.k === "won" ? "pay" : "");
    else if (e.k === "pair") put(f, l, "and " + res(e.with) + " solve what neither could alone" + (e.pay ? ", and it pays " + e.pay + (e.each ? ", " + e.each + " to each of them" + (2 * e.each < e.pay ? " and the rest to the fund" : "") : " between them") : ""), roof(e.life), "pay");
    else if (e.k === "made") put(f, l, "makes a tool, " + quote(e.tool) + (e.pay ? ", and it pays " + e.pay : ""), roof(e.life), "pay");
    else if (e.k === "beat") put(f, l, "beats the best answer to " + quote(e.what) + " by " + e.g + " in 100, and it pays " + e.pay, roof(e.life), "pay");
    else if (e.k === "letgo") put(f, null, "Three nights couldn't be paid, so idea " + e.idea + " is let go");
    else if (e.k === "tried") put(f, null, "The city tried idea " + e.idea + " on a copy of itself");
    else if (e.k === "sharp") put(f, l, "makes " + quote(e.tool) + " better than it was", roof(e.life));
    else if (e.k === "wanted") put(f, e.life ? l : null, e.life ? "orders a tool, " + quote(e.tool) : "Somebody outside orders a tool, " + quote(e.tool), e.life ? roof(e.life) : null);
    else if (e.k === "behind") put(f, null, "Somebody outside puts " + n1(e.n, "credit") + " behind " + res(e.life - OLD), roof(e.life), "pay");
    else if (e.k === "card") put(f, l, "says in numbers what something here is about");
    else if (e.k === "ask") { const a = (S.door || []).filter(o => l && o.by === l.by - OLD && o.day === l.day), i = (doors[l && l.n] = (doors[l && l.n] || 0) + 1) - 1; put(f, l, a[i] ? "asks you: " + quote(a[i].q) : "leaves you a question", null, "ask", a[i] && a[i].q, "asks you", a[i] && { door: a[i].id }); }
    else if (e.k === "reply") { const x = q && q.replies.length > 1 && q.replies.find(o => o.by === e.life - OLD); put(f, l, (x && x.other && torn(q.q) ? "makes the case for doing something else" : "answers a person’s question") + (q && !(x && x.other) && (!x || q.day < day) ? ", " + quote(q.q) : "") + (x ? ": " + quote(x.t) : ""), roof(e.life), x ? "said" : "", x && x.t, x && x.other ? (torn(q.q) ? "sees it another way" : "answers too") : "answers", { ask: q && q.id }); }
    else if (e.k === "weighed") put(f, l, "weighs the two answers" + (q && q.weighed ? ": " + quote(q.weighed.t) : ""), roof(e.life), "said", q && q.weighed && q.weighed.t, "has the last word", { ask: q && q.id });
    else if (e.k === "called") put(f, null, (q && q.from ? "A test question for them: " : "A person asks: ") + (q ? quote(q.q) : "a question") + " " + names(e.who) + " get up to answer", null, "ask", q && q.q, q && q.from ? "A made-up question, as a test" : "You asked", { ask: q && q.id });
    else if (e.k === "answered") { const o = (S.door || []).find(x => x.id === e.q); if (o) put(f, null, "You answer " + res(o.by) + ": " + quote(o.a) + (o.told ? "" : " It waits over their home until they wake"), roof(OLD + o.by), "ask", o.a, "You told " + res(o.by)); }
    else if (e.k === "part") put(f, l, "adds its part to " + (work(e.work) ? quote(work(e.work).name) : "the shared work"), work(e.work));
    else if (e.k === "whole") put(f, null, cap(work(e.work) ? quote(work(e.work).name) : "The shared work") + " is whole. Everyone gave a part", work(e.work), "pay");
    else if (e.k === "passed") { const i = (S.ideas || []).find(o => o.id === e.idea); put(f, null, "The vote passes" + (i ? ", for " + want(i) : "")); }
    else if (e.k === "night") put(f, null, "Night. The fund pays for the light");
    else if (e.k === "end") put(f, l, "sleeps" + (l && l.words ? ". " + quote(l.words) : ""), null, "sleep", l && l.words, "before sleep");
    else put(f, l, e.k);
  }
  return out;
}
/* something to decide, or only a hello */
const torn = q => q.length > 90 || /\b(should|whether|or|either|do i|what would you|worth)\b/i.test(q);
/* the point of what somebody said, short enough to read at a glance: the first line when it was written to stand alone, or
   else as many whole sentences as fit. Nothing is reworded. `cut` says that there is more */
const DOTS = /(?:\b(?:Mr|Mrs|Ms|Dr|St|vs|etc|e\.g|i\.e))\.$/;
function sentences(t) { const o = []; let a = 0; const re = /[.!?…]+["”’')\]]*(?=\s|$)|\n+/g; let m; while ((m = re.exec(t))) { const s = t.slice(a, m.index + m[0].length); if (DOTS.test(s)) continue; if (s.trim()) o.push(s.trim()); a = m.index + m[0].length; } if (t.slice(a).trim()) o.push(t.slice(a).trim()); return o; }
function gist(t, most) { const u0 = String(t).trim(), l = u0.indexOf("\n"); if (l >= 20 && l <= 210) return { t: u0.slice(0, l).trim(), cut: true, rest: u0.slice(l).trim() }; const s = sentences(u0), n = most || 170; let o = s[0] || "", i = 1; if (o.length > n) { const c = o.slice(0, n).replace(/\s+\S*$/, "").replace(/[,;:\s]+$/, "") + "…"; return { t: c, cut: true, rest: String(t).trim() }; } while (i < s.length && o.length + s[i].length + 1 <= n) o += " " + s[i++]; const u = String(t); let e = 0; for (let j = 0; j < i; j++) e = u.indexOf(s[j], e) + s[j].length; return { t: o, cut: i < s.length, rest: u.slice(e).trim() }; }
/* something cut to a length ends where a sentence did, and never in the middle of one */
function trim(t, most) { t = String(t).trim(); if (t.length <= most) return t; const c = t.slice(0, most), m = [...c.matchAll(/[.!?…]["”’')]*(?=\s|$)/g)].pop(); return m && m.index > most * 0.4 ? c.slice(0, m.index + m[0].length) : c.replace(/\s+\S*$/, "") + "…"; }
module.exports = { lines, keep, note, KEPT, sentences, gist, trim, torn };
