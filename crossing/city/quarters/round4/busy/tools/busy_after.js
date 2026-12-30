"use strict";
/* node busy_after.js CITYCODE SNAPFOLDER OUT.json [MORE.json ...]
   Two looks at a city that has lived, both with the page's own code (worlds/line.js of CITYCODE) and no browser.

   LINKS. SNAPFOLDER holds the city's line as it was at many moments (busy_snap.js), MORE are later pictures of it (after a stop
   and a start, for one). For every moment, in order: the link that "Copy link" gives for each thing on the line, and where that
   link leads at the next moment and at the last one. A link has MOVED when it leads to other words later, and is DEAD when it
   leads nowhere.

   QUOTES. From outside, the page lets you hear what somebody said, in quotation marks. The pattern that picks those words is
   taken out of line.js and run over everything said on the last picture: how many quotes begin in the middle of a sentence. */
const fs = require("node:fs"), path = require("node:path");
const [code, snaps, out, ...more] = process.argv.slice(2); if (!out) { console.log("node busy_after.js CITYCODE SNAPFOLDER OUT.json [MORE.json ...]"); process.exit(1); }
const src = fs.readFileSync(path.join(code, "worlds", "line.js"), "utf8"), words = x => (x.w || []).map(w => w[0]).join(" ");
const of = re => { const l = src.split("\n").find(x => re.test(x)); if (!l) throw new Error("line.js has changed: " + re); return l; };
const copy = /but\("Copy link", e => link\((.+?), e\.currentTarget\)\)/.exec(src); if (!copy) throw new Error("line.js has changed: Copy link");
const make = new Function("items", "location", "goTo", "followOne", "CITY", "let went = false;\n" + of(/^const nth\b/) + "\n" + of(/^function hashed\(/) + "\nif (location) hashed(); return it => " + copy[1] + ";");
const page = L => { const items = L.line.map((x, n) => ({ ...x, n, s0: n })); return { items, link: make(items, null, () => {}, () => {}, L), leads: hash => { let to = null; make(items, { hash }, s => { to = { n: s, words: words(items[s]) }; }, by => { to = { all: by }; }, L); return to; } }; };

const files = fs.readdirSync(snaps).filter(f => /^\d{6}\.json$/.test(f)).sort().map(f => path.join(snaps, f)).concat(more);
const pics = files.map(f => ({ f: path.basename(f), L: JSON.parse(fs.readFileSync(f, "utf8")) })).filter(p => Array.isArray(p.L.line));
const R = { code: path.basename(path.dirname(path.dirname(code))), pictures: pics.map(p => ({ file: p.f, day: p.L.day, entries: p.L.line.length })) };
console.log("pictures of the line: " + pics.length + ", from " + pics[0].f + " (" + pics[0].L.line.length + " entries, day " + pics[0].L.day + ") to " + pics[pics.length - 1].f + " (" + pics[pics.length - 1].L.line.length + " entries, day " + pics[pics.length - 1].L.day + ")");

/* ---- links */
const P = pics.map(p => page(p.L)); let made = 0, none = 0, pairs = 0, same = 0; const moved = [], dead = [], own = [];
P.forEach((p, i) => {
  const links = []; for (const it of p.items) { if (!(it.by >= 0) || it.k !== "said") continue; /* a link is to something said out loud */ let h; try { h = p.link(it); } catch (e) { h = null; } if (!h) { none++; continue; } made++; links.push([h, words(it), it]); }
  /* a link must lead to its own words on the picture it was taken from */
  for (const [h, w, it] of links) { const to = p.leads(h); if (!to || to.words !== w) own.push({ at: pics[i].f, link: h, said: w.slice(0, 90), leads: to ? (to.words || "all of " + to.all).slice(0, 90) : null }); }
  for (const j of [...new Set([i + 1, P.length - 1])].filter(j => j > i && j < P.length)) for (const [h, w, it] of links) {
    pairs++; const to = P[j].leads(h);
    if (to && to.words === w) same++; else (to ? moved : dead).push({ taken: pics[i].f, tried: pics[j].f, link: h, who: it.who, day: it.day, said: w.slice(0, 100), leads: to ? (to.words || "all of " + to.all).slice(0, 100) : null });
  }
});
const uniq = l => [...new Map(l.map(x => [x.link + "|" + x.said, x])).values()];
R.links = { made, things_with_no_link: none, tried_later: pairs, led_to_the_same_words: same, moved: moved.length, dead: dead.length, wrong_on_its_own_picture: own.length, different_links_that_moved: uniq(moved).length, different_links_that_died: uniq(dead).length, moved_examples: uniq(moved).slice(0, 12), dead_examples: uniq(dead).slice(0, 12), own_examples: own.slice(0, 6) };
console.log("links made: " + made + " (things on the line with no link: " + none + "); tried again on a later picture: " + pairs + " times; led to the same words: " + same + "; MOVED: " + moved.length + " (" + uniq(moved).length + " different links); DEAD: " + dead.length + " (" + uniq(dead).length + " different links); wrong on the very picture it was taken from: " + own.length);
for (const m of uniq(moved).slice(0, 5)) console.log("   moved: " + m.link + " taken " + m.taken + ", tried " + m.tried + "\n      said:  " + m.said + "\n      leads: " + m.leads);
for (const m of uniq(dead).slice(0, 3)) console.log("   dead: " + m.link + " taken " + m.taken + ", tried " + m.tried + "; said: " + m.said);
for (const m of own.slice(0, 3)) console.log("   wrong at once: " + m.link + " at " + m.at + "\n      said:  " + m.said + "\n      leads: " + m.leads);

/* whose links moved, between which two pictures, and what was put in before them */
const byWho = {}; for (const m of uniq(moved)) byWho[m.who] = (byWho[m.who] || 0) + 1; const step = {}; for (const m of moved) if (pics.findIndex(p => p.f === m.tried) === pics.findIndex(p => p.f === m.taken) + 1) step[m.taken + " -> " + m.tried] = (step[m.taken + " -> " + m.tried] || 0) + 1;
const ins = []; for (const who of Object.keys(byWho)) for (let i = 0; i + 1 < P.length; i++) { const l = p => p.items.filter(x => x.k === "said" && x.who === who), a = l(P[i]).map(words), b = l(P[i + 1]); let k = 0; while (k < a.length && a[k] === words(b[k] || {})) k++; if (k < a.length) ins.push({ who, between: pics[i].f + " -> " + pics[i + 1].f, days: [pics[i].L.day, pics[i + 1].L.day], number: k + 1, put_in: words(b[k]).slice(0, 120), day_of_it: b[k].day, pushed_on: a[k].slice(0, 70) }); }
R.links.moved_by_agent = byWho; R.links.moved_between = step; R.links.put_in = ins;
console.log("   different links that moved, by agent: " + JSON.stringify(byWho) + "; between which pictures: " + JSON.stringify(step));
for (const x of ins) console.log("   put in: " + x.who + " number " + x.number + ", between " + x.between + " (day " + x.days.join(" to ") + "), day of it " + x.day_of_it + ": " + x.put_in);
/* ---- quotes heard from outside */
const pat = /\.join\(" "\)\.match\(\/(.+?)\/([a-z]*)\)/.exec(of(/function listen\(/)); if (!pat) throw new Error("line.js has changed: the pattern in listen()");
const re = new RegExp(pat[1], pat[2]), last = pics[pics.length - 1].L, said = last.line.filter(x => x.k === "said" && x.by >= 0), days = [...new Set(said.map(x => x.day))].sort((a, b) => a - b);
const look = l => { const q = [], cut = []; for (const x of l) { const t = words(x), m = t.match(re); if (!m) continue; q.push(m[0]); const before = t.slice(0, m.index); if (m.index > 0 && !/[.?!]["'\u201d\u2019)\]]* $/.test(before)) { const from = Math.max(before.lastIndexOf(". "), before.lastIndexOf("? "), before.lastIndexOf("! ")) + 1; cut.push({ who: x.who, day: x.day, shown: m[0], sentence: t.slice(from ? from + 1 : 0, m.index + m[0].length) }); } } return { said: l.length, with_a_quote: q.length, begin_in_the_middle: cut.length, cut }; };
const all = look(said), by = days.slice(-3).map(d => [d, look(said.filter(x => x.day === d))]);
R.quotes = { pattern: "/" + pat[1] + "/" + pat[2], whole_line: { said: all.said, with_a_quote: all.with_a_quote, begin_in_the_middle: all.begin_in_the_middle }, last_days: by.map(([d, o]) => ({ day: d, said: o.said, with_a_quote: o.with_a_quote, begin_in_the_middle: o.begin_in_the_middle })), examples: all.cut.slice(-10) };
console.log("quotes heard from outside, pattern " + R.quotes.pattern + ": of " + all.said + " things said on the whole line, " + all.with_a_quote + " give a quote, and " + all.begin_in_the_middle + " of those begin in the middle of a sentence");
for (const [d, o] of by) console.log("   day " + d + ": " + o.said + " said, " + o.with_a_quote + " with a quote, " + o.begin_in_the_middle + " from the middle of a sentence");
for (const c of all.cut.slice(-4)) console.log("   " + c.who + ", day " + c.day + "\n      shown:    \u201c" + c.shown + "\u201d\n      sentence: " + c.sentence);
fs.writeFileSync(out, JSON.stringify(R, null, 1)); console.log("written: " + path.basename(out));
