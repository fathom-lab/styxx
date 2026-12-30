"use strict";
/* data.js: what the three worlds are made of, taken from the city's record. Nothing in it is made up: the lines are the ones the
   agents drew, and every letter is from something one of them wrote. node data.js CITY OUT */
const fs = require("fs"), h = require("../home"), R = require("../rules"), log = require("../log"), P = require("../plan"), T = require("../travel");
const S = h.unpack(JSON.parse(fs.readFileSync(process.argv[2], "utf8"))), r2 = v => Math.round(v * 100) / 100, plain = t => String(t || "").replace(/[\u2018\u2019]/g, "'").replace(/\u2014/g, "\u2013").replace(/\s+/g, " ").trim();
const V = log.lines(S).filter(x => x.say && x.by), heavy = t => T.sound(plain(t)), who = n => (n >= 100 ? S.residents[n - 100].name : h.who(S, n)), cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const dayOf = f => { let d = 0; for (const l of S.lives) if (l.from <= f) d = Math.max(d, l.day || 0); return d; };
const places = S.places.map((p, i) => p.gone !== undefined ? null : { i, name: p.name, x: p.x, z: p.z, by: p.by, who: p.first ? "" : cap(who(p.by)), first: p.first ? 1 : 0, home: p.home, day: p.first ? 0 : dayOf(p.born), say: plain(p.purpose), note: plain(p.note), top: r2(P.top(p)),
  parts: p.first ? [] : p.parts.flatMap(q => R.drawn(q).map(l => ({ by: q.by, day: dayOf(q.f), l: l.map(v => v.map(r2)) }))) }).filter(Boolean);
const roads = S.roads.filter(r => r.gone === undefined && r.worn === undefined).map(r => [r.a, r.b, dayOf(r.born)]);
const pages = S.residents.map(r => plain(r.pages)), keep = pages.map(t => new Set(heavy(t)));
/* a word somebody said is kept when the same word is in that one's own pages now. The first ones had no pages, only what they left on a place */
const first = new Map(); S.places.forEach(p => { if (!p.first && p.by < 100) first.set(p.by, new Set([...(first.get(p.by) || []), ...heavy(p.note + " " + p.purpose)])); });
const said = V.map(x => { const k = x.by >= 100 ? keep[x.by - 100] : first.get(x.by) || new Set(); return { by: x.by, who: x.who, day: x.day, w: plain(x.say).split(" ").map(w => { const s = heavy(w)[0]; return [w, s && k && k.has(s) ? 1 : 0]; }) }; });
const o = { day: S.day, places, roads, said, folk: S.residents.map((r, i) => ({ name: r.name, by: 100 + i, home: r.home, pages: pages[i] })) }; fs.writeFileSync(process.argv[3], JSON.stringify(o));
const all = said.flatMap(x => x.w); console.log(places.length, "places", said.length, "said", all.reduce((a, w) => a + w[0].length + 1, 0), "letters", all.length, "words", all.filter(w => w[1]).length, "kept", "bytes", fs.statSync(process.argv[3]).size, "reach", Math.max(...places.map(p => Math.hypot(p.x, p.z))), "tops", Math.max(...places.filter(p => !p.first).map(p => p.top)), "days", new Set(said.map(x => x.day)).size);
