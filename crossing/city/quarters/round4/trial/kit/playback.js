"use strict";
/* playback.js: what arrived when, from the poller's record and nothing else.
     node playback.js RUNFOLDER            each arrival, with its clock time and the gap before it
     node playback.js RUNFOLDER --pace 10  the same, printed at a tenth of the true gaps
   One arrival is everything of one agent that came between two looks. A turn comes whole, so that is a turn. Two turns
   of one agent less than about four seconds apart would come out as one. */
const path = require("node:path"), R = require("./record"), a = process.argv.slice(2), i = a.indexOf("--pace"), pace = i < 0 ? 0 : +a[i + 1] || 1, f = path.join(a[0], "record", "beat.jsonl"), whole = R.check(f), count = {};
if (!whole.ok) { console.log("The record was changed: line " + whole.line + " doesn't follow from the one before it."); process.exit(1); }
const clock = t => { const d = new Date(t), p = (n, w = 2) => String(n).padStart(w, "0"); return p(d.getUTCHours()) + ":" + p(d.getUTCMinutes()) + ":" + p(d.getUTCSeconds()) + "." + p(d.getUTCMilliseconds(), 3) + "Z"; };
const one = x => (x.k === "said" ? "said: " + x.text : x.k === "paid" ? (x.more ? "earns " + x.more + " more (" + x.amt + " so far)" : x.text) : x.k === "made" ? "made: " + (x.name || "something") + ", " + (x.more || x.strokes) + " strokes" : x.k === "sleep" ? "sleeps" : x.k);
(async () => {
  const L = R.read(f); if (L[0]) console.log("Recorded on " + new Date(L[0].t).toISOString().slice(0, 10) + (pace ? ". Gaps are shortened " + pace + " times" : ". Gaps are the true ones") + "."); let last = L[0] && L[0].t;
  for (const l of L) {
    if (pace) await new Promise(ok => setTimeout(ok, (l.t - last) / pace)); const head = clock(l.t) + "  +" + ((l.t - last) / 1000).toFixed(1) + "s  "; last = l.t; const out = [];
    if (l.start) out.push("the poller starts. Day " + l.day + ", " + l.items + " things on the line, awake: " + (l.up.join(", ") || "nobody")); if (l.no_answer) out.push("no answer from the city: " + l.no_answer); if (l.answering_again) out.push("the city answers again"); if (l.new_day) out.push("day " + l.day + " begins"); if (l.woke) out.push(l.woke.join(", ") + " woke"); if (l.took_a_name) out.push("a newcomer is called " + l.took_a_name.join(", another ") + " now");
    const by = new Map(); for (const x of l.come || []) { if (!by.has(x.who)) by.set(x.who, []); by.get(x.who).push(x); } for (const [who, xs] of by) { const k = who + " day " + xs[0].day; count[k] = (count[k] || 0) + 1; out.push("arrival " + count[k] + " of " + who + " on day " + xs[0].day + "\n" + xs.map(x => "      " + one(x)).join("\n")); }
    if (l.slept) out.push(l.slept.join(", ") + " went to sleep"); if (l.left_the_line) out.push(l.left_the_line + " older things left the line or were changed"); console.log(head + out.join("\n                         "));
  }
})();
