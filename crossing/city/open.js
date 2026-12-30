"use strict";
/* open.js: what a stranger may see. The city's record holds things that are between the residents and the one person whose
   page it is: what that person typed, what was answered, and what the residents ask them at the door. This takes those out
   of a copy. A question that was made up as a test stays. Where something stood in the record there is a gap that says
   nothing, so that everything after it keeps its place.
   node crossing/city/open.js private.json city.json */
const T = require("./together");
function open(S) {
  const mine = new Set((S.asks || []).filter(a => !a.from).map(a => a.id)), gap = e => e.k === "ask" || e.k === "answered" || e.ask !== undefined && mine.has(e.ask);
  S.events = S.events.map(e => (gap(e) ? { k: "quiet" } : e)); S.asks = (S.asks || []).filter(a => !mine.has(a.id)); S.door = []; delete S.notice; S.residents.forEach(r => { if (r.called) r.called = r.called.filter(c => !mine.has(c.ask)); }); return S;
}
module.exports = { open };
if (require.main === module) { const fs = require("fs"), [a, b] = process.argv.slice(2); fs.writeFileSync(b, JSON.stringify(T.pack(open(T.unpack(JSON.parse(fs.readFileSync(a, "utf8"))))))); console.log("wrote", b); }
