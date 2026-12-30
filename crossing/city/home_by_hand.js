"use strict";
/* home_by_hand.js: one resident's day at a time, for an agent that works in a shell instead of in the page.
     node home_by_hand.js DIR wake [NAME]        what the one who wakes today is given
     node home_by_hand.js DIR say FILE [NAME]    its next turn; prints what came of it, or that the day has ended
   On a day when two are awake, each gives its NAME, and `wait NAME` prints the next turn once the other has gone.
   The city is DIR/city.json. Every word of day n is kept in DIR/day-n.json, and the day is played again from there. */
const fs = require("node:fs"), path = require("node:path"), h = require("./home"), [, , dir, act, ...rest] = process.argv, at = f => path.join(dir, f), read = f => JSON.parse(fs.readFileSync(at(f), "utf8")), name = act === "say" ? rest[1] : rest[0];
const sleep = ms => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms), end = l => "What came of your last turn:\n- " + l.join("\n- ") + "\nYour day has ended.";
/* the day as it stands: whose turn it is, and what it is told */
async function play(said) { const S = h.unpack(read("city.json")); if (S.v !== 2) h.begin(S); let i = 0, told = null; const last = {}; await h.live(S, async (t, o, life) => { if (i >= said.length) { told = { by: life.name, was: S.residents[life.by - h.OLD].named ? life.name : "", text: t[t.length - 1].content }; throw { code: "waiting" }; } return said[i++]; }, (k, x) => { if (k === "said") last[x.life.by] = []; if (k === "did") last[x.life.by].push(x.d); }); return { S, told, last }; }
(async () => {
  const day = h.unpack(read("city.json")).day + 1, mine = "day-" + day + ".json", done = "ended-" + day + ".json"; let said = fs.existsSync(at(mine)) ? read(mine) : null;
  if (act === "wake") { const two = h.pair(h.unpack(read("city.json"))); if (two && !name) throw new Error("two are awake today, " + two.map(r => r.name).join(" and ") + ". Each needs an agent of its own, and gives its NAME"); if (!said) { fs.copyFileSync(at("city.json"), at("before-" + day + ".json")); } if (!said) fs.writeFileSync(at(mine), JSON.stringify(said = [])); else if (!name) throw new Error("someone is already awake"); }
  if (act === "say") { said.push(fs.readFileSync(rest[0], "utf8")); fs.writeFileSync(at(mine), JSON.stringify(said)); }
  const over = d => { const f = at("ended-" + d + ".json"); return name && fs.existsSync(f) && JSON.parse(fs.readFileSync(f, "utf8"))[name]; };
  if (act === "wait") for (const d of [day, day - 1]) if (over(d)) { console.log(over(d)); return; }
  for (let k = 0; ; k++) {
    said = read(mine); const { S, told, last } = await play(said), says = l => end(last[l.by].map(d => d.say));
    if (!told) { fs.writeFileSync(at("city.json"), JSON.stringify(h.pack(S))); const ls = S.lives.filter(l => l.by && l.day === day); fs.writeFileSync(at(done), JSON.stringify(Object.fromEntries(ls.map(l => [l.name, says(l)])))); console.log(says(ls.find(l => l.name === name) || ls[ls.length - 1])); return; }
    if (!name || told.was === name) { console.log(told.text); return; } if (k > 90) { console.log("The other one is still busy. Run: node home_by_hand.js " + dir + " wait " + name); return; }
    for (let j = 0; j < 10; j++) { sleep(100); } if (over(day)) { console.log(over(day)); return; } if (!fs.existsSync(at(mine))) return;
  }
})();
