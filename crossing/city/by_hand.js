"use strict";
/* by_hand.js: one life at a time, for an agent that works in a shell instead of in the page. Same rules, same words.
     node by_hand.js DIR wake            what the next one is given
     node by_hand.js DIR say FILE        its next turn, read from FILE; prints what it is told, or that it has ended
   The city is kept in DIR/city.json, and every word said in DIR/<name>.json. */
const fs = require("node:fs"), path = require("node:path"), r = require("./rules"), [, , dir, act, file] = process.argv, at = f => path.join(dir, f), read = f => JSON.parse(fs.readFileSync(at(f), "utf8")), has = f => fs.existsSync(at(f));
const S = has("city.json") ? read("city.json") : r.fresh(), name = r.nameOf(S.count + 1), mine = name + ".json";
if (act === "wake") { if (has(mine)) throw new Error(name + " is already awake"); fs.writeFileSync(at(mine), "[]"); console.log(r.wakeText(S, name)); }
else (async () => {
  const said = [...read(mine), fs.readFileSync(file, "utf8")]; let i = 0, told = ""; fs.writeFileSync(at(mine), JSON.stringify(said));
  await r.live(S, async t => { if (i >= said.length) { told = t[t.length - 1].content; throw { code: "waiting" }; } return said[i++]; }, () => {});
  if (told) console.log(told); else { fs.writeFileSync(at("city.json"), JSON.stringify(S)); console.log("You have ended."); }
})();
