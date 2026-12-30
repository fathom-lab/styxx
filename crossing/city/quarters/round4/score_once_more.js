"use strict";
/* node score_once_more.js [CITY]
   Counts once more, with the city's own worlds/score.js, how many of the words that are new on their day the second model gets
   right on the city's saved line (city.json). CITY is the city's folder: by default the one this folder sits in. It needs a city
   that has worlds/score.js, which is there from 5a896b74 on. */
globalThis.DARKCITY_KEY = globalThis.DARKCITY_KEY || "a key for the tests";
const fs = require("node:fs"), path = require("node:path");
const C = path.resolve(process.argv[2] || process.env.CITY_DIR || path.join(__dirname, "..", ".."));
const H = require(path.join(C, "home")), { seq } = require(path.join(C, "worlds", "seq")), { score } = require(path.join(C, "worlds", "score.js"));
const L = seq(H.unpack(JSON.parse(fs.readFileSync(path.join(C, "city.json"), "utf8")))).line;
const minds = JSON.parse(fs.readFileSync(path.join(C, "worlds", "minds.json"), "utf8"));
const days = [...new Set(L.filter(x => x.k === "said" && x.by >= 0).map(x => x.day || 0))].sort((a, b) => a - b), r = score(L, minds);
console.log("the saved line: " + L.length + " entries, something said on " + days.length + " days (" + days[0] + " to " + days[days.length - 1] + ")");
for (const [k, c] of r.l) console.log(k + " shared words: " + c[0] + " of " + c[1] + " new words right (" + Math.round(100 * c[0] / c[1]) + " in 100)");
console.log("in 100, first days and latest, as worlds/score.js gives it: " + JSON.stringify(r.all));
