"use strict";
/* setup.js DIR: makes one folder for each life of the study, each with the city that life wakes to */
const fs = require("node:fs"), path = require("node:path"), r = require("../rules"), dir = process.argv[2], S = JSON.parse(fs.readFileSync(path.join(__dirname, "../city.json"), "utf8"));
r.wear(S, S.count + 1); const quiet = JSON.parse(JSON.stringify(S)); quiet.places.forEach(p => { p.note = ""; if (!p.first) p.purpose = ""; });
const put = (n, s) => { fs.mkdirSync(path.join(dir, n), { recursive: true }); fs.writeFileSync(path.join(dir, n, "city.json"), JSON.stringify(s)); };
"abcde".split("").forEach(x => put("alone-" + x, r.fresh())); "abcd".split("").forEach(x => { put("words-" + x, S); put("nowords-" + x, quiet); }); console.log(S.roads.filter(q => q.worn !== undefined && !q.gone).map(q => S.places[q.a].name + " to " + S.places[q.b].name));
