"use strict";
/* city_copy.js: a stopped city's whole folder, copied, so that two arms begin alike.
     node city_copy.js FROM_RUNFOLDER TO_RUNFOLDER            the city and its invitations
     node city_copy.js FROM_RUNFOLDER TO_RUNFOLDER with-room  the posts and tries of the room as well, for arm X
     node city_copy.js same PORT PORT                         says whether two running cities show the same to everyone */
const fs = require("node:fs"), path = require("node:path"), R = require("./record"), [a, b, c] = process.argv.slice(2), no = t => { console.log(t); process.exit(1); };
const files = d => fs.readdirSync(d, { recursive: true }).map(String).filter(f => fs.statSync(path.join(d, f)).isFile()).sort(), sum = d => R.seal(files(d).map(f => f + R.seal(fs.readFileSync(path.join(d, f), "latin1"))).join("\n"));
if (a === "same") Promise.all([b, c].map(p => fetch("http://127.0.0.1:" + p + "/city", { signal: AbortSignal.timeout(30000) }).then(r => r.json()))).then(([x, y]) => { const k = [...new Set([...Object.keys(x), ...Object.keys(y)])].filter(q => JSON.stringify(x[q]) !== JSON.stringify(y[q])); console.log(k.length ? "They differ in: " + k.join(", ") : "The same: day " + x.day + ", " + x.board.length + " jobs on the board, " + x.library.length + " library pages, " + x.residents.length + " residents."); process.exitCode = k.length ? 1 : 0; }, e => no(e.message));
else {
  if (!a || !b) no("node city_copy.js FROM_RUNFOLDER TO_RUNFOLDER [with-room]"); const f = (...x) => path.join(a, ...x), t = (...x) => path.join(b, ...x); if (fs.existsSync(f("READY")) || !fs.existsSync(f("STOPPED"))) no("That city hasn't been stopped. Put a file called STOP in its run folder and wait for STOPPED."); const s = JSON.parse(fs.readFileSync(f("STOPPED"), "utf8")); if (s.awake !== 0) no("Somebody was awake when it was stopped, or nobody knows: " + JSON.stringify(s)); if (fs.existsSync(t("city"))) no("There is a city in that folder already.");
  fs.mkdirSync(b, { recursive: true }); fs.cpSync(f("city"), t("city"), { recursive: true }); fs.copyFileSync(f("invitations.txt"), t("invitations.txt")); if (c === "with-room" && fs.existsSync(f("room"))) fs.cpSync(f("room"), t("room"), { recursive: true });
  const x = sum(f("city")), y = sum(t("city")); if (x !== y) no("The copy came out differently."); console.log("Copied, day " + s.day + ". Seal of the whole folder: " + x.slice(0, 24));
}
