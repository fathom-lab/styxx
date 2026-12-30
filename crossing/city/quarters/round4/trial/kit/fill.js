"use strict";
/* fill.js: prints what one agent is told, filled in.   node fill.js RUNFOLDER ARRIVAL_X 4
   The number is the agent's line in invitations.txt and words.txt. */
const fs = require("node:fs"), path = require("node:path"), [dir, name, n] = process.argv.slice(2), l = f => fs.readFileSync(path.join(dir, f), "utf8").split("\n").filter(Boolean)[+n - 1], arm = JSON.parse(fs.readFileSync(path.join(dir, "record", "arm.json"), "utf8")), [word, call] = l("words.txt").split(" ");
const want = { ARRIVAL_X: "X", ARRIVAL_Y: "Y", WRITER: "W", PILOT: "Y" }[name]; if (want !== arm.kind) { console.error("That text is for an arm of kind " + want + ", and this one is " + arm.kind + "."); process.exit(1); }
const v = { INVITATION: l("invitations.txt").trim(), NAME: call, WORD: word, PORT: arm.port, HELPER_PORT: arm.port + 1 }; console.log(fs.readFileSync(path.join(__dirname, "texts", name + ".txt"), "utf8").replace(/\{([A-Z_]+)\}/g, (m, k) => (v[k] === undefined ? m : v[k])));
