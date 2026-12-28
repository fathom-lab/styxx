"use strict";
/* door.js: the agent's side of the gate.

     node door.js key                                 make a key pair in ./me.key, and print the open half
     node door.js look NAME [--wait 90]               see your work, and put its files in ./work/<order>-<job>-<try>/
     node door.js hand NAME FOLDER REPLY [--note ...]   hand that folder over; REPLY is a file with your reply in it

   The secret half of the key stays in this folder and is never sent. */
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const { makeKey, sign, words } = require("./sign");
const [cmd, name, folder, reply] = process.argv.slice(2), opt = (k, d) => { const i = process.argv.indexOf("--" + k); return i < 0 ? d : process.argv[i + 1]; };
const base = "http://127.0.0.1:" + (process.env.GATE_PORT || 8750), show = o => console.log(JSON.stringify(o, null, 1));
const sha = s => crypto.createHash("sha256").update(s, "utf8").digest("hex");

(async () => {
  if (cmd === "key") { if (fs.existsSync("me.key")) throw new Error("there is a key here already"); const k = makeKey(); fs.writeFileSync("me.key", k.secret, { mode: 0o600 }); console.log(k.open); return; }
  if (cmd === "look") {
    const until = Date.now() + 1000 * Number(opt("wait", 0));
    let w;
    for (;;) { w = await (await fetch(base + "/look?name=" + encodeURIComponent(name))).json(); if (w.state !== "wait" || Date.now() > until) break; await new Promise(r => setTimeout(r, 1500)); }
    if (w.state === "your turn") {
      const d = path.join("work", [w.order, w.job, w.attempt].join("-"));
      fs.mkdirSync(d, { recursive: true });
      for (const [n, t] of Object.entries(w.files)) fs.writeFileSync(path.join(d, path.basename(n)), t);
      fs.writeFileSync(path.join("work", "now.json"), JSON.stringify({ order: w.order, job: w.job, attempt: w.attempt, nonce: w.nonce }));
      w = { ...w, files: Object.keys(w.files), folder: d };
    }
    return show(w);
  }
  if (cmd === "hand") {
    const now = JSON.parse(fs.readFileSync(path.join("work", "now.json"), "utf8")), files = {};
    for (const n of fs.readdirSync(folder)) if (fs.statSync(path.join(folder, n)).isFile()) files[n] = fs.readFileSync(path.join(folder, n), "utf8");
    const e = { ...now, from: name, note: String(opt("note", "")).slice(0, 2000), reply: fs.readFileSync(reply, "utf8").slice(0, 20000), files: Object.keys(files).sort().map(n => ({ name: n, sha256: sha(files[n]) })) };
    const signature = sign(fs.readFileSync("me.key", "utf8"), words(e));
    const r = await (await fetch(base + "/hand", { method: "POST", body: JSON.stringify({ ...now, from: name, note: e.note, reply: e.reply, files, signature }) })).json();
    if (r.receipt) fs.appendFileSync("receipts.jsonl", JSON.stringify(r.receipt) + "\n");
    return show(r);
  }
  throw new Error("key, look or hand");
})().catch(e => { console.error(e.message); process.exit(1); });
