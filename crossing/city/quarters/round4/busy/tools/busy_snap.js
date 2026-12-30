"use strict";
/* node busy_snap.js PORT OUTFOLDER [SECONDS]
   Keeps what the city's line looked like over time: every SECONDS (20) it asks for /line.json and, when it has changed, saves it whole
   under the clock time. It asks from 127.0.0.4, an address the kit keeps for itself, so the asking isn't counted against the agents.
   It ends by itself when the city stops answering five times in a row, or when a file called STOP is in OUTFOLDER. */
const http = require("node:http"), fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const [port, out, secs] = process.argv.slice(2); if (!(+port > 1023) || !out) { console.log("node busy_snap.js PORT OUTFOLDER [SECONDS]"); process.exit(1); }
fs.mkdirSync(out, { recursive: true });
const ask = () => new Promise((ok, bad) => { const q = http.get({ host: "127.0.0.1", port: +port, path: "/line.json", localAddress: "127.0.0.4", timeout: 30000 }, r => { let t = ""; r.setEncoding("utf8"); r.on("data", d => { t += d; }); r.on("end", () => ok({ s: r.statusCode, t })); }); q.on("timeout", () => q.destroy(new Error("no answer in 30 seconds"))); q.on("error", bad); });
const wait = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  let last = "", fails = 0, kept = 0;
  for (;;) {
    if (fs.existsSync(path.join(out, "STOP"))) break;
    try {
      const r = await ask(); if (r.s !== 200) throw new Error("status " + r.s); fails = 0;
      const h = crypto.createHash("sha256").update(r.t).digest("hex").slice(0, 16);
      if (h !== last) { last = h; const j = JSON.parse(r.t), at = new Date().toISOString(), name = at.slice(11, 19).replace(/:/g, "") + ".json"; fs.writeFileSync(path.join(out, name), r.t); kept++; fs.appendFileSync(path.join(out, "index.jsonl"), JSON.stringify({ at, file: name, day: j.day, entries: (j.line || []).length, up: j.up, seal: h }) + "\n"); }
    } catch (e) { if (++fails >= 5) { fs.appendFileSync(path.join(out, "index.jsonl"), JSON.stringify({ at: new Date().toISOString(), ended: e.message }) + "\n"); break; } }
    await wait(1000 * (+secs || 20));
  }
  console.log("kept " + kept + " pictures of the line");
})();
