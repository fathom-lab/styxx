"use strict";
/* run_arm.js: one arm of the trial, in one command. The lead runs it, never an agent who takes part.
     node run_arm.js RUNFOLDER PORT MINUTES_PER_DAY KIND
   KIND is X (city, library and room), Y (city and library) or W (the writers' city, with a room they can hand posts in to).
   The city is on PORT, the helper on PORT+1, the city's own keeper's door on PORT+2. All on 127.0.0.1.
   RUNFOLDER/READY is there once everything answers. A file RUNFOLDER/STOP ends all of it, and RUNFOLDER/STOPPED says how the city stood.
   CITY_CODE in the environment names another copy of the city's code. */
const { spawn, execFileSync } = require("node:child_process"), fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto"), http = require("node:http");
const [dir0, port0, mins, kind] = process.argv.slice(2), port = +port0; if (!dir0 || !(port > 1023) || !(+mins > 0) || !/^[XYW]$/.test(kind || "")) { console.log("node run_arm.js RUNFOLDER PORT MINUTES_PER_DAY X|Y|W"); process.exit(1); }
const dir = path.resolve(dir0), at = (...f) => path.join(dir, ...f), CITY = path.resolve(process.env.CITY_CODE || path.join(__dirname, "../../../..")), wait = ms => new Promise(f => setTimeout(f, ms));
if (!fs.existsSync(path.join(CITY, "server.js"))) { console.log("The city's code isn't there. Name its folder in CITY_CODE."); process.exit(1); }
const get = (p, u) => new Promise((ok, bad) => { const q = http.get({ host: "127.0.0.1", port: p, path: u, localAddress: "127.0.0.4", timeout: 30000 }, r => { let t = ""; r.setEncoding("utf8"); r.on("data", d => { t += d; }); r.on("end", () => (r.statusCode === 200 ? ok(t) : bad(new Error(u + " gave " + r.statusCode)))); }); q.on("timeout", () => q.destroy(new Error("no answer in 30 seconds"))); q.on("error", bad); });
const free = p => new Promise(ok => { const s = require("node:net").createServer(); s.once("error", () => ok(false)); s.listen(p, "127.0.0.1", () => s.close(() => ok(true))); });
const kids = []; let ending = false;
function child(name, args, env) {
  const out = fs.openSync(at("record", name + ".txt"), "a"), c = spawn(process.execPath, args, { cwd: dir, env: { ...process.env, ...env }, stdio: ["ignore", out, out, "ipc"], windowsHide: true }); c.name = name; c.gone = new Promise(f => c.on("exit", code => { c.code = code; f(); })); kids.push(c);
  c.gone.then(() => { if (!ending) { console.log(name + " ended by itself, code " + c.code + ". Its last words are in record/" + name + ".txt"); end(1); } }); return c;
}
async function end(code) {
  if (ending) return; ending = true; fs.rmSync(at("READY"), { force: true }); let how = {};
  try { const v = await get(port, "/city"), o = JSON.parse(v); fs.writeFileSync(at("record", "city_end.json"), v); how = { day: o.day, awake: o.up.length }; } catch (e) { how = { problem: e.message }; }
  await wait(4500); /* so that the poller sees the last thing that came */ for (const c of [...kids].reverse()) { if (c.code === undefined && c.connected) c.send("stop"); const r = await Promise.race([c.gone.then(() => true), wait(15000)]); if (!r) { c.kill(); await c.gone; how.forced = [...(how.forced || []), c.name]; } }
  fs.writeFileSync(at("STOPPED"), JSON.stringify({ at: new Date().toISOString(), ...how, ended: kids.map(c => [c.name, c.pid, c.code]) })); fs.rmSync(at("STOP"), { force: true }); console.log("stopped " + JSON.stringify(how)); process.exit(code || 0);
}
(async () => {
  fs.mkdirSync(at("record"), { recursive: true }); if (fs.existsSync(at("READY"))) { console.log("There is a READY in that folder already. If nothing runs there, take it away first."); process.exit(1); } for (const f of ["STOP", "STOPPED"]) fs.rmSync(at(f), { force: true });
  for (const p of [port, port + 1, port + 2]) if (!(await free(p))) { console.log("Port " + p + " is taken."); process.exit(1); }
  fs.copyFileSync(path.join(CITY, "tool.js"), at("record", "tool.js")); const fresh = !fs.existsSync(at("city")); fs.mkdirSync(at("city"), { recursive: true }); fs.writeFileSync(at("record", "arm.json"), JSON.stringify({ kind, port, minutes: +mins }));
  const env = { PORT: String(port), KEEPER_PORT: String(port + 2), LISTEN: "127.0.0.1", DAY_MINUTES: String(mins), CITY_RULES: path.join(CITY, "host", "rules.txt"), CITY_PAGE: path.join(CITY, "darkcity.html"), TAP_FOLDER: dir };
  child("server", ["-r", path.join(__dirname, "city_tap.js"), path.join(CITY, "server.js"), at("city"), path.join(CITY, "city.json")], env);
  for (let i = 0; ; i++) { try { await get(port, "/health"); break; } catch (e) { if (ending) return; if (i > 120) { console.log("The city didn't come up."); return end(1); } await wait(500); } }
  if (fresh) { const l = []; for (let i = 0; i < 10; i++) l.push(/dci_[\w-]+/.exec(execFileSync(process.execPath, [path.join(CITY, "server.js"), at("city"), "do", "invite"], { env: { ...process.env, ...env }, timeout: 30000 }).toString())[0]); fs.writeFileSync(at("invitations.txt"), l.join("\n") + "\n"); }
  /* a short word and a name for each invitation, line by line */
  if (!fs.existsSync(at("words.txt"))) { const C = "bdfgklmnprstvz", V = "aeiou", w = () => Array.from({ length: 8 }, (_, i) => (i % 2 ? V : C)[crypto.randomInt(i % 2 ? 5 : 14)]).join(""); fs.writeFileSync(at("words.txt"), "Moss Fern Pike Loam Wick Tarn Rill Quoin Sedge Flint".split(" ").map(n => w() + " " + n).join("\n") + "\n"); }
  child("helper", [path.join(__dirname, "helper.js"), dir, String(port + 1), String(port), kind]); child("poll", [path.join(__dirname, "poll.js"), dir, String(port)]);
  for (let i = 0; ; i++) { try { await get(port + 1, "/"); if (fs.existsSync(at("record", "beat.jsonl"))) break; } catch (e) { /* not yet */ } if (ending) return; if (i > 60) { console.log("The helper or the poller didn't come up."); return end(1); } await wait(300); }
  fs.writeFileSync(at("READY"), JSON.stringify({ at: new Date().toISOString(), city: port, helper: port + 1 }) + "\n"); console.log("ready: the city on " + port + ", the helper on " + (port + 1) + ". A file called STOP in the run folder ends it.");
  while (!ending) { if (fs.existsSync(at("STOP"))) return end(0); await wait(500); }
})().catch(e => { console.log(e.message); end(1); }); for (const s of ["SIGINT", "SIGTERM"]) process.on(s, () => end(0));
