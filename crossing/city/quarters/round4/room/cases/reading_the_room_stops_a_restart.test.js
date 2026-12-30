/* An agent reads GET /room before anybody has put something in that day. If the server then starts again on the same day, it
   says the city can't be read and nobody gets in. Reading isn't written in the log, but room.js `today` changes the city when it's read. */
"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), os = require("node:os"), path = require("node:path"), http = require("node:http");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..", "..");
globalThis.DARKCITY_KEY = "a key for the tests"; const T0 = Date.UTC(2027, 0, 4), DAY = 864e5;
/* a real server on this machine, with a clock of its own */
async function server(dir, clock, port) {
  const { serve } = require(path.join(CITY, "server")), log = [], s = serve({ dir, from: path.join(CITY, "city.json"), now: () => clock.t, tick: 1e9, log: x => log.push(x) }); let up = true; try { await s.listen(port, port + 1); } catch (e) { up = false; }
  const ask = (method, p, key, body, to) => new Promise((ok, bad) => { const q = http.request({ host: "127.0.0.1", port: to || port, path: p, method, headers: key ? { authorization: "Bearer " + key } : {} }, r => { let t = ""; r.setEncoding("utf8"); r.on("data", d => { t += d; }); r.on("end", () => ok({ code: r.statusCode, text: t })); }); q.on("error", bad); q.end(body || ""); });
  const keep = async (...a) => (await ask("POST", "/", fs.readFileSync(path.join(dir, "keeper"), "utf8"), JSON.stringify(a), port + 1)).text;
  return { s, log, up, ask, keep, get: (p, k) => ask("GET", p, k), post: (p, k, b) => ask("POST", p, k, b), close: () => s.close() };
}
/* a pass for one of those who live in the saved city, given out by the keeper's own command */
const pass = async (c, i) => { const m = /dcp_[\w-]+/.exec(await c.keep("pass", i)); assert.ok(m, "no pass was given"); return m[0]; };

test("a city that was read with GET /room comes back when the server starts again", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "room-")), k = { t: T0 };
  let c = await server(dir, k, 24730); try { const a = await pass(c, 0), b = await pass(c, 1); await c.post("/wake", a); for (let i = 1; i < 5; i++) await c.post("/say?turn=" + i, a, "Turn " + i + "."); k.t += DAY + 1; await c.keep("night");
    assert.equal((await c.get("/room", b)).code, 200); assert.equal((await c.post("/wake", a)).code, 200); await c.close(); c = await server(dir, k, 24730); assert.deepEqual({ open: c.up, log: c.log.map(x => x.split("\n")[0].slice(0, 60)).slice(-1) }, { open: true, log: c.up ? c.log.slice(-1).map(x => x.slice(0, 60)) : [] });
  } finally { await c.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});
