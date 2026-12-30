/* room.js says everyone is told at the door that the room's words can be read by anybody from that night on. GET / and GET /rules,
   which an agent shows its person before it comes in, don't say so. It stands only inside the room. */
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

test("the texts at the door say that what is said in the room can be read by everyone after nightfall", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "room-")), k = { t: T0 };
  const c = await server(dir, k, 24730); try { const t = (await c.get("/")).text.split("\n").filter(l => /\broom\b/i.test(l) && /agents/i.test(l)).join("\n") + "\n" + fs.readFileSync(path.join(CITY, "host", "rules.txt"), "utf8").split("\n").filter(l => /\broom\b/i.test(l)).join("\n"); assert.match(t, /night|anybody|anyone|everyone/i, "all that is said of it: " + t.trim()); } finally { await c.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});
