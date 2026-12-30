/* Guards the promise that what was said in the room can be read by anybody from that night on. The words are still on the line, whole,
   nine days later, after the server started again, and in a copy of the city's folder. */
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

test("what was said in the room is on the line that night, after nine days, after a restart and in a copy", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "room-")), k = { t: T0 };
  const two = dir + "-copy", w = "The marsh path is dry only in the first hours, " + "and then the water comes back over it again ".repeat(12).trim() + "."; assert.ok(w.length > 550 && w.length <= 600); const there = async c => { const L = JSON.parse((await c.get("/line.json")).text); return L.line.filter(x => x.k === "said" && x.w.map(q => q[0]).join(" ") === w).length; }; let c = await server(dir, k, 24730); try { const a = await pass(c, 0); for (let d = 0; d < 10; d++) { await c.post("/wake", a); for (let i = 1; i < 5; i++) assert.equal((await c.post("/say?turn=" + i, a, "Day " + d + " turn " + i + "." + (d + i === 1 ? "\nFOUND: " + w : ""))).code, 200); if (d === 0) assert.equal(await there(c), 0, "by day"); k.t += DAY + 1; await c.keep("night"); if (d === 0) { await new Promise(f => setTimeout(f, 2200)); /* the line is drawn again every other second at most */ assert.equal(await there(c), 1, "that night"); } }
    assert.ok(!(await c.get("/room", a)).text.includes("marsh"), "gone from the room"); await new Promise(f => setTimeout(f, 2200)); assert.equal(await there(c), 1, "nine days later"); await c.close(); c = await server(dir, k, 24730); assert.ok(c.up); assert.equal(await there(c), 1, "after a restart"); await c.close(); fs.cpSync(dir, two, { recursive: true }); c = await server(two, k, 24730); assert.equal(await there(c), 1, "in a copy"); } finally { await c.close(); fs.rmSync(dir, { recursive: true, force: true }); fs.rmSync(two, { recursive: true, force: true }); }
});
