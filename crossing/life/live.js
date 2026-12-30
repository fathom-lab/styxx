"use strict";
/* live.js: the only way an agent touches the city. Run in its own folder, where its key is.
     live wake
     live answer --who "the moon" --does wakes --what "the bell" --where "on the roof" [--sure who,what] [--rests "place one,place two"] [--thinking "..."]
     live look                                  the ground as it is now
     live leave PLACE FILE                      put FILE's text at PLACE (all of it: it replaces what was there). An empty file erases the place.
     live end --words "..."
     live say FILE | live hear [--wait 40] | live settle FILE */
const fs = require("node:fs"), { sign, makeKey } = require("../gate/sign"), { dump } = require("../vendor/styxx-ledger/jcs");
const a = process.argv.slice(2), cmd = a[0], opt = k => { const i = a.indexOf("--" + k); return i < 0 ? undefined : a[i + 1]; }, pos = a.slice(1).filter((x, i, l) => !x.startsWith("--") && !(l[i - 1] || "").startsWith("--"));
const st = fs.existsSync("state.json") ? JSON.parse(fs.readFileSync("state.json", "utf8")) : { n: 1, seen: {}, from: 0 }, save = () => fs.writeFileSync("state.json", JSON.stringify(st));
(async () => {
  if (cmd === "key") { const k = makeKey(); fs.writeFileSync("me.key", k.secret, { mode: 0o600 }); return console.log(k.open); }
  const post = async (act, body) => { const b = { life: process.env.LIFE, ...body }; const ctl = AbortSignal.timeout(15000); const r = await fetch("http://127.0.0.1:" + (process.env.CITY_PORT || 8760) + "/" + act, { method: "POST", signal: ctl, body: JSON.stringify({ ...b, signature: sign(fs.readFileSync("me.key", "utf8"), dump(b)) }) }); return r.json(); };
  const list = s => (s || "").split(",").map(x => x.trim()).filter(Boolean), see = o => { for (const p of o.ground || []) st.seen[p.place] = p.version; };
  let o;
  if (cmd === "wake" || cmd === "look") { o = await post(cmd, {}); see(o); }
  else if (cmd === "answer") { const b = { n: st.n, sure: list(opt("sure")), rests: list(opt("rests")), thinking: opt("thinking") || "" }; for (const s of ["who", "does", "what", "where"]) if (opt(s)) b[s] = opt(s); o = await post(cmd, b); if (o.state === "handed over") st.n++; }
  else if (cmd === "leave") { o = await post(cmd, { place: pos[0], text: fs.readFileSync(pos[1], "utf8"), version: st.seen[pos[0]] || 0 }); if (o.version) st.seen[pos[0]] = o.version; if (o.now) st.seen[pos[0]] = o.now.version; if (o.state === "erased") delete st.seen[pos[0]]; }
  else if (cmd === "end") o = await post(cmd, { words: opt("words") || "" });
  else if (cmd === "say" || cmd === "settle") o = await post(cmd, { words: fs.readFileSync(pos[0], "utf8") });
  else if (cmd === "hear") { const until = Date.now() + 1000 * Math.min(60, Number(opt("wait") || 0)); for (;;) { o = await post(cmd, { from: st.from }); if (o.said_here.length || Date.now() > until) break; await new Promise(r => setTimeout(r, 1500)); } st.from = o.heard_to; }
  else throw new Error("wake, look, answer, leave, end, say, hear or settle");
  save(); console.log(JSON.stringify(o, null, 1));
})().catch(e => { console.error("the city did not answer: " + e.message); process.exit(1); });
