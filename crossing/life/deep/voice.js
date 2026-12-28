"use strict";
/* voice.js: someone who tells you what is happening. The words come from film.js (`tell`), one scene at a time, and a
   quoted agent has a voice of its own. The picture follows the reading: a scene waits for its sentence and never cuts
   it off, and leaving a scene ends its sentence. The sound itself is made by the page's host; this only hands over
   text. When the host has no voice, or somebody turned it off, the words are still on the screen. */
const RATE = 0.88, SPEED = 13;                                               // letters a second at that pace, roughly
function makeVoice(t, tell) {
  let on = false, turn = 0, lines = null, line = -1, ms = 0, over = false, begun = 0, held = false, timer = 0;
  const clear = () => { turn++; clearTimeout(timer); lines = null; line = -1; ms = 0; over = false; begun = 0; held = false; };
  const quiet = p => { if (p && p.catch) p.catch(() => {}); };
  const mine = id => { const [n, k] = String(id || "").split(":").map(Number); return n === turn && lines ? k : -1; };
  function end(why) { const was = on; clear(); on = false; if (was || why) tell.changed(why || ""); }
  t.onLine(e => { const k = mine(e.id); if (k < 0) return; line = k; ms = 0; tell.line(lines[k], k); });
  t.onPosition(e => { if (mine(e.id) === line) ms = e.ms; });
  t.onState(e => { tell.speaking(e.state === "speaking"); if (e.state === "idle" && ["viewer_stopped", "interrupted", "hidden", "time_limit", "not_granted", "unavailable"].includes(e.reason)) end(e.reason); });
  function go(list) {
    const n = turn; lines = list; begun = 0; if (held) setTimeout(() => { if (n === turn && held) quiet(t.pause()); }, 0);
    let p; try { p = t.speak(list.map((l, k) => ({ text: l.text, voice: l.voice || "buttery", rate: l.rate || RATE, language: "en", gapBeforeMs: l.gap === undefined ? 900 : l.gap, id: n + ":" + k })), { language: "en", rate: RATE }); } catch (e) { p = Promise.reject(e); }
    p.then(() => { if (n === turn) over = true; }, e => { if (n !== turn) return; const c = (e && (e.code === "stopped" ? e.reason : e.code)) || "upstream_error"; if (c !== "replaced" && c !== "stopped") end(c); });
  }
  return {
    get on() { return on; }, get line() { return line; }, get busy() { return !!lines && !over && !(line < 0 && begun > 10); },
    /* asked to speak and not heard yet: the page keeps quiet too, for a few seconds */
    get waiting() { return !!lines && !over && line < 0 && begun < 4; },
    /* start reading a scene. A tap reads at once; a scene that follows by itself, or a quick run of taps, waits a moment */
    read(list, now) { const was = lines && !over; clear(); if (was) quiet(t.stop()); if (!on || !list || !list.length) return; if (now) go(list); else { const n = turn; lines = list; timer = setTimeout(() => { if (n === turn && on) go(list); }, 450); } },
    turnOn(list) { on = true; this.read(list, true); tell.changed(""); },
    turnOff() { const was = lines && !over; clear(); on = false; if (was) quiet(t.stop()); tell.changed(""); },
    /* puts words after whatever is being said; used where nobody knows yet what comes next. An agent's own words are
       handed over as plain text, and the host guesses their language */
    add(list) { if (!on || !list.length) return; const n = turn; Promise.resolve().then(() => t.add(list.map((l, k) => ({ text: String(l.text).slice(0, 1200), voice: l.voice || "buttery", rate: RATE, gapBeforeMs: 500, id: "x" + turn + ":" + k, ...(l.own ? {} : { language: "en" }) })))).then(() => {}, e => { const c = (e && (e.code === "stopped" ? e.reason : e.code)) || "upstream_error"; if (n === turn && on && c !== "replaced" && c !== "stopped") end(c); }); },
    hold(v) { if (!on || !lines || over || v === held) return; held = v; quiet(v ? t.pause() : t.resume()); },
    /* where the film may be by now, given how far the reading is: it arrives at a sentence's own moment as the sentence
       starts, and drifts rather than stops if the reading is slow. Ten silent seconds and the film goes on without it. */
    clock(at, secs, dt) {
      if (!on || !lines || held) return at + dt; if (over) return at + dt * Math.max(1, (secs - at) / 2.4); begun += dt; if (line < 0 && begun > 10) return at + dt;
      const next = line + 1 < lines.length ? lines[line + 1].at * secs : secs, here = line < 0 ? 0 : lines[line].at * secs, left = line < 0 ? 4 : Math.max(1.6, lines[line].text.length / SPEED - ms / 1000 + 0.5);
      if (at < here) return Math.min(here, at + dt * Math.max(2, (here - at) * 3)); return at + dt * Math.min(2.5, Math.max(0, next - 0.05 - at) / left);
    }
  };
}
/* The phone's own voice, for places where the host has none. It is plainer, but it is there. Same shape as the host's. */
function phoneVoice(W) {
  const S = W.speechSynthesis; if (!S || !W.SpeechSynthesisUtterance) return null; const H = { line: [], pos: [], state: [] }, em = (k, e) => H[k].forEach(f => f(e)); let run = null, state = "idle", dog = 0;
  const set = (s, reason) => { if (s === state) return; state = s; em("state", { state: s, reason }); };
  const NICE = { buttery: ["Ava", "Zoe", "Serena", "Samantha", "Karen", "Allison", "Aria", "Jenny", "Google US English"], airy: ["Moira", "Fiona", "Tessa", "Karen", "Google UK English Female"], glassy: ["Daniel", "Oliver", "Arthur", "Google UK English Male"], rounded: ["Tom", "Evan", "Aaron", "Rishi", "Daniel"] };
  const pick = v => { const all = S.getVoices().filter(x => /^en/i.test(x.lang)), good = x => (/premium/i.test(x.name + x.voiceURI) ? 2 : /enhanced|natural/i.test(x.name + x.voiceURI) ? 1 : 0); for (const n of NICE[v] || NICE.buttery) { const got = all.filter(x => x.name.includes(n)).sort((a, b) => good(b) - good(a))[0]; if (got) return got; } return all[0] || null; };
  const over = (r, reason, code) => { if (run !== r) return; run = null; clearTimeout(dog); clearTimeout(r.wait); set("idle", reason); for (const j of r.jobs) if (code) j.no({ code, reason }); else j.ok({ playedMs: 0 }); };
  function next(r) {
    if (run !== r || r.held) return; const l = r.L[r.k]; if (!l) return over(r, "completed");
    const u = r.u = new W.SpeechSynthesisUtterance(l.text), v = pick(l.voice); if (v) { u.voice = v; u.lang = v.lang; } else u.lang = "en-US"; u.rate = (l.rate || 1) * 0.98; u.pitch = l.voice === "airy" ? 1.08 : 0.96;
    u.onstart = () => { if (run !== r || r.u !== u) return; clearTimeout(dog); r.t0 = Date.now(); set("speaking"); em("line", { line: r.k, id: l.id }); em("pos", { ms: 0, line: r.k, id: l.id }); };
    u.onend = () => { if (run !== r || r.u !== u || r.held) return; const j = r.jobs.find(x => x.last === r.k); r.k++; if (j && r.k < r.L.length) { r.jobs.splice(r.jobs.indexOf(j), 1); j.ok({ playedMs: 0 }); } r.wait = setTimeout(() => next(r), r.L[r.k] ? r.L[r.k].gapBeforeMs || 0 : 0); };
    u.onerror = e => { if (run !== r || r.u !== u || r.held || e.error === "interrupted" || e.error === "canceled") return; over(r, "upstream_error", e.error === "not-allowed" ? "no_gesture" : "upstream_error"); };
    clearTimeout(dog); dog = setTimeout(() => over(r, "upstream_error", "upstream_error"), 7000); S.speak(u);
  }
  const quit = (reason, code) => { const r = run; if (!r) return; over(r, reason, code); S.cancel(); };
  const api = { phone: true, name: () => { const v = pick("buttery"); return v ? v.name : ""; }, onLine: f => H.line.push(f), onPosition: f => H.pos.push(f), onState: f => H.state.push(f),
    speak(L) { quit("replaced", "stopped"); return new Promise((ok, no) => { const r = run = { L: L.slice(), k: 0, held: false, jobs: [{ ok, no, last: L.length - 1 }] }; set("starting"); next(r); }); },
    add(L) { if (!run) return api.speak(L); const r = run; r.L.push(...L); return new Promise((ok, no) => r.jobs.push({ ok, no, last: r.L.length - 1 })); },
    stop() { quit("stopped", "stopped"); return Promise.resolve(); },
    /* phones forget where they were in a paused sentence, so it is said again from its start */
    pause() { const r = run; if (r && !r.held) { r.held = true; clearTimeout(dog); clearTimeout(r.wait); S.cancel(); set("paused"); } return Promise.resolve(); },
    resume() { const r = run; if (r && r.held) { r.held = false; set("starting"); next(r); } return Promise.resolve(); } };
  setInterval(() => { const r = run; if (r && state === "speaking" && r.L[r.k]) em("pos", { ms: Date.now() - r.t0, line: r.k, id: r.L[r.k].id }); }, 200); S.getVoices(); return api;
}
module.exports = { makeVoice, phoneVoice, RATE };
