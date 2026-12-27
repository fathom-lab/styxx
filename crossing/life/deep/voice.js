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
    Promise.resolve().then(() => t.speak(list.map((l, k) => ({ text: l.text, voice: l.voice || "buttery", rate: l.rate || RATE, language: "en", gapBeforeMs: l.gap === undefined ? 900 : l.gap, id: n + ":" + k })), { language: "en", rate: RATE })).then(() => { if (n === turn) over = true; }, e => { if (n !== turn) return; const c = (e && (e.code === "stopped" ? e.reason : e.code)) || "upstream_error"; if (c !== "replaced" && c !== "stopped") end(c); });
  }
  return {
    get on() { return on; }, get line() { return line; }, get busy() { return !!lines && !over && !(line < 0 && begun > 10); },
    /* asked to speak and not heard yet: the page keeps quiet too, for a few seconds */
    get waiting() { return !!lines && !over && line < 0 && begun < 4; },
    /* start reading a scene. A tap reads at once; a scene that follows by itself, or a quick run of taps, waits a moment */
    read(list, now) { const was = lines && !over; clear(); if (was) quiet(t.stop()); if (!on || !list || !list.length) return; if (now) go(list); else { const n = turn; lines = list; timer = setTimeout(() => { if (n === turn && on) go(list); }, 450); } },
    turnOn(list) { on = true; this.read(list, true); tell.changed(""); },
    turnOff() { const was = lines && !over; clear(); on = false; if (was) quiet(t.stop()); tell.changed(""); },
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
module.exports = { makeVoice, RATE };
