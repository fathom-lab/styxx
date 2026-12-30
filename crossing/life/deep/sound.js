"use strict";
/* sound.js: the record, heard. Nothing plays until the reader asks, and then it answers at once.

   A word has one note for good: its kind (who, does, what, where) picks the octave and its place in that kind picks
   the step. A part read right rings. A part read wrong is the same note, choked. A living agent is a held tone that
   stops when it does. After the copy there are two tones a little apart, and they meet when both sign. Under it all is
   one low chord, which opens up as more of the language has been read.

   Two things play, and neither needs the other. The bed is an ordinary sound file, played the way a song is. The notes
   that answer the record are made as they happen, on top. A phone can hold either back: a page may only start sound
   inside a tap; an iPhone on silent mutes made notes unless a file is playing too; and a call or a locked screen stops
   both until the next tap. state() and tell-tales in why() say which of these is true. */
/* a small sound made here and now, as a file in one line of text: what the sound test plays first */
function chime() {
  const R = 22050, n = R * 1.6, b = new Uint8Array(44 + n * 2), d = new DataView(b.buffer), put = (t, a) => { for (let i = 0; i < t.length; i++) b[a + i] = t.charCodeAt(i); };
  put("RIFF", 0); d.setUint32(4, 36 + n * 2, true); put("WAVEfmt ", 8); d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, 1, true); d.setUint32(24, R, true); d.setUint32(28, R * 2, true); d.setUint16(32, 2, true); d.setUint16(34, 16, true); put("data", 36); d.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) { const t = i / R; let v = 0; [495, 660, 990].forEach((f, k) => { const u = t - k * 0.16; if (u > 0) v += Math.min(1, u / 0.01) * Math.exp(-u * 3.4) * Math.sin(2 * Math.PI * f * u); }); d.setInt16(44 + i * 2, v * 13000, true); }
  let s = ""; for (let i = 0; i < b.length; i += 4096) s += String.fromCharCode(...b.subarray(i, i + 4096)); return "data:audio/wav;base64," + btoa(s);
}
function makeSound(DATA, changed, bed) {
  const A = window.AudioContext || window.webkitAudioContext; if (!A) return null;
  try { if (navigator.audioSession) navigator.audioSession.type = "playback"; } catch (e) { /* an older phone: the file below does it */ }
  const ac = new A(), now = () => ac.currentTime, out = ac.createGain(), wet = ac.createGain(), room = ac.createConvolver(), press = ac.createDynamicsCompressor(), ear = ac.createAnalyser(), wave = new Float32Array(512);
  const song = b64 => { const a = document.createElement("audio"); a.loop = true; a.setAttribute("playsinline", ""); a.setAttribute("x-webkit-airplay", "deny"); a.preload = "auto"; let tried = false; a.addEventListener("error", () => { a.fault = (a.error && a.error.code) || 1; if (tried) return; tried = true; try { a.src = URL.createObjectURL(new Blob([Uint8Array.from(atob(b64), c => c.charCodeAt(0))], { type: "audio/mpeg" })); if (want) a.play().catch(() => {}); } catch (e) { /* the notes may still play */ } }); a.src = "data:audio/mpeg;base64," + b64; return a; };
  const track = song(bed.loud), under = song(bed.low); under.muted = true; const turns = (() => { try { track.volume = 0.5; const ok = Math.abs(track.volume - 0.5) < 0.01; track.volume = 1; return ok; } catch (e) { return false; } })(); let refused = "", fade = 0;
  const len = Math.floor(ac.sampleRate * 3), ir = ac.createBuffer(2, len, ac.sampleRate); for (let c = 0; c < 2; c++) { const d = ir.getChannelData(c); let l = 0; for (let i = 0; i < len; i++) { const t = i / len, k = 0.65 * (1 - t) + 0.05; l += ((Math.random() * 2 - 1) - l) * k; d[i] = l * Math.pow(1 - t, 3); } }
  ear.fftSize = 512; room.buffer = ir; wet.gain.value = 0.8; out.gain.value = 0; press.threshold.value = -14; press.ratio.value = 5; out.connect(press); out.connect(room); room.connect(wet); wet.connect(press); press.connect(ear); ear.connect(ac.destination);
  const STEPS = [1, 9 / 8, 5 / 4, 45 / 32, 3 / 2, 5 / 3, 15 / 8, 2], KIND = ["where", "what", "does", "who"], count = {}, NOTE = {};
  DATA.words.forEach(([w, , k]) => { const n = count[k] = (count[k] || 0) + 1; NOTE[w] = 165 * Math.pow(2, Math.max(0, KIND.indexOf(k)) * 0.75) * STEPS[n - 1]; }); NOTE[DATA.small] = 110;
  const tones = new Map(); let last = 0, want = false, gone = false, low = 1;
  function bell(f, vol, at, pan, long) { const t = Math.max(now(), at || 0), L = long || 2.4, o = ac.createOscillator(), m = ac.createOscillator(), mg = ac.createGain(), g = ac.createGain(), p = ac.createStereoPanner ? ac.createStereoPanner() : ac.createGain(); if (p.pan) p.pan.value = pan || 0; o.frequency.value = f; m.frequency.value = f * 2.756; mg.gain.setValueAtTime(f * 0.9, t); mg.gain.exponentialRampToValueAtTime(f * 0.01, t + 0.6); m.connect(mg); mg.connect(o.frequency); g.gain.setValueAtTime(0.0001, t); g.gain.linearRampToValueAtTime(vol, t + 0.006); g.gain.exponentialRampToValueAtTime(0.0001, t + L); o.connect(g); g.connect(p); p.connect(out); o.start(t); m.start(t); o.stop(t + L + 0.1); m.stop(t + L + 0.1); }
  function choke(f, vol, at) { const t = Math.max(now(), at || 0), o = ac.createOscillator(), g = ac.createGain(), l = ac.createBiquadFilter(); o.type = "sawtooth"; o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(f * 0.7, t + 0.16); l.type = "lowpass"; l.frequency.value = 900; g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.17); o.connect(l); l.connect(g); g.connect(out); o.start(t); o.stop(t + 0.2); }
  function hold(id, f, vol, cut) { let x = tones.get(id); if (!x) { const g = ac.createGain(), l = ac.createBiquadFilter(); l.type = "lowpass"; l.frequency.value = cut || 900; g.gain.value = 0; const os = [1, 1.0035, 2.001, 3.002].map((r, i) => { const o = ac.createOscillator(), h = ac.createGain(); o.type = i < 2 ? "triangle" : "sine"; h.gain.value = [1, 1, 0.5, 0.3][i]; o.frequency.value = f * r; o.connect(h); h.connect(l); o.start(); return [o, r]; }); l.connect(g); g.connect(out); tones.set(id, x = { g, l, os }); } x.g.gain.setTargetAtTime(vol, now(), 0.5); if (cut) x.l.frequency.setTargetAtTime(cut, now(), 0.8); x.os.forEach(([o, r]) => o.frequency.setTargetAtTime(f * r, now(), 1.2)); }
  function release(id) { const x = tones.get(id); if (!x) return; tones.delete(id); x.g.gain.setTargetAtTime(0, now(), 0.7); x.os.forEach(([o]) => { o.frequency.setTargetAtTime(Math.max(20, o.frequency.value * 0.5), now(), 1.4); o.stop(now() + 5); }); }
  const tell = () => { if (changed) changed(); }; ac.onstatechange = tell;
  /* everything a phone needs, in the order it needs it, inside the tap that asked */
  const play = a => { try { const p = a.play(); if (p && p.then) p.then(() => { refused = ""; tell(); }, e => { refused = (e && e.name) || "refused"; tell(); }); } catch (e) { refused = e.name; } };
  let bare = false; function start() { if (!bare) { play(track); if (!turns) play(under); } if (ac.state !== "running") { const r = ac.resume(); if (r && r.then) r.then(tell, tell); } }
  const playing = () => !track.paused && !track.ended && !refused && !track.error;
  /* the file goes under a voice: turned down where a page may do that, and swapped for its quiet copy where it may not */
  function sink() { if (!turns) { track.muted = low < 1; under.muted = low >= 1; return; } clearInterval(fade); const to = low < 1 ? 0.24 : 1; fade = setInterval(() => { const d = to - track.volume; if (Math.abs(d) < 0.02) { track.volume = to; clearInterval(fade); } else track.volume = Math.max(0, Math.min(1, track.volume + d * 0.2)); }, 40); }
  const loop = { hello() { [220, 330, 440, 660].forEach((f, i) => bell(f, 0.3, now() + i * 0.09, 0, 3)); } };
  document.addEventListener("visibilitychange", () => { gone = document.hidden; if (!want) return; if (gone) { track.pause(); under.pause(); if (ac.suspend) ac.suspend(); } else start(); });
  return Object.assign(loop, {
    on(v, only) { want = v; bare = !!only; if (v) { start(); out.gain.setTargetAtTime(1.15 * low, now(), 0.03); loop.hello(); } else { out.gain.setTargetAtTime(0, now(), 0.12); track.pause(); under.pause(); } tell(); },
    /* makes room for someone speaking, and comes back slowly after */
    duck(v) { low = v ? 0.34 : 1; if (want) out.gain.setTargetAtTime(1.15 * low, now(), v ? 0.25 : 1.1); sink(); },
    /* the new language has notes too */
    learn(list) { list.forEach(([w, k, i]) => { NOTE[w] = 196 * Math.pow(2, Math.max(0, KIND.indexOf(k)) * 0.75) * STEPS[(i * 2) % 8]; }); },
    murmur(i) { bell(440 * STEPS[i % 8], 0.05, now(), Math.sin(i) * 0.4, 0.7); },
    nudge() { if (want && (ac.state !== "running" || (!bare && !playing()))) start(); },
    state() { return !want ? "off" : ac.state === "running" || playing() ? "on" : "held"; },
    why() { return { file: refused || (track.error ? "error " + track.error.code : track.paused ? "paused" : "playing"), at: track.currentTime, notes: ac.state, clock: ac.currentTime, quiet: turns }; },
    level() { ear.getFloatTimeDomainData(wave); let s = 0; for (const v of wave) s += v * v; return Math.sqrt(s / wave.length); },
    answer(e, soft) { if (ac.state !== "running" || now() - last < 0.05) return; last = now(); const pan = /-b$|right$/.test(e.life) ? 0.45 : /-a$|left$/.test(e.life) ? -0.45 : 0, v = soft || 1; e.heard.split(" ").forEach((w, i) => { const t = now() + i * 0.085; if (e.held.includes(w)) bell(NOTE[w], 0.24 * v, t, pan); else if (w === DATA.small) bell(110, 0.2 * v, t, pan, 1.4); else choke(NOTE[w], 0.12 * v, t); }); },
    line(words) { words.forEach((w, i) => bell(NOTE[w] || 220, 0.34, now() + i * 0.42, 0, 5)); },
    cover() { for (let i = 0; i < 12; i++) choke(130 + 60 * (i % 5), 0.12, now() + i * 0.07); },
    sign() { [165, 220, 330, 440, 550, 660].forEach((f, i) => bell(f, 0.2, now() + i * 0.12, 0, 7)); },
    beat(n) { bell(n ? 147 : 110, 0.3, now(), 0, 1.1); },
    ring(i) { bell(220 * STEPS[i % 8] * (i > 7 ? 2 : 1), 0.32, now(), Math.sin(i * 2) * 0.5, 3); },
    touch(h) { bell(220 * STEPS[Math.max(0, Math.min(7, Math.floor(h * 8)))] * 2, 0.16, now(), 0, 1.6); },
    living(list, share) { if (ac.state !== "running") return; const ids = new Set(["low", "high", ...list.map(l => l.id)]); for (const id of [...tones.keys()]) if (!ids.has(id)) release(id); const br = 1 + 0.25 * Math.sin(now() * 0.8); hold("low", 165, 0.05 * br, 260 + 900 * share); hold("high", 247.5, 0.03 * (2 - br), 260 + 1500 * share); list.forEach(l => hold(l.id, l.f, l.v)); }
  });
}
module.exports = { makeSound, chime };
