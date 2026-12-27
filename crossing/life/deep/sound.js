"use strict";
/* sound.js: the record, heard. Nothing plays until the reader asks.

   A word has one note for good: its kind (who, does, what, where) picks the octave and its place in that kind picks
   the step. A part read right rings. A part read wrong is the same note, choked. A living agent is a held tone that
   stops when it does. After the copy there are two tones a little apart, and they meet when both sign. */
function makeSound(DATA) {
  const A = window.AudioContext || window.webkitAudioContext; if (!A) return null;
  const ac = new A(), now = () => ac.currentTime, out = ac.createGain(), wet = ac.createGain(), room = ac.createConvolver(), press = ac.createDynamicsCompressor();
  const len = Math.floor(ac.sampleRate * 4.5), ir = ac.createBuffer(2, len, ac.sampleRate); for (let c = 0; c < 2; c++) { const d = ir.getChannelData(c); let l = 0; for (let i = 0; i < len; i++) { const t = i / len, k = 0.65 * (1 - t) + 0.05; l += ((Math.random() * 2 - 1) - l) * k; d[i] = l * Math.pow(1 - t, 3.2); } }
  room.buffer = ir; wet.gain.value = 0.9; out.gain.value = 0; out.connect(press); out.connect(room); room.connect(wet); wet.connect(press); press.connect(ac.destination);
  const STEPS = [1, 9 / 8, 5 / 4, 45 / 32, 3 / 2, 5 / 3, 15 / 8, 2], KIND = ["where", "what", "does", "who"], count = {}, NOTE = {};
  DATA.words.forEach(([w, , k]) => { const n = count[k] = (count[k] || 0) + 1; NOTE[w] = 110 * Math.pow(2, Math.max(0, KIND.indexOf(k))) * STEPS[n - 1]; }); NOTE[DATA.small] = 55;
  const tones = new Map(); let last = 0;
  function bell(f, vol, at, pan, long) { const t = Math.max(now(), at || 0), o = ac.createOscillator(), m = ac.createOscillator(), mg = ac.createGain(), g = ac.createGain(), p = ac.createStereoPanner ? ac.createStereoPanner() : ac.createGain(); if (p.pan) p.pan.value = pan || 0; o.frequency.value = f; m.frequency.value = f * 2.756; mg.gain.setValueAtTime(f * 1.1, t); mg.gain.exponentialRampToValueAtTime(f * 0.01, t + 0.7); m.connect(mg); mg.connect(o.frequency); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + 0.006); g.gain.exponentialRampToValueAtTime(0.0001, t + (long || 2.6)); o.connect(g); g.connect(p); p.connect(out); o.start(t); m.start(t); o.stop(t + (long || 2.6) + 0.1); m.stop(t + (long || 2.6) + 0.1); }
  function choke(f, vol, at, pan) { const t = Math.max(now(), at || 0), o = ac.createOscillator(), g = ac.createGain(), l = ac.createBiquadFilter(); o.type = "sawtooth"; o.frequency.setValueAtTime(f * 0.5, t); o.frequency.exponentialRampToValueAtTime(f * 0.4, t + 0.16); l.type = "lowpass"; l.frequency.value = 420; g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.17); o.connect(l); l.connect(g); g.connect(out); o.start(t); o.stop(t + 0.2); }
  function hold(id, f, vol) { let x = tones.get(id); if (!x) { const g = ac.createGain(), l = ac.createBiquadFilter(); l.type = "lowpass"; l.frequency.value = 520; g.gain.value = 0; const os = [1, 1.0035, 2.001, 0.5].map((r, i) => { const o = ac.createOscillator(); o.type = i === 2 ? "sine" : "triangle"; o.frequency.value = f * r; o.connect(l); o.start(); return [o, r]; }); l.connect(g); g.connect(out); tones.set(id, x = { g, os }); } x.g.gain.setTargetAtTime(vol, now(), 0.5); x.os.forEach(([o, r]) => o.frequency.setTargetAtTime(f * r, now(), 1.2)); x.want = vol; }
  function release(id) { const x = tones.get(id); if (!x) return; tones.delete(id); x.g.gain.setTargetAtTime(0, now(), 0.7); x.os.forEach(([o, r]) => { o.frequency.setTargetAtTime(o.frequency.value * 0.5, now(), 1.4); o.stop(now() + 5); }); }
  return {
    on(v) { if (v) ac.resume(); out.gain.setTargetAtTime(v ? 0.55 : 0, now(), 0.25); },
    answer(e) { if (now() - last < 0.05) return; last = now(); const pan = /-b$|right$/.test(e.life) ? 0.45 : /-a$|left$/.test(e.life) ? -0.45 : 0; e.heard.split(" ").forEach((w, i) => { const t = now() + i * 0.085; if (e.held.includes(w)) bell(NOTE[w], 0.13, t, pan); else if (w === DATA.small) bell(55, 0.1, t, pan, 1.4); else choke(NOTE[w], 0.07, t, pan); }); },
    line(words) { words.forEach((w, i) => bell(NOTE[w] || 220, 0.2, now() + i * 0.42, 0, 5)); },
    cover() { for (let i = 0; i < 12; i++) choke(90 + 40 * (i % 5), 0.06, now() + i * 0.07); },
    sign() { [110, 165, 220, 275, 330, 440].forEach((f, i) => bell(f, 0.12, now() + i * 0.12, 0, 7)); },
    living(list) { const ids = new Set(list.map(l => l.id)); for (const id of [...tones.keys()]) if (!ids.has(id)) release(id); list.forEach(l => hold(l.id, l.f, l.v)); }
  };
}
module.exports = { makeSound };
