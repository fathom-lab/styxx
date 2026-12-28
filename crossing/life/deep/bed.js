"use strict";
/* bed.js: the music under everything, made once into an ordinary sound file, so a phone plays it like any song and
   nothing has to be worked out while it plays. There is a quiet copy for under a voice, because an iPhone won't let a
   page turn a file down.   node bed.js out.wav   then:  ffmpeg -i out.wav -ac 1 -b:a 64k bed.mp3
                            and:  ffmpeg -i out.wav -af volume=-13dB -ac 1 -b:a 40k low.mp3
   It is the record too: the ten lives in order, a bell for every word read right, over one chord that opens up. */
const fs = require("node:fs"), RATE = 44100, SECS = 76, N = RATE * SECS;
function render() {
  const D = require("./data")(), A = D.kept.filter(e => e.k === "answer"), L = new Float32Array(N), STEPS = [1, 9 / 8, 5 / 4, 45 / 32, 3 / 2, 5 / 3, 15 / 8, 2], KIND = ["where", "what", "does", "who"], count = {}, NOTE = {};
  D.words.forEach(([w, , k]) => { const n = count[k] = (count[k] || 0) + 1; NOTE[w] = 330 * Math.pow(2, Math.max(0, KIND.indexOf(k)) * 0.42) * STEPS[n - 1]; });
  const bell = (f, t0, v, long) => { const a = Math.floor(t0 * RATE), n = Math.min(N - a, Math.floor(long * RATE)); for (let i = 0; i < n; i++) { const t = i / RATE, e = Math.min(1, t / 0.008) * Math.exp(-t * 4.2 / long); L[a + i] += v * e * (Math.sin(2 * Math.PI * f * t + 0.8 * Math.exp(-t * 5) * Math.sin(2 * Math.PI * f * 2.756 * t)) + 0.25 * Math.sin(4 * Math.PI * f * t) * Math.exp(-t * 3)); } };
  // the chord: five soft tones that come in one after another and breathe
  [[330, 0], [247.5, 3], [495, 14], [412.5, 28], [660, 42]].forEach(([f, from], k) => { for (let i = 0; i < N; i++) { const t = i / RATE, up = Math.min(1, Math.max(0, (t - from) / 7)), br = 0.72 + 0.28 * Math.sin(2 * Math.PI * t / (8 + k * 1.7) + k); L[i] += 0.055 * up * br * (Math.sin(2 * Math.PI * f * t) + Math.sin(2 * Math.PI * f * 1.0028 * t) + 0.35 * Math.sin(2 * Math.PI * f * 2.001 * t)); } });
  A.forEach((e, i) => e.held.forEach((w, k) => bell(NOTE[w], 1.5 + i * (SECS - 9) / A.length + k * 0.16, 0.2, 3.6)));
  // a room: four echoes that feed back, softened each time round
  const wet = new Float32Array(N); [0.0671, 0.0797, 0.0973, 0.1129].forEach(d => { const n = Math.floor(d * RATE), b = new Float32Array(n); let p = 0, low = 0; for (let i = 0; i < N; i++) { const o = b[p]; low += (o - low) * 0.45; b[p] = L[i] * 0.5 + low * 0.86; p = (p + 1) % n; wet[i] += o * 0.3; } });
  let top = 0; for (let i = 0; i < N; i++) { const t = i / RATE; L[i] = (L[i] + wet[i]) * Math.min(1, t / 0.5) * Math.min(1, (SECS - t) / 5); top = Math.max(top, Math.abs(L[i])); }
  for (let i = 0; i < N; i++) L[i] = Math.tanh(L[i] / top * 1.7) * 0.8; return L;
}
if (require.main === module) { const L = render(), b = Buffer.alloc(44 + N * 2); b.write("RIFF", 0); b.writeUInt32LE(36 + N * 2, 4); b.write("WAVEfmt ", 8); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(RATE, 24); b.writeUInt32LE(RATE * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write("data", 36); b.writeUInt32LE(N * 2, 40); L.forEach((v, i) => b.writeInt16LE(Math.round(v * 32767), 44 + i * 2)); fs.writeFileSync(process.argv[2], b); }
module.exports = { render };
