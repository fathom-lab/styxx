/* ears.js: the buttons and tests for sound and voice. build.js leaves this file, the sound files, sound.js and voice.js
   out of the page unless it is asked for them:   node build.js --sound */
const HELD = "Your phone is holding the sound back. Tap the speaker once more.", PLAYS = "Sound is playing. If you hear nothing, turn the volume up, take the phone off silent, and try the sound test on the first screen.";
let noteAt = 0; function note(t) { const n = $("note"); n.textContent = t; n.hidden = !t; clearTimeout(noteAt); if (t && t !== HELD) noteAt = setTimeout(() => { n.hidden = true; }, 7000); }
function heard() { const st = sound ? sound.state() : "off", b = $("sound"); loud = st !== "off"; b.dataset.state = st; b.setAttribute("aria-pressed", String(st === "on")); b.setAttribute("aria-label", st === "on" ? "Sound is on. Turn it off" : st === "held" ? HELD : "Turn the sound on"); if (st === "held") note(HELD); else if (st === "on" && $("note").textContent !== PLAYS) note(PLAYS); else if (st === "off") note(""); }
const tune = () => { if (!sound) { sound = makeSound(DATA, heard, BED); if (sound) sound.learn(Object.entries(born.tongue().words).map(([w, x]) => [w, x.slot, born.SLOTS[x.slot].indexOf(x.means)])); } return sound; };
$("sound").onclick = () => { if (!tune()) { note("This browser can't make sound."); return; } if (sound.state() === "held") sound.on(true); else { $("note").textContent = ""; sound.on(sound.state() === "off"); } setTimeout(heard, 400); };
addEventListener("pointerdown", () => { if (sound) sound.nudge(); }, true);
/* the voice. It is the host's own, so the button shows only once the host says it has one; on phones the host may draw
   the button itself, over the place kept for it. */
const NOVOICE = { rate_limited: "The voice has said all it can for now. Try it again a little later.", upstream_error: "The voice dropped out. Tap it to try again.", busy: "Something else is using the sound. Tap the voice again in a moment.", no_gesture: "Tap the voice once more." };
function telling(on) { if (!voice) return; if (!on) { voice.turnOff(); return; } if (view === "it") receive(false); calm = false; playing = true; button(); if (!scene.end && !scene.alive) clock = 0; voice.turnOn(scene.tell); }
let host = null, hostSaid = "still asking"; function give(t) {
  const box = $("voicebox"), b = $("voice"); if (voice && voice.on) return;
  const mine = makeVoice(t, {
    line(l) { caption = l.by ? "“" + l.text + "”" : l.text; }, speaking() {},
    changed(why) { if (voice !== mine) return; b.dataset.state = voice.on ? "on" : "off"; b.setAttribute("aria-pressed", String(voice.on)); b.setAttribute("aria-label", voice.on ? "Turn the voice off" : "Turn the voice on"); $("say").setAttribute("aria-live", voice.on ? "off" : "polite"); if (sound) sound.duck(voice.on); if (why === "not_granted" || why === "unavailable") box.hidden = true; else if (NOVOICE[why]) note(NOVOICE[why]); }
  }); voice = mine; b.onclick = () => telling(!voice.on); box.hidden = false;
}
const own = phoneVoice(window); setTimeout(() => { if (!host && own) give(own); }, window.claude && claude.use ? 2500 : 0);
if (window.claude && claude.use) claude.use("tts").then(async t => {
  hostSaid = t ? "offered" : "not offered here"; if (!t) return; host = t; give(t); if (!t.soundButton) return; const box = $("voicebox");
  const drawn = await t.soundButton(box, { tone: "dark" }).catch(() => false); if (!drawn) return; hostSaid = "offered, with the app's own button"; $("voice").hidden = true; box.classList.add("drawn"); if (t.onSound) t.onSound(e => { if (e.on !== voice.on) telling(e.on); });
}).catch(e => { hostSaid = "refused: " + ((e && e.code) || "unknown"); });
/* the sound test: five ways to make a sound, one tap each, and what this phone did with it */
const TESTS = [["A plain sound", () => { const a = new Audio(chime()); let r = "no answer"; try { const p = a.play(); if (p) p.then(() => { r = ""; }, e => { r = "refused, " + e.name; }); } catch (e) { r = "refused, " + e.name; } return () => r || (a.currentTime > 0.2 ? "played" : "accepted, but it never moved"); }],
  ["The music", () => { if (!tune()) return () => "no sound engine"; const a0 = sound.why().at; sound.on(true); return () => { const w = sound.why(); return w.file !== "playing" ? w.file : w.at !== a0 ? "playing" : "accepted, but it isn't moving"; }; }],
  ["The bells", () => { if (!tune()) return () => "no sound engine"; const c0 = sound.why().clock; sound.on(true, true); return () => { const w = sound.why(); return w.notes + (w.clock > c0 + 0.3 ? ", clock moving" : ", clock stopped") + ", level " + sound.level().toFixed(2); }; }],
  ["The phone's voice", () => { if (!own) return () => "this phone offers none"; let r = "asked, but it never spoke"; own.onState(e => { if (e.state === "speaking") r = "speaking" + (own.name() ? " as " + own.name() : ""); }); own.speak([{ text: "Hello. This is your phone’s own voice.", voice: "buttery", rate: 0.9 }]).catch(e => { if (e.code !== "stopped") r = "refused, " + e.code; }); return () => r; }],
  ["Claude's voice", () => { if (!host) return () => hostSaid; let r = "asked, but it never spoke"; host.onState(e => { if (e.state === "speaking") r = "speaking"; }); host.speak([{ text: "Hello. This is Claude’s voice.", voice: "buttery" }], { language: "en" }).catch(e => { r = "refused, " + (e.reason || e.code); }); return () => r; }]];
TESTS.forEach(([name, go], i) => { const row = el("div", "try"), b = el("button", "", i + 1 + ". " + name), out = el("span", "", "not tried yet"); row.append(b, out); $("tries").append(row); b.onclick = () => { if (voice && voice.on) telling(false); if (sound) sound.on(false); own && own.stop(); out.textContent = "trying"; let look; try { look = go(); } catch (e) { out.textContent = "failed, " + e.name; return; } setTimeout(() => { out.textContent = look(); about(); }, 1300); }; });
function about() { const v = (/OS (\d+[_.]\d+)/.exec(navigator.userAgent) || [])[1]; $("about").textContent = "Test 1. " + (v ? "iOS " + v.replace("_", ".") : "Not an iPhone") + ", " + (navigator.standalone === undefined && !/Safari\//.test(navigator.userAgent) ? "inside an app" : "in a browser") + ", sound session " + (navigator.audioSession ? navigator.audioSession.type : "unknown") + ", Claude's voice " + hostSaid + "."; }
const testing = v => { $("test").hidden = !v; about(); }; $("testit").onclick = () => testing(true); $("testend").onclick = () => { if (sound) sound.on(false); testing(false); };
function meter() { const v = Math.min(1, sound.level() * 5); [...$("sound").querySelectorAll(".m")].forEach((m, i) => { m.style.transform = "scaleY(" + Math.max(0.12, Math.min(1, v * [0.8, 1.25, 1][i] * (0.75 + 0.25 * Math.sin(life * [9, 13, 11][i])))).toFixed(2) + ")"; }); }
