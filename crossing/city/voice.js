/* voice.js: what they say, one voice at a time. Goes into app.js.
   The big words on the screen are somebody's own words and nothing else: who, how they came to say it, and the point of it
   in their own sentences. A line under it says what is going on in the city. All of the record is one tap away. */
let V = [], at = 0, C1 = null, shown = null; const corpus = () => C1 || (C1 = travel.gather(S, LOG)), relog = () => { LOG = home.lines(S); V = LOG.filter(x => x.say); C1 = null; }, homeOf = x => x.p || (x.by ? corpus().of(x.by) : null);
/* words that lead somewhere can be tapped. The text goes on the page as text, cut only between words */
function speak(box, t, o) {
  const L = o.links || [], M = new Set(o.marks || []); if (!L.length && !M.size) { box.replaceChildren(t); return; } const out = [], re = /[A-Za-z]+(?:['’][A-Za-z]+)?/g, used = new Set(); let a = 0, m;
  while ((m = re.exec(t))) { const w = travel.stem(m[0].replace(/’/g, "'")), k = L.find(l => l.w === w); if (!(k && !used.has(w)) && !M.has(w)) continue; out.push(t.slice(a, m.index)); a = m.index + m[0].length; if (M.has(w)) { out.push(el("mark", "", m[0])); continue; } used.add(w); const v = m[0], b = el("button", "word", v); b.onclick = () => { if (!living) follow(v); }; b.setAttribute("aria-label", v + ", go where else it was said"); out.push(b); } out.push(t.slice(a)); box.replaceChildren(...out.filter(x => x !== ""));
}
const when = d => (d ? (d === S.day ? "the last day" : "day " + d) : "before anyone stayed");
/* one voice in the middle of the screen. `o.t` is what to show when it isn't the whole of it */
function voice(x, o) {
  o = o || {}; const g = o.t ? { t: o.t, cut: o.t.length < x.say.trim().length } : log.gist(x.say), you = !x.by, k = x.f + "|" + g.t + "|" + (o.marks || ""); stage.style.setProperty("--c", x.by ? css(hue(x.by)) : "var(--cool)"); $("whole").hidden = !g.cut; $("whole").onclick = () => wholeOf(x); shown = x; if (k === told) return; told = k;
  $("who").hidden = true; $("by").hidden = false; $("by").replaceChildren(el("i"), el("b", "", you ? x.how || "You" : x.who), (you ? "" : x.how ? " " + x.how : "") + (o.day ? ", " + when(x.day) : "")); $("what").className = "say"; speak($("what"), g.t, { marks: o.marks, links: you ? [] : travel.links(corpus(), S, g.t, x.by, 3) }); $("what").scrollTop = 0;
}
/* everything they said that time, on a page of its own */
function wholeOf(x) { if (living) return; rest(); const a = x.ask && (S.asks || []).find(q => q.id === x.ask); $("outhead").textContent = a ? "What they say" : x.who; $("outbody").replaceChildren(...(a ? [asked(a)] : [p(cap((x.how ? x.how + ", " : "") + when(x.day)) + ".", "made"), box("reply top", x.by ? hue(x.by) : null, p(x.say))])); openPage("out"); }
/* back and on through everything that was ever said */
function turnVoice(d) { if (!V.length || living) return; playing = false; now = end(); at = Math.max(0, Math.min(V.length, at + d)); rest(); voiceNow(); }
/* the one it's at. Past the last of them is the one who is waiting to hear from you */
function voiceNow() { if (mode !== "log") return; const x = V[at]; if (x) { voice(x, { day: !playing }); look(homeOf(x)); } else if (asking) { voice({ f: "door" + asking.id, by: 100 + asking.by, who: S.residents[asking.by].name, how: "asks you", day: asking.day, say: asking.q }); look(homeOf({ by: 100 + asking.by })); } else { voice({ f: "none", by: 0, ...(window.LIVE_CITY ? { how: nowHere(), say: "What they say and do shows up here as it happens. Bring an agent of your own, or follow a thought through the city." } : { how: "Nobody is waiting for you", say: "Ask them something you're torn about, or follow a thought through the city." }) }); } foot(); }
/* what shows at the foot of the screen, for each way of looking */
function foot() {
  stage.classList.toggle("reads", mode === "read"); const L = mode === "log", R = mode === "ride", Q = mode === "self", far = mode === "all" || mode === "replay", quiet = L && !playing, pick = !$("go").hidden; $("say").hidden = pick; $("turnover").hidden = !(L || Q) || pick; $("count").textContent = Q ? (self.x ? self.mine.indexOf(self.x) + 1 + " of " + self.mine.length + " things said" : "") : L ? (V[at] ? at + 1 + " of " + V.length + " things said" : "") : ""; $("back").disabled = Q ? self.mine.indexOf(self.x) < 1 : at < 1; $("on").disabled = Q ? self.mine.indexOf(self.x) >= self.mine.length - 1 : !V[at]; $("steps").hidden = !!living || pick || mode === "replay" || R && trip.phase !== "stop"; $("in").disabled = zoom.want >= 3; $("out1").disabled = zoom.want <= 0;
  $("prompt").hidden = !quiet || pick || !!V[at] || !asking; $("tick").hidden = R || far || Q || pick; $("time").hidden = !far || pick; $("deck").hidden = R || pick; $("rides").hidden = !R || pick; $("near").hidden = !Q || pick; $("back2").hidden = !Q; $("all").hidden = !far; $("trav").hidden = !!living; if (!L && !R && !Q) $("whole").hidden = true; if (mode === "read") { for (const k of ["turnover", "steps", "prompt", "tick", "time", "deck", "near", "whole"]) $(k).hidden = true; $("rides").hidden = pick; } if (mode === "all" && word1 && !word1.off) { $("deck").hidden = $("time").hidden = true; $("rides").hidden = pick; }
}
