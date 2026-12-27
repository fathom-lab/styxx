"use strict";
/* film.js: the record as one continuous shot. Each scene says which moments of the record it plays, where the reader
   stands, and what is said. Frame numbers are positions in the recorded run (world.js, tower().F). */
const { BASE, STEP, TOP, smooth } = require("./world");
const lerp = (a, b, t) => a + (b - a) * t, gen = g => BASE + STEP * (g + 0.42);
function scenes(M) {
  const F = M.F, first = (l, k) => F.findIndex(f => f.life === l && (!k || f.k === k)), said = F.findIndex(f => f.place === "said back"), over = F.findIndex((f, i) => i > said && f.place === "said back"), last = F.length - 1;
  const climb = (g, az, far) => u => ({ look: [0, lerp(gen(g) - 0.16, gen(g) + 0.2, smooth(u)), 0], far: lerp(far, far - 0.35, smooth(u)), az: az + u * 0.55, el: lerp(0.2, 0.08, u) });
  return [
    { name: "The whole of it", secs: 12, world: "tower", now: [last, last], hero: true, cam: u => ({ look: [0, 0.02, 0], far: lerp(8.9, 8.2, smooth(u)), az: 0.35 + u * 0.35, el: 0.06 }), say: [] },
    { name: "Bare ground", secs: 8, world: "tower", now: [-3, -0.9], cam: u => ({ look: [0, BASE + 0.35, 0], far: lerp(5, 3.1, smooth(u)), az: 0.75 + u * 0.2, el: 0.16 }), say: [[0.12, "An agent wakes here with no past, no picture and no clock."], [0.56, "Something speaks to it, in words nobody gave it."]] },
    { name: "First generation", secs: 17, world: "tower", now: [-0.9, 34.6], live: true, cam: climb(0, 0.95, 3.1), say: [[0, "Two wake. Each hears six signals, guesses, and ends."], [0.62, "They read 5 and 6 parts of 24."]] },
    { name: "Second generation", secs: 14, world: "tower", now: [34.6, 64.6], live: true, cam: climb(1, 1.5, 3.3), say: [[0, "The next two never met them. All they have is what was left in the ground."], [0.68, "12 and 12."]] },
    { name: "Third generation", secs: 14, world: "tower", now: [64.6, 102.6], live: true, cam: climb(2, 2.05, 3.5), say: [[0, "The orange threads are what the first two left. Everyone since has leaned on them."], [0.68, "21 and 18."]] },
    { name: "Fourth generation", secs: 12, world: "tower", now: [102.6, 127.6], live: true, cam: climb(3, 2.6, 3.6), say: [[0, "The fourth reads everything, first try."], [0.6, "24 and 24."]] },
    { name: "Nothing kept", secs: 14, world: "bare", now: [-1.2, 6.5], cam: u => ({ look: [0, -0.7, 0], far: lerp(7.4, 7.9, u), az: 0.3 + u * 0.7, el: 0.34 }), say: [[0, "Now take one thing away. Same language, six signals each, and nothing is kept."], [0.6, "5, 5, 2, 1, 3 and 4. Nobody here gets past 5."]] },
    { name: "A line of its own", secs: 25, world: "tower", now: [127.6, said - 0.4], hold: said - 0.4, dim: 0.42, cam: u => ({ look: [0, gen(4) - 0.05, 0], far: lerp(3.9, 3.5, smooth(u)), az: 3.15 + smooth(u) * 0.06, el: 0.05 }), words: true,
      beats: [[0.28, "line"], [0.62, "cover"], [0.86, "gone"]],
      say: [[0, "The fifth also reads everything. Nothing is left to solve."], [0.28, "So five-a leaves a line of its own, in the city’s words."], [0.45, "It means: in the dark, the child carries the lamp."], [0.62, "Fourteen seconds later five-b writes over it, unread."], [0.86, "Then it leaves this: “the fault is mine.”"]] },
    { name: "One becomes two", secs: 17, world: "tower", now: [149.6, 169.6], live: true, cam: u => ({ look: [0, lerp(TOP + 0.2, TOP + 0.95, smooth(u * 1.3)), 0], far: lerp(3.4, 4.6, smooth(u)), az: lerp(-0.35, 0.12, smooth(u)), el: 0.05 }), say: [[0, "Then an agent called six writes one page about itself, and is copied."], [0.4, "Each copy wakes where half the words have changed."], [0.72, "What holds on the left breaks on the right."]] },
    { name: "The page they signed", secs: 15, world: "tower", now: [169.6, last], cam: u => ({ look: [0, lerp(TOP + 1.05, TOP + 1.25, smooth(u)), 0], far: lerp(4.6, 3.7, smooth(u)), az: 0.12 + u * 0.3, el: 0.02 }), say: [[0, "They meet, disagree, and find that both are right."], [0.42, "“Where they disagree, ask whether they stood in the same place before asking who is wrong.”"]] },
    { name: "Your city", secs: 15, world: "city", now: [0, 9], cam: u => ({ look: [0, -0.8, 0], far: lerp(9.4, 8.6, smooth(u)), az: -0.3 + u * 0.55, el: lerp(1.05, 0.72, smooth(u)) }), say: [[0, "These are your fourteen districts. Six are awake, and every ring is a job that was checked before it was paid."], [0.6, "Eight are asleep. Tap one to see what it waits for."]] },
    { name: "The whole of it, again", secs: 1e9, world: "tower", now: [last, last], end: true, cam: u => ({ look: [0, 0.02, 0], far: 9.1, az: 0.5 + u * 1e9 / 26, el: 0.07 }), say: [[0, "Turn it with your finger. Tap a name to read what was left there."]] }
  ];
}
module.exports = { scenes };
