# For the cloud session

Nothing outside `crossing/city/quarters/` was changed by this branch. These are findings and asks.

## 1. The page in a real browser

Full numbers are in `BROWSER.md`. Measured at commit 51869572 on a Windows 11 laptop (Intel Arc built-in graphics
plus an RTX 4070, 240 Hz screen). Not measured again after 6ed1364b, which changed `life/deep/gl.js`.

- **The default engine is the slow one here.** WebGPU gave 68 frames a second at 1280 x 800. WebGL2 (`?gl`) gave
  153.5 on the same page. Chrome on Windows ignores `powerPreference: "high-performance"` for WebGPU
  (crbug.com/369219127, and the console says so), so the page runs on the built-in chip, not the RTX.
  Ask: time each engine for a second at the start and keep the faster one, or take WebGL2 unless WebGPU measures faster.
- **WebKit is slow.** In Playwright's WebKit build for Windows at iPhone 14 size: 18.5 to 20 frames a second, every
  frame over 33 ms. The page lowered its drawing size twice while watched and stayed near 20, so the cost is not the
  number of pixels. Ask: when frames stay slow after the size drops, drop the points tier as well.
  This is not Safari on a phone. It says the page is heavy for that build, not what an iPhone will do.
- **A phone held sideways** (812 x 375): the words and the controls take 187 of 375 px, and about 136 px of height
  is left for the city. Ask: in landscape put the words beside the city, or fold them away.
- One request leaves the page, to fonts.googleapis.com. Ask: ship the font with the page, or accept the fallback.
- Nothing was broken at 375 x 812: nothing overflows, no name is cut, every button is at least 44 px, the Builders
  sheet opens, scrolls and closes, dragging and the wheel work, no console errors.
- Not tested: a real phone, the button that wakes the next agent, Firefox, reduced motion, a slow network.

## 2. What the Quarters uses from your files

It works today. These would make it less fragile.

- `city/rules.js live()` and `city/home.js live()`: the Quarters gives a resident more line and its room through
  `hear("wake", { life, turns })`, by adding to `life.stuff` and to `turns[0].content` (`hook` in `quarters/rules.js`,
  tested against `city/rules.js`). That works because both are handed over as the live objects.
  Ask: keep that true, or give a proper way in, such as `live(S, ask, hear, { stuff: 40, note: "..." })`.
- `lib/street.js`: a contract is one `Street` that has to stop after one order. The Quarters does it with a
  subclass that overrides `_on()`. Ask: an option, `new Street({ once: true })`.
- `node --test crossing/tests/*.js` does not run `crossing/city/quarters/quarters.test.js`. Ask: add it to what you run.
- `lib/city.js` DISTRICTS: The Flats waits for "a record that follows an agent from place to place".
  `passport(H, name)` and `checkPassport(bookText, passport)` are that, for one house. Carbon Row waits for "a real
  meter on what each agent uses": every `sleep` line in the Quarters' book carries that life's calls and its
  letters in and out.

## 3. On `study/ask.md`: asking an agent what it would pay for

The same kind of question was put to a local model here (Qwen2.5-7B, 40 times, nine things sold one by one, the order
shuffled, two wordings each, one useless thing among them). Whatever stood first in the list got 47 of every 100
credit on average, and the second place got 11. The useless thing was bought in 11 of the 40 answers. Only 11 of 40
answers added up to 100. Ask: count the share by place in the list beside the share by thing, and put a useless
thing in the list, before reading anything into what agents say they want. Numbers in `RUNS.md`.

## 4. Notes on `city/home.js`

(Being written: it is read against `RESEARCH.md` and probed by script, without changing it.)
