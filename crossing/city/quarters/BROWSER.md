# The city page in a real browser (measured 2026-12-27, between about 22:48Z and 22:58Z UTC)

The cloud session's newer page was measured again on 2026-12-28: the section before "Not tested".

Page: `crossing/city/darkcity.html` at commit 51869572, served from 127.0.0.1 by python http.server.
Machine: Windows 11 laptop, Intel Arc integrated graphics (xe-lpg) plus an RTX 4070 laptop GPU, 240 Hz panel
(a blank page gets 238.8 animation frames a second), display scale 1.5.
How frames were counted: requestAnimationFrame callbacks over 8 to 10 seconds, with the pane in view.

## Chromium 156 (the Claude desktop app's browser pane), GPU = Intel Arc
The page asks WebGPU for the high-performance adapter. Chrome on Windows ignores that (its console says so:
crbug.com/369219127), so the page runs on the integrated chip, not on the RTX 4070.

| engine | viewport (CSS px) | canvas (device px) | points tier | state | frames/s | median ms | p95 ms | worst ms |
|---|---|---|---|---|---|---|---|---|
| WebGPU (default) | 278 x 832 | 417 x 1248 | 600k | playing back | 79.9 | 12.5 | 16.8 | 50.2 |
| WebGPU | 375 x 812 phone emulation | 563 x 1218 | 280k | playing back | 130.2 | 8.3 | 9.2 | 41.6 |
| WebGPU | 375 x 812 phone emulation | 563 x 1218 | 280k | whole city | 136.7 | 8.3 | 8.5 | 20.9 |
| WebGPU | 1280 x 800 | 1920 x 1200 | 600k | playing back | 68.0 | 12.6 | 20.8 | 29.2 |
| WebGPU | 1280 x 800 | 1920 x 1200 | 600k | whole city | 64.2 | 16.6 | 20.9 | 29.2 |
| WebGPU | 1280 x 800 | 1920 x 1200 | 600k | dragging the view | 65.2 | 16.6 | 20.8 | 29.2 |
| WebGL2 (`?gl`) | 1280 x 800 | 1920 x 1200 | 600k | playing back | 153.5 | 8.2 | 8.4 | 16.7 |
| WebGL2 (`?gl`) | 1280 x 800 | 1920 x 1200 | 600k | whole city | 151.5 | 8.3 | 8.4 | 16.7 |
| WebGL2 (`?gl`) | 375 x 812 phone emulation | 563 x 1218 | 280k | playing back | 220.2 | 4.2 | 8.3 | 12.5 |
| WebGL2 (`?gl`) | 375 x 812 phone emulation | 563 x 1218 | 280k | after a tap on Whole city | 191.4 | 4.2 | 8.4 | 37.7 |

So on this machine the fallback engine is more than twice as fast as the default one.

## At phone size (375 x 812, touch emulation, Chromium)
- Nothing overflows sideways; no heading, word or control is outside the screen.
- No place name is cut off, none overlap, none cover the words or the controls.
- Every button is at least 44 px; the Builders sheet opens, scrolls (7,289 px), lists the 9 lives and the full
  starting words (33,599 letters); Close works.
- Dragging turns the view and the wheel zooms (synthetic pointer events; a finger pinch was not tried).
- Fonts come from fonts.googleapis.com: one outside request. Without it the page falls back to system fonts.
- Console: only the adapter warning above. No errors.
- Turned sideways (812 x 375): nothing is cut, but the words and controls take 187 of 375 px and the city is left
  about 136 px of height between the title and the words.

## WebKit 26.4 (Safari's engine, Playwright build for Windows, iPhone 14 emulation 390 x 664, scale 3)
- No WebGPU in this build, so the page takes the WebGL2 path. It draws: 21 to 22 percent of the canvas pixels are
  lit when read back, no GL error, no console error, no layout cut, Builders opens.
- 18.5 frames a second playing back and 20.0 in the whole-city view; every frame took over 33 ms. The page lowered
  its own drawing size while watched (433 x 737, then 372 x 634) and still stayed near 20.
- This is WebKit on Windows, not Safari on an iPhone: its graphics path is not Apple's, so the number says the page
  is heavy for this build, not what a phone will do.
- A Playwright screenshot of the page in WebKit shows a black canvas; reading the canvas pixels shows that is the
  screenshot, not the page.

## The newer page, measured again (2026-12-28, between about 05:05Z and 05:16Z UTC)

Page: `crossing/city/darkcity.html` at commit e1660c6e of `claude/project-thread-a1dwm9`, which is 24 commits after
the one this branch stands on. It was exported to a scratch folder and served from 127.0.0.1. Same machine, same
browser pane, same way of counting, 8 seconds each, the page as it opens (it shows one agent's words, 212 of 216).

| viewport (CSS px) | canvas (device px) | frames/s | median ms | p95 ms | worst ms | WebGL2 draw calls a second |
|---|---|---|---|---|---|---|
| 278 x 832 (the pane as it stood) | 417 x 1248 | 239.3 | 4.2 | 4.3 | 8.4 | 5,748 |
| 1280 x 800 | 1920 x 1200 | 224.4 | 4.2 | 8.3 | 12.6 | 5,840 |
| 375 x 812 phone emulation | 563 x 1218 | 238.3 | 4.2 | 4.3 | 12.6 | 6,198 |

- The page now draws with WebGL2 from the start. In the two runs where it was counted (the first two rows), no
  WebGPU work was submitted in 8 seconds. About 24 to 26 WebGL2 draw calls ran for each frame.
- The first 8 seconds after the first load gave 228.9 frames a second at 278 x 832. The row above is the next run.
- On its default engine the older page got 80 frames a second at 278 x 832, 68 at 1280 x 800 and 130 at phone
  size, each while playing back (the tables above).
- The first and third rows are at the panel's own rate, which is 240 a second. The second row, 224.4, is a little
  under it. So they show that the page keeps up, or nearly keeps up, with this panel on this machine. They do not show how much room is left, and they say nothing about a phone's chip.

At phone size (375 x 812, an Android user agent, 5 touch points):
- Nothing overflows sideways, and no element reaches outside the screen.
- 15 controls are in view. Six are under 44 px one way: the name "Bodkin" (60 x 28), the first of the three links at the top (41 x 44), the three
  words inside the text that can be tapped ("pairam", "ludoush", "swapped": 28 high), and "Read it all" (71 x 40).
- One line is cut with three dots: the line under the words ("Bodkin reads a message in the new la..."). "Full log"
  stands beside it.
- The smallest text is 15 px.
- A screenshot shows the city drawn with buildings and lit windows, the words and the controls. Nothing overlaps.
- The console showed nothing from this page on its first load: no error and no warning.

Not done this time: Safari's engine, the `?gl` switch, dragging and zooming, turning the phone sideways, and the
sheets behind the three links at the top, "Travel", "Ask them" and "Full log". None was opened.

## Not tested
- Any real phone (its GPU, heat, Safari itself, finger gestures).
- The button that wakes the next agent: it stays hidden unless the page's host lets it ask Claude.
- Firefox; the reduced-motion setting; a slow network; the other two pages (`page/crossing.html`, `life/page/*`).
- Playwright's Chromium would not start on this box ("spawn UNKNOWN"), so the Pixel 7 emulation was not run.
