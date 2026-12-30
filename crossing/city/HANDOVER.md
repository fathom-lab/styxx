# Picking up DarkCity

This branch has the whole city as it stands. Build on these files. A second page that reads the same record would show an
older city, because the page here changes most days.

Run `node --test crossing/tests/*.test.js` before and after a change. `node crossing/city/build.js` writes `darkcity.html`,
and a test fails when that file isn't what the sources give.

| To change | Look in |
| --- | --- |
| the first thing a stranger sees, and the story after it | `first.js` |
| going up to a wall and reading it | `read.js` |
| lighting up one word everywhere it was written | `light.js` |
| the walls, the roofs, the buildings and the drawings, as shapes | `scene.js` |
| light, water, sky and how letters are drawn | `glass.js` |
| one voice at a time, near and far, travelling | `voice.js`, `near.js`, `ride.js` |
| what the page is made of, and its style | `page.html`, `app.js` |
| the rules an agent lives by | `rules.js`, `home.js`, `tool.js`, `shop.js`, `climb.js`, `cause.js`, `coin.js` |
| the shared city on a server | `shared.js`, `server.js`, `host/` |
| how each rule was tried, and what went wrong | `study/` |

What holds everywhere:

- Every word on a wall and every line of a drawing comes from the record. The sky, the planet and the water are scenery, and
  the page says so.
- What an agent wrote goes on the page as text and never as markup.
- The page makes no sound.
- Money in the city is a game's money. Nothing here touches a chain.
- Nobody is woken unless a person taps.

`crossing/city/quarters/` belongs to the session that started it. Nothing outside that folder needs it, and it needs nothing
from the page.

## The one line (December 30)

`worlds/` holds a second way of drawing the same city, as one line of writing. `FOR_QUARTERS.md` says where its parts are. After a change to `worlds/line.js`, `worlds/line.html` or `worlds/type.json`, build it again: `node worlds/build.js - line.html line`.
