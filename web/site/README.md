# web/site — the styxx front page

A static site: `index.html`, `style.css`, `app.js`, `404.html`, `favicon.svg` and `receipts.json`,
with `assemble.sh` to build what a host serves.
No framework and no bundler. The page loads its own files and nothing from another site.

## Look at it locally

```bash
cp web/gate/diffgate.js web/site/diffgate.js     # the one build step
python -m http.server -d web/site 8000           # then open http://localhost:8000
```

`web/site/diffgate.js` is in `.gitignore`: the repository keeps one copy of the JavaScript port
of the diff gate, in `web/gate/`, and the build copies it next to the page. Without the copy the
page still reads; only the playground's button answers that the gate did not load.

## Deploy

Nothing deploys by itself. `.github/workflows/site.yml` is started by hand, and it stops before
it builds anything unless the repository's Pages source is "GitHub Actions". A run of the workflow
publishes the `exhibit` branch file for file at the paths it has, with its `index.html` kept
beside them as `exhibit.html`, and puts this page at the root. The page links that file at its
GitHub Pages address, so the page the site used to open on stays one click away. `assemble.sh`
does the building and stops if the exhibit branch already holds a file of the front page's name.
With "GitHub Actions" as the source, a push to `exhibit` or a change to this page is published by
the next run of the workflow on `main`, not by the push.

Any other static host works too: run `bash web/site/assemble.sh "" OUT /` and serve `OUT`.

The page carries its own content security policy in a `<meta>` tag: it may load and reach its
own origin only.

## The design

The page is laid out as a crossing: the near bank at the top, a river under the logo, and the far
bank at the foot. The block-letter words that open each section are set in the logo's typeface
(FIGlet's "ANSI Shadow") and pasted into `index.html` as text, so nothing draws them at load.

The river under the logo is drawn in text by `crossingFrame` in `app.js`, a function of time that
touches no page. It carries the claims of the built example across and gives each the mark the
port of the gate returns for it. Without the script, or with reduced motion asked for, the page
shows one still frame. To print a frame in a terminal:

```bash
node -e "const {crossingFrame} = require('./web/site/app.js'); const c = [{kind: 'tests_added', verdict: 'CONTRADICTED'}]; for (const row of crossingFrame(6, 80, c)) console.log(row.map((s) => s[0]).join(''))"
```

## The playground

The two text boxes are handed to `gateDiffText` of the port, and what it returns is printed in the
shape the command line prints it. The port is held to `styxx/diffgate.py` by the differential test
in `web/gate/differential/`. The Python is the instrument. The page sends the text nowhere.
The built example is the README's. The other three examples were written for this page.

## The toy in the crossing section

"send a word across" is a toy on made-up points, seeded so it repeats itself. It turns a word into
its distances to a set of anchor points and lets a rotated, noisy copy of those points name it.
It is handed the dictionary between the two sets of anchors, which the lab's method has to find
without labels. It is not the lab's code and it is not a result. The results are the studies
listed under it, each bound to its file like every other number on the page.

## Numbers on the page

A number on `index.html` sits in an element with a `data-r` key, and `receipts.json` gives, for
that key, a file of this repository and a quote from it. `tests/test_site.py` checks that

- each quote is still in its file,
- the text shown under a key is inside that key's quote,
- no token made only of digits and punctuation is on the page without a key (a token with a
  letter in it, such as `V14` or `SHA-256`, is a name to this check and is not read; section
  numbers carry `data-nr`),
- the release shown is the one in `styxx/_version.py`,
- each link into this repository names a file that exists,
- the page links the exhibit branch's own index at its GitHub Pages address, under the name
  `assemble.sh` gives it,
- the page asks no other site for a script, a style, an image or a font,
- `scripts/surface_lint.py` reports nothing on the page's text,
- the lines the playground shows before any click are what the port returns for the built example
  (skipped where `node` is not installed),
- each grid of squares (`data-units`) and each row of gate marks (`data-pips`) names a phrase of
  its receipt's quote in `data-of` and holds as many filled and empty marks as that phrase says.

So when a release is cut or the README's numbers move, the test fails until the page says the same
thing. This binds the page to the repository. It does not check that the repository is right, and
it does not read words: a sentence can say something its source does not while its number matches.

To change a number: change it on the page, and point its key at the line it now comes from. Where
a grid or a row of gate marks stands beside it, change its `data-of` and its marks too.
