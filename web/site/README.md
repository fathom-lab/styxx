# web/site — the styxx front page

A static site: `index.html`, `style.css`, `app.js`, `404.html`, `favicon.svg` and `receipts.json`.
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

`netlify.toml` at the root of the repository publishes this directory, runs the copy above, and
sets the response headers (a content security policy that lets the page load and reach its own
origin only). Any static host works the same way: run the copy, serve `web/site`.

## The playground

The two text boxes are handed to `gateDiffText` of the port, and what it returns is printed in the
shape the command line prints it. The port is held to `styxx/diffgate.py` by the differential test
in `web/gate/differential/`. The Python is the instrument. The page sends the text nowhere.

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
- the page asks no other site for a script, a style, an image or a font,
- `scripts/surface_lint.py` reports nothing on the page's text,
- the lines the playground shows before any click are what the port returns for the built example
  (skipped where `node` is not installed).

So when a release is cut or the README's numbers move, the test fails until the page says the same
thing. This binds the page to the repository. It does not check that the repository is right, and
it does not read words: a sentence can say something its source does not while its number matches.

To change a number: change it on the page, and point its key at the line it now comes from.
