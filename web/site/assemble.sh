#!/usr/bin/env bash
# web/site/assemble.sh EXHIBIT_DIR OUT_DIR BASE_PATH
#
# Builds the directory GitHub Pages serves: a checkout of the exhibit branch, file for file,
# with its index.html published as exhibit.html, and the front page at the root.
# BASE_PATH is the path the site is served under, for the one absolute link on 404.html
# ("/" on a host that serves the site at its root, "/styxx/" on GitHub Pages).
set -euo pipefail

exhibit="$1"; base="$3"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
port="$here/../gate/diffgate.js"
mkdir -p "$2"
out="$(cd "$2" && pwd)"

if [ -d "$exhibit" ]; then
  # everything the exhibit branch holds, except git's own directory
  find "$exhibit" -mindepth 1 -maxdepth 1 ! -name .git -exec cp -a {} "$out/" \;
  if [ -f "$out/index.html" ]; then mv "$out/index.html" "$out/exhibit.html"; fi
fi

# the front page must not replace a file the exhibit branch already publishes
for f in index.html style.css app.js receipts.json favicon.svg 404.html diffgate.js; do
  if [ -e "$out/$f" ]; then echo "assemble: the exhibit branch already holds $f; stopping" >&2; exit 1; fi
done

for f in index.html style.css app.js receipts.json favicon.svg 404.html; do
  cp "$here/$f" "$out/$f"
done
cp "$port" "$out/diffgate.js"

# 404.html is served for any missing path, so its link home has to be absolute
sed -i "s|href=\"/\"|href=\"$base\"|" "$out/404.html"
echo "assemble: $(find "$out" -type f | wc -l) files in $out"
