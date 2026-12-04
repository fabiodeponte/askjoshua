#!/bin/bash
# Publishes what is on GitHub (the main branch) to ask.joshua.earth, so that every Joshua's Update button finds it.
# Run it on a computer whose SSH key the server knows (the Mac):   bash release.sh
# Or on the server itself, with no other computer:                 SERVER=local bash release.sh
# DRY_RUN=1 bash release.sh builds everything and stops before uploading.
set -euo pipefail
SERVER="${SERVER:-digit@joshua.earth}"
WEBROOT="${WEBROOT:-/var/www/html/askjoshua}"
REPO="${REPO:-https://github.com/fabiodeponte/askjoshua}"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

echo "1/5 Getting the main branch from GitHub…"
git clone -q --depth 1 "$REPO" "$WORK/src"
VERSION=$(tr -d '[:space:]' < "$WORK/src/joshua/VERSION")
echo "    version $VERSION"

echo "2/5 Building the website in every language…"
python3 -m venv "$WORK/venv"
"$WORK/venv/bin/pip" -q install beautifulsoup4
"$WORK/venv/bin/python" "$WORK/src/site/sitei18n.py" build "$WORK/out"
cp "$WORK/src/install.sh" "$WORK/src/install.ps1" "$WORK/out/"

echo "3/5 Packing Joshua…"  # COPYFILE_DISABLE: no ._ files from macOS in the archives
(cd "$WORK/src" && COPYFILE_DISABLE=1 tar -czf "$WORK/out/joshua.tar.gz" --exclude=__pycache__ --exclude=.DS_Store joshua)
echo "$VERSION" > "$WORK/out/version.txt"
(cd "$WORK/out" && COPYFILE_DISABLE=1 tar -czf "$WORK/release.tar.gz" .)
echo "    $(du -h "$WORK/release.tar.gz" | cut -f1) to upload"

if [ -n "${DRY_RUN:-}" ]; then
  echo "DRY_RUN: built in $WORK/out, nothing uploaded."; ls "$WORK/out"; exit 0
fi

if [ "$SERVER" = "local" ]; then  # already on the server: straight into the web folder
  echo "4/5 Putting it in $WEBROOT…"
  (cd "$WEBROOT" && tar xzf "$WORK/release.tar.gz" && echo "    the server now says: $(cat version.txt)")
else
  echo "4/5 Uploading to ${SERVER}…"
  scp -q "$WORK/release.tar.gz" "$SERVER:/tmp/askjoshua-release.tar.gz"
  ssh "$SERVER" "cd '$WEBROOT' && tar xzf /tmp/askjoshua-release.tar.gz && rm -f /tmp/askjoshua-release.tar.gz && echo \"    the server now says: \$(cat version.txt)\""
fi

echo "5/5 Done: ask.joshua.earth offers $VERSION. In Joshua, reload the page: the Update button appears."
