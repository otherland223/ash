#!/bin/bash
# The quick checks, without the ROM, a GPU or the model code: a few seconds. Usage: tests/check.sh
cd "$(dirname "$0")/.."; bad=0
say() { if "${@:2}" > /tmp/check.$$ 2>&1; then echo "ok    $1"; else echo "WRONG $1"; cat /tmp/check.$$; bad=1; fi; rm -f /tmp/check.$$; }
scripts() { for f in $(git ls-files '*.sh') tests/check.sh deploy/release.sh; do bash -n "$f" || return 1; done; }
version() {      # the same number in the program, its lock file, the citation and at the top of the list of changes
  v=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
  grep -m1 '^## ' CHANGELOG.md | grep -q "^## $v, " || { echo "CHANGELOG.md does not start with $v"; return 1; }
  grep -A1 '^name = "gb-nav-jepa"' uv.lock | grep -q "\"$v\"" || { echo "uv.lock is old: run uv lock"; return 1; }
  grep -q "^version: \"$v\"" CITATION.cff || { echo "CITATION.cff has another version"; return 1; }
}
links() {        # every file that a page points to exists
  r=0; for p in README.md CHANGELOG.md docs/*.md roms/README.md; do
    for l in $(grep -oE '\]\([^)#: ]+' "$p" | cut -c3- | sort -u) $(grep -oE 'src="[^":]+"' "$p" | cut -d'"' -f2 | sort -u); do
      case $l in http*) ;; *) [ -e "$(dirname "$p")/$l" ] || { echo "$p: $l does not exist"; r=1; } ;; esac; done; done; return $r
}
no_game_data() { # no ROM, save state or recorded frames; one README screenshot is the only exception
  ! git ls-files | grep -v '^assets/forest-start-goal\.png$' | grep -iE '\.(gb|gbc|sav|state|npz|png|gif|jpe?g|mp4)$|^(data|states)/'
}
run_logs() {     # the Claude run logs parse and hold no images
  python3 - <<'PY'
import glob, json
for f in glob.glob("runs/m*/*.json"):
    s = open(f).read()
    json.loads(s)
    assert "base64" not in s and "image/png" not in s, f
PY
}
say "Python: names and syntax" uvx -q ruff@0.15.0 check src scripts tests
say "shell scripts" scripts
say "version and list of changes" version
say "links in the documentation" links
say "no game data in the repository" no_game_data
say "Claude run logs" run_logs
exit $bad
