#!/bin/bash
# Commit, push, and, for a new version, the tag that makes the release on GitHub.
# deploy/release.sh "what is new, in one line"
# Before a new version: the number in pyproject.toml and CITATION.cff, "uv lock", and its text at the
# top of CHANGELOG.md. Without a new number it only commits and pushes, for example documentation.
set -euo pipefail
cd "$(dirname "$0")/.."; tag=v$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml); words=.git/info/private-words  # one pattern a line, local only
[ -n "${1:-}" ] || { sed -n 3,5p "$0"; exit 1; }
[ "$(git branch --show-current)" = main ] || { echo "not on main"; exit 1; }
[ "$(git config user.name)" = PI ] || { echo "git user.name must be PI"; exit 1; }
git fetch -q origin main --tags; git merge-base --is-ancestor origin/main HEAD || { echo "GitHub has newer changes: git pull first"; exit 1; }
[ -s "$words" ] || { echo "$words is missing: one pattern a line, or a line with only a dash when there is none"; exit 1; }
tests/check.sh
GBNAV_DEVICE=cpu uv run --group dev python -m pytest -q
git add -A
all=$(paste -sd'|' "$words")
# the address of the repository may have the name of the account
if [ "$all" != - ] && git grep --cached -nIiE "$all" -- . ':!uv.lock' | sed -E 's#github\.com/[a-z0-9]+/ash##g' | grep -iE "$all"; then echo "PRIVATE WORDS, nothing was sent"; exit 1; fi
new=1; if git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then new=0; fi
if [ $new = 0 ] && ! git diff --cached --quiet -- src scripts; then echo "the program changed, but $tag exists: give it a new number"; exit 1; fi
git diff --cached --quiet || git commit -qm "$1"
git push -q origin main
if [ $new = 1 ]; then git tag -a "$tag" -m "$1"; git push -q origin "$tag"; echo "$tag: GitHub tests it and makes the release"; fi
git log -1 --format='%h %an %s'; git status -sb | head -3
