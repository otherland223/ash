"""The text of a release, from CHANGELOG.md: all versions after the release before.

Usage: python3 tests/notes.py v1.2.3 [v1.1.0]
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def number(v):
    return tuple(int(x) for x in v.lstrip("v").split("."))


def notes(tag, before):
    parts = re.split(r"(?m)^## (?=\d+\.\d+\.\d+, )", (ROOT / "CHANGELOG.md").read_text())
    out = []
    for p in parts[1:]:
        m = re.match(r"(\d+\.\d+\.\d+), (.*)\n", p)
        if not m or number(m[1]) > number(tag) or (before and number(m[1]) <= number(before)):
            continue
        if not before and number(m[1]) != number(tag):
            continue
        text = re.sub(r"(?m)^(New|Better|Fixed|Changed|Removed): ", r"- **\1:** ", p[m.end():].strip())
        out.append(text if number(m[1]) == number(tag) else f"### Also in {m[1]}, {m[2]}\n\n{text}")
    return "\n\n".join(out)


def main():
    tag = sys.argv[1]
    if len(sys.argv) > 2:
        before = sys.argv[2]
    else:
        known = subprocess.run(["gh", "release", "list", "--limit", "1", "--json", "tagName", "--jq", ".[].tagName"],
                               capture_output=True, text=True, cwd=ROOT).stdout.strip()
        before = known if known and number(known) < number(tag) else ""
    text = notes(tag, before)
    if not text:
        sys.exit(f"CHANGELOG.md has nothing about {tag}")
    print(text)


if __name__ == "__main__":
    main()
