"""Unified-diff helpers.

The model is shown each patch with new-file line numbers already written in, so
it copies a number instead of counting hunk offsets, which small local models
get wrong. The same walk yields the set of lines a finding may cite.
"""

from __future__ import annotations

import re

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(?P<new_start>\d+)(?:,\d+)? @@")


def number_patch(patch: str) -> tuple[str, set[int]]:
    """Return the patch with a new-file line number column, and the citable lines.

    Removed lines get no number: they don't exist in the new file.
    """
    out: list[str] = []
    valid: set[int] = set()
    new_line = 0
    for line in patch.splitlines():
        hunk = HUNK_RE.match(line)
        if hunk:
            new_line = int(hunk["new_start"])
            out.append(line)
            continue
        if line.startswith("\\"):  # "\ No newline at end of file"
            continue
        if line.startswith("-"):
            out.append(f"{'':>6} {line}")
            continue
        valid.add(new_line)
        out.append(f"{new_line:>6} {line}")
        new_line += 1
    return "\n".join(out), valid


def truncate(text: str, limit: int) -> tuple[str, bool]:
    """Cut `text` to at most `limit` characters on a line boundary."""
    if len(text) <= limit:
        return text, False
    cut = text.rfind("\n", 0, limit)
    return text[: cut if cut > 0 else limit], True


def number_file(text: str, focus: list[int], max_lines: int, radius: int = 60) -> str:
    """A file with line numbers: whole if short, else windows around `focus` lines."""
    lines = text.splitlines()
    width = len(str(len(lines)))
    if len(lines) <= max_lines:
        keep = range(1, len(lines) + 1)
    else:
        wanted: set[int] = set()
        for line in focus:
            wanted.update(range(max(1, line - radius), min(len(lines), line + radius) + 1))
        keep = sorted(wanted)

    out: list[str] = []
    previous = 0
    for n in keep:
        if n != previous + 1:
            out.append(f"{'':>{width}} | … lines {previous + 1}-{n - 1} not shown")
        out.append(f"{n:>{width}} | {lines[n - 1]}")
        previous = n
    if previous < len(lines):
        out.append(f"{'':>{width}} | … lines {previous + 1}-{len(lines)} not shown")
    return "\n".join(out)
