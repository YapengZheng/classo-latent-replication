"""Compare generated LaTeX tables with the reference copies of the paper's tables.

The comparison is on the text of the files, line by line.  Line endings and comment lines
(starting with ``%``, which name the generating script) are ignored.  Every other line must be
identical, so every printed digit is compared.

    python tools/compare_tables.py output/savings reference_tables/savings
"""
from __future__ import annotations

import difflib
import sys
from pathlib import Path


def body(path: Path) -> list[str]:
    """The lines of a .tex file without comment lines and trailing blanks."""
    lines = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    lines = [ln.rstrip() for ln in lines if not ln.lstrip().startswith("%")]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def differences(generated: Path, reference: Path) -> list[tuple[str, str]]:
    """Pairs (generated line, reference line) that differ; '' when a line has no counterpart."""
    a, b = body(generated), body(reference)
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        left, right = a[i1:i2], b[j1:j2]
        for k in range(max(len(left), len(right))):
            out.append((left[k] if k < len(left) else "", right[k] if k < len(right) else ""))
    return out


def compare_folders(generated: Path, reference: Path, names=None, quiet=False) -> dict:
    """Compare every reference .tex file with the generated file of the same name.

    ``names`` maps a reference file name to the generated file name when they differ.
    Returns {reference file name: list of differing line pairs}."""
    generated, reference = Path(generated), Path(reference)
    names = names or {}
    res = {}
    for ref in sorted(reference.glob("*.tex")):
        gen = generated / names.get(ref.name, ref.name)
        if not gen.exists():
            res[ref.name] = [("(file not generated)", "")]
        else:
            res[ref.name] = differences(gen, ref)
        if not quiet:
            n = len(res[ref.name])
            print(f"{ref.name:28s} {'identical' if n == 0 else f'{n} line(s) differ'}")
    return res


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    r = compare_folders(Path(sys.argv[1]), Path(sys.argv[2]))
    for name, d in r.items():
        for g, ref in d:
            print(f"\n{name}\n  generated: {g}\n  reference: {ref}")
    sys.exit(1 if any(r.values()) else 0)
