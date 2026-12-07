"""Fetch and verify the village data of Banerjee, Chandrasekhar, Duflo and Jackson (2013).

The data are NOT shipped with this repository.  The archive is

    datav4.0.zip   16,037,457 bytes
    MD5     a61cc1f89000677b46dcfbc492e81b64
    SHA256  f79fe1fee323fe868eb6a666fe651bbbc51e97241733113a1f2f2c2838398433

Sources (the same file, byte for byte):
  1. Harvard Dataverse, https://doi.org/10.7910/DVN/U3BIHX  (file "datav4.0.zip", licence CC0 1.0).
     The Dataverse asks for a guestbook entry, so the download is done in the browser.  Save the
     file anywhere and pass it with ``--from-file``.
  2. M. Jackson's Stanford page, https://web.stanford.edu/~jacksonm/diffusion-science-data.zip
     (the file name differs, the content is the same).  ``--download`` fetches this copy.

Usage (from the repository root)::

    python -I applications/savings/download_data.py --from-file <path to the downloaded zip>
    python -I applications/savings/download_data.py --download

Both write ``data/savings/raw/datav4.0.zip`` after the size and the two checksums are verified.
The archive is not unpacked and nothing in it is executed; ``prepare_data.py`` reads the data
files it needs straight from the zip.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

URL = "https://web.stanford.edu/~jacksonm/diffusion-science-data.zip"
SIZE = 16_037_457
MD5 = "a61cc1f89000677b46dcfbc492e81b64"
SHA256 = "f79fe1fee323fe868eb6a666fe651bbbc51e97241733113a1f2f2c2838398433"
ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "data" / "savings" / "raw" / "datav4.0.zip"


def checksums(path: Path) -> tuple[int, str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
            n += len(chunk)
    return n, md5.hexdigest(), sha.hexdigest()


def verify(path: Path) -> None:
    n, md5, sha = checksums(path)
    if (n, md5, sha) != (SIZE, MD5, SHA256):
        raise SystemExit(f"{path}: not the expected archive\n"
                         f"  size   {n} (expected {SIZE})\n"
                         f"  md5    {md5} (expected {MD5})\n"
                         f"  sha256 {sha} (expected {SHA256})")
    print(f"[ok] {path}: size, MD5 and SHA256 as expected")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-file", help="a copy of datav4.0.zip downloaded by hand")
    g.add_argument("--download", action="store_true", help=f"fetch {URL}")
    g.add_argument("--verify", action="store_true", help="only verify the file already in data/")
    ap.add_argument("--target", default=str(TARGET))
    a = ap.parse_args(argv)
    target = Path(a.target)
    if a.verify:
        verify(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    if a.from_file:
        verify(Path(a.from_file))
        shutil.copyfile(a.from_file, tmp)
    else:
        print(f"downloading {URL} ({SIZE / 1e6:.1f} MB) ...", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
    try:
        verify(tmp)
    except SystemExit:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(target)
    print(f"[done] {target}")


if __name__ == "__main__":
    sys.exit(main())
