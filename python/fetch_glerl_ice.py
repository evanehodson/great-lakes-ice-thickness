"""Fetch and cache the NOAA/GLERL Great Lakes ice-cover record.

Two products, both small enough to keep under data/raw/glerl/:

  daily lake-wide tables   sup.txt, mic.txt, hur.txt   (~69 KB each)
      One column per ice year (named for the January), one row per day from
      November to June, `NA` where no chart exists.  This is the calibration
      and validation target for the heat-storage term.
      https://www.glerl.noaa.gov/data/ice/glicd/daily/

  gridded concentration    gridYYYY_YYYY.zip              (20-37 MB per decade)
      The same charts as 1.8 km ASCII grids: the only way to check *where* the
      ice is, not just how much.  G10029, doi:10.7265/krkb-f591.
      https://www.glerl.noaa.gov/data/ice/glicd/grids/

By default the script refreshes the daily tables (cheap, ~200 KB) and prints a
size report for the grid archives without downloading them.  Pass `--grids` to
download and verify the archives; it prints the total before writing anything.

Run:
  $env:PYTHONIOENCODING="utf-8"
  python python/fetch_glerl_ice.py
  python python/fetch_glerl_ice.py --grids
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "glerl"
DAILY = "https://www.glerl.noaa.gov/data/ice/glicd/daily/"
GRIDS = "https://www.glerl.noaa.gov/data/ice/glicd/grids/"
TABLES = ("sup", "mic", "hur")
ARCHIVES = ("grid1973_1979.zip", "grid1980_1989.zip", "grid1990_1999.zip",
            "grid2000_2009.zip", "grid2010_2019.zip", "grid2020_2025.zip")
UA = {"User-Agent": "ice-map-build"}


def head(url: str) -> tuple[int, int]:
    """(status, Content-Length) without downloading the body."""
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.status), int(r.headers.get("Content-Length") or 0)


def download(url: str, dest: pathlib.Path, expect: int | None = None) -> pathlib.Path:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r, tmp.open("wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    size = tmp.stat().st_size
    if expect and size != expect:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name}: got {size} bytes, expected {expect}")
    tmp.replace(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grids", action="store_true",
                    help="download the 1.8 km ASCII grid archives (~175 MB)")
    args = ap.parse_args(argv)

    RAW.mkdir(parents=True, exist_ok=True)

    print("daily lake-wide tables")
    for stem in TABLES:
        dest = RAW / f"{stem}.txt"
        status, size = head(DAILY + f"{stem}.txt")
        if status != 200:
            raise RuntimeError(f"{stem}.txt: HTTP {status}")
        before = dest.stat().st_size if dest.exists() else 0
        download(DAILY + f"{stem}.txt", dest, size)
        lines = dest.read_text(encoding="utf-8").splitlines()
        years = lines[0].split()
        print(f"  {stem}.txt  {size:>7,} bytes  {len(years)} ice years "
              f"{years[0]}-{years[-1]}" + ("" if before else "  (new)"))

    print("\ngridded archives (1.8 km ASCII, by decade)")
    plan: list[tuple[str, int]] = []
    for name in ARCHIVES:
        try:
            status, size = head(GRIDS + name)
        except Exception as exc:                       # 404 on a future decade
            print(f"  {name:24} unavailable ({exc})")
            continue
        if status != 200:
            print(f"  {name:24} HTTP {status}")
            continue
        plan.append((name, size))
        have = "cached" if (RAW / name).exists() else ""
        print(f"  {name:24} {size / 1e6:>7.1f} MB  {have}")
    total = sum(s for _, s in plan)
    print(f"  total {total / 1e6:.1f} MB")

    if not args.grids:
        print("\nnot downloading the archives (pass --grids)")
        return 0

    print(f"\ndownloading {total / 1e6:.1f} MB")
    for name, size in plan:
        dest = RAW / name
        if dest.exists() and dest.stat().st_size == size:
            print(f"  {name}: already cached")
        else:
            download(GRIDS + name, dest, size)
            print(f"  {name}: {size / 1e6:.1f} MB")
        with zipfile.ZipFile(dest) as z:
            bad = z.testzip()
            if bad is not None:
                raise RuntimeError(f"{name}: corrupt member {bad}")
            members = z.namelist()
            ascii_members = [m for m in members if m.lower().endswith((".txt", ".asc", ".dat"))]
            print(f"  {name}: {len(members)} members, "
                  f"{len(ascii_members)} text/grid files, first {members[0]}")

    print(f"\nwrote {RAW.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
