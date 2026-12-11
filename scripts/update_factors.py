"""Append new months of factor data to factorgrowth/data/factors.csv.

Sources: Kenneth French's data library (developed and emerging five factors, developed and emerging
momentum) and AQR's HML Devil (global). Only months after each series' last month are added, so the
history in the file stays as it is. Both providers revise their history now and then; the script prints
the largest revision it sees, and --refresh replaces the whole history with the current download.

    python scripts/update_factors.py            # append and save
    python scripts/update_factors.py --dry-run  # show what would change
    python scripts/update_factors.py --refresh  # take the providers' current history

Needs pandas and openpyxl (pip install -e ".[update]").
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run without installing the package

from factorgrowth.data import DATA_DIR, read_monthly, write_monthly  # noqa: E402
from factorgrowth.updates import fetch_factors, merge_new  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=str(DATA_DIR), help="folder that holds factors.csv")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    ap.add_argument("--refresh", action="store_true", help="overwrite the stored history with the download")
    args = ap.parse_args(argv)
    path = Path(args.data_dir) / "factors.csv"
    old = read_monthly(path)
    print("Downloading Fama-French and AQR factors ...")
    new = fetch_factors()
    merged, report = merge_new(old, new[[c for c in new.columns if c in old.columns]], refresh=args.refresh)
    report["largest_revision"] = report["largest_revision"].map(lambda x: "%.4f" % x)
    print(report.to_string())
    if args.refresh:
        print("History refreshed: the data checksum tests (tests/test_data.py) will flag the revised months.")
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0
    write_monthly(merged[old.columns], path, 4)
    print("Saved %s (%s to %s)" % (path, merged.index[0], merged.index[-1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
