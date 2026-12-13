"""Check completion of the per-sample mean/HVG coordinate update."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

import h5py

PLATE_DIR = Path(__file__).resolve().parent


def expected_files(directory):
    inventory = directory / "_cell_counts_per_file.csv"
    with inventory.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"plate", "cell_line"}.issubset(reader.fieldnames or ()):
            raise ValueError("Inventory must include plate and cell_line columns.")
        expected = {
            f"plate{int(row['plate'])}_{row['cell_line'].strip()}.h5ad"
            for row in reader
        }
    if not expected:
        raise ValueError("Inventory contains no plate files.")
    return expected


def check_file(path, version):
    try:
        with h5py.File(path, "r") as handle:
            obs = handle["obs"]
            marker = obs.attrs.get("tahoe_coordinate_version")
            if marker != version:
                return "Pending", f"marker {marker!r}" if marker is not None else "no completion marker"
            n_cells = handle["X"].shape[0] if isinstance(handle["X"], h5py.Dataset) else handle["X"].attrs["shape"][0]
            for field in ("coord_1", "coord_2"):
                column = obs.get(field)
                if (not isinstance(column, h5py.Dataset) or column.shape != (n_cells,)
                        or column.dtype.kind != "f"):
                    return "Invalid", f"obs/{field} is missing or has an unexpected shape or dtype"
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        return "Unreadable", str(error)
    return "Done", ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=PLATE_DIR)
    parser.add_argument("--hvg", type=int, default=15_000,
                        help="HVG count used by the updater (default: %(default)s).")
    parser.add_argument("--summary-only", action="store_true", help="Print counts without file names.")
    args = parser.parse_args()
    if args.hvg < 1:
        parser.error("--hvg must be at least 1.")

    try:
        expected = expected_files(args.directory)
        present = {p.name for p in args.directory.glob("plate*_CVCL_*.h5ad") if p.is_file()}
    except (OSError, AttributeError, TypeError, ValueError, csv.Error) as error:
        print(f"Could not read the file inventory: {error}", file=sys.stderr)
        return 2

    version = f"mean-hvg{args.hvg}-percentile-v1"
    counts = Counter()
    for name in sorted(expected | present):
        if name in present:
            status, detail = check_file(args.directory / name, version)
        else:
            status, detail = "Missing", "listed in inventory"
        counts[status] += 1
        if not args.summary_only and status != "Done":
            print(f"{status}: {name} ({detail})")
        if not args.summary_only and name not in expected:
            print(f"Unlisted: {name}")

    total = len(expected | present)
    print(f"{counts['Done']:,}/{total:,} H5AD files complete with {args.hvg:,} HVGs.")
    print(f"Pending: {counts['Pending']:,} | Missing: {counts['Missing']:,} | "
          f"Invalid: {counts['Invalid']:,} | Unreadable: {counts['Unreadable']:,} | "
          f"Unlisted: {len(present - expected):,}")
    return int(counts["Done"] != total)


if __name__ == "__main__":
    sys.exit(main())

