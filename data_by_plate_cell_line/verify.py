"""Check which plate H5AD files listed in _cell_counts_per_file.csv exist."""

import csv
from pathlib import Path
import sys

PLATE_DIR = Path(__file__).resolve().parent


def main():
    inventory = PLATE_DIR / "_cell_counts_per_file.csv"
    try:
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
    except (OSError, AttributeError, TypeError, ValueError, csv.Error) as error:
        print(f"Could not read {inventory}: {error}", file=sys.stderr)
        return 2

    present = {path.name for path in PLATE_DIR.glob("*.h5ad") if path.is_file()}
    missing = sorted(expected - present)
    extra = sorted(present - expected)

    print(f"{len(expected) - len(missing):,}/{len(expected):,} expected H5AD files exist.")
    for name in missing:
        print(f"Missing: {name}")
    for name in extra:
        print(f"Unlisted: {name}")
    return int(bool(missing))


if __name__ == "__main__":
    sys.exit(main())
