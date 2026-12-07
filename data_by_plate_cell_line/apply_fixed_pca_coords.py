"""Fit independent PCA coordinates for each sample and cell line in a plate H5AD.

Examples from the plate directory:
    python apply_fixed_pca_coords.py --file plate1_CVCL_0023.h5ad --dry-run
    python apply_fixed_pca_coords.py --all --workers 8

PC1 replaces obs["coord_1"] (x), and PC2 replaces obs["coord_2"] (y).
Use the file while no other process is reading or writing it.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import sys
from queue import SimpleQueue

import h5py
import numpy as np
from anndata.io import read_elem, sparse_dataset
from threadpoolctl import threadpool_limits
from tqdm import tqdm

PLATE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PLATE_DIR.parent))
from Archive.fixed_coordinates.pca_coordinates import fit_sample

N_HVG = 10_000
PLATE_FILENAME = re.compile(r"plate[0-9]+_CVCL_[^.]+\.h5ad")


def apply_coordinates(path, dry_run, position):
    with h5py.File(path, "r" if dry_run else "r+") as handle:
        obs = handle["obs"]
        matrix = handle["X"]
        if isinstance(matrix, h5py.Group):
            matrix = sparse_dataset(matrix)
        n_cells = matrix.shape[0]
        samples = np.asarray(read_elem(obs["sample"]), dtype=str)
        if samples.shape != (n_cells,):
            raise ValueError("Sample labels do not match the number of expression rows.")
        if "cell_line_id" in obs:
            expected = path.stem.split("_", 1)[1]
            if set(map(str, read_elem(obs["cell_line_id"]))) - {expected}:
                raise ValueError(f"Cell line labels do not match {expected} in the filename.")

        destinations = [obs.get("coord_1"), obs.get("coord_2")]
        for name, dataset in zip(("coord_1", "coord_2"), destinations):
            if (
                not isinstance(dataset, h5py.Dataset)
                or dataset.shape != (n_cells,)
                or dataset.dtype.kind != "f"
            ):
                raise ValueError(f"Expected obs/{name} to be a floating-point vector of {n_cells} cells.")

        coordinates = np.full((n_cells, 2), np.nan, dtype=np.float64)
        _, sample_indices, sample_counts = np.unique(samples, return_inverse=True, return_counts=True)
        ordered_rows = np.argsort(sample_indices, kind="stable")
        offsets = np.concatenate(([0], np.cumsum(sample_counts)))
        skipped = 0
        with tqdm(total=n_cells, desc=path.name, unit="cell", position=position,
                  leave=False, dynamic_ncols=True) as progress:
            for start, stop in zip(offsets[:-1], offsets[1:]):
                rows = ordered_rows[start:stop]
                if len(rows) < 3:
                    skipped += 1
                else:
                    try:
                        scores, _, _ = fit_sample(matrix[rows, :], N_HVG)
                    except ValueError as error:
                        if str(error) != "PCA needs at least two expressed genes with usable variation.":
                            raise
                        skipped += 1
                    else:
                        tolerance = np.finfo(scores.dtype).eps * max(scores.shape) * np.max(np.abs(scores))
                        if not np.isfinite(scores).all():
                            raise ValueError(f"PCA returned nonfinite scores for {samples[rows[0]]}.")
                        if np.any(np.linalg.norm(scores, axis=0) <= tolerance):
                            skipped += 1
                        else:
                            coordinates[rows] = scores
                progress.update(len(rows))

        summary = f"{path.name}: {n_cells:,} cells, {len(sample_counts):,} samples, {skipped:,} skipped (NaN)"
        if dry_run:
            tqdm.write(f"{summary} [dry run]")
            return

        original = [dataset[:] for dataset in destinations]
        try:
            for column, dataset in enumerate(destinations):
                dataset[:] = coordinates[:, column]
            handle.flush()
        except (Exception, KeyboardInterrupt):
            for dataset, values in zip(destinations, original):
                dataset[:] = values
            handle.flush()
            raise

    tqdm.write(f"{summary}. Replaced coord_1 (PC1/x) and coord_2 (PC2/y).")


def process_file(path, dry_run, positions):
    position = positions.get()
    try:
        apply_coordinates(path, dry_run, position)
    finally:
        positions.put(position)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--file", type=Path, nargs="+", action="extend",
                           help="One or more H5AD paths or local plate filenames")
    selection.add_argument("--all", action="store_true", help="Select all plate and cell line files")
    parser.add_argument("--workers", type=int, default=1, help="Maximum number of files processed concurrently")
    parser.add_argument("--dry-run", action="store_true", help="Compute and validate coordinates without writing")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    if args.all:
        paths = sorted(PLATE_DIR.glob("plate*_CVCL_*.h5ad"))
    else:
        paths = [path if path.is_absolute() or path.is_file() else PLATE_DIR / path
                 for path in args.file]
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    if not paths:
        parser.error("No plate files found")
    for path in paths:
        if not PLATE_FILENAME.fullmatch(path.name) or not path.is_file():
            parser.error(f"Expected an existing plate*_CVCL_*.h5ad file: {path}")

    worker_count = min(args.workers, len(paths))
    positions = SimpleQueue()
    for position in range(1, worker_count + 1):
        positions.put(position)

    failures = 0
    # Each worker owns one H5AD handle. Limit BLAS to one thread per projection.
    with threadpool_limits(limits=1, user_api="blas"):
        with tqdm(total=len(paths), desc="Plate files", unit="file", position=0,
                  dynamic_ncols=True) as overall:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                jobs = {pool.submit(process_file, path, args.dry_run, positions): path
                        for path in paths}
                for job in as_completed(jobs):
                    try:
                        job.result()
                    except Exception as error:
                        failures += 1
                        tqdm.write(f"{jobs[job].name}: failed: {error}")
                    overall.update(1)
    if failures:
        parser.exit(1, f"{failures} of {len(paths)} files failed.\n")


if __name__ == "__main__":
    main()
