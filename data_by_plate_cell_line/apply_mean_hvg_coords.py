"""Replace H5AD coord_1/coord_2 with per-sample, mean-anchored HVG layouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np
from anndata.io import read_elem, sparse_dataset
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from tqdm import tqdm

HVG_COUNT = 15_000
DENSE_LIMIT = 2_000
COORDINATE_VERSION = "mean-hvg{hvg}-percentile-v1"
VERSION_ATTR = "tahoe_coordinate_version"
WORKER_POSITION = 1


def centered_gram(matrix, mean_dot, mean_norm_sq):
    gram = (matrix @ matrix.T).toarray()
    gram -= mean_dot[:, None]
    gram -= mean_dot[None, :]
    gram += mean_norm_sq
    return gram


def dense_loss(matrix, mean_dot, mean_norm_sq, radii):
    gram = centered_gram(matrix, mean_dot, mean_norm_sq)
    outer = radii[:, None] * radii[None, :]
    target = np.clip(gram / outer, -1, 1)
    squared_distances = radii[:, None] ** 2 + radii[None, :] ** 2 - 2 * gram
    np.fill_diagonal(squared_distances, np.inf)
    count = min(15, len(radii) - 1)
    neighbors = np.argpartition(squared_distances, count - 1, axis=1)[:, :count]
    local = np.zeros_like(target, dtype=bool)
    local[np.arange(len(radii))[:, None], neighbors] = True
    local |= local.T.copy()
    weights = (outer / np.mean(radii) ** 2) ** 2
    weights[local] *= 21
    np.fill_diagonal(weights, 0)
    weights /= weights.sum()

    def loss(unit):
        error = unit @ unit.T - target
        weighted = error * weights
        return np.sum(error * weighted), 4 * (weighted @ unit)

    return loss


def sampled_loss(matrix, mean_dot, mean_norm_sq, radii, projected, rng):
    """Bound memory by fitting projected neighbors and sampled distant pairs."""
    n = len(radii)
    local = cKDTree(projected).query(projected, k=16)[1][:, 1:]
    random_partners = rng.integers(n, size=(n, 64))
    partners = np.concatenate((local, random_partners), axis=1)
    sources = np.broadcast_to(np.arange(n)[:, None], partners.shape)
    valid = sources != partners
    left = sources[valid]
    right = partners[valid]
    local_pair = np.broadcast_to(np.arange(partners.shape[1]) < local.shape[1], partners.shape)[valid]
    outer = radii[left] * radii[right]
    target = np.empty(len(left))
    for start in range(0, len(left), 1024):
        stop = min(start + 1024, len(left))
        i, j = left[start:stop], right[start:stop]
        dot = np.asarray(matrix[i].multiply(matrix[j]).sum(axis=1)).ravel()
        target[start:stop] = (dot - mean_dot[i] - mean_dot[j] + mean_norm_sq) / outer[start:stop]
    np.clip(target, -1, 1, out=target)
    weights = (outer / np.mean(radii) ** 2) ** 2
    # Correct for using a smaller fraction of all distant pairs.
    weights[local_pair] *= 21 * random_partners.shape[1] / n
    weights /= weights.sum()

    def loss(unit):
        x, y = unit.T
        error = x[left] * x[right] + y[left] * y[right] - target
        weighted = error * weights
        gradient = np.column_stack([
            np.bincount(left, 2 * weighted * axis[right], minlength=n)
            + np.bincount(right, 2 * weighted * axis[left], minlength=n)
            for axis in (x, y)
        ])
        return np.sum(error * weighted), gradient

    return loss


def sample_coordinates(counts, initial_axes, neighbor_axes, hvg=HVG_COUNT):
    counts = sparse.csr_matrix(counts, dtype=np.float64)
    counts.sum_duplicates()
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Counts must be finite and nonnegative.")
    totals = np.asarray(counts.sum(axis=1)).ravel()
    factors = np.divide(10_000, totals, out=np.zeros_like(totals), where=totals > 0)
    logged = counts.multiply(factors[:, None]).tocsr()
    np.log1p(logged.data, out=logged.data)

    mean = np.asarray(logged.mean(axis=0)).ravel()
    variance = np.asarray(logged.power(2).mean(axis=0)).ravel() - mean**2
    genes = np.flatnonzero(variance > 1e-12)
    genes = genes[np.argsort(-variance[genes], kind="stable")[:hvg]]
    coordinates = np.zeros((len(totals), 2))
    if not len(genes):
        return coordinates, 0, "constant", True

    matrix = logged[:, genes].tocsr()
    mean = mean[genes]
    mean_norm_sq = mean @ mean
    mean_dot = matrix @ mean
    norms_sq = np.asarray(matrix.power(2).sum(axis=1)).ravel()
    radii = np.sqrt(np.maximum(norms_sq - 2 * mean_dot + mean_norm_sq, 0))
    positive = radii > 1e-6
    radii[~positive] = 0
    if not positive.any():
        return coordinates, len(genes), "constant", True

    rng = np.random.default_rng(42)
    selected = matrix[positive]
    initial = selected @ initial_axes[genes] - mean @ initial_axes[genes]
    missing = np.linalg.norm(initial, axis=1) < 1e-12
    initial[missing] = rng.standard_normal((missing.sum(), 2))
    angles = np.arctan2(initial[:, 1], initial[:, 0])
    n = len(angles)
    converged = True
    mode = "dense"
    if n > 1:
        if n <= DENSE_LIMIT:
            loss = dense_loss(selected, mean_dot[positive], mean_norm_sq, radii[positive])
        else:
            mode = "sampled"
            projected = selected @ neighbor_axes[genes]
            loss = sampled_loss(selected, mean_dot[positive], mean_norm_sq, radii[positive], projected, rng)

        def objective(bearings):
            unit = np.column_stack((np.cos(bearings), np.sin(bearings)))
            value, gradient = loss(unit)
            tangent = gradient[:, 1] * unit[:, 0] - gradient[:, 0] * unit[:, 1]
            return value, tangent

        fit = minimize(objective, angles, jac=True, method="L-BFGS-B",
                       options={"maxiter": 240, "ftol": 1e-7, "gtol": 1e-6})
        initial_loss = objective(angles)[0]
        if not np.isfinite(fit.fun) or fit.fun > initial_loss + 1e-12:
            raise RuntimeError(f"Could not fit bearings: {fit.message}")
        angles = fit.x
        converged = fit.success

    scaled = 10 * rankdata(radii, method="average")[positive] / len(radii)
    coordinates[positive] = scaled[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    return coordinates, len(genes), mode, converged


def write_coordinates(path, coordinates, version):
    # Stage a complete copy on the same volume, then commit it by renaming.
    before = path.stat()
    with tempfile.NamedTemporaryFile(prefix=f".{path.stem}.", suffix=".tmp",
                                     dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        shutil.copy2(path, staging)
        with h5py.File(staging, "r+") as handle:
            obs = handle["obs"]
            for index, name in enumerate(("coord_1", "coord_2")):
                if name not in obs:
                    raise ValueError(f"{path.name}: missing obs/{name}")
                column = obs[name]
                if not isinstance(column, h5py.Dataset) or column.shape != (len(coordinates),):
                    raise ValueError(f"{path.name}: unexpected shape or encoding for obs/{name}")
                if column.dtype.kind != "f":
                    raise ValueError(f"{path.name}: expected floating-point obs/{name}")
                column[:] = coordinates[:, index]
                np.testing.assert_array_equal(column[:], coordinates[:, index].astype(column.dtype))
            obs.attrs[VERSION_ATTR] = version
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"{path.name}: changed while staging; retry with exclusive access.")
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def process(path, *, apply, force, hvg=HVG_COUNT):
    version = COORDINATE_VERSION.format(hvg=hvg)
    original = path.stat()
    with h5py.File(path, "r") as handle:
        obs = handle["obs"]
        if obs.attrs.get(VERSION_ATTR) == version and not force:
            return f"{path.name}: already updated with {hvg:,} HVGs"
        samples = np.asarray(read_elem(obs["sample"]))
        if any(not isinstance(sample, str) or not sample for sample in samples):
            raise ValueError(f"{path.name}: cells with missing sample IDs.")
        x = handle["X"]
        counts = sparse_dataset(x) if isinstance(x, h5py.Group) else x
        if len(samples) != counts.shape[0] or not len(samples):
            raise ValueError(f"{path.name}: inconsistent or empty sample column.")
        rng = np.random.default_rng(42)
        initial_axes, _ = np.linalg.qr(rng.standard_normal((counts.shape[1], 2)))
        neighbor_axes = rng.standard_normal((counts.shape[1], 12))
        sample_ids, codes = np.unique(samples, return_inverse=True)
        order = np.argsort(codes, kind="stable")
        groups = np.split(order, np.cumsum(np.bincount(codes))[:-1])
        coordinates = np.empty((len(samples), 2))
        reduced = approximate = limited = 0
        with tqdm(total=len(sample_ids), unit="sample", position=WORKER_POSITION,
                  desc=f"Worker {WORKER_POSITION} | {path.name}", leave=False) as progress:
            for sample_id, indices in zip(sample_ids, groups, strict=True):
                try:
                    result, genes, mode, converged = sample_coordinates(
                        counts[indices, :], initial_axes, neighbor_axes, hvg
                    )
                except Exception as error:
                    raise RuntimeError(f"{path.name}/{sample_id}: coordinate fit failed") from error
                coordinates[indices] = result
                reduced += genes < hvg
                approximate += mode == "sampled"
                limited += not converged
                progress.update(1)
            progress.refresh()
    if not np.isfinite(coordinates).all() or np.max(np.abs(coordinates)) > 10 + 1e-10:
        raise RuntimeError(f"{path.name}: invalid output coordinates.")
    if apply:
        current = path.stat()
        if (original.st_size, original.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
            raise RuntimeError(f"{path.name}: changed during fit; retry with exclusive access.")
        write_coordinates(path, coordinates, version)
    status = "updated" if apply else "checked (dry run)"
    return (f"{path.name}: {status}; {len(samples):,} cells, {len(sample_ids)} samples, "
            f"{hvg:,} HVGs requested, {reduced} samples with fewer variable genes, "
            f"{approximate} sampled fits, {limited} optimizer limits")


def init_worker(lock, positions):
    global WORKER_POSITION
    tqdm.set_lock(lock)
    WORKER_POSITION = positions.get()


def process_worker(path, apply, force, hvg):
    with threadpool_limits(limits=1, user_api="blas"):
        return process(path, apply=apply, force=force, hvg=hvg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--file", action="append", metavar="NAME",
                        help="Process only this H5AD filename; repeat to select more.")
    parser.add_argument("--apply", action="store_true",
                        help="Replace coordinates. Default: calculate and validate without writing.")
    parser.add_argument("--force", action="store_true", help="Reprocess already updated files.")
    parser.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1),
                        help="Number of files to process in parallel (default: up to 2).")
    parser.add_argument("--hvg", type=int, default=HVG_COUNT,
                        help="Maximum variable genes per sample (default: %(default)s).")
    args = parser.parse_args()
    if args.hvg < 1:
        parser.error("--hvg must be at least 1.")
    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    files = sorted(args.directory.glob("plate*_CVCL_*.h5ad"))
    if args.file:
        requested = set(args.file)
        files = [path for path in files if path.name in requested]
        if missing := requested - {path.name for path in files}:
            parser.error(f"Files not found in {args.directory}: {', '.join(sorted(missing))}")
    if not files:
        parser.error(f"No plate/cell-line H5AD files in {args.directory}.")
    failed = []
    worker_count = min(args.workers, len(files))
    context = get_context("spawn")
    lock = context.RLock()
    positions = context.SimpleQueue()
    for position in range(1, worker_count + 1):
        positions.put(position)
    tqdm.set_lock(lock)
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=context,
                             initializer=init_worker, initargs=(lock, positions)) as pool:
        jobs = {pool.submit(process_worker, path, args.apply, args.force, args.hvg): path for path in files}
        with tqdm(total=len(jobs), unit="file", desc=f"H5AD files ({worker_count} workers)") as progress:
            for job in as_completed(jobs):
                try:
                    tqdm.write(job.result())
                except Exception as error:
                    path = jobs[job]
                    failed.append(path.name)
                    tqdm.write(f"{path.name}: failed: {error}")
                finally:
                    progress.update(1)
    positions.close()
    if failed:
        raise SystemExit(f"{len(failed)} file(s) failed: {', '.join(sorted(failed))}")


if __name__ == "__main__":
    main()

