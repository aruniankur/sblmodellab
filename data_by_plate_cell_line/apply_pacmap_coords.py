"""
Apply each cell line's fitted PaCMAP + StandardScaler to every cell of every plate file,
overwriting ONLY obs['coord_1'] and obs['coord_2'] in place.

Behaviour
---------
* All files matching plate*_CVCL_*.h5ad under ROOT (plates 1-14, all cell lines).
* Cell lines in SKIP_CELL_LINES -> both coords set to NaN for every cell.
* Otherwise the cell line's pacmap_by_cell_line/<CVCL>/pacmap_pipeline.pkl is loaded
  (reducer + scaler) and each unique obs['sample'] is transformed separately:
      normalize_total(1e4) -> log1p -> reducer.transform -> scaler.transform
  Samples with fewer than --min-cells cells get NaN and are not transformed.
* Nothing else is modified: no other obs column, no var/X/layers/obsm/uns, no new file,
  no cell/gene filtering, no re-ordering.

Usage
-----
    python apply_pacmap_coords.py --dry-run                     # report only, no writes
    python apply_pacmap_coords.py --file plate13_CVCL_1517.h5ad # one file
    python apply_pacmap_coords.py --all                         # all 700 files
    python apply_pacmap_coords.py --all --min-cells 10 --force
"""
import argparse
import csv
import gc
import glob
import os
import re
import sys
import time
import traceback

import h5py
import joblib
import numpy as np
import pacmap
import scanpy as sc
from scipy import sparse
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = r"H:\mtp\Tahoe_100M_new\data_by_plate_cell_line"
PIPE_DIR = os.path.join(ROOT, "pacmap_by_cell_line")
SKIP_CELL_LINES = {"CVCL_1531", "CVCL_1571"}
SEED = 0
STATUS_PATH = os.path.join(ROOT, "_coord_update_status.csv")

# transform() uses the module-global random state; the unpickled reducer never runs __init__
try:
    import pacmap.pacmap as _pm
    _pm._RANDOM_STATE = SEED
except Exception:
    pass


# ----------------------------------------------------------------------------- h5ad helpers
def read_col(g):
    """Read an h5ad column stored as dataset / categorical / nullable array."""
    if isinstance(g, h5py.Dataset):
        a = g[:]
        return np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)
    if "codes" in g:  # categorical
        return read_col(g["categories"])[g["codes"][:]]
    if "values" in g:  # nullable: mask True == missing
        vals = read_col(g["values"])
        mask = g["mask"][:]
        if not mask.any():
            return vals
        out = np.empty(len(mask), dtype=object)
        out[~mask] = vals
        out[mask] = None
        return out
    raise TypeError(f"unknown column layout: {list(g.keys())}")


def read_csr_rows(h, row_idx, n_genes):
    """Read selected (sorted, unique) rows of a CSR-encoded /X into a new csr_matrix."""
    indptr = h["X/indptr"][:].astype(np.int64)
    n = len(indptr) - 1
    if len(row_idx) == 0:
        return sparse.csr_matrix((0, n_genes), dtype=np.float32)
    if row_idx[-1] > n:
        raise ValueError("row index out of range")

    breaks = np.where(np.diff(row_idx) != 1)[0] + 1
    runs = np.split(row_idx, breaks)

    data_parts, ind_parts, len_parts = [], [], []
    for run in runs:
        a, b = int(run[0]), int(run[-1]) + 1
        s, e = int(indptr[a]), int(indptr[b])
        data_parts.append(h["X/data"][s:e])
        ind_parts.append(h["X/indices"][s:e])
        len_parts.append(np.diff(indptr[a:b + 1]))

    data = np.concatenate(data_parts).astype(np.float32, copy=False)
    indices = np.concatenate(ind_parts)
    row_lens = np.concatenate(len_parts)
    new_indptr = np.concatenate(([0], np.cumsum(row_lens))).astype(np.int64)
    return sparse.csr_matrix((data, indices, new_indptr), shape=(len(row_idx), n_genes))


def parse_name(path):
    m = re.match(r"plate(\d+)_(CVCL_[^.]+)\.h5ad$", os.path.basename(path))
    if not m:
        raise ValueError(f"cannot parse plate/cell line from {path}")
    return int(m.group(1)), m.group(2)


def sample_codes_and_categories(h):
    g = h["obs"]["sample"]
    if isinstance(g, h5py.Dataset):
        vals = read_col(g)
        cats, codes = np.unique(vals, return_inverse=True)
        return codes.astype(np.int64), cats
    cats = read_col(g["categories"])
    return g["codes"][:].astype(np.int64), cats


def write_coords(ds1, ds2, a1, a2):
    ds1[:] = a1.astype(ds1.dtype, copy=False)
    ds2[:] = a2.astype(ds2.dtype, copy=False)


# ----------------------------------------------------------------------------- transform
def transform_sample(reducer, scaler, Xs):
    """Exactly the notebook flow for one sample."""
    ad = sc.AnnData(Xs)
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    Xd = ad.X.toarray()
    del ad
    Y = reducer.transform(Xd)
    del Xd
    Y = scaler.transform(Y)
    return Y


def process_file(path, min_cells, dry_run, pipeline_cache, progress=True):
    plate, cell_line = parse_name(path)
    t0 = time.time()
    res = dict(file=os.path.basename(path), plate=plate, cell_line=cell_line,
               status="", n_cells=0, n_samples=0, n_transformed=0,
               n_nan_samples=0, n_nan_cells=0, sample_errors=0,
               seconds=0.0, timestamp="", error="")

    with h5py.File(path, "r" if dry_run else "r+") as h:
        obs = h["obs"]
        if "coord_1" not in obs or "coord_2" not in obs:
            res["status"] = "missing_coord_cols"
            return res
        ds1, ds2 = obs["coord_1"], obs["coord_2"]
        n_obs = int(ds1.shape[0])
        res["n_cells"] = n_obs

        # sanity: filename cell line should agree with obs
        if "cell_line_id" in obs:
            ids = {str(v) for v in np.unique(read_col(obs["cell_line_id"]))}
            if ids and cell_line not in ids:
                res["status"] = "cell_line_mismatch"
                res["error"] = f"filename={cell_line} obs={sorted(ids)[:5]}"
                return res

        a1 = np.full(n_obs, np.nan, dtype=np.float32)
        a2 = np.full(n_obs, np.nan, dtype=np.float32)

        # ---- excluded cell lines: NaN everywhere
        if cell_line in SKIP_CELL_LINES:
            res.update(status="nan_excluded", n_nan_cells=n_obs)
            if not dry_run:
                write_coords(ds1, ds2, a1, a2)
            res["seconds"] = round(time.time() - t0, 1)
            return res

        pkl = os.path.join(PIPE_DIR, cell_line, "pacmap_pipeline.pkl")
        if not os.path.exists(pkl):
            res["status"] = "missing_pipeline"
            return res

        if cell_line not in pipeline_cache:
            pipeline_cache[cell_line] = joblib.load(pkl)
        pipe = pipeline_cache[cell_line]
        reducer, scaler = pipe["reducer"], pipe["scaler"]

        codes, cats = sample_codes_and_categories(h)
        uniq = np.unique(codes)
        res["n_samples"] = int(len(uniq))

        n_genes = (int(h["X"].attrs["shape"][1]) if isinstance(h["X"], h5py.Group)
                   else int(h["X"].shape[1]))

        sample_bar = tqdm(
            uniq, desc=f"  {os.path.basename(path)[:30]}", unit="sample",
            leave=False, disable=not progress, dynamic_ncols=True, file=sys.stdout,
        )
        for c in sample_bar:
            idx = np.flatnonzero(codes == c)
            if len(idx) < min_cells:
                res["n_nan_samples"] += 1
                res["n_nan_cells"] += len(idx)
                sample_bar.set_postfix(ok=res["n_transformed"], nan=res["n_nan_samples"],
                                       cells=len(idx))
                continue
            try:
                if isinstance(h["X"], h5py.Group):
                    Xs = read_csr_rows(h, idx, n_genes)
                else:
                    Xs = sparse.csr_matrix(h["X"][idx, :].astype(np.float32))
                Y = transform_sample(reducer, scaler, Xs)
                del Xs
                a1[idx] = Y[:, 0]
                a2[idx] = Y[:, 1]
                del Y
                res["n_transformed"] += 1
            except Exception as e:
                res["sample_errors"] += 1
                res["n_nan_samples"] += 1
                res["n_nan_cells"] += len(idx)
                sample_bar.write(f"    sample error {cell_line} plate{plate} sample={cats[c]}: "
                                 f"{type(e).__name__}: {e}")
                traceback.print_exc()
            finally:
                gc.collect()
            sample_bar.set_postfix(ok=res["n_transformed"], nan=res["n_nan_samples"])

        if not dry_run:
            write_coords(ds1, ds2, a1, a2)

    res["status"] = "ok" if res["sample_errors"] == 0 else "ok_with_errors"
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ----------------------------------------------------------------------------- status / main
FIELDS = ["file", "plate", "cell_line", "status", "n_cells", "n_samples",
          "n_transformed", "n_nan_samples", "n_nan_cells", "sample_errors",
          "seconds", "timestamp", "error"]


def append_status(row):
    exists = os.path.exists(STATUS_PATH)
    row = dict(row)
    row["timestamp"] = row.get("timestamp") or time.strftime("%Y-%m-%d %H:%M:%S")
    with open(STATUS_PATH, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def load_done():
    done = set()
    if os.path.exists(STATUS_PATH):
        with open(STATUS_PATH) as fh:
            for r in csv.DictReader(fh):
                if r.get("status") in {"ok", "ok_with_errors", "nan_excluded"}:
                    done.add(r["file"])
    return done


def _worker_task(args):
    """Top-level worker: process one file in its own process (no shared cache)."""
    path, min_cells, dry_run, progress = args
    try:
        return process_file(path, min_cells, dry_run, {}, progress=progress)
    except Exception as e:
        return {"file": os.path.basename(path), "status": "error",
                "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


def report(bar, r):
    bar.set_postfix(file=str(r.get("file", ""))[:24], status=r.get("status", ""))
    if r.get("status") == "error" and r.get("traceback"):
        bar.write(r["traceback"])
    bar.write(f"[{r.get('file','?')}] {r.get('status','?')} | cells={r.get('n_cells','')} "
              f"samples={r.get('n_samples','')} transformed={r.get('n_transformed','')} "
              f"nan_samples={r.get('n_nan_samples','')} ({r.get('n_nan_cells','')} cells) "
              f"{r.get('seconds','')}s")


def run_sequential(todo, args, progress):
    cache = {}
    bar = tqdm(todo, desc="files (1 worker)", unit="file", disable=not progress,
               dynamic_ncols=True, file=sys.stdout)
    for path in bar:
        try:
            r = process_file(path, args.min_cells, args.dry_run, cache, progress=progress)
            if not args.dry_run:
                append_status(r)
            report(bar, r)
        except Exception as e:
            bar.write(f"ERROR {os.path.basename(path)}: {type(e).__name__}: {e}")
            traceback.print_exc()
            if not args.dry_run:
                append_status({"file": os.path.basename(path), "status": "error",
                               "error": f"{type(e).__name__}: {e}"})


def run_parallel(todo, args, progress):
    bar = tqdm(total=len(todo), desc=f"files ({args.workers} workers)", unit="file",
               disable=not progress, dynamic_ncols=True, file=sys.stdout)
    tasks = [(p, args.min_cells, args.dry_run, False) for p in todo]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_worker_task, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            try:
                r = fut.result()
            except Exception as e:
                p = futures[fut]
                r = {"file": os.path.basename(p), "status": "error",
                     "error": f"{type(e).__name__}: {e}"}
            if not args.dry_run:
                append_status(r)
            bar.update(1)
            report(bar, r)
    bar.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--file", default=None, help="one file (path or basename)")
    ap.add_argument("--min-cells", type=int, default=10,
                    help="samples with fewer cells get NaN (default 10)")
    ap.add_argument("--dry-run", action="store_true", help="report only, never write")
    ap.add_argument("--force", action="store_true", help="ignore the status log and redo")
    ap.add_argument("--no-progress", action="store_true", help="disable tqdm progress bars")
    ap.add_argument("--workers", type=int, default=1,
                    help="number of worker processes, one file per task (default 1)")
    args = ap.parse_args()

    if args.file:
        p = args.file
        if not os.path.isabs(p):
            p = os.path.join(ROOT, p)
        todo = [p]
    elif args.all:
        todo = sorted(glob.glob(os.path.join(ROOT, "plate*_CVCL_*.h5ad")))
    else:
        ap.error("pass --all or --file")

    done = set() if (args.force or args.dry_run) else load_done()
    todo = [p for p in todo if os.path.basename(p) not in done]
    print(f"files to process: {len(todo)} | min_cells={args.min_cells} | "
          f"dry_run={args.dry_run} | workers={args.workers}", flush=True)

    t_start = time.time()
    progress = not args.no_progress
    if args.workers > 1 and len(todo) > 1:
        run_parallel(todo, args, progress)
    else:
        run_sequential(todo, args, progress)
    print(f"ALL DONE in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    main()
