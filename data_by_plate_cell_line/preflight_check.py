"""Preflight: verify gene order/identity across all h5ad files, and report DMSO counts."""
import glob, os, hashlib, json
import h5py
import numpy as np
import pandas as pd

ROOT = r"H:\mtp\Tahoe_100M_new\data_by_plate_cell_line"

def read_col(g):
    if isinstance(g, h5py.Dataset):
        a = g[:]
        return np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)
    if "codes" in g:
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

files = sorted(glob.glob(os.path.join(ROOT, "plate*_CVCL_*.h5ad")))
print(f"files: {len(files)}", flush=True)

fps = {}
gene_names = None
for i, f in enumerate(files, 1):
    with h5py.File(f, "r") as h:
        v = h["var"]
        col = "gene_name" if "gene_name" in v else v.attrs.get("_index", "_index")
        names = read_col(v[col])
        if gene_names is None:
            gene_names = names
        fp = hashlib.md5("\x00".join(map(str, names)).encode()).hexdigest()
        fps.setdefault(fp, []).append(os.path.basename(f))
    if i % 100 == 0:
        print(f"  {i}/{len(files)}", flush=True)

print(f"distinct gene-set fingerprints: {len(fps)}")
for fp, fl in fps.items():
    print(f"  {fp}  n_files={len(fl)}  example={fl[0]}")
print("n_genes:", len(gene_names))
print("first genes:", list(gene_names[:8]))
print("last genes:", list(gene_names[-5:]))
print("any None:", any(x is None for x in gene_names), "| unique:", len(set(gene_names)))

# DMSO counts on plates 1-12 for the 48 lines
df = pd.read_csv(os.path.join(ROOT, "_cell_counts_per_file.csv"))
skip = ["CVCL_1531", "CVCL_1571"]
d = df[(df.plate <= 12) & (~df.cell_line.isin(skip))]
agg = d.groupby("cell_line").agg(dmso=("dmso", "sum"), total=("total", "sum"), plates=("plate", "nunique"))
print("\n48 lines, plates 1-12: min dmso", int(agg.dmso.min()), "max", int(agg.dmso.max()),
      "sum", int(agg.dmso.sum()), "| all have 12 plates:", bool((agg.plates == 12).all()))

out = {
    "n_files": len(files),
    "n_genes": len(gene_names),
    "gene_fingerprints": {k: len(v) for k, v in fps.items()},
    "genes_identical": len(fps) == 1,
    "gene_fingerprint": next(iter(fps)),
    "first_genes": list(gene_names[:8]),
}
with open(os.path.join(ROOT, "_preflight.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print("\nwrote _preflight.json")
