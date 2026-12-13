"""CPU sample-expression summaries shared across training runs."""
from collections import OrderedDict
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from models.tahoe_data import library_scale


class SampleBaselineCache:
    def __init__(self, directory, max_files):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_files = max_files
        self.loaded = OrderedDict()

    def get(self, backed):
        source = Path(backed.path).resolve()
        stamp = source.stat()
        key = (str(source), stamp.st_size, stamp.st_mtime_ns)
        if key in self.loaded:
            self.loaded.move_to_end(key)
            return self.loaded[key]

        digest = hashlib.sha256(json.dumps((1, *key)).encode()).hexdigest()
        path = self.directory / f"{source.stem}-{digest}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                samples, counts, sums = saved["samples"], saved["counts"], saved["sums"]
        else:
            print(f"Building sample baselines for {source.name}", flush=True)
            samples = np.array([well.sample for well in backed.wells])
            counts = np.array([well.n_cells for well in backed.wells], dtype=np.int64)
            sums = np.empty((len(samples), backed.n_vars), dtype=np.float32)
            for index, well in enumerate(backed.wells):
                total = np.zeros(backed.n_vars, dtype=np.float64)
                for start in range(0, well.n_cells, 256):
                    block = backed.read_sorted_csr(well.rows[start:start + 256])
                    block.sum_duplicates()
                    scale = library_scale(np.asarray(block.sum(axis=1)).ravel())
                    block.data *= np.repeat(scale, np.diff(block.indptr))
                    np.log1p(block.data, out=block.data)
                    total += np.asarray(block.astype(np.float64).sum(axis=0)).ravel()
                sums[index] = total
            final_stamp = source.stat()
            if (final_stamp.st_size, final_stamp.st_mtime_ns) != key[1:]:
                raise RuntimeError(f"Source changed while building sample baselines: {source}")
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".npz", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                np.savez(temporary, samples=samples, counts=counts, sums=sums)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

        summaries = {str(sample): (int(count), total)
                     for sample, count, total in zip(samples, counts, sums, strict=True)}
        self.loaded[key] = summaries
        if len(self.loaded) > self.max_files:
            self.loaded.popitem(last=False)
        return summaries


def sample_baseline_losses(target, control_summary, target_summary, scale_exponent):
    """Score the full DMSO sample and the leave-one-out target sample on CPU."""
    observed = target.detach().numpy().reshape(-1).astype(np.float64)
    scale = observed.size ** scale_exponent
    control_count, control_total = control_summary
    target_count, target_total = target_summary
    control_delta = control_total.astype(np.float64) / control_count - observed
    input_loss = float(np.square(control_delta).sum() / scale)
    target_loss = None
    if target_count > 1:
        target_delta = (target_total - target_count * observed) / (target_count - 1)
        target_loss = float(np.square(target_delta).sum() / scale)
    return input_loss, target_loss
