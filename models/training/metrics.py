"""Parameter groups and one durable CSV row per backward pass."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

# CSV is text: limit gradient display precision without changing training tensors.
GRADIENT_DECIMAL_PLACES = 8


def parameter_group(name):
    parts = name.split(".")
    return f"layer{parts[1]}.{parts[2]}" if parts[0] == "layers" else parts[0]


def parameter_counts(model):
    groups = {}
    for name, parameter in model.named_parameters():
        key = parameter_group(name)
        groups[key] = groups.get(key, 0) + parameter.numel()
    return groups


def gradient_norms(model, groups):
    """Report gradient norms before clipping."""
    squared = {key: 0.0 for key in groups}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach().float()
        norm2 = float(grad.square().sum())
        squared[parameter_group(name)] += norm2
    norms = {key: math.sqrt(value) for key, value in squared.items()}
    return norms, math.sqrt(sum(squared.values()))


class PassLog:
    def __init__(self, path, groups, committed_passes=0, diagnostics=()):
        self.path = Path(path)
        self.fields = ["epoch", "unit", "optimizer_step", "backward_pass", "batch_size", "batch_samples", "file", "plate", "cell_line", "control_sample",
                       "target_sample", "drug", "dose", "loss", "i_mean_loss", "t_mean_loss", "grad_total",
                       "seconds", "peak_vram_gb"] + [f"grad_{key}" for key in groups]
        self.norm_fields = {"grad_total", "grad_total_post_clip", *(f"grad_{key}" for key in groups)}
        original_fields = self.fields.copy()
        self.fields.extend(diagnostics)
        if self.path.exists():
            # Drop rows newer than the checkpoint after a crash. Never duplicate steps.
            tmp = self.path.with_suffix(".csv.tmp")
            with self.path.open(newline="", encoding="utf-8") as src, tmp.open("w", newline="", encoding="utf-8") as dst:
                reader = csv.DictReader(src)
                if reader.fieldnames not in (original_fields, self.fields):
                    raise ValueError("CSV schema differs from saved model parameter groups")
                writer = csv.DictWriter(dst, fieldnames=self.fields)
                writer.writeheader()
                for row in reader:
                    if int(row["backward_pass"]) <= committed_passes:
                        writer.writerow(row)
            os.replace(tmp, self.path)
        self.fh = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.fh, fieldnames=self.fields)
        if self.path.stat().st_size == 0:
            self.writer.writeheader()
            self.fh.flush()

    def write(self, values):
        values = {key: (format(value, f".{GRADIENT_DECIMAL_PLACES}f")
                        if key in self.norm_fields and isinstance(value, (int, float)) else value)
                  for key, value in values.items()}
        self.writer.writerow(values)
        self.fh.flush()

    def close(self):
        self.fh.close()
