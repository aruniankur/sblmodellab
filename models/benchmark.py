"""Benchmark one user configuration with exactly ten real training updates."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = Path(__file__).resolve().parent / "benchmark_results"
STEPS = 10


def isolated_trial(cfg, options, timeout):
    """A timed-out/OOM child cannot retain memory for the next candidate."""
    base = {"dim": cfg.dim, "head_dim": cfg.head_dim, "conc_dim": cfg.conc_dim,
            "layers": cfg.layers, "heads": cfg.heads,
            "model_type": cfg.model_type, "normalization": cfg.normalization, "gene_statistics": cfg.gene_statistics, "file": cfg.file}
    try:
        cfg.validate()
    except ValueError as exc:
        return {**base, "status": "invalid", "reason": str(exc)}
    with tempfile.TemporaryDirectory(prefix="tahoe_capacity_") as temporary:
        request = Path(temporary) / "request.json"
        result = Path(temporary) / "result.json"
        request.write_text(json.dumps({"config": cfg.to_dict(), "trial": options}), encoding="utf-8")
        command = [sys.executable, "-m", "models.training.capacity", "--request", str(request),
                   "--result", str(result)]
        start = time.perf_counter()
        process = subprocess.Popen(command, cwd=str(REPO_ROOT), stdout=subprocess.PIPE,
                                   # Inherit the terminal so worker tqdm updates are visible immediately.
                                   stderr=None, text=True, encoding="utf-8", errors="replace")
        try:
            _, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return {**base, "status": "timeout", "wall_seconds": time.perf_counter() - start,
                    "reason": f"Exceeded {timeout:g}s including startup/data preparation; fit is unconfirmed"}
        except BaseException:
            process.kill()
            process.communicate()
            raise
        if process.returncode != 0 or not result.is_file():
            return {**base, "status": "error", "wall_seconds": time.perf_counter() - start,
                    "reason": f"Worker exit {process.returncode}: {(stderr or 'See worker output above.')[-2000:]}"}
        return {**base, **json.loads(result.read_text(encoding="utf-8")),
                "wall_seconds": time.perf_counter() - start}


def select_file(cfg):
    """Choose the first usable training file, or validate an explicit file."""
    from dataclasses import replace
    from models.tahoe_data import BackedFile
    from models.training.data import discover_files, targets

    records = discover_files(cfg if cfg.file else replace(cfg, mode="all"))
    for record in records:
        backed = BackedFile(record["path"])
        try:
            if backed.control_wells and targets(backed, cfg):
                return record["path"]
        finally:
            backed.close()
    raise ValueError("No usable H5AD file with DMSO context and eligible target wells")


def report_text(cfg, row):
    def metric(key, suffix=""):
        value = row.get(key)
        return "N/A" if value is None else f"{value:.4f}{suffix}"

    return "\n".join([
        "Ten-step training benchmark",
        f"Status: {row['status']} | completed: {row.get('completed_steps', 0)}/{STEPS} steps",
        f"File: {cfg.file}",
        f"Model: {cfg.model_type} | heads: {cfg.heads} | head dim: {cfg.head_dim} | "
        f"width: {cfg.dim} | layers: {cfg.layers} | batch size: {cfg.batch_size}",
        f"Precision: {cfg.amp} | device: {row.get('device', 'N/A')}",
        f"Parameters: {row.get('parameters', 'N/A')}",
        f"Training time: {metric('training_seconds', ' s')}",
        f"Mean step: {metric('seconds_per_unit', ' s')} | "
        f"min: {metric('min_step_seconds', ' s')} | max: {metric('max_step_seconds', ' s')}",
        f"Data preparation: {metric('data_seconds', ' s')} | worker wall time: {metric('wall_seconds', ' s')}",
        f"Peak allocated VRAM: {metric('peak_allocated_gb', ' GB')} | "
        f"peak reserved VRAM: {metric('peak_reserved_gb', ' GB')}",
        f"Total VRAM: {metric('total_vram_gb', ' GB')}",
        f"Final loss: {metric('loss')}",
        f"Details: {row.get('reason') or 'Completed successfully'}",
        "Timing includes the first update and optimizer-state allocation; no warmup updates.",
        "The same sampled real batch is reused for all steps. VRAM uses decimal GB.",
        "This measures one workload; other files and training settings can use more memory.",
    ]) + "\n"


def benchmark(cfg, *, output, timeout=1800.):
    from models.training.checkpoints import write_json

    cfg.validate()
    if cfg.accumulate_batches:
        raise ValueError("Benchmark requires one optimizer update per batch")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    info = {"created": datetime.now().isoformat(timespec="seconds"), "status": "running",
            "config": cfg.to_dict(), "steps": STEPS, "warmup": 0}
    write_json(output / "summary.json", info)
    try:
        row = isolated_trial(cfg, dict(steps=STEPS, warmup=0, max_vram_fraction=1., progress=True), timeout)
    except KeyboardInterrupt:
        info["status"] = "interrupted"
        write_json(output / "summary.json", info)
        raise
    info.update(status=row["status"], result=row)
    write_json(output / "summary.json", info)
    flat = {key: value for key, value in row.items() if not isinstance(value, (list, dict))}
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat))
        writer.writeheader()
        writer.writerow(flat)
    with (output / "steps.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step", "seconds", "loss"])
        for index, (seconds, loss) in enumerate(zip(row.get("step_seconds", []), row.get("step_losses", [])), 1):
            writer.writerow([index, seconds, loss])
    report = report_text(cfg, row)
    (output / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report + f"Reports saved to: {output.resolve()}")
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("full", "control"), default="full")
    parser.add_argument("--file", help="Optional training H5AD; otherwise select a usable file automatically")
    parser.add_argument("--root")
    for flag in ("heads", "head-dim", "batch-size", "layers"):
        parser.add_argument(f"--{flag}", type=int)
    parser.add_argument("--amp", choices=("off", "bf16"))
    parser.add_argument("--normalization", choices=("layernorm", "none"), default="layernorm")
    parser.add_argument("--no-gene-stats", dest="gene_statistics", action="store_false", default=True)
    for flag, default in (("query-chunk", 4096), ("readout-chunk", 16),
                          ("n-control", 512), ("n-target", 128), ("min-cells", 128)):
        parser.add_argument(f"--{flag}", type=int, default=default)
    parser.add_argument("--atom-cache")
    parser.add_argument("--timeout", type=float, default=1800., help="Worker timeout in seconds, including setup")
    parser.add_argument("--out", help="New report folder")
    return parser, parser.parse_args(argv)


def main(argv=None):
    parser, args = parse_args(argv)
    from models.run import check_environment, number
    detected_amp = check_environment()
    from models.training.config import TrainingConfig

    for key, label, default in (("heads", "number of heads", 8), ("head_dim", "head dimension", 64),
                                ("batch_size", "batch size (wells per update)", 2), ("layers", "layers", 1)):
        if getattr(args, key) is None:
            setattr(args, key, number(label, default))
    cfg = TrainingConfig(model_type=args.model, mode="single", accumulate_batches=False,
                         amp=args.amp or detected_amp,
                         **{key: getattr(args, key) for key in ("heads", "head_dim", "batch_size", "layers",
                            "query_chunk", "readout_chunk", "n_control", "n_target", "min_cells",
                            "normalization", "gene_statistics")})
    if args.root:
        cfg.root = str(Path(args.root).expanduser().resolve())
    if args.file:
        cfg.file = args.file
    if args.atom_cache:
        cfg.atom_cache = str(Path(args.atom_cache).expanduser().resolve())
    try:
        if args.timeout <= 0:
            raise ValueError("timeout must be positive")
        if cfg.model_type == "full" and not Path(cfg.atom_cache).is_file():
            raise ValueError("Chemical cache is missing; run python models/molformer_atoms.py first")
        cfg.file = select_file(cfg)
        cfg.validate()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    output = Path(args.out) if args.out else DEFAULT_RESULTS / f"benchmark_{datetime.now():%Y%m%d_%H%M%S_%f}"
    print(f"Selected file: {cfg.file}\nRunning exactly {STEPS} training steps; benchmark weights are discarded.")
    if cfg.model_type == "control":
        print("Control model has no layer stack; the layers setting has no effect.")
    row = benchmark(cfg, output=output, timeout=args.timeout)
    if row.get("completed_steps") != STEPS:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except EOFError:
        raise SystemExit("Interactive input ended; benchmark was not started.")
    except KeyboardInterrupt:
        raise SystemExit("Benchmark interrupted.")
