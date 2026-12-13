"""Interactive launcher. Dependency and GPU checks run before training imports."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check_environment():
    required = {"torch": "torch", "numpy": "numpy", "scipy": "scipy", "pandas": "pandas",
                "anndata": "anndata", "h5py": "h5py", "tqdm": "tqdm"}
    problems = []
    print("Checking training libraries:")
    for module, package in required.items():
        try:
            importlib.import_module(module)
            print(f"  {package}: OK")
        except Exception as exc:
            problems.append(package)
            print(f"  {package}: unavailable ({exc})")
    if problems:
        requirements = Path(__file__).resolve().parents[1] / "requirements-training.txt"
        raise SystemExit(f"Install the required libraries with:\n  {sys.executable} -m pip install -r {requirements}")
    import torch
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu.name}; {gpu.total_memory / 2**30:.2f} GiB ({gpu.total_memory / 1e9:.2f} GB); CUDA {torch.version.cuda}")
        amp = "bf16" if torch.cuda.is_bf16_supported() else "off"
        print(f"Training precision: {amp}")
        return amp
    print("No CUDA GPU detected. Training will use CPU and FP32 (full-size runs will be slow).")
    return "off"


def choice(prompt, options):
    print(f"\n{prompt}")
    for index, label in enumerate(options, 1):
        print(f"  {index}. {label}")
    while True:
        raw = input("Select: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw) - 1
        print(f"Enter a number from 1 to {len(options)}.")


def number(prompt, default, minimum=1):
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        try:
            value = int(raw) if raw else default
            if value >= minimum:
                return value
        except ValueError:
            pass
        print(f"Enter an integer >= {minimum}.")


def existing_runs(root):
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if p.is_dir()
                   and (p / "last.pt").is_file() and (p / "config.json").is_file()),
                  key=lambda p: p.name, reverse=True)


def main():
    amp = check_environment()
    from models.training.data import discover_files
    from models.training.config import LAST_TRAINING_PLATE, TRAINED_ROOT, VALIDATION_PLATE, TrainingConfig
    from models.training.engine import train

    action = choice("Training", ["Train a new model", "Continue an existing model"])
    if action == 1:
        runs = existing_runs(TRAINED_ROOT)
        if not runs:
            print(f"No resumable runs found in {TRAINED_ROOT}")
            return
        descriptions = []
        for run in runs:
            cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
            descriptions.append(f"{run.name} ({cfg['model_type']}, {cfg['mode']})")
        selected = runs[choice("Select a saved run", descriptions)]
        epochs = number("How many more epochs?", 10)
        saved = json.loads((selected / "config.json").read_text(encoding="utf-8"))
        batch_size = number("treatment wells per forward batch (B)", saved.get("batch_size", 2))
        train(resume=str(selected), additional_epochs=epochs, batch_size=batch_size)
        return

    model_type = ("full", "control")[choice("Model", ["Full chemical perturbation model", "Control: DMSO only"])]
    mode = ("all", "cell_line")[choice("Data", ["All eligible cell lines", "One cell line"])]
    cfg = TrainingConfig(model_type=model_type, mode=mode, amp=amp)
    print(f"Training plates 1-{LAST_TRAINING_PLATE}, validation plate {VALIDATION_PLATE}.")
    if mode == "cell_line":
        while True:
            cfg.cell_line = input("Cell-line ID (e.g. CVCL_0428): ").strip().upper()
            try:
                plates = sorted({r["plate"] for r in discover_files(cfg)})
                if VALIDATION_PLATE not in plates or not any(p <= LAST_TRAINING_PLATE for p in plates):
                    raise ValueError(f"{cfg.cell_line} needs plate {VALIDATION_PLATE} and at least one training plate")
            except ValueError as exc:
                print(exc)
                continue
            print(f"Candidate plates for {cfg.cell_line}: {plates}.")
            break
    if model_type == "control":
        print("Control has no attention stack: heads and head_dim set width/bottleneck; layers are inactive.")
    while True:
        # These are the only numerical training/model settings requested interactively.
        heads = number("number of heads", 8)
        head_dim = number("dimension per head", 64)
        cfg.set_head_shape(heads, head_dim)
        print(f"Derived dim={cfg.dim}, conc_dim={cfg.conc_dim}")
        cfg.layers = number("layers", 1, 0 if model_type == "control" else 1)
        cfg.batch_size = number("treatment wells per forward batch (B)", 2)
        cfg.batches_per_plate = number("training batches per plate per epoch (N)", cfg.batches_per_plate)
        cfg.query_chunk = number("co-expression query chunk size (0 disables chunking)", cfg.query_chunk, minimum=0)
        cfg.epochs = number("epochs", 60 if mode == "all" else 10)
        try:
            cfg.validate()
            break
        except ValueError as exc:
            print(f"Invalid configuration: {exc}")
    if model_type == "full" and not Path(cfg.atom_cache).is_file():
        raise SystemExit("Chemical cache is missing. Build it first with: python models/molformer_atoms.py")
    print("One forward/backward batch, then one optimizer update; no gradient accumulation.")
    train(cfg)


if __name__ == "__main__":
    try:
        main()
    except EOFError:
        raise SystemExit("Interactive input ended; no further training was started.")
    except KeyboardInterrupt:
        raise SystemExit("Cancelled.")
