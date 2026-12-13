"""Shared full-grid and single-file training engine for both architectures."""
from __future__ import annotations

import copy
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from models.expression_features import GENE_STAT_NAMES
from models.tahoe_data import FileCache
from models.training.baselines import SampleBaselineCache, sample_baseline_losses
from models.training.checkpoints import (SCHEMA_VERSION, create_run, load_checkpoint, restore_rng,
                                          save_checkpoint, write_json)
from models.training.config import TrainingConfig
from models.training.data import (DataPlan, epoch_units, make_plan, sample_example,
                                  targets, validation_units)
from models.training.gradient_monitor import GradientMonitor
from models.training.metrics import PassLog, parameter_counts
from models.training.modeling import create_model, load_chemistry, losses_for_batch, optimizer_step


def device_for(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.amp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16. Use --amp off")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return device


def checked_file(cache, record, plan):
    backed = cache.get(record["path"])
    if backed.n_vars != plan.n_genes or backed._adata.var_names.astype(str).tolist() != plan.gene_names:
        raise ValueError(f"Gene vocabulary changed: {record['path']}")
    return backed


def evaluate(model, store, plan, cfg, device, cache):
    """Fixed-seed held-out score, or a reconstruction probe for control/single runs."""
    records = validation_units(plan, cfg)
    label = "validation"
    if not records:
        if cfg.model_type == "full" and cfg.mode == "all":
            return None, "validation"
        # These are training-file probes, deliberately not labeled generalization.
        records = plan.files[:min(4, len(plan.files))]
        label = "reconstruction_probe"
    rng = np.random.default_rng(cfg.seed + 100_000)
    losses = []
    model.eval()
    try:
        with torch.no_grad():
            for record in tqdm(records, desc=label.replace("_", " "), leave=False, unit="file"):
                backed = checked_file(cache, record, plan)
                wells = targets(backed, cfg)
                picks = rng.permutation(len(wells))[:min(cfg.batches_per_unit, len(wells))]
                cell_line_id = plan.cell_line_ids[record["cell_line"]]
                examples = [sample_example(backed, wells[int(pick)].sample, cfg, rng, index,
                                           cell_line_id=cell_line_id)
                            for index, pick in enumerate(picks)]
                for offset in range(0, len(examples), cfg.batch_size):
                    losses.extend(losses_for_batch(model, examples[offset:offset + cfg.batch_size],
                                                   cfg, device, store).cpu().tolist())
    finally:
        model.train()
    return float(np.mean(losses)) if losses else None, label


def dry_run(cfg):
    cfg.validate()
    plan = make_plan(cfg)
    store = load_chemistry(cfg)
    cache = FileCache(1)
    try:
        record = plan.training_files()[0]
        backed = cache.get(record["path"])
        wells = targets(backed, cfg)
        cell_line_id = plan.cell_line_ids[record["cell_line"]]
        examples = [sample_example(backed, well.sample, cfg, np.random.default_rng(cfg.seed + i), i,
                                   cell_line_id=cell_line_id)
                    for i, well in enumerate(wells[:cfg.batch_size])]
        print(f"Usable files: {len(plan.files)}; train lines: {len(plan.train_lines)}; held out: {plan.val_lines}")
        if plan.heldout_plates:
            print(f"Training plates {sorted({r['plate'] for r in plan.training_files()})}; "
                  f"validation plates {plan.heldout_plates}")
        print(f"B={len(examples)}; genes={plan.n_genes}; control={tuple(torch.stack([e.control for e in examples]).shape)}; "
              f"target={tuple(torch.stack([e.target for e in examples]).shape)}; "
              f"coords={tuple(torch.stack([e.coords for e in examples]).shape)}")
        if store is not None:
            chem, mask = store.collate([e.drug for e in examples], [e.concentration for e in examples], mode=cfg.chem_tokens)
            print(f"chem={tuple(chem.shape)}; mask={tuple(mask.shape)}; drugs={[e.drug for e in examples]}")
        else:
            print("DMSO-only: no chemical cache or chemical tensors")
    finally:
        cache.close()


def train(cfg=None, *, resume="", additional_epochs=None, grad_clip=None, batch_size=None):
    """Start a fresh run, or restore the saved configuration and add epochs.

    A unit ends with one optimizer update. Checkpoints are written only at unit
    boundaries, so accumulated gradients never need to be serialized. Following
    an interruption, resume replays only work newer than the last checkpoint.
    """
    state = None
    if resume:
        run_dir, state = load_checkpoint(resume)
        cfg = TrainingConfig(**state["config"])
        # Keep the saved architecture, but use the current requested clipping policy.
        cfg.grad_clip = TrainingConfig().grad_clip if grad_clip is None else grad_clip
        if additional_epochs is None or additional_epochs <= 0:
            raise ValueError("Specify a positive number of additional epochs")
        progress = state["progress"]
        if batch_size is not None:
            if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
                raise ValueError("batch_size must be a positive integer")
            cfg.batch_size = batch_size
            if progress["units"] is not None:
                done = progress["units"][:progress["cursor"]]
                pending = progress["units"][progress["cursor"]:]
                progress["units"] = done + [{**unit, "samples": unit["samples"][i:i + batch_size],
                    **({"selected_controls": unit["selected_controls"][i:i + batch_size]} if "selected_controls" in unit else {}),
                    **({"chemical_classes": unit["chemical_classes"][i:i + batch_size]} if "chemical_classes" in unit else {})}
                    for unit in pending for i in range(0, len(unit["samples"]), batch_size)]

        # An incomplete current epoch counts as the first additional epoch.
        cfg.epochs = progress["epoch"] + additional_epochs
        plan = DataPlan.from_dict(state["plan"])
        info = copy.deepcopy(state["info"])
    else:
        if cfg is None:
            raise ValueError("A new run requires configuration")
        cfg.validate()
        cfg.root = str(Path(cfg.root).expanduser().resolve())
        cfg.atom_cache = str(Path(cfg.atom_cache).expanduser().resolve())
        if cfg.file:
            candidate = Path(cfg.file).expanduser()
            if not candidate.is_file():
                candidate = Path(cfg.root) / candidate
            cfg.file = str(candidate.resolve())
        run_dir = create_run(cfg.model_type)
        info = {"schema_version": SCHEMA_VERSION, "run": run_dir.name,
                "created": datetime.now().isoformat(timespec="seconds"),
                "status": "indexing", "config": cfg.to_dict(), "epochs": []}
        write_json(run_dir / "info.json", info)
        try:
            plan = make_plan(cfg)
        except BaseException as exc:
            info.update(status="failed", error=str(exc))
            write_json(run_dir / "info.json", info)
            raise
        progress = {"epoch": 0, "cursor": 0, "units": None, "optimizer_step": 0,
                    "backward_pass": 0, "loss_sum": 0.0, "passes_in_epoch": 0,
                    "best_score": None}
    try:
        cfg.validate()
        device = device_for(cfg)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        store = load_chemistry(cfg)
        chem_dim = store.dim + 1 if store is not None else None
        model = create_model(cfg, plan.n_genes, chem_dim, num_cell_lines=len(plan.cell_line_ids)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        if state is not None:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            restore_rng(state, rng)
        groups = parameter_counts(model)
        info.update(schema_version=SCHEMA_VERSION, status="running", config=cfg.to_dict(), data=plan.to_dict(),
                    model={"n_genes": plan.n_genes, "chem_dim": chem_dim,
                           "parameters": groups, "parameter_total": sum(groups.values()),
                           "uses_attention_stack": cfg.model_type == "full",
                           "normalization": "rmsnorm" if cfg.model_type == "full" else cfg.normalization,
                           "attention_normalization": cfg.model_type == "full",
                           "ffn_multiplier": cfg.ffn_multiplier if cfg.model_type == "full" else None,
                           "gene_residual": cfg.model_type == "control" and cfg.gene_residual,
                           "gene_statistics": list(GENE_STAT_NAMES) if cfg.model_type == "control" and cfg.gene_statistics else []},
                    device=str(device), target_epochs=cfg.epochs,
                    batching={"forward_batch_size": cfg.batch_size,
                              "checkpoint_layers": cfg.model_type == "full" and cfg.checkpoint_layers})
        write_json(run_dir / "info.json", info)
        write_json(run_dir / "config.json", cfg.to_dict())
        print(f"Run: {run_dir}\nModel: {cfg.model_type}; mode: {cfg.mode}; "
              f"train cell lines: {len(plan.train_lines)}; validation lines: {plan.val_lines}; "
              f"genes: {plan.n_genes}; parameters: {sum(groups.values()):,}; normalization: {info['model']['normalization']}; "
              f"forward batch size: {cfg.batch_size}")
        if plan.heldout_plates:
            print(f"Training plates {sorted({r['plate'] for r in plan.training_files()})}; "
                  f"validation plates {plan.heldout_plates}")
        if cfg.mode != "single":
            training_files = len(plan.training_files())
            planned_updates = training_files * cfg.batches_per_plate
            if cfg.max_units_per_epoch:
                planned_updates = min(planned_updates, cfg.max_units_per_epoch)
            print(f"{training_files} eligible training files; {planned_updates} updates per epoch. "
                  f"{cfg.batches_per_plate} training batch(es) per eligible plate and cell line.")
        if cfg.model_type == "control":
            print("DMSO-only reconstruction. Head sizing sets width/bottleneck; layers/dropout are inactive.")
        cache = FileCache(cfg.file_cache)
        sample_cache = SampleBaselineCache(run_dir.parent / ".sample_baselines", cfg.file_cache)
        monitor = GradientMonitor(model, groups, progress.setdefault("gradient_monitor", {}))
        log = PassLog(run_dir / "log.csv", groups, progress["backward_pass"], monitor.fields)

    except BaseException as exc:
        info.update(status="failed", error=str(exc))
        write_json(run_dir / "info.json", info)
        raise

    def save(name="last.pt"):
        save_checkpoint(run_dir / name, model, optimizer, cfg, plan, progress, rng, info)

    # A fresh run is resumable even if the first unit fails or is interrupted.
    if state is None:
        save()
    model.train()
    stopped = False
    started_steps = progress["optimizer_step"]
    epoch_bar = tqdm(total=cfg.epochs, initial=progress["epoch"], desc="Epochs", unit="epoch")
    try:
        while progress["epoch"] < cfg.epochs:
            epoch_start = time.perf_counter()
            if progress["units"] is None:
                progress["units"] = epoch_units(plan, cfg, rng, progress.setdefault("sampler_state", {}))
            units = progress["units"]
            remaining = units[progress["cursor"]:]
            with tqdm(total=len(units), initial=progress["cursor"],
                      desc=f"Epoch {progress['epoch'] + 1} backward passes", unit="pass", leave=False) as bar:
                for unit in remaining:
                    backed = checked_file(cache, unit, plan)
                    cell_line_id = plan.cell_line_ids[unit["cell_line"]]
                    summaries = sample_cache.get(backed)
                    start = time.perf_counter()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    samples = unit["samples"]
                    controls = unit.get("selected_controls") or [
                        backed.control_wells[i % len(backed.control_wells)].sample
                        for i in range(len(samples))
                    ]
                    examples = [sample_example(backed, sample, cfg, rng, control_sample=control,
                                               cell_line_id=cell_line_id)
                                for sample, control in zip(samples, controls, strict=True)]
                    baselines = [sample_baseline_losses(example.target, summaries[control],
                                                         summaries[sample], cfg.scale_exponent)
                                 for example, control, sample in zip(examples, controls, samples, strict=True)]
                    try:
                        values, norms, grad_total, diagnostics = optimizer_step(
                            model, optimizer, examples, cfg, device, store, groups, monitor=monitor
                        )
                    except FloatingPointError as exc:
                        raise FloatingPointError(f"{exc}: {unit['path']} / {samples}") from exc
                    value = float(np.mean(values))
                    input_baseline = float(np.mean([item[0] for item in baselines]))
                    target_losses = [item[1] for item in baselines if item[1] is not None]
                    target_baseline = float(np.mean(target_losses)) if target_losses else None
                    progress["backward_pass"] += 1
                    progress["passes_in_epoch"] += len(examples)
                    progress["loss_sum"] += sum(values)
                    details = [{"control_sample": control,
                                "chemical_class": plan.chemical_classes.get(example.drug),
                                "target_sample": sample, "drug": example.drug,
                                "dose": example.concentration, "loss": loss, "i_mean_loss": baseline_losses[0],
                                "t_mean_loss": baseline_losses[1]}
                               for control, sample, example, loss, baseline_losses in
                               zip(controls, samples, examples, values, baselines, strict=True)]
                    doses = {example.concentration for example in examples}
                    log.write({"epoch": progress["epoch"] + 1, "unit": progress["cursor"] + 1,
                               "optimizer_step": progress["optimizer_step"] + 1,
                               "backward_pass": progress["backward_pass"], "batch_size": len(examples),
                               "batch_samples": json.dumps(details), "file": Path(unit["path"]).name,
                               "plate": unit["plate"], "cell_line": unit["cell_line"],
                               "control_sample": " | ".join(controls), "target_sample": " | ".join(samples),
                               "drug": " | ".join(example.drug for example in examples),
                               "dose": next(iter(doses)) if len(doses) == 1 else "", "loss": value,
                               "i_mean_loss": input_baseline, "t_mean_loss": target_baseline,
                               "grad_total": grad_total,
                               "seconds": time.perf_counter() - start,
                               "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0,
                               **{f"grad_{key}": norm for key, norm in norms.items()}, **diagnostics})
                    bar.update()
                    bar.set_postfix(loss=f"{value:.4f}", i_mean_loss=f"{input_baseline:.4f}",
                                    t_mean_loss=f"{target_baseline:.4f}" if target_baseline is not None else "n/a",
                                    grad=f"{grad_total:.2e}", file=Path(unit["path"]).stem)
                    progress["optimizer_step"] += 1
                    progress["cursor"] += 1
                    if cfg.save_every and progress["optimizer_step"] % cfg.save_every == 0:
                        save()
                    if (cfg.max_steps and progress["optimizer_step"] - started_steps >= cfg.max_steps
                            and progress["cursor"] < len(units)):
                        stopped = True
                        break
            if stopped:
                # Mid-epoch position, sampler state and CSV rows are committed together.
                save()
                break
            score, label = evaluate(model, store, plan, cfg, device, cache)
            train_loss = progress["loss_sum"] / max(1, progress["passes_in_epoch"])
            info["epochs"].append({"epoch": progress["epoch"] + 1, "train_loss": train_loss,
                                   label: score, "seconds": time.perf_counter() - epoch_start,
                                   "optimizer_step": progress["optimizer_step"],
                                   "backward_pass": progress["backward_pass"]})
            improved = score is not None and (progress["best_score"] is None or score < progress["best_score"])
            if improved:
                progress["best_score"] = score
            progress.update(epoch=progress["epoch"] + 1, cursor=0, units=None, loss_sum=0.0,
                            passes_in_epoch=0)
            save()
            if improved:
                save("best.pt")
            write_json(run_dir / "info.json", info)
            tqdm.write(f"Epoch {progress['epoch']}: train={train_loss:.5f}, {label}={score}")
            epoch_bar.update()
            if cfg.max_steps and progress["optimizer_step"] - started_steps >= cfg.max_steps:
                stopped = progress["epoch"] < cfg.epochs
                break
        info["status"] = "stopped" if stopped else "finished"
    except KeyboardInterrupt:
        # A backward pass can be interrupted halfway through a unit. Preserve the
        # last completed checkpoint rather than saving partially updated state.
        info["status"] = "interrupted"
        tqdm.write("Interrupted. Resume last.pt; work since its last save will be replayed.")
    except BaseException as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        info["updated"] = datetime.now().isoformat(timespec="seconds")
        write_json(run_dir / "info.json", info)
        log.close()
        cache.close()
        epoch_bar.close()
    return run_dir
