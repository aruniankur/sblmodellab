"""Experiment indexing and sampling. One example always belongs to one file."""
from __future__ import annotations

import csv
import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from models.tahoe_data import BackedFile, build_example, build_file_index
from models.training.config import LAST_TRAINING_PLATE, VALIDATION_PLATE


@dataclass
class DataPlan:
    files: list[dict]
    train_lines: list[str]
    val_lines: list[str]
    n_genes: int
    gene_names: list[str]
    chemical_classes: dict = field(default_factory=dict)
    class_mapping_hash: str = ""
    cell_line_ids: dict[str, int] = field(default_factory=dict)
    heldout_plates: list[int] = field(default_factory=list)

    def __post_init__(self):
        lines = sorted(set(self.train_lines) | set(self.val_lines))
        if not self.cell_line_ids:
            self.cell_line_ids = {line: index for index, line in enumerate(lines)}
        elif set(self.cell_line_ids) != set(lines) or sorted(self.cell_line_ids.values()) != list(range(len(lines))):
            raise ValueError("Cell-line IDs must map each planned cell line to a unique contiguous index")

    def training_files(self):
        return [record for record in self.files if record["cell_line"] in self.train_lines
                and record["plate"] not in self.heldout_plates]

    def to_dict(self):
        return vars(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)


def targets(backed, cfg):
    if cfg.model_type == "control":
        return [well for well in backed.control_wells if well.n_cells >= cfg.min_cells]
    return backed.drug_wells(cfg.min_cells)


def coordinate_status(root):
    """Use the optional verification CSV as a fast all-NaN exclusion hint.

    Eligibility is still checked against actual finite-coordinate wells. No cell
    line ID is hard-coded; external datasets need not have this bookkeeping file.
    """
    path = Path(root) / "_coord_verify.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return {row["file"]: float(row["nan_frac"]) < 1 for row in csv.DictReader(fh)}


def discover_files(cfg):
    if cfg.mode == "single":
        from models.cli import choose_file
        path = Path(choose_file(cfg.root, cfg.file)).resolve()
        import re
        match = re.fullmatch(r"plate(\d+)_(.+)\.h5ad", path.name)
        if not match or not 1 <= int(match[1]) <= LAST_TRAINING_PLATE:
            raise ValueError(f"Training requires a plate1..plate{LAST_TRAINING_PLATE}_<cell_line>.h5ad file")
        return [{"path": str(path), "plate": int(match[1]), "cell_line": match[2]}]
    status = coordinate_status(cfg.root)
    records = [{"path": str(Path(f.path).resolve()), "plate": f.plate, "cell_line": f.cell_line}
               for f in build_file_index(cfg.root, exclude_plates=()) if 1 <= f.plate <= VALIDATION_PLATE
               and (cfg.mode != "cell_line" or f.cell_line == cfg.cell_line)
               and status.get(Path(f.path).name, True)]
    if cfg.mode == "cell_line" and not records:
        raise ValueError(f"No eligible plate 1-{VALIDATION_PLATE} files found for {cfg.cell_line}")
    return records


def make_plan(cfg):
    """Inspect wells once, saving the usable experiment list for exact resume."""
    files = []
    gene_names = None
    for record in tqdm(discover_files(cfg), desc="Indexing usable wells", unit="file"):
        backed = BackedFile(record["path"])
        try:
            if not backed.control_wells or not targets(backed, cfg):
                continue
            names = backed._adata.var_names.astype(str).tolist()
            if gene_names is None:
                gene_names = names
            elif names != gene_names:
                raise ValueError(f"Gene identity/order mismatch: {record['path']}")
            files.append({**record, "target_samples": [w.sample for w in targets(backed, cfg)],
                          "target_drugs": {w.sample: w.drug for w in targets(backed, cfg)},
                          "control_samples": [w.sample for w in backed.control_wells]})
        finally:
            backed.close()
    if not files:
        raise ValueError("No usable files: check DMSO wells, finite coordinates and min_cells")
    heldout_plates = [] if cfg.mode == "single" else [VALIDATION_PLATE]
    train_lines = sorted({record["cell_line"] for record in files if record["plate"] not in heldout_plates})
    if not train_lines:
        raise ValueError(f"No usable training files on plates 1-{LAST_TRAINING_PLATE}")
    val_lines = sorted({record["cell_line"] for record in files
                        if record["plate"] in heldout_plates and record["cell_line"] in train_lines})
    if heldout_plates and not val_lines:
        raise ValueError(f"No usable plate {VALIDATION_PLATE} validation files for the training cell lines")
    plan = DataPlan(files, train_lines, val_lines, len(gene_names), gene_names,
                    heldout_plates=heldout_plates)
    if cfg.model_type == "full" and cfg.mode in ("all", "cell_line"):
        payload = json.loads(Path(cfg.chemical_classes).read_text(encoding="utf-8"))
        plan.chemical_classes = payload["classes"]
        if not plan.chemical_classes or any(type(v) is not int or not 1 <= v <= 8 for v in plan.chemical_classes.values()):
            raise ValueError("Chemical mapping must contain integer classes 1..8")
        needed = {drug for record in plan.training_files() for drug in record["target_drugs"].values()}
        missing = needed - plan.chemical_classes.keys()
        if missing:
            raise ValueError(f"Chemical class mapping is missing training drugs: {sorted(missing)}")
        plan.class_mapping_hash = hashlib.sha256(json.dumps(plan.chemical_classes, sort_keys=True).encode()).hexdigest()
    return plan


def shuffled_plate_rounds(records, rounds, rng):
    """Visit each file once per round, shuffling plates and lines."""
    by_plate = {}
    for record in records:
        by_plate.setdefault(record["plate"], []).append(record)
    ordered = []
    for _ in range(rounds):
        for plate in rng.permutation(sorted(by_plate)):
            group = by_plate[int(plate)]
            ordered.extend(group[int(i)] for i in rng.permutation(len(group)))
    return ordered


def epoch_units(plan, cfg, rng, sampler_state=None):
    """Schedule batches from eligible training files."""
    if cfg.model_type == "full" and cfg.mode != "single":
        if sampler_state is None:
            raise ValueError("Class rotation requires persistent sampler_state")
        return class_rotation_units(plan, cfg, rng, sampler_state)

    ordered = shuffled_plate_rounds(plan.training_files(), cfg.batches_per_plate, rng)
    units = []
    for record in ordered:
        samples = record["target_samples"]
        selected = rng.permutation(samples).tolist()
        if cfg.mode != "single":
            selected = selected[:cfg.batch_size]
        drugs = record.get("target_drugs", {})
        if cfg.model_type == "control" or cfg.batch_size == 1 or not drugs:
            units.extend({**record, "samples": selected[i:i + cfg.batch_size]}
                         for i in range(0, len(selected), cfg.batch_size))
            continue
        while selected:
            batch = []
            used_drugs = set()
            for _ in range(min(cfg.batch_size, len(selected))):
                index = next((i for i, sample in enumerate(selected)
                              if drugs.get(sample) not in used_drugs), 0)
                sample = selected.pop(index)
                batch.append(sample)
                used_drugs.add(drugs.get(sample))
            units.append({**record, "samples": batch})
    return units[:cfg.max_units_per_epoch] if cfg.max_units_per_epoch else units


def validation_units(plan, cfg):
    return sorted((record for record in plan.files
                   if record["plate"] in plan.heldout_plates and record["cell_line"] in plan.val_lines),
                  key=lambda record: (record["plate"], record["cell_line"]))


def sample_example(backed, sample, cfg, rng, index=0, control_sample=None, *, cell_line_id=None):
    """Cross-well sampling is allowed; cross-file/plate/line sampling is impossible."""
    target = next(w for w in targets(backed, cfg) if w.sample == sample)
    control = (next(w for w in backed.control_wells if w.sample == control_sample)
               if control_sample is not None else backed.control_wells[index % len(backed.control_wells)])
    return build_example(backed, control, target, cfg.n_control, rng,
                         cell_line_id=cell_line_id)


def class_rotation_units(plan, cfg, rng, sampler_state):
    """Rotate least-exposed classes, drugs and wells across same-file batches.

    Counters describe the saved planned schedule. The engine checkpoints them
    together with that schedule and its execution cursor, including mid-epoch.
    """
    records = plan.training_files()
    ordered = shuffled_plate_rounds(records, cfg.batches_per_plate, rng)
    if cfg.max_units_per_epoch:
        ordered = ordered[:cfg.max_units_per_epoch]
    states = sampler_state.setdefault("files", {})
    global_drugs = sampler_state.setdefault("drugs", {})
    units = []
    for record in ordered:
        state = states.setdefault(record["path"], {"classes": {}, "drugs": {}, "wells": {}})
        candidates = list(record["target_samples"])
        drugs = record["target_drugs"]
        classes = plan.chemical_classes
        chosen, used_classes, used_drugs = [], set(), set()
        for _ in range(min(cfg.batch_size, len(candidates))):
            available = {classes[drugs[s]] for s in candidates}
            options = available - used_classes
            if not options:
                used_classes.clear()
                options = available
            lowest = min(state["classes"].get(str(c), 0) for c in options)
            options = sorted(c for c in options if state["classes"].get(str(c), 0) == lowest)
            cls = options[int(rng.integers(len(options)))]
            pool = [s for s in candidates if classes[drugs[s]] == cls]
            novel = [s for s in pool if drugs[s] not in used_drugs]
            pool = novel or pool
            def exposure(sample):
                drug = drugs[sample]
                return (state["drugs"].get(drug, 0), global_drugs.get(drug, 0),
                        state["wells"].get(sample, 0))
            best = min(exposure(s) for s in pool)
            pool = [s for s in pool if exposure(s) == best]
            sample = pool[int(rng.integers(len(pool)))]; drug = drugs[sample]
            candidates.remove(sample); chosen.append(sample)
            used_classes.add(cls); used_drugs.add(drug)
            for counts, key in ((state["classes"], str(cls)), (state["drugs"], drug),
                                (state["wells"], sample), (global_drugs, drug)):
                counts[key] = counts.get(key, 0) + 1
        controls = record["control_samples"]
        control_order = []
        while len(control_order) < len(chosen):
            control_order.extend(controls[int(i)] for i in rng.permutation(len(controls)))
        units.append({**record, "samples": chosen,
                      "selected_controls": control_order[:len(chosen)],
                      "chemical_classes": [classes[drugs[s]] for s in chosen]})
    return units
