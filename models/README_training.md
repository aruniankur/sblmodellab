# Tahoe model training

Start from the repository root:

```powershell
python run.py
```

The implementation lives entirely under `models/`. The root `run.py` is only a
launcher; `python models/run.py` and `cd models; python run.py` also work.

## Interactive workflow

1. Check imports for torch, numpy, scipy, pandas, anndata, h5py and tqdm.
2. Report the CUDA GPU and available VRAM. Use BF16 on supported GPUs, FP32
   otherwise; CPU fallback is reported explicitly.
3. Choose a new run or an existing saved run.
4. For a new run, choose `full` or `control`, then all files or one file.
5. Enter `heads`, `head_dim`, `layers`, forward batch size `B`, query chunk size, and `epochs`. Total width is
   `dim = heads * head_dim`; the co-expression bottleneck is `conc_dim = head_dim`.
   Gene count and chemical feature width come from the data and MolFormer cache.
6. For an existing run, choose the run and enter the number of additional epochs.
   Select the forward batch size B; each batch updates weights once.
   Saved architecture, optimizer and data selection are restored. Clipping uses
   the current default of `3.0`, including when resuming an older run.

For example, `heads=8` and `head_dim=128` creates `dim=1024` and `conc_dim=128`.
The control model also uses these derived widths, but has no attention stack,
so `layers` and `dropout` do not affect its computation. Existing checkpoints
retain their original widths and bottleneck, even if they predate this sizing rule.

Full-model blocks use pre-normalization before attention and FFNs. The chemical
FFN residual computes `chem_context + chem_ffn(chem_ffn_norm(chem_context))`.
Use `--no-chem-ffn-residual` to disable the residual for a new run.

## Two models, two training modes

| Model | Context | Target | Extra input |
|---|---|---|---|
| `full` | DMSO cells | Drug-treated cells | MolFormer tokens + dose, treated-cell coordinates, cell-line ID |
| `control` | DMSO cells | DMSO cells | DMSO target-cell coordinates; no chemicals |

For both models, context and target always belong to the **same plate and cell
line**. Different DMSO wells and overlapping cells are allowed. All training is
restricted to plates **1-12**, including single-file training.

- **Full all-file mode (new runs):** visit every eligible training plate/cell-line
  file once per epoch. Select one batch of up to B treatment wells, rotating
  among the least-exposed available MolFormer classes, then chemicals and wells.
  B=2 uses different classes whenever at least two are available. Each item uses
  a DMSO well from that same file; DMSO assignment is shuffled without replacement
  before cycling. One forward/backward batch produces one optimizer update.
- **Legacy/control all-file mode:** select five distinct available plates per
  training cell line and up to `max(batch_size, batches_per_unit)` target wells
  per file. `--sampling-strategy legacy` selects this schedule for a new full run.
- **Single-file mode:** visit every eligible target well in the chosen file once
  per epoch, in random order, grouped into B-well batches. Each forward batch
  has one backward pass and one optimizer update.
- **Control:** train every eligible cell line with usable coordinates (48 in the
  intended dataset). No cell lines are reserved. Fixed DMSO reconstruction probes
  measure fitting; they are not held-out generalization measurements.
- **Full:** reserve two eligible cell lines by a fixed seeded split. Score them
  on their first two available plates with fixed-seed sampling. Single-file runs
  instead use fixed reconstruction probes from the same training file.

The planner checks finite-coordinate wells and matching gene identity/order.
Optional `_coord_verify.csv` bookkeeping skips files known to have no coordinates.
The actual usable files, training lines, validation lines, and cell-line ID
mapping are saved with the run. Full models use one trainable embedding row per
planned line. Its feature-wise product with the learned gene embedding is
normalized before co-expression SDPA and the merger. Each held-out line has its
own embedding row but contributes no training examples to learn it.
No cell-line IDs or gene counts are hard-coded. A file without DMSO context or an
eligible target well is omitted. The summary reports the actual number of lines.

## Data and defaults

`data_by_plate_cell_line/plate{N}_{CELL_LINE}.h5ad` must contain CSR raw counts,
`var` gene IDs in a consistent order, and `obs` columns `sample`, `drug`,
`canonical_smiles`, `concentration`, `coord_1`, and `coord_2`.

Only sampled rows are densified and converted to `log1p(CP10K)`. Defaults are
512 context cells and 128 target cells, with a target-well eligibility threshold
of 128 cells. Sampling uses replacement when a context or target pool is smaller
than its requested sample count. Duplicate sampled rows are read once and then
expanded back into the requested order.

The full model reads `models/cache/atom_embeddings.pt`. Build it once with:

```powershell
python models/molformer_atoms.py
```

The control path never loads that cache. Both models use the targeted hidden-state normalization described below. The objective is squared error summed over genes, averaged over
cells and examples, and divided by `n_genes ** 0.5`.

Full-grid defaults: AdamW, learning rate `1e-4`, weight decay `0.01`, gradient
clipping `3.0`, dropout `0`, eight heads of width `64` (total width `512`,
bottleneck `64`) and one perturbation block. Single-file fitting uses learning
rate `3e-4` and dropout `0`, also with clipping `3.0`. Readout chunk `16` bounds readout memory in both models. Both models use query chunk `8192` for co-expression SDPA.

Install torch with the appropriate CUDA build, then:

```powershell
python -m pip install -r requirements-training.txt
```

`transformers` and `rdkit` are needed only to build the chemical cache; they are
not required to train with an existing cache or to train the control model.
Set `TAHOE_DATA_ROOT` before launching, or use `--root`, for an external data path.

## Saved runs and resuming

```text
models/trained_model/
  model_YYYYMMDD_HHMMSS_microseconds_control/  # or _full
    info.json       # architecture, data plan, parameter counts, epoch scores, status
    config.json     # resolved training settings
    log.csv         # one row for every training backward pass
    last.pt         # resumable model + optimizer + progress + random states
    best.pt         # best held-out score, or reconstruction probe for fitting runs
```

Every new run creates a unique directory, including single-file runs. Resuming
continues in the same directory and appends to its CSV. The checkpoint restores
best score, gene vocabulary, selected experiments, position within an epoch,
optimizer and NumPy/PyTorch CPU/CUDA random states. The normalization setting is
also saved. Pre-normalization checkpoints resume with `normalization=none`;
start a new run to use LayerNorm rather than silently changing an old experiment.

`last.pt` is atomically replaced every 50 optimizer steps and at epoch boundaries.
A newly initialized model also gets an initial checkpoint. An interrupted run
replays work after the last saved boundary; CSV rows newer than that checkpoint
are removed before continuing, preventing duplicate backward-pass records.
If an epoch is incomplete, finishing it counts as the first additional epoch.
Older checkpoints from the previous pipeline are not accepted as resumable runs.

`log.csv` contains epoch, unit, optimizer step, backward-pass index, micro-batch,
accumulation count, file, plate, cell line, input/target sample, drug, dose, loss,
backward loss, gradient norm by module, total gradient norm, elapsed time and peak
allocated VRAM. No separate gradient CSV is created.

`loss` is the unaveraged example objective; `backward_loss` is `loss / number of
micro-batches in the unit`. Gradient columns measure that example's contribution
before clipping, with accumulation averaging undone. Prior accumulated gradients
are subtracted so each row describes its own backward pass. Gradient CSV fields
use eight digits after the decimal point (text formatting, not FP16/BF16 tensor storage); loss
and training/checkpoint precision are unchanged. For accumulation,
this requires a temporary copy of the preceding gradients.

## Non-interactive commands

```powershell
python models/train.py --model control --epochs 60
python models/train.py --model full --heads 8 --head-dim 128 --epochs 60
python models/train_small.py --model control --file plate6_CVCL_1125.h5ad --epochs 10
python models/train_small.py --model full --file plate6_CVCL_1125.h5ad --epochs 10
python models/train.py --resume models/trained_model/<run> --epochs 10
python models/train.py --model control --dry-run
```

On resume, `--epochs` means additional epochs. Clipping defaults to `3.0`;
`--grad-clip` can override it explicitly. Architecture overrides are rejected. Use `--help` for script-only settings, including sampling counts,
precision, memory chunks, save frequency and debug limits. `--max-steps` limits
optimizer updates per invocation; `--max-units-per-epoch` caps sampled units.
`--dry-run` builds a data plan and one example without creating a training run.

## Code organization and future changes

| File | Responsibility |
|---|---|
| `run.py` | Interactive menus and environment checks |
| `zipfolder.py` | Select and ZIP a complete run for transfer |
| `train.py`, `train_small.py` | Thin command-line entry points |
| `model.py` | Chemical perturbation architecture |
| `control_model.py` | Provided DMSO reconstruction architecture |
| `expression_features.py` | Shared five-feature summaries of pre-L2 log-expression |
| `tahoe_data.py` | Backed H5AD reading, well grouping, normalization, row sampling |
| `molformer_atoms.py` | Offline drug embedding cache builder/reader |
| `training/config.py` | Defaults, validation, CLI configuration |
| `training/data.py` | Eligible files, splits, epoch schedules, target selection |
| `training/modeling.py` | Model factory, chemical loading, forward/loss dispatch |
| `training/engine.py` | Shared optimization loop and evaluation |
| `training/metrics.py` | Module gradient metrics and one CSV writer |
| `training/checkpoints.py` | Run naming, atomic saves, metadata, RNG restoration |
| `benchmark.py`, `training/capacity.py` | Four-step configuration benchmark and isolated training worker |
| `model_flow.mmd` | Current full/control architecture and training flow |
| `tests/test_training.py` | Synthetic-data sampling, training and resume tests |

Change sampling in `training/data.py`, defaults in `training/config.py`, metrics
in `training/metrics.py`, or model integration in `training/modeling.py`. Both
entry points use the same engine. When changing persisted state or CSV schema,
bump the checkpoint schema and explicitly handle old-run compatibility.

Run checks without touching real data:

```powershell
python -m unittest discover -s models/tests -v
```

The supplied coordinates are expression-derived inputs. A reconstruction probe
checks fitting at known coordinates; it does not demonstrate prediction at
unknown coordinates or prove that the chemical branch is being used.

## Four-step training benchmark

```powershell
python models/benchmark.py
```

Enter heads, head dimension, batch size (wells per update), layers, and query chunk size. The script
selects the first usable plate1..12 H5AD file automatically and prints its path.
Total width is `heads * head_dim`; the concentration dimension is `head_dim`.
For a non-interactive configuration:

```powershell
python models/benchmark.py --file plate6_CVCL_1125.h5ad --heads 8 --head-dim 64 --batch-size 2 --layers 1 --query-chunk 8192
```

One isolated worker performs exactly **4 optimizer updates**, with no additional
warmup updates. Each update uses the requested batch size, real cells and all genes,
and the existing forward/backward/gradient-metrics/clipping/AdamW path. A sampled
batch is reused for all four updates; wells are sampled with replacement when fewer
eligible wells exist than the requested batch size. Weights are discarded.

Results print only in the terminal; no report directory or report files are saved.
Live tqdm progress shows completed steps, loss, step time, elapsed time and ETA.
Training time includes the first update and optimizer-state allocation. Data setup
and worker wall time are reported separately. Peak allocated/reserved VRAM includes
model setup and training and uses decimal GB. `--timeout` defaults to 1800 seconds,
including worker startup and data loading. OOM, numerical errors, and timeouts are
printed as failures, with a nonzero exit code if four steps did not complete.
Temporary subprocess request/result files are removed automatically.

Use `--amp`, `--query-chunk`, `--readout-chunk`, `--n-control`, `--n-target`,
`--min-cells` and `--normalization` to match your training setup. The control
model also accepts `--no-gene-stats`, and layers have no effect for that model.
One file and one sampled batch do not predict every workload in a full training run.

## Targeted hidden-state normalization

New runs default to `normalization=layernorm` in both training modes and the
capacity benchmark. Current full models use these placements:

| Model | Placement | Normalized feature width |
|---|---|---|
| Both | At the merger | `dim` |
| Full | After gene and cell-line embedding multiplication | `dim` |
| Full | Before the co-expression FFN | `conc_dim` |
| Full | After chemical projection and before the block's Q and K/V projections | `dim` |
| Full | Before gene self-attention projection | `2 * dim` |
| Full | Before each chemical and gene FFN | `dim` |
| Full | After the block stack | `dim` |

LayerNorm uses learnable scale/bias and epsilon `1e-5`. It normalizes each token's
hidden features; it never normalizes across genes or cells. The chemical states
are normalized once because they are reused unchanged across attention blocks.
The chemical FFN residual is enabled for new full-model runs, as described above.
The cosine kernel, raw coordinates, and output expression scale are unchanged.

For an explicit new-run ablation, pass `--normalization none` to `train.py`,
`train_small.py` or `benchmark.py`. Saved metadata and benchmark results record
which architecture was used. Gradient columns include each trainable norm group.

Checkpoint schema 2 introduced the normalization setting; schema 3 also records
the gene-statistics setting. Schema-1 checkpoints
without that setting are interpreted as `none`, preserving their weights,
optimizer parameter groups and CSV schema on resume. Normalized checkpoints
resume with their own LayerNorm parameters and optimizer state. Normalization
cannot be changed during resume; use a fresh run for a different architecture.

## Per-gene log-expression features in the control model

The control model appends five features directly to its merger:

1. Mean `log1p(CP10K)` expression across the sampled DMSO context cells.
2. Population standard deviation of those same log values (`correction=0`).
3. Detected fraction: number of positive log values divided by context-cell count.
4. Median of strictly positive log-expression values.
5. 90th percentile of strictly positive log-expression values.

The shared implementation is `expression_features.py`. It operates on the
existing `(B, G, C)` log-expression tensor **before** gene-wise L2 normalization.
It does not reconstruct counts, apply another logarithm, normalize the summaries
or fit a negative-binomial distribution. Reductions and quantile calculations
run in FP32 even inside mixed precision. Positive quantiles use linear
interpolation and one shared sort. For an all-zero gene, all five features are
zero; with one positive value, both positive quantiles equal that value.

The concatenation order is `[gene_embedding, coexpression_context, statistics]`,
where statistics follow the list above. The merger is now
`Linear(dim + conc_dim + 5, dim)`, followed by the existing merger LayerNorm.
No additional MLP is introduced. All summaries are invariant to control-cell
order and describe the same sampled DMSO population used by the cosine pathway.

Use `--no-gene-stats` to disable the control-model summaries for a new run.
The full model merges gene embeddings and co-expression context at width
`dim + conc_dim`.

Schema-1 and schema-2 control checkpoints without the statistics setting resume with
`gene_statistics=False`; their merger weights, optimizer groups and original
architecture are preserved. Schema 3 introduced the saved setting.
Start a new run to use five-feature fusion with a formerly statistics-free model.

## Bring a server run back to your PC

From the repository root:

```powershell
python zipfolder.py
```

Select a folder listed from `models/trained_model/`. The helper creates a ZIP in
`models/trained_model_zips/` containing that run's top-level folder, finalized
weights (including `last.pt` and `best.pt` when present), JSON metadata, CSV logs
and other finalized run files. It preserves the source folder, supports ZIP64,
checks ZIP integrity, and uses unique names so earlier exports are not replaced.
Temporary `.tmp`/`.partial` files are omitted. Changes to the selected run during
export cause the export to fail rather than publish an inconsistent archive.

`python models/zipfolder.py` also works. No torch, CUDA or third-party libraries
are required. For non-interactive use:

```powershell
python zipfolder.py --folder model_<timestamp>_control
python zipfolder.py --folder model_<timestamp>_full --out /scratch/exports
```

Transfer the resulting ZIP to your PC, extract it into `models/trained_model/`,
to keep its weights and metadata together. The ZIP contains the run only; the PC
still needs the code and any dataset/drug cache required to train. Continuing
training also requires the saved data paths to be available on the destination.

### Gene embedding residual

The control model adds the gene embedding before merger LayerNorm. The full
model adds the cell-line-conditioned gene embedding after merger LayerNorm.
Use `--no-gene-residual` to disable this residual for a new run.

### Training mean-loss comparisons

Every backward-pass CSV row and tqdm postfix includes `loss`, `t_mean_loss`,
and `i_mean_loss`. The target baseline repeats the sampled target cells' mean
expression vector; the input baseline repeats the sampled DMSO cells' mean
expression vector. Means are computed per gene from log1p(CP10K) expression,
before the model's L2 normalization. Both use the model's squared-error loss
and `scale_exponent`, without accumulation averaging, and do not affect gradients
or checkpoint selection. The target mean is a target-derived constant reference.
Schema 7 adds these CSV columns. On resume, old committed rows receive blank
baseline fields; values cannot be reconstructed from historical scalar losses.

Full models use `ffn_multiplier=2` for both FFNs. Use
`--ffn-multiplier 4` for a wider new run.

Every attention block computes `z = x + gene_context + 0.2 * chem_context`
and returns `z + gene_ffn(gene_ffn_norm(z))`. The chemical contribution
uses the output of the chemical FFN residual.

### Full-model checkpoint compatibility (schema 14)

Schema 14 saves the cell-line ID mapping with the data plan. Resume restores
that mapping, the embedding weights, and optimizer state. Earlier full-model
checkpoints require the code revision that trained them. Start a new run to
train the cell-line-conditioned architecture. Older control checkpoints can
still resume.

### Eight-class sampling (schema 12)

New full all-file runs default to `sampling_strategy=class_rotation`.
The frozen mapping is `Chemcial_info/drug_cluster_labels_k8.json`; override with
`--chemical-classes PATH` for an explicitly prepared mapping. Unknown training
drugs fail indexing rather than being silently assigned a class. The mapping and
its hash are stored in the plan. No clustering runs during training or resume.
The approved 367-drug membership is preserved; other library drugs are assigned
to the nearest frozen centroid for alternate training splits.

For the current split, B=2 means 550 updates and 1,100 treatment presentations
per epoch, with every available class in each file covered within four complete
epochs. Files with missing classes use only their available classes; one-class
files may repeat a class within a batch. Wells remain unique within a batch.
Short files yield short batches. B stays configurable; larger batches rotate
through available classes before repeating a class. Control wells cycle when
B exceeds their count. Control cells are never pooled across lines or plates.

Class/drug/well rotation counts are saved in `progress.sampler_state`, together
with the planned epoch units and their execution cursor. Counts describe planned
exposure, including pending units; completed exposure can be read from the CSV.
Each `batch_samples` entry includes its chemical class and actual control well.
Existing schema 1Ã¢â‚¬â€œ11 resumes retain their original sampler. Single-file and
control-model schedules remain unchanged. `passes_per_cell_line` and
`batches_per_unit` no longer set the new full training epoch size; the latter
still determines the fixed validation well count. Validation inputs are unchanged.


If a new server run reports 230 passes for 46 lines, it is using the legacy
five-plates-per-line sampler. Updated startup output names the sampler and shows
eligible training files, held-out files and updates per epoch. Synchronize the
training package AND Chemcial_info/drug_cluster_labels_k8.json before restarting
a new run. Updating files does not change a Python process already running;
resuming its saved legacy configuration preserves the legacy schedule.
For the current split, expect 550 training updates, not all 576 indexed files:
held-out cell lines and ineligible files are excluded. Tqdm omits B; CSV retains
batch_size for reproducibility.
