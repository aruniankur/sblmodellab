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

## Models and training modes

| Model | Context | Target | Extra input |
|---|---|---|---|
| `full` | DMSO cells | Drug-treated cells | MolFormer tokens + dose, treated-cell coordinates, cell-line ID |
| `control` | DMSO cells | DMSO cells | DMSO target-cell coordinates; no chemicals |

For both models, context and target always belong to the **same plate and cell
line**. Different DMSO wells and overlapping cells are allowed. All training is
restricted to plates **1–13**, including single-file training. All-file and
one-cell-line runs validate only on **plate 14**, using eligible files for cell
lines represented in training. These modes require usable plate 14 data.

- **Full multi-file mode (default):** visit every eligible training plate/cell-line
  file N times per epoch. For each visit, sample up to B treatment wells, rotating
  among the least-exposed available MolFormer classes, then chemicals and wells.
  B=2 uses different classes whenever at least two are available. Each item uses
  a DMSO well from that same file; DMSO assignment is shuffled without replacement
  before cycling. One forward/backward batch produces one optimizer update.
- **Control multi-file mode (default):** visit every eligible training file
  N times per epoch and sample up to B DMSO target wells per visit.
- **Single-file mode:** visit every eligible target well in the chosen file once
  per epoch in B-well batches and report a reconstruction probe on that file.

The interactive launcher asks for N, the number of training batches per eligible
plate and cell line per epoch. Use `--batches-per-plate N` on the command line.
The default is 1. With N=2, a cell line present on all 13 training plates gets
26 optimizer updates per epoch and, at B=2 with two eligible wells per plate,
52 target-cell draws. Plate 14 is evaluated once per epoch.

The planner checks finite-coordinate wells and matching gene identity/order.
Optional `_coord_verify.csv` bookkeeping skips files known to have no coordinates.
The actual usable files, training lines, validation lines, and cell-line ID
mapping are saved with the run. Full models use one trainable embedding row per
planned line. Its feature-wise product with the learned gene embedding is
normalized before co-expression SDPA and the merger. Plate 14
uses the same cell-line embedding rows as training.
No cell-line IDs or gene counts are hard-coded. A file without DMSO context or an
eligible target well is omitted. The summary reports the actual number of lines.

## Data and defaults

`data_by_plate_cell_line/plate{N}_{CELL_LINE}.h5ad` must contain CSR raw counts,
`var` gene IDs in a consistent order, and `obs` columns `sample`, `drug`,
`canonical_smiles`, `concentration`, `coord_1`, and `coord_2`.

Only sampled rows are densified and converted to `log1p(CP10K)`. Defaults are
512 context cells and one target cell per well, with a target-well eligibility threshold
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
rate `3e-4` and dropout `0`, also with clipping `3.0`. Both models use query chunk `8192` for co-expression SDPA.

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

`log.csv` records each optimizer step with the plate and well identifiers,
batch size, model loss, DMSO and target-sample baselines, pre-clipping gradient norms, timing,
and peak allocated VRAM. Gradient norms are formatted to eight decimal places.


## Non-interactive commands

```powershell
python models/train.py --model control --epochs 60
python models/train.py --model full --heads 8 --head-dim 128 --epochs 60
python models/train.py --model control --single-file plate6_CVCL_1125.h5ad --epochs 10
python models/train.py --model full --single-file plate6_CVCL_1125.h5ad --epochs 10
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
bump the checkpoint schema.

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
selects the first usable plate1..13 H5AD file automatically and prints its path.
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

Use `--amp`, `--query-chunk`, `--n-control`,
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

### Gradient diagnostics

Each optimizer step logs the original group norms and total norm before
clipping. Group diagnostics also report gradient RMS, zero and missing
gradient percentages, gradient-to-weight ratio, gradient energy share, and
non-finite percentage. Update ratios use the actual AdamW weight change.
The post-clip norm, clip coefficient, and clipping fraction over the last
100 recorded steps show the effect of the configured clipping threshold.

Activation rows measure gradient RMS at the encoder, merger, decoder and
prediction, plus chemical conditioning and attention blocks in the full
model. Embedding metrics track nonzero rows and coverage over the last
1,000 recorded steps. Chemical rows are rows of the trainable projection
matrix. Active-row RMS and update ratios are blank when no row is active.
An invalid gradient aborts the step and records affected groups in run metadata.

Monitoring requires a temporary weight snapshot during each AdamW step.
The capacity benchmark includes this cost. The dashboard's Gradients tab
groups diagnostic series by metric. Resume preserves rolling histories
from existing monitoring checkpoints. Earlier schema 17 logs gain blank
diagnostic columns for their historical rows.

### Training loss and baselines

Training logs the model loss and two CPU baselines on the same loss scale.
`i_mean_loss` uses the mean of all eligible cells in the matched DMSO sample.
`t_mean_loss` uses the mean of the other eligible cells in the target sample.
A singleton target sample has no target-mean score.

The first visit to each training file builds a NumPy archive of per-sample
gene sums and cell counts under `models/trained_model/.sample_baselines/`.
Later runs reuse the archives. Changes to a source file invalidate its cache
key. Recently accessed summaries stay in CPU RAM, bounded by `--file-cache`.

### Checkpoint format

Resume supports schema 17. Start a new run when switching from an earlier
checkpoint schema.

### Eight-class sampling

New full all-file runs default to `sampling_strategy=class_rotation`.
The frozen mapping is `Chemcial_info/drug_cluster_labels_k8.json`; override with
`--chemical-classes PATH` for an explicitly prepared mapping. Unknown training
drugs fail indexing rather than being silently assigned a class. The mapping and
its hash are stored in the plan. No clustering runs during training or resume.
The approved 367-drug membership is preserved; other library drugs are assigned
to the nearest frozen centroid for alternate training splits.

With B=2, each full batch presents two treatment wells. Each file with
eight available classes covers them within four complete epochs. Files with missing classes use only their available classes; one-class
files may repeat a class within a batch. Wells remain unique within a batch.
Short files yield short batches. B stays configurable; larger batches rotate
through available classes before repeating a class. Control wells cycle when
B exceeds their count. Control cells are never pooled across lines or plates.

Class/drug/well rotation counts are saved in `progress.sampler_state`, together
with the planned epoch units and their execution cursor. Counts describe planned
exposure, including pending units; completed exposure can be read from the CSV.
Each `batch_samples` entry includes its chemical class and actual control well.
Resumes use the saved data split and sampler. In the default schedule,
`batches_per_unit` sets the number of validation wells sampled per file and
batch size sets the maximum number of training wells per update.


The epoch update count is N times the number of eligible training files for the
selected cell lines, subject to any explicit epoch cap.
