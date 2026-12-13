# Tahoe-100M perturbation models

Train models on the [Tahoe-100M dataset](https://huggingface.co/datasets/tahoebio/Tahoe-100M)
using per-plate, per-cell-line H5AD files. The full model uses drug tokens and
DMSO context. The control model uses DMSO context alone. Both predict one
cell's gene-expression profile per target coordinate.

Run `python run.py` for interactive training. The launcher supports all eligible
cell lines or one cell line. Training uses plates 1–13 and validation uses
plate 14. Choose how many training batches each plate contributes per epoch.

- [Setup and commands](run.md)
- [Model and training reference](models/README_training.md)
- [Live training dashboard](UIeval/README.md)
- [Plate data preparation scripts and inventory](data_by_plate_cell_line/)
- [Drug metadata and chemical classes](Chemcial_info/)

See the [upstream dataset card](https://huggingface.co/datasets/tahoebio/Tahoe-100M)
for dataset licensing and citation. [Project presentation](https://canva.link/5s48ihmbb7viw6a)
