"""Construct either architecture and dispatch batches without chemical work for controls."""
from __future__ import annotations

import math

import torch

from models.control_model import ControlPerturbationModel
from models.model import PerturbationModel, perturbation_loss
from models.training.metrics import gradient_norms


def create_model(cfg, n_genes, chem_dim=None, *, num_cell_lines=48):
    kwargs = dict(dim=cfg.dim, conc_dim=cfg.conc_dim, num_heads=cfg.heads,
                  num_layers=cfg.layers, dropout=cfg.dropout, num_of_genes=n_genes,
                  cell_coordi_dim=2)
    if cfg.model_type == "control":
        return ControlPerturbationModel(gene_statistics=cfg.gene_statistics,
                                        normalization=cfg.normalization == "layernorm",
                                        gene_residual=cfg.gene_residual, **kwargs)
    if chem_dim is None:
        raise ValueError("Chemical feature width must be inferred from the token cache")
    return PerturbationModel(chem_dim=chem_dim, ffn_multiplier=cfg.ffn_multiplier,
                             num_of_cell_line=num_cell_lines, checkpoint_layers=cfg.checkpoint_layers, **kwargs)


def load_chemistry(cfg):
    if cfg.model_type == "control":
        return None
    from models.molformer_atoms import AtomEmbeddingStore
    return AtomEmbeddingStore(cfg.atom_cache)


def predict_batch(model, examples, cfg, device, store=None):
    """Each batch item is an independent treatment well with its own controls."""
    if not examples:
        raise ValueError("A forward batch needs at least one example")
    control = torch.stack([example.control for example in examples]).to(device)
    coords = torch.stack([example.coords for example in examples]).to(device)
    query_chunk = cfg.query_chunk or None
    if cfg.model_type == "control":
        return model(control, coords, query_chunk=query_chunk)
    chem, mask = store.collate([example.drug for example in examples],
                               [example.concentration for example in examples], device,
                               mode=cfg.chem_tokens)
    cell_ids = [example.cell_line_id for example in examples]
    if any(cell_line_id is None for cell_line_id in cell_ids):
        raise ValueError("Full-model batches require a cell-line ID for each example")
    cell_ids = torch.tensor(cell_ids, dtype=torch.long, device=device)
    return model(control, chem, coords, cell_ids, chem_mask=mask,
                 query_chunk=query_chunk)


def predict(model, example, cfg, device, store=None):
    return predict_batch(model, [example], cfg, device, store)


def losses_for_batch(model, examples, cfg, device, store=None):
    """Compute one expression loss per well."""
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.amp == "bf16"):
        predicted = predict_batch(model, examples, cfg, device, store)
    target = torch.stack([example.target for example in examples]).to(device)
    return (predicted.float() - target.float()).square().sum(-1).mean(-1) / target.shape[-1]**cfg.scale_exponent


def loss_for(model, example, cfg, device, store=None):
    return losses_for_batch(model, [example], cfg, device, store).mean()


def optimizer_step(model, optimizer, examples, cfg, device, store, groups):
    """Run the same forward, backward and update in training and benchmarks."""
    optimizer.zero_grad(set_to_none=True)
    losses = losses_for_batch(model, examples, cfg, device, store)
    if not torch.isfinite(losses).all():
        raise FloatingPointError("Non-finite training loss")
    losses.mean().backward()
    norms, total = gradient_norms(model, groups)
    if not math.isfinite(total):
        raise FloatingPointError("Non-finite training gradients")
    if cfg.grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    return losses.detach().cpu().tolist(), norms, total


@torch.no_grad()
def input_mean_loss(example, cfg):
    """Score the mean DMSO context profile against the target expression."""
    target = example.target.float()
    input_mean = example.control.float().mean(dim=-1)
    return float(perturbation_loss(input_mean, target, cfg.scale_exponent))
