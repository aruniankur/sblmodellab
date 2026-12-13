"""Training diagnostics measured around clipping and AdamW updates."""
import math

import torch

from models.training.metrics import parameter_group


EPSILON = 1e-12
GROUP_METRICS = ("grad_rms", "grad_zero_pct", "grad_none_pct", "grad_weight_ratio",
                 "update_ratio", "grad_energy_pct", "grad_nonfinite_pct")
EMBEDDING_METRICS = ("emb_active_row_pct", "emb_active_grad_rms", "emb_active_update_ratio",
                     "emb_row_coverage_1000")
EMBEDDINGS = ("gene_embedding", "cell_embedding", "chem_embedding")


class GradientMonitor:
    def __init__(self, model, groups, state):
        self.parameters = [(parameter_group(name), parameter)
                           for name, parameter in model.named_parameters()]
        self.embeddings = {name: getattr(model, name).weight
                           for name in EMBEDDINGS if hasattr(model, name)}
        self.groups = groups
        self.state = state
        activations = ["gene_emb", "conc", "merger", "decoder_in", "prediction"]
        if hasattr(model, "layers"):
            activations += ["chem"] + [f"layer{i}_{location}" for i in range(len(model.layers))
                                       for location in ("in", "out", "chem", "gene")]
        self.fields = [
            "grad_total_post_clip", "clip_coef", "clip_frequency_100",
            *(f"{metric}_{group}" for metric in GROUP_METRICS for group in groups),
            *(f"act_grad_{name}" for name in activations),
            *(f"{metric}_{name}" for metric in EMBEDDING_METRICS for name in self.embeddings),
        ]
        self.activation_rms = {}

    def watch(self, name, tensor):
        if tensor.requires_grad:
            def record(grad):
                self.activation_rms[f"act_grad_{name}"] = (
                    torch.linalg.vector_norm(grad.detach(), dtype=torch.float32) / math.sqrt(grad.numel())
                )
            tensor.register_hook(record)

    @torch.no_grad()
    def before_clip(self):
        statistics = {group: [0., 0., 0, 0, 0] for group in self.groups}
        reductions = []
        for group, parameter in self.parameters:
            weight_sq = torch.linalg.vector_norm(parameter.detach(), dtype=torch.float32).square()
            grad = parameter.grad
            count = 0
            grad_sq = zeros = nonfinite = weight_sq.new_zeros(())
            if grad is not None:
                grad = grad.detach()
                count = grad.numel()
                grad_sq = torch.linalg.vector_norm(grad, dtype=torch.float32).square()
                zeros = (grad == 0).sum(dtype=torch.int64)
                nonfinite = (~torch.isfinite(grad)).sum(dtype=torch.int64)
            values = torch.stack((weight_sq.double(), grad_sq.double(), zeros.double(), nonfinite.double()))
            reductions.append((group, count, values))
        reported = torch.stack([values for _, _, values in reductions]).cpu().tolist()
        for (group, count, _), (weight_sq, grad_sq, zeros, nonfinite) in zip(reductions, reported, strict=True):
            stats = statistics[group]
            stats[0] += weight_sq
            stats[1] += grad_sq
            stats[2] += count
            stats[3] += zeros
            stats[4] += nonfinite

        energy = sum(stats[1] for stats in statistics.values())
        total = math.sqrt(energy)
        norms = {}
        metrics = {}
        for group, (weight_sq, grad_sq, count, zeros, nonfinite) in statistics.items():
            size = self.groups[group]
            norm = norms[group] = math.sqrt(grad_sq)
            metrics.update({
                f"grad_rms_{group}": norm / math.sqrt(size),
                f"grad_zero_pct_{group}": 100 * zeros / max(count, 1),
                f"grad_none_pct_{group}": 100 * (size - count) / size,
                f"grad_weight_ratio_{group}": norm / max(math.sqrt(weight_sq), EPSILON),
                f"grad_energy_pct_{group}": 100 * grad_sq / max(energy, EPSILON ** 2),
                f"grad_nonfinite_pct_{group}": 100 * nonfinite / max(count, 1),
            })
        if not math.isfinite(total):
            affected = {key: value for key, value in metrics.items()
                        if key.startswith("grad_nonfinite_pct_") and value > 0}
            raise FloatingPointError(f"Non-finite training gradients or norm. Non-finite percentages: {affected}")

        active = {}
        for name, weight in self.embeddings.items():
            grad = weight.grad
            mask = ((grad != 0).any(dim=1) if grad is not None
                    else torch.zeros(weight.shape[0], dtype=torch.bool, device=weight.device))
            active[name] = mask
            active_count = int(mask.sum())
            metrics[f"emb_active_row_pct_{name}"] = 100 * active_count / weight.shape[0]
            grad_rms = None
            if active_count:
                weight_grad_norm = (float(torch.linalg.vector_norm(grad, dtype=torch.float32))
                                    if name == "chem_embedding" else norms[name])
                grad_rms = weight_grad_norm / math.sqrt(active_count * weight.shape[1])
            metrics[f"emb_active_grad_rms_{name}"] = grad_rms
        return norms, total, metrics, statistics, active

    @torch.no_grad()
    def snapshot(self):
        # AdamW skips parameters with no gradient. Their update is exactly zero.
        return [(group, parameter, parameter.detach().clone())
                for group, parameter in self.parameters if parameter.grad is not None]

    @torch.no_grad()
    def after_step(self, measurements, snapshots, post_clip, clip_coef):
        _, _, metrics, statistics, active = measurements
        changes = {group: [] for group in self.groups}
        embedding_names = {id(weight): name for name, weight in self.embeddings.items()}
        for group, parameter, previous in snapshots:
            delta = parameter.detach() - previous
            changes[group].append(torch.linalg.vector_norm(delta, dtype=torch.float32).square())
            name = embedding_names.get(id(parameter))
            if name is not None:
                mask = active[name]
                if bool(mask.any()):
                    delta_norms = torch.linalg.vector_norm(delta, dim=1, dtype=torch.float32)
                    previous_norms = torch.linalg.vector_norm(previous, dim=1, dtype=torch.float32)
                    numerator = torch.linalg.vector_norm(delta_norms[mask])
                    denominator = torch.linalg.vector_norm(previous_norms[mask])
                    metrics[f"emb_active_update_ratio_{name}"] = float(numerator / denominator.clamp_min(EPSILON))
        update_squares = [torch.stack(values).sum() if values else None for values in changes.values()]
        indices = [i for i, value in enumerate(update_squares) if value is not None]
        squares = [0.] * len(changes)
        if indices:
            for index, value in zip(indices, torch.stack([update_squares[i] for i in indices]).cpu().tolist(), strict=True):
                squares[index] = value
        for group, square in zip(changes, squares, strict=True):
            metrics[f"update_ratio_{group}"] = math.sqrt(square) / max(math.sqrt(statistics[group][0]), EPSILON)

        step = self.state.get("step", 0) + 1
        self.state["step"] = step
        last_seen = self.state.setdefault("embedding_last_seen", {})
        for name, mask in active.items():
            cpu_mask = mask.cpu()
            rows = last_seen.setdefault(name, torch.zeros(cpu_mask.numel(), dtype=torch.int64))
            rows[cpu_mask] = step
            covered = (rows > max(0, step - 1000)).count_nonzero().item()
            metrics[f"emb_row_coverage_1000_{name}"] = 100 * covered / rows.numel()

        history = self.state.setdefault("clip_history", [])
        history.append(clip_coef < 1.)
        del history[:-100]
        metrics.update(grad_total_post_clip=post_clip, clip_coef=clip_coef,
                       clip_frequency_100=sum(history) / len(history))
        if self.activation_rms:
            values = torch.stack(list(self.activation_rms.values())).cpu().tolist()
            metrics.update(zip(self.activation_rms, values, strict=True))
        self.activation_rms.clear()
        return metrics
