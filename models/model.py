"""Standalone chemical perturbation architecture selected on held-out compounds."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _coexpression_attention(
    profiles: torch.Tensor,
    embeddings: torch.Tensor,
    query_chunk: int | None,
) -> torch.Tensor:
    """Split queries while keeping all genes available as keys and values."""
    if not query_chunk or profiles.shape[-2] <= query_chunk:
        return F.scaled_dot_product_attention(profiles, profiles, embeddings, scale=10)

    needs_grad = torch.is_grad_enabled() and (profiles.requires_grad or embeddings.requires_grad)
    outputs = []
    for queries in profiles.split(query_chunk, dim=-2):
        if needs_grad:
            output = checkpoint(
                F.scaled_dot_product_attention,
                queries, profiles, embeddings,
                scale=10, use_reentrant=False,
            )
        else:
            output = F.scaled_dot_product_attention(queries, profiles, embeddings, scale=10)
        outputs.append(output)
    return torch.cat(outputs, dim=-2)


class ExternalPerturbAttention(nn.Module):
    """Apply gene-to-chemical cross-attention and conditioned gene self-attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        dropout: float = 0.0,
        ffn_multiplier: int = 2,
    ):
        super().__init__()
        assert num_heads > 0 and dim % num_heads == 0, "dim must be divisible by num_heads"
        if (
            isinstance(ffn_multiplier, bool)
            or not isinstance(ffn_multiplier, int)
            or ffn_multiplier < 1
        ):
            raise ValueError("ffn_multiplier must be a positive integer")

        self.num_heads = num_heads
        self.dropout = dropout

        ffn_dim = dim * ffn_multiplier
        self.q_linear = nn.Linear(dim, dim)
        self.kv_linear = nn.Linear(dim, dim * 2)
        self.chem_ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))

        self.kqv = nn.Linear(dim * 2, dim * 3)
        self.gene_ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))
        self.block_pre = nn.RMSNorm(dim)
        self.block_post = nn.RMSNorm(dim)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2).flatten(start_dim=2)

    def forward(
        self,
        x: torch.Tensor,
        chem_embeddings: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        *,
        watch=None,
        prefix="",
    ) -> torch.Tensor:
        attn_dropout = self.dropout if self.training else 0.0
        x = self.block_pre(x)

        queries = self.q_linear(x)
        keys, values = self.kv_linear(chem_embeddings).chunk(2, dim=-1)
        chem_context = F.scaled_dot_product_attention(
            self.split_heads(queries),
            self.split_heads(keys),
            self.split_heads(values),
            attn_mask=attn_mask,
            dropout_p=attn_dropout,
        )
        chem_context = self.chem_ffn(self.merge_heads(chem_context))

        keys, queries, values = self.kqv(torch.cat([x, chem_context], dim=-1)).chunk(3, dim=-1)
        gene_context = F.scaled_dot_product_attention(
            self.split_heads(queries),
            self.split_heads(keys),
            self.split_heads(values),
            dropout_p=attn_dropout,
        )
        if watch is not None:
            watch(f"{prefix}_chem", chem_context)
            watch(f"{prefix}_gene", gene_context)
        gene_states = x + self.merge_heads(gene_context)
        return self.block_post(self.gene_ffn(gene_states))


class PerturbationModel(nn.Module):
    """Predict expression from control-cell profiles, chemical tokens, and coordinates."""

    def __init__(
        self,
        dim: int = 1024,
        conc_dim: int = 128,
        num_heads: int = 8,
        dropout: float = 0.0,
        num_layers: int = 4,
        num_of_genes: int = 1000,
        chem_dim: int = 128,
        cell_coordi_dim: int = 2,
        ffn_multiplier: int = 2,
        *,
        num_of_cell_line: int = 48,
        checkpoint_layers: bool = True,
    ):
        super().__init__()
        if num_of_cell_line < 1:
            raise ValueError("At least one cell line is required")

        self.num_genes = num_of_genes
        self.use_checkpoint_layers = checkpoint_layers
        self.gene_embedding = nn.Embedding(num_of_genes, dim)
        self.cell_embedding = nn.Embedding(num_of_cell_line, dim)
        self.gene_embedding_norm = nn.RMSNorm(dim, elementwise_affine=False)
        self.chem_embedding = nn.Linear(chem_dim, dim)

        self.conc_emb = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, conc_dim),
            nn.RMSNorm(conc_dim, elementwise_affine=True),
        )
        self.conc_ffn = nn.Sequential(
            nn.Linear(conc_dim, dim),
            nn.GELU(),
            nn.Linear(dim, conc_dim),
        )
        self.merger = nn.Linear(dim + conc_dim, dim)

        self.layers = nn.ModuleList(
            ExternalPerturbAttention(dim, num_heads, dropout, ffn_multiplier)
            for _ in range(num_layers)
        )

        self.cell_coordi_dim = cell_coordi_dim
        self.coordi_layer = nn.Sequential(
            nn.Linear(dim + cell_coordi_dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 1),
        )

    def forward(
        self,
        control_cell_line: torch.Tensor,
        chem: torch.Tensor,
        cell_coordi: torch.Tensor,
        cell_id: torch.Tensor,
        chem_mask: torch.Tensor | None = None,
        *,
        query_chunk: int | None = None,
        watch=None,
    ) -> torch.Tensor:
        """Predict (B, 1, G) expression for coordinates shaped (B, 1, D).

        Control profiles are (B, G, C_in) and chemical tokens are (B, Nc, F).
        Supply one integer cell-line ID per well and a mask for valid tokens.
        """
        if cell_coordi.shape != (control_cell_line.shape[0], 1, self.cell_coordi_dim):
            raise ValueError("cell_coordi must have shape (batch_size, 1, cell_coordi_dim)")
        # control_cell_line: [batch, genes, cells], already log1p-transformed
        num_cells = control_cell_line.size(-1)
        control_cell_line = control_cell_line / (num_cells ** 0.5)

        if cell_id.shape != (control_cell_line.shape[0],):
            raise ValueError("cell_id must have shape (batch_size,)")

        gene_ids = torch.arange(self.num_genes, device=control_cell_line.device)
        gene_embeddings = self.gene_embedding(gene_ids)
        if watch is not None:
            watch("gene_emb", gene_embeddings)
        gene_embeddings = gene_embeddings * self.cell_embedding(cell_id).unsqueeze(1)
        gene_embeddings = self.gene_embedding_norm(gene_embeddings)
        chem_embeddings = self.chem_embedding(chem)

        concise_gene_embeddings = self.conc_emb(gene_embeddings)
        coexpression_context = _coexpression_attention(
            control_cell_line, concise_gene_embeddings, query_chunk
        )
        coexpression_context = coexpression_context + self.conc_ffn(coexpression_context)
        gene_states = self.merger(torch.cat([gene_embeddings, coexpression_context], dim=-1))

        if watch is not None:
            watch("conc", coexpression_context)
            watch("merger", gene_states)
            watch("chem", chem_embeddings)
        checkpoint_layers = self.use_checkpoint_layers and self.training and torch.is_grad_enabled()
        for index, layer in enumerate(self.layers):
            prefix = f"layer{index}"
            if watch is not None:
                watch(f"{prefix}_in", gene_states)
            if checkpoint_layers:
                gene_states = checkpoint(layer, gene_states, chem_embeddings, chem_mask,
                                         use_reentrant=False, watch=watch, prefix=prefix)
            else:
                gene_states = layer(gene_states, chem_embeddings, chem_mask, watch=watch, prefix=prefix)
            if watch is not None:
                watch(f"{prefix}_out", gene_states)

        coords = cell_coordi.expand(-1, gene_states.shape[1], -1)
        features = torch.cat([coords, gene_states], dim=-1)
        prediction = self.coordi_layer(features).transpose(1, 2)
        if watch is not None:
            watch("decoder_in", features)
            watch("prediction", prediction)
        return prediction


def perturbation_loss(
    predicted_expression: torch.Tensor,
    target_expression: torch.Tensor,
    scale_exponent: float = 0.5,
) -> torch.Tensor:
    """Sum squared errors over genes, average over cells and wells, and scale."""
    num_genes = predicted_expression.shape[-1]
    loss = (target_expression - predicted_expression).square().sum(dim=-1)
    return loss.mean(dim=-1).mean() / (num_genes**scale_exponent)
