"""Chemical perturbation model for coordinate-conditioned gene expression."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _coexpression_attention(
    profiles: torch.Tensor,
    embeddings: torch.Tensor,
    query_chunk: int | None,
) -> torch.Tensor:
    """Split only queries, keeping every gene available as a key and value."""
    if not query_chunk or profiles.shape[-2] <= query_chunk:
        return F.scaled_dot_product_attention(profiles, profiles, embeddings, scale=10)

    needs_grad = torch.is_grad_enabled() and (profiles.requires_grad or embeddings.requires_grad)
    pieces = []
    for queries in profiles.split(query_chunk, dim=-2):
        if needs_grad:
            # Recompute scores for each chunk during backward instead of saving them all.
            piece = checkpoint(F.scaled_dot_product_attention, queries, profiles, embeddings,
                               scale=10, use_reentrant=False)
        else:
            piece = F.scaled_dot_product_attention(queries, profiles, embeddings, scale=10)
        pieces.append(piece)
    return torch.cat(pieces, dim=-2)


class ExternalPerturbAttention(nn.Module):
    """
    Two-stage Pre-Norm attention block.

    Stage 1: Chemical cross-attention
        Q <- genes
        K/V <- chemicals

    Stage 2: Chemically conditioned gene self-attention
        Q/K/V <- concat([genes, chemical context])

    Add gene attention and a fixed chemical contribution before the gene FFN.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        dropout: float = 0.0,
        normalization: bool = True,
        attention_normalization: bool = True,
        ffn_multiplier: int = 2,
        chem_ffn_residual: bool = True,
    ):
        super().__init__()

        assert num_heads > 0 and dim % num_heads == 0, (
            "dim must be divisible by num_heads"
        )

        if (
            isinstance(ffn_multiplier, bool)
            or not isinstance(ffn_multiplier, int)
            or ffn_multiplier < 1
        ):
            raise ValueError(
                "ffn_multiplier must be a positive integer"
            )

        ffn_dim = dim * ffn_multiplier

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout
        self.use_chem_ffn_residual = chem_ffn_residual
        self.chem_gate = 0.2

        normalize_updates = (
            normalization and attention_normalization
        )

        # Pre-Normalization layers

        # Chemical cross-attention normalization
        self.gene_query_norm = (
            nn.LayerNorm(dim)
            if normalize_updates else nn.Identity()
        )

        self.chem_kv_norm = (
            nn.LayerNorm(dim)
            if normalize_updates else nn.Identity()
        )

        # Chemical FFN normalization
        self.chem_ffn_norm = (
            nn.LayerNorm(dim)
            if normalize_updates else nn.Identity()
        )

        # Gene self-attention normalization
        # Input is concatenated gene + chemical context
        self.gene_attn_norm = (
            nn.LayerNorm(dim * 2)
            if normalize_updates else nn.Identity()
        )

        # Gene FFN normalization
        self.gene_ffn_norm = (
            nn.LayerNorm(dim)
            if normalize_updates else nn.Identity()
        )

        # Stage 1: Chemical cross-attention

        self.kv_linear = nn.Linear(dim, dim * 2)
        self.q_linear = nn.Linear(dim, dim)

        self.chem_ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

        # Stage 2: Gene self-attention

        self.kqv = nn.Linear(dim * 2, dim * 3)

        self.gene_ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, T, D) -> (B, H, T, Dh)
        """
        batch, tokens, _ = x.shape

        x = x.reshape(batch, tokens, self.num_heads, self.head_dim)

        return x.transpose(1, 2)

    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, H, T, Dh) -> (B, T, D)
        """
        batch, heads, tokens, head_dim = x.shape

        return x.transpose(1, 2).contiguous().view(batch, tokens, heads * head_dim)

    def forward(
        self,
        x: torch.Tensor,
        chem_embeddings: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_dropout = self.dropout if self.training else 0.0

        # Stage 1: Genes attend over chemicals

        # Pre-Norm before cross-attention
        x_norm = self.gene_query_norm(x)
        chem_norm = self.chem_kv_norm(chem_embeddings)

        keys, values = self.kv_linear(chem_norm).chunk(2, dim=-1)

        queries = self.q_linear(x_norm)

        chem_context = F.scaled_dot_product_attention(
            self.split_heads(queries),
            self.split_heads(keys),
            self.split_heads(values),
            attn_mask=attn_mask,
            dropout_p=attn_dropout,
        )

        chem_context = self.merge_heads(chem_context)

        # Chemical FFN: Pre-Norm + residual
        chem_update = self.chem_ffn(self.chem_ffn_norm(chem_context))
        chem_context = chem_context + chem_update if self.use_chem_ffn_residual else chem_update

        # Stage 2: Chemically conditioned gene
        # self-attention

        joint_input = torch.cat([x, chem_context], dim=-1)

        # Pre-Norm before gene self-attention
        joint_input = self.gene_attn_norm(joint_input)

        # Preserve original K/Q/V ordering
        keys, queries, values = self.kqv(joint_input).chunk(3, dim=-1)

        gene_context = F.scaled_dot_product_attention(
            self.split_heads(queries),
            self.split_heads(keys),
            self.split_heads(values),
            dropout_p=attn_dropout,
        )

        gene_context = self.merge_heads(gene_context)

        # Attention residual + chemical conditioning
        fused_context = x + gene_context + self.chem_gate * chem_context

        # Gene FFN: Pre-Norm
        gene_update = self.gene_ffn(self.gene_ffn_norm(fused_context))

        # Baseline + perturbation-induced delta
        return fused_context + gene_update


class PerturbationModel(nn.Module):
    """Predict expression from control-cell profiles, chemical tokens, and cell coordinates."""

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
        normalization: bool = True,
        gene_residual: bool = True,
        attention_normalization: bool = True,
        chem_ffn_residual: bool = True,
        ffn_multiplier: int = 2,
        checkpoint_layers: bool = True,
        *,
        num_of_cell_line: int = 48,
    ):
        super().__init__()

        if num_of_cell_line < 1:
            raise ValueError("At least one cell line is required")

        self.use_checkpoint_layers = checkpoint_layers
        self.num_genes = num_of_genes
        self.use_gene_residual = gene_residual

        self.gene_embedding = nn.Embedding(num_of_genes, dim)
        self.cell_embedding = nn.Embedding(num_of_cell_line, dim)
        self.gene_norm = nn.LayerNorm(dim) if normalization else nn.Identity()

        self.chem_embedding = nn.Linear(chem_dim, dim)
        self.chem_norm = nn.LayerNorm(dim) if normalization else nn.Identity()

        self.layers = nn.ModuleList(
            [
                ExternalPerturbAttention(
                    dim=dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    normalization=normalization,
                    attention_normalization=attention_normalization,
                    chem_ffn_residual=chem_ffn_residual,
                    ffn_multiplier=ffn_multiplier,
                )
                for _ in range(num_layers)
            ]
        )

        self.conc_emb = nn.Linear(dim, conc_dim)

        self.conc_ffn_norm = nn.LayerNorm(conc_dim) if normalization else nn.Identity()

        self.post_norm = nn.LayerNorm(dim) if normalization else nn.Identity()

        self.conc_ffn = nn.Sequential(
            nn.Linear(conc_dim, dim),
            nn.GELU(),
            nn.Linear(dim, conc_dim),
        )

        self.merger = nn.Linear(dim + conc_dim, dim)
        self.merger_norm = nn.LayerNorm(dim) if normalization else nn.Identity()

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
        readout_chunk: int | None = None,
        *,
        query_chunk: int | None = None,
    ) -> torch.Tensor:
        """Predict (B, C_out, G) expression for the supplied cell coordinates.

        Control profiles are (B, G, C_in), chemical tokens are (B, Nc, F),
        and coordinates are (B, C_out, 2). Pass one integer cell-line ID per well
        in cell_id (B,). The mask marks valid chemical tokens.
        Query chunks limit co-expression attention memory. Readout chunks limit output cell memory.
        """
        # --- unit-normalise each gene's expression profile over the cell axis ---
        gene_norms = torch.linalg.norm(control_cell_line, dim=-1, keepdim=True)
        control_cell_line = control_cell_line / gene_norms.clamp_min(1e-12)

        batch_size = control_cell_line.shape[0]

        gene_embeddings = (
            self.gene_embedding(
                torch.arange(self.num_genes, device=control_cell_line.device)
            )
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )

        if cell_id.shape != (batch_size,):
            raise ValueError("cell_id must have shape (batch_size,)")
        cell_embeddings = self.cell_embedding(cell_id).unsqueeze(1)
        gene_embeddings = self.gene_norm(gene_embeddings * cell_embeddings)

        # Fixed chemical tokens are normalised once and reused by all blocks.
        chem_embeddings = self.chem_norm(self.chem_embedding(chem))

        # --- part 1: co-expression context via cosine kernel ---
        # Queries and keys are normalized expression profiles. Values are learned gene embeddings.
        concise_gene_embeddings = self.conc_emb(gene_embeddings)

        coexpression_context = _coexpression_attention(
            control_cell_line, concise_gene_embeddings, query_chunk
        )

        coexpression_context = concise_gene_embeddings + coexpression_context

        # Pre-Norm FFN with residual connection
        coexpression_context = coexpression_context + self.conc_ffn(
            self.conc_ffn_norm(coexpression_context)
        )

        gene_states = self.merger(torch.cat([gene_embeddings, coexpression_context], dim=-1))

        gene_states = self.merger_norm(gene_states)
        if self.use_gene_residual:
            gene_states = gene_embeddings + gene_states

        # --- part 2: chemical-conditioned layer stack ---
        for layer in self.layers:
            if self.use_checkpoint_layers and self.training and torch.is_grad_enabled():
                gene_states = checkpoint(layer, gene_states, chem_embeddings, chem_mask, use_reentrant=False)
            else:
                gene_states = layer(gene_states, chem_embeddings, chem_mask)

        gene_states = self.post_norm(gene_states)

        if readout_chunk is None:
            return self._readout(cell_coordi, gene_states)

        needs_grad = torch.is_grad_enabled() and gene_states.requires_grad
        outputs = []
        for coords in cell_coordi.split(readout_chunk, dim=1):
            if needs_grad:
                output = checkpoint(self._readout, coords, gene_states, use_reentrant=False)
            else:
                output = self._readout(coords, gene_states)
            outputs.append(output)
        return torch.cat(outputs, dim=1)

    def _readout(self, coords: torch.Tensor, gene_states: torch.Tensor) -> torch.Tensor:
        coords = coords.unsqueeze(2).expand(-1, -1, gene_states.shape[1], -1)
        states = gene_states.unsqueeze(1).expand(-1, coords.shape[1], -1, -1)
        features = torch.cat([coords, states], dim=-1)
        return self.coordi_layer(features).squeeze(-1)


def perturbation_loss(
    predicted_expression: torch.Tensor,
    target_expression: torch.Tensor,
    scale_exponent: float = 0.5,
) -> torch.Tensor:
    """Sum-over-genes squared error, averaged over cells and batch, then scaled.

    ``scale_exponent`` (``z`` in the notebook) divides the loss by
    ``num_genes ** z`` so the magnitude does not grow with the panel size.
    """
    num_genes = predicted_expression.shape[-1]

    loss = (target_expression - predicted_expression) ** 2
    loss = loss.sum(dim=-1)  # sum across genes
    loss = loss.mean(dim=-1)  # mean across cells
    loss = loss.mean()  # mean across batch

    return loss / (num_genes**scale_exponent)
