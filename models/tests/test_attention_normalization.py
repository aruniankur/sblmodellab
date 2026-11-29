import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models.model import ExternalPerturbAttention
from models.training.checkpoints import load_checkpoint
from models.training.config import TrainingConfig


class AttentionNormalizationTests(unittest.TestCase):
    def test_block_normalizes_inputs_before_projections(self):
        torch.manual_seed(9)
        block = ExternalPerturbAttention(16, 2, dropout=0).eval()
        self.assertEqual({n for n, m in block.named_modules() if isinstance(m, torch.nn.LayerNorm)},
                         {"gene_query_norm", "chem_kv_norm", "chem_ffn_norm", "gene_attn_norm", "gene_ffn_norm"})
        x = torch.randn(2, 7, 16, requires_grad=True)
        chem = torch.randn(2, 3, 16, requires_grad=True)
        calls = []
        projections = []
        joint_inputs = []
        original = F.scaled_dot_product_attention
        def capture(q, k, v, **kwargs):
            calls.append((q, k, v))
            return original(q, k, v, **kwargs)
        handle = block.kqv.register_forward_hook(lambda m, a, result: projections.append(result))
        norm_handle = block.gene_attn_norm.register_forward_pre_hook(lambda m, a: joint_inputs.append(a[0]))
        with patch("models.model.F.scaled_dot_product_attention", side_effect=capture):
            out = block(x, chem)
        handle.remove()
        norm_handle.remove()
        k, v = block.kv_linear(block.chem_kv_norm(chem)).chunk(2, -1)
        for actual, expected in zip(calls[0], (block.q_linear(block.gene_query_norm(x)), k, v)):
            torch.testing.assert_close(actual, block.split_heads(expected))
        torch.testing.assert_close(projections[0], block.kqv(block.gene_attn_norm(joint_inputs[0])))
        k, q, v = projections[0].chunk(3, -1)
        for actual, expected in zip(calls[1], (q, k, v)):
            torch.testing.assert_close(actual, block.split_heads(expected))
        out.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(chem.grad).all())

    def test_full_checkpoint_with_legacy_attention_norms_is_rejected(self):
        config = TrainingConfig(dim=16, conc_dim=4, heads=2).to_dict()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            for schema, legacy_fields in (
                (10, {}),
                (12, {"legacy_attention_norms": True, "joint_normalization": True}),
            ):
                with self.subTest(schema=schema):
                    torch.save(dict(schema_version=schema, config={**config, **legacy_fields}), path)
                    with self.assertRaisesRegex(ValueError, "removed legacy attention norms"):
                        load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
