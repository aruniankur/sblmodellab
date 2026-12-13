import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models.model import ExternalPerturbAttention


class AttentionNormalizationTests(unittest.TestCase):
    def test_block_normalizes_inputs_before_projections(self):
        torch.manual_seed(9)
        block = ExternalPerturbAttention(16, 2, dropout=0).eval()
        self.assertEqual({n for n, m in block.named_modules() if isinstance(m, torch.nn.RMSNorm)},
                         {"block_pre", "block_post"})
        x = torch.randn(2, 7, 16, requires_grad=True)
        chem = torch.randn(2, 3, 16, requires_grad=True)
        calls = []
        projections = []
        original = F.scaled_dot_product_attention
        def capture(q, k, v, **kwargs):
            calls.append((q, k, v))
            return original(q, k, v, **kwargs)
        handle = block.kqv.register_forward_hook(lambda m, a, result: projections.append(result))
        with patch("models.model.F.scaled_dot_product_attention", side_effect=capture):
            out = block(x, chem)
        handle.remove()
        k, v = block.kv_linear(chem).chunk(2, -1)
        for actual, expected in zip(calls[0], (block.q_linear(block.block_pre(x)), k, v)):
            torch.testing.assert_close(actual, block.split_heads(expected))
        k, q, v = projections[0].chunk(3, -1)
        for actual, expected in zip(calls[1], (q, k, v)):
            torch.testing.assert_close(actual, block.split_heads(expected))
        out.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(chem.grad).all())

if __name__ == "__main__":
    unittest.main()
