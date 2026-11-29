import unittest
from unittest.mock import patch

import torch

from models.model import ExternalPerturbAttention


class ChemicalContextTests(unittest.TestCase):
    def test_fixed_chemical_contribution_survives_zero_gene_attention_and_ffn(self):
        torch.manual_seed(6)
        block = ExternalPerturbAttention(16, 2, normalization=False)
        with torch.no_grad():
            for ffn in (block.chem_ffn, block.gene_ffn):
                ffn[-1].weight.zero_()
                ffn[-1].bias.zero_()
        x, chem = torch.randn(2, 7, 16), torch.randn(2, 3, 16)
        chemical_message = torch.randn_like(x)
        with patch("models.model.F.scaled_dot_product_attention", side_effect=[
            block.split_heads(chemical_message), block.split_heads(torch.zeros_like(x))
        ]):
            result = block(x, chem)
        torch.testing.assert_close(result, x + 0.2 * chemical_message)
        self.assertNotIn("chem_gate", dict(block.named_parameters()))


if __name__ == "__main__":
    unittest.main()
