import unittest

import torch

from models.model import ExternalPerturbAttention
from models.training.config import TrainingConfig, parse_args
from models.training.modeling import create_model


class ChemicalFFNResidualTests(unittest.TestCase):
    def test_zero_chemical_ffn_removes_chemical_context_from_joint_projection(self):
        torch.manual_seed(4)
        block = ExternalPerturbAttention(16, 2, dropout=0)
        with torch.no_grad():
            block.chem_ffn[2].weight.zero_()
            block.chem_ffn[2].bias.zero_()
        after = []
        h2 = block.kqv.register_forward_pre_hook(lambda m, args: after.append(args[0][..., 16:]))
        x, chem = torch.randn(1, 5, 16), torch.randn(1, 3, 16)
        block(x, chem)
        torch.testing.assert_close(after[-1], torch.zeros_like(after[-1]))
        h2.remove()

    def test_new_run_default_and_ablation(self):
        _, cfg = parse_args([])
        self.assertTrue(cfg.chem_ffn_residual)
        _, cfg = parse_args(["--no-chem-ffn-residual"])
        self.assertFalse(cfg.chem_ffn_residual)
        cfg.chem_ffn_residual = "yes"
        with self.assertRaisesRegex(ValueError, "chem_ffn_residual"):
            cfg.validate()


if __name__ == "__main__":
    unittest.main()
