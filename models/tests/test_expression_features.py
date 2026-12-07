"""Tests for log-scale, cell-order-invariant magnitude features and model fusion."""
import math
import unittest

import torch

from models.expression_features import GENE_STAT_NAMES, gene_expression_statistics
from models.control_model import ControlPerturbationModel
from models.model import PerturbationModel


class ExpressionFeatureTests(unittest.TestCase):
    def test_five_statistics_are_on_the_supplied_log_scale(self):
        x = torch.tensor([[[0., 1., 2., 3.], [0., 0., 0., 0.],
                           [0., 0., 2., 0.], [2., 2., 2., 2.]]])
        expected = torch.tensor([[[1.5, math.sqrt(1.25), .75, 2., 2.8],
                                  [0., 0., 0., 0., 0.],
                                  [.5, math.sqrt(.75), .25, 2., 2.],
                                  [2., 0., 1., 2., 2.]]])
        actual = gene_expression_statistics(x)
        self.assertEqual(len(GENE_STAT_NAMES), 5)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, gene_expression_statistics(x[..., [3, 1, 0, 2]]))

    def test_one_cell_empty_input_and_finite_input_gradients(self):
        x = torch.tensor([[[0.], [2.]]], requires_grad=True)
        actual = gene_expression_statistics(x)
        torch.testing.assert_close(actual, torch.tensor([[[0., 0., 0., 0., 0.], [2., 0., 1., 2., 2.]]]))
        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for invalid in (torch.zeros(2, 4), torch.zeros(1, 4, 0)):
            with self.assertRaises(ValueError):
                gene_expression_statistics(invalid)

    def test_fp32_statistics_inside_autocast(self):
        x = torch.tensor([[[0., .1, .3, .9]]])
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = gene_expression_statistics(x)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, gene_expression_statistics(x))

    def test_control_merger_receives_five_features(self):
        torch.manual_seed(7)
        control = torch.rand(1, 16, 8)
        control[control < .2] = 0
        coords = torch.randn(1, 4, 2)
        kwargs = dict(dim=16, conc_dim=4, num_of_genes=16)
        model = ControlPerturbationModel(**kwargs).eval()
        self.assertEqual(model.merger.in_features, 16 + 4 + 5)
        captured = []
        handle = model.merger.register_forward_pre_hook(lambda m, args: captured.append(args[0].detach()))
        first = model(control, coords, query_chunk=5, readout_chunk=2)
        handle.remove()
        torch.testing.assert_close(captured[0][..., -5:], gene_expression_statistics(control))
        permuted = model(control[..., [4, 1, 7, 3, 0, 6, 5, 2]], coords, query_chunk=5, readout_chunk=2)
        torch.testing.assert_close(first, permuted, atol=1e-6, rtol=1e-5)
        scaled = model(control * 3, coords, query_chunk=5, readout_chunk=2)
        self.assertGreater(float((first - scaled).abs().max()), 1e-5)
        first.square().mean().backward()
        self.assertTrue(torch.isfinite(model.merger.weight.grad).all())
        self.assertGreater(float(model.merger.weight.grad[:, -5:].abs().sum()), 0)
        ablated = ControlPerturbationModel(**kwargs, gene_statistics=False).eval()
        self.assertEqual(ablated.merger.in_features, 16 + 4)
        with torch.no_grad():
            torch.testing.assert_close(ablated(control, coords), ablated(control * 3, coords),
                                       atol=1e-6, rtol=1e-5)

    def test_full_merger_uses_only_gene_embeddings_and_coexpression(self):
        model = PerturbationModel(dim=16, conc_dim=4, num_heads=2, num_layers=1,
                                  num_of_genes=16, chem_dim=5).eval()
        self.assertEqual(model.merger.in_features, 16 + 4)
        control = torch.rand(1, 16, 8)
        chem = torch.rand(1, 3, 5)
        coords = torch.randn(1, 4, 2)
        ids = torch.tensor([0])
        with torch.no_grad():
            output = model(control, chem, coords, ids)
            permuted = model(control.flip(-1), chem, coords, ids)
        torch.testing.assert_close(output, permuted, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
