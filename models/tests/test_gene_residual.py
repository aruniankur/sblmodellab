"""Residual placement, identity gradient path, and legacy forward compatibility."""
import tempfile
import unittest
from pathlib import Path
import torch
from models.control_model import ControlPerturbationModel
from models.model import PerturbationModel
from models.training.checkpoints import load_checkpoint

class GeneResidualTests(unittest.TestCase):
    def test_control_identity_path_precedes_norm(self):
        model = ControlPerturbationModel(dim=16, conc_dim=4, num_of_genes=8).eval()
        with torch.no_grad():
            model.merger.weight.zero_()
            model.merger.bias.zero_()
        captured = []
        handle = model.merger_norm.register_forward_pre_hook(lambda m, args: captured.append(args[0]))
        args = (torch.rand(1, 8, 6), torch.rand(1, 3, 2))
        model(*args)
        torch.testing.assert_close(captured[0], model.gene_embedding.weight.unsqueeze(0))
        captured[0].sum().backward()
        torch.testing.assert_close(model.gene_embedding.weight.grad, torch.ones_like(model.gene_embedding.weight))
        model.use_gene_residual = False
        model(*args)
        torch.testing.assert_close(captured[-1], torch.zeros_like(captured[-1]))
        handle.remove()

    def test_full_identity_path_uses_cell_conditioned_genes_after_merger_norm(self):
        model = PerturbationModel(dim=16, conc_dim=4, num_heads=2, num_layers=1,
                                  num_of_genes=8, chem_dim=5, num_of_cell_line=2).eval()
        with torch.no_grad():
            model.merger.weight.zero_()
            model.merger.bias.zero_()
        captured = []
        handle = model.layers[0].register_forward_pre_hook(lambda m, args: captured.append(args[0]))
        ids = torch.tensor([0, 1])
        args = (torch.rand(2, 8, 6), torch.rand(2, 2, 5), torch.rand(2, 3, 2), ids)
        model(*args)
        condition = model.cell_embedding(ids).unsqueeze(1)
        expected = model.gene_norm(model.gene_embedding.weight.unsqueeze(0) * condition)
        torch.testing.assert_close(captured[0], expected)
        self.assertFalse(torch.allclose(captured[0][0], captured[0][1]))
        captured[0][..., 0].sum().backward()
        self.assertTrue((model.cell_embedding.weight.grad.abs().sum(dim=-1) > 0).all())
        model.use_gene_residual = False
        model(*args)
        torch.testing.assert_close(captured[-1], torch.zeros_like(captured[-1]))
        handle.remove()

    def test_old_checkpoint_disables_residual_and_new_requires_setting(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'last.pt'
            torch.save({'schema_version':3,'config':{'model_type':'control','normalization':'layernorm','gene_statistics':True}},path)
            _,state=load_checkpoint(path)
            self.assertFalse(state['config']['gene_residual'])
            torch.save({'schema_version':4,'config':{'model_type':'control','normalization':'layernorm','gene_statistics':True}},path)
            with self.assertRaisesRegex(ValueError,'gene-residual'):load_checkpoint(path)

if __name__=='__main__':unittest.main()
