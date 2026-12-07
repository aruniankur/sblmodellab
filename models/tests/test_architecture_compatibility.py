import tempfile, unittest
from pathlib import Path
import torch
from models.training.config import TrainingConfig
from models.training.modeling import create_model
from models.training.checkpoints import SCHEMA_VERSION, load_checkpoint

class ArchitectureCompatibilityTests(unittest.TestCase):
    def test_old_full_checkpoint_requires_a_new_run(self):
        cfg = TrainingConfig(heads=2, head_dim=8)
        config = dict(cfg.to_dict(), legacy_attention_norms=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            torch.save(dict(schema_version=13, config=config), path)
            with self.assertRaisesRegex(ValueError, "predates cell-line embeddings"):
                load_checkpoint(path)
            config["gene_statistics"] = True
            torch.save(dict(schema_version=13, config=config), path)
            with self.assertRaisesRegex(ValueError, "removed gene statistics"):
                load_checkpoint(path)

    def test_full_checkpoint_requires_the_saved_cell_line_mapping(self):
        cfg = TrainingConfig(heads=2, head_dim=8)
        model = create_model(cfg, 12, 6, num_cell_lines=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            checkpoint = dict(schema_version=SCHEMA_VERSION, config=cfg.to_dict(), model=model.state_dict())
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "cell-line ID mapping"):
                load_checkpoint(path)
            mapping = {"A": 0, "B": 1}
            checkpoint["plan"] = {"cell_line_ids": mapping}
            torch.save(checkpoint, path)
            _, saved = load_checkpoint(path)
            restored = create_model(TrainingConfig(**saved["config"]), 12, 6,
                                    num_cell_lines=len(saved["plan"]["cell_line_ids"]))
            restored.load_state_dict(saved["model"], strict=True)
            torch.testing.assert_close(model.cell_embedding.weight, restored.cell_embedding.weight)

    def test_new_schema_requires_architecture_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            config = TrainingConfig().to_dict()
            config.pop('ffn_multiplier')
            path = Path(directory) / 'last.pt'
            torch.save(dict(schema_version=8, config=config), path)
            with self.assertRaisesRegex(ValueError, 'FFN-width'):
                load_checkpoint(path)
