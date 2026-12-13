import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models.training.metrics import PassLog
from models.tahoe_data import BackedFile, normalize_log1p
from models.training.baselines import SampleBaselineCache, sample_baseline_losses
import test_training as fixtures


class MeanBaselineTests(unittest.TestCase):
    def test_cached_summaries_match_dense_reference_and_reload(self):
        fixture = fixtures.PipelineTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        path = fixture.data / "plate1_A.h5ad"
        backed = BackedFile(str(path))
        self.addCleanup(backed.close)
        cache_directory = fixture.root / "samples"
        stored = SampleBaselineCache(cache_directory, 1).get(backed)
        dense = {}
        for well in backed.wells:
            cells = normalize_log1p(backed.read_rows(well.rows))
            dense[well.sample] = cells
            count, total = stored[well.sample]
            self.assertEqual(count, len(cells))
            np.testing.assert_allclose(total, cells.astype(np.float64).sum(axis=0), atol=1e-5)

        # A second cache instance loads the saved arrays without reopening CSR rows.
        backed.read_sorted_csr = None
        cached = SampleBaselineCache(cache_directory, 1).get(backed)
        target = dense["drug1"][0]
        input_loss, target_loss = sample_baseline_losses(
            torch.from_numpy(target), cached["dmso1"], cached["drug1"], 0.5
        )
        input_expected = ((target - dense["dmso1"].mean(axis=0)) ** 2).sum() / target.size**0.5
        target_expected = ((target - dense["drug1"][1:].mean(axis=0)) ** 2).sum() / target.size**0.5
        self.assertAlmostEqual(input_loss, input_expected, places=5)
        self.assertAlmostEqual(target_loss, target_expected, places=5)
        _, singleton = sample_baseline_losses(
            torch.from_numpy(target), cached["dmso1"], (1, target), 0.5
        )
        self.assertIsNone(singleton)

    def test_csv_trims_uncommitted_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'log.csv'
            log = PassLog(path, ['gene_embedding'])
            fields = log.fields
            log.close()
            row = {f: '' for f in fields}
            row.update(backward_pass='1', loss='4.123456789', grad_gene_embedding='0.00000001')
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
                writer.writerow({**row, 'backward_pass': '999'})
            log = PassLog(path, ['gene_embedding'], committed_passes=1)
            log.write({**row, 'backward_pass': 2,
                       'i_mean_loss': 3.5, 'grad_total': 1e-8, 'grad_gene_embedding': 1e-8})
            log.close()
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r['backward_pass'] for r in rows], ['1', '2'])
            self.assertEqual(rows[0]['loss'], '4.123456789')
            self.assertEqual(rows[0]['i_mean_loss'], '')
            self.assertEqual(rows[1]['i_mean_loss'], '3.5')
            self.assertEqual(rows[1]['grad_gene_embedding'], '0.00000001')

    def test_csv_migration_still_rejects_different_parameter_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'log.csv'
            log = PassLog(path, ['gene_embedding'])
            log.close()
            with self.assertRaisesRegex(ValueError, 'parameter groups'):
                PassLog(path, ['different_model'])


if __name__ == '__main__':
    unittest.main()
