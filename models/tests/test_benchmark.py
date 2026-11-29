"""Capacity-sweep orchestration and real tiny training-worker tests."""
import csv
import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import test_training as fixtures
from models.benchmark import benchmark, isolated_trial, select_file, parse_args
from models.training.capacity import run_trial
from models.training.metrics import PassLog


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PipelineTests()
        self.fixture.setUp()

    def tearDown(self):
        self.fixture.tearDown()

    def config(self, **kwargs):
        return self.fixture.cfg(mode="single", file=str(self.fixture.data / "plate1_A.h5ad"), **kwargs)

    def test_invalid_heads(self):
        row = isolated_trial(self.config(model_type="full", dim=17), {}, 1)
        self.assertEqual(row["status"], "invalid")

    def test_real_isolated_control_training(self):
        result = isolated_trial(self.config(), {"steps": 1, "warmup": 1,
                                "max_vram_fraction": .99}, 60)
        self.assertIn(result["status"], ("fits", "tight", "cpu_completed"), result)
        self.assertEqual(result["completed_steps"], 1)
        self.assertEqual(result["n_genes"], 16)
        self.assertEqual(result["micro_batches_per_unit"], 2)
        self.assertGreater(result["seconds_per_unit"], 0)
        self.assertGreater(result["parameters"], 0)

    def test_full_worker_performs_training(self):
        with patch("models.training.capacity.load_chemistry", return_value=fixtures.FakeChemistry()):
            result = run_trial(self.config(model_type="full", accumulate_batches=False), steps=4, warmup=0)
        self.assertIn(result["status"], ("fits", "tight", "cpu_completed"), result)
        self.assertEqual(result["completed_steps"], 4)
        self.assertGreater(result["grad_total"], 0)

    def test_timeout_kills_worker(self):
        process = Mock()
        process.communicate.side_effect = [subprocess.TimeoutExpired("worker", .1), ("", "")]
        with patch("models.benchmark.subprocess.Popen", return_value=process):
            result = isolated_trial(self.config(), {}, .1)
        self.assertEqual(result["status"], "timeout")
        process.kill.assert_called_once()
        self.assertEqual(process.communicate.call_count, 2)

    def test_interrupt_kills_worker(self):
        process = Mock()
        process.communicate.side_effect = [KeyboardInterrupt, ("", "")]
        with patch("models.benchmark.subprocess.Popen", return_value=process):
            with self.assertRaises(KeyboardInterrupt):
                isolated_trial(self.config(), {}, 1)
        process.kill.assert_called_once()

    def test_four_real_steps_without_saved_reports(self):
        before = set(self.fixture.root.rglob("*"))
        with patch("models.benchmark.isolated_trial",
                   side_effect=lambda cfg, options, timeout: run_trial(cfg, **options)) as worker:
            row = benchmark(self.config(accumulate_batches=False))
        self.assertEqual(worker.call_args.args[1]["warmup"], 0)
        self.assertEqual(worker.call_args.args[1]["steps"], 4)
        self.assertEqual(row["completed_steps"], 4, row)
        self.assertEqual(len(row["step_seconds"]), 4)
        self.assertAlmostEqual(row["training_seconds"], sum(row["step_seconds"]))
        self.assertEqual(row["micro_batches_per_unit"], 1)
        self.assertEqual(set(self.fixture.root.rglob("*")), before)

    def test_progress_tracks_completed_updates(self):
        with patch("models.training.capacity.tqdm") as tqdm:
            result = run_trial(self.config(accumulate_batches=False), steps=4, warmup=0, progress=True)
        self.assertEqual(result["completed_steps"], 4, result)
        self.assertEqual(tqdm.call_args.kwargs["total"], 4)
        self.assertFalse(tqdm.call_args.kwargs["disable"])
        self.assertEqual(tqdm.return_value.update.call_count, 4)
        tqdm.return_value.close.assert_called_once()

    def test_failure_is_printed(self):
        with patch("models.benchmark.isolated_trial", return_value={
                "status": "oom", "completed_steps": 3, "reason": "out of memory"}), \
                patch("builtins.print") as printed:
            benchmark(self.config(accumulate_batches=False))
        self.assertIn("3/4", printed.call_args.args[0])
        self.assertIn("out of memory", printed.call_args.args[0])

    def test_selects_usable_real_file(self):
        cfg = self.config()
        cfg.file = ""
        self.assertTrue(Path(select_file(cfg)).is_file())

    def test_launcher_selects_file_before_single_mode_validation(self):
        from models.benchmark import main
        with patch("models.run.check_environment", return_value="off"), \
                patch("models.benchmark.sys.stdin.isatty", return_value=False), \
                patch("models.benchmark.benchmark", return_value={"completed_steps": 4}) as run:
            main(["--model", "control", "--root", str(self.fixture.data),
                  "--heads", "2", "--head-dim", "8", "--batch-size", "2", "--layers", "1",
                  "--min-cells", "2"])
        cfg = run.call_args.args[0]
        self.assertTrue(Path(cfg.file).is_file())
        self.assertEqual(cfg.query_chunk, 8192)
        cfg.validate()

    def test_interactive_query_chunk_and_explicit_override(self):
        from models.benchmark import main
        args = ["--model", "control", "--root", str(self.fixture.data),
                "--heads", "2", "--head-dim", "8", "--batch-size", "2", "--layers", "1",
                "--min-cells", "2"]
        with patch("models.run.check_environment", return_value="off"), \
                patch("models.benchmark.sys.stdin.isatty", return_value=True), \
                patch("models.benchmark.benchmark", return_value={"completed_steps": 4}) as run, \
                patch("builtins.input", side_effect=["-1", "4096"]) as prompt:
            main(args)
            self.assertEqual(prompt.call_count, 2)
            self.assertIn("[8192]", prompt.call_args.args[0])
            self.assertEqual(run.call_args.args[0].query_chunk, 4096)
            prompt.reset_mock()
            main([*args, "--query-chunk", "0"])
            prompt.assert_not_called()
            self.assertEqual(run.call_args.args[0].query_chunk, 0)

    def test_benchmark_cli_single_configuration(self):
        _, args = parse_args(["--heads", "8", "--head-dim", "32",
                              "--layers", "3", "--batch-size", "4"])
        self.assertEqual((args.heads, args.head_dim, args.layers, args.batch_size), (8, 32, 3, 4))
        self.assertFalse(hasattr(args, "steps"))
        self.assertFalse(hasattr(args, "warmup"))

    def test_gradient_csv_uses_eight_decimal_places_only_for_gradients(self):
        path = self.fixture.root / "log.csv"
        log = PassLog(path, ["gene_embedding"])
        values = {key: "" for key in log.fields}
        values.update(grad_total=1.23456789123, grad_gene_embedding=1.23456789e-8, loss=1.23456789123)
        log.write(values)
        log.close()
        with path.open(newline="") as fh:
            row = next(csv.DictReader(fh))
        self.assertEqual(row["grad_total"], "1.23456789")
        self.assertEqual(row["grad_gene_embedding"], "0.00000001")
        self.assertEqual(row["loss"], "1.23456789123")


if __name__ == "__main__":
    unittest.main()
