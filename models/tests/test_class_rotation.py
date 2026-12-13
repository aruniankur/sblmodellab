import copy
import io
from contextlib import redirect_stdout, redirect_stderr
import csv
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import test_training as fixtures
from models.training.config import TrainingConfig
from models.training.data import DataPlan, epoch_units
from models.training.engine import train
from models.training.gradient_monitor import GradientMonitor
from models.training.metrics import parameter_counts
from models.training.checkpoints import load_checkpoint


class ClassRotationTests(unittest.TestCase):
    def plan(self):
        samples = [f"w{i}" for i in range(16)]
        record = dict(path="plate1_A.h5ad", plate=1, cell_line="A", target_samples=samples,
                      target_drugs={s:f"d{i}" for i,s in enumerate(samples)}, control_samples=["c1","c2"])
        return DataPlan([record, {**record, "path":"plate2_A.h5ad", "plate":2},
                         {**record, "path":"plate1_V.h5ad", "cell_line":"V"}],
                        ["A"],["V"],4,["g"]*4,{f"d{i}":i//2+1 for i in range(16)})

    def test_all_files_distinct_classes_controls_and_four_epoch_coverage(self):
        plan=self.plan();cfg=TrainingConfig();rng=np.random.default_rng(8);state={};seen={}
        for _ in range(4):
            units=epoch_units(plan,cfg,rng,state)
            self.assertEqual(len(units),2)
            for u in units:
                self.assertEqual(u["cell_line"],"A")
                self.assertEqual(len(set(u["chemical_classes"])),2)
                self.assertEqual(set(u["selected_controls"]),{"c1","c2"})
                seen.setdefault(u["path"],set()).update(u["chemical_classes"])
        self.assertTrue(all(v==set(range(1,9)) for v in seen.values()))
        # Two drugs per class: the next cycle rotates to the other member.
        for _ in range(4):epoch_units(plan,cfg,rng,state)
        for counters in state["files"].values():
            self.assertEqual(set(counters["wells"].values()),{1})
            self.assertEqual(len(counters["wells"]),16)

    def test_sparse_files_and_larger_or_short_batches(self):
        plan=self.plan();plan.files=plan.files[:1];plan.files[0]["target_samples"]=["w0","w1","w2"]
        for b in (1,2,4):
            cfg=TrainingConfig(batch_size=b)
            u=epoch_units(plan,cfg,np.random.default_rng(0),{})[0]
            self.assertEqual(len(u["samples"]),min(b,3))
            self.assertEqual(len(set(u["samples"])),len(u["samples"]))
            if b>1:self.assertEqual(len(set(u["chemical_classes"])),2)
            self.assertEqual(len(u["selected_controls"]),len(u["samples"]))

    def test_schedule_and_counters_resume_exactly(self):
        plan=self.plan();cfg=TrainingConfig();rng=np.random.default_rng(7);state={}
        epoch_units(plan,cfg,rng,state)
        restored=json.loads(json.dumps(state));rng2=np.random.default_rng();rng2.bit_generator.state=copy.deepcopy(rng.bit_generator.state)
        self.assertEqual(epoch_units(plan,cfg,rng,state),epoch_units(plan,cfg,rng2,restored))
        self.assertEqual(state,restored)

    def test_capped_schedule_does_not_count_unselected_files(self):
        state={};units=epoch_units(self.plan(),TrainingConfig(max_units_per_epoch=1),np.random.default_rng(0),state)
        self.assertEqual(len(units),1);self.assertEqual(len(state["files"]),1)


class GradientMeasurementsTests(unittest.TestCase):
    def test_group_norms_missing_elements_and_actual_adamw_update(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 1))
        layer = model[0]
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[3., 4.]]))
            layer.bias.fill_(0.)
        layer.weight.grad = torch.tensor([[0., 2.]])
        groups = parameter_counts(model)
        monitor = GradientMonitor(model, groups, {})
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)

        measurements = monitor.before_clip()
        norms, total, before = measurements[:3]
        self.assertEqual(norms["0"], 2.)
        self.assertEqual(total, 2.)
        self.assertAlmostEqual(before["grad_rms_0"], 2 / np.sqrt(3))
        self.assertEqual(before["grad_zero_pct_0"], 50.)
        self.assertAlmostEqual(before["grad_none_pct_0"], 100 / 3)
        self.assertEqual(before["grad_weight_ratio_0"], 0.4)
        self.assertEqual(before["grad_energy_pct_0"], 100.)

        original = layer.weight.detach().clone()
        snapshots = monitor.snapshot()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        result = monitor.after_step(measurements, snapshots, float(layer.weight.grad.norm()), 0.5)
        expected = float((layer.weight.detach() - original).norm()) / 5.
        self.assertAlmostEqual(result["update_ratio_0"], expected)
        self.assertAlmostEqual(result["grad_total_post_clip"], 1., places=5)
        self.assertEqual(result["clip_frequency_100"], 1.)

        layer.weight.grad[0, 1] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "grad_nonfinite_pct_0.*50"):
            monitor.before_clip()


class ClassRotationPipelineTests(unittest.TestCase):
    def test_real_pipeline_exact_resume_and_logged_pairing(self):
        fixture=fixtures.PipelineTests();fixture.setUp()
        try:
            mapping=fixture.root/"classes.json"
            mapping.write_text(json.dumps({"classes":{"drugA":1,"drugB":8}}))
            cfg=fixture.cfg(model_type="full",chemical_classes=str(mapping),
                            batch_size=2,epochs=1)
            with patch("models.training.checkpoints.TRAINED_ROOT",fixture.root/"runs"), patch("models.training.engine.load_chemistry",return_value=fixtures.FakeChemistry()):
                stdout, stderr = io.StringIO(), io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    run=train(copy.deepcopy(cfg))
                self.assertIn("4 updates per epoch",stdout.getvalue())
                self.assertNotIn("B=",stderr.getvalue())
                _,reference=load_checkpoint(run)
                interrupted=copy.deepcopy(cfg);interrupted.max_steps=2
                partial=train(interrupted)
                train(resume=str(partial),additional_epochs=1)
                _,resumed=load_checkpoint(partial)
            self.assertEqual(reference["plan"]["cell_line_ids"], {"A": 0, "B": 1})
            self.assertEqual(resumed["plan"]["cell_line_ids"], reference["plan"]["cell_line_ids"])
            self.assertEqual(reference["model"]["cell_embedding.weight"].shape[0], 2)
            self.assertEqual(reference["progress"]["optimizer_step"],4)
            self.assertEqual(reference["progress"]["sampler_state"],resumed["progress"]["sampler_state"])
            for key,value in reference["model"].items():
                torch.testing.assert_close(value,resumed["model"][key],rtol=0,atol=0)
            with (run/"log.csv").open() as f:rows=list(csv.DictReader(f))
            with (partial / "log.csv").open() as f:
                resumed_rows = list(csv.DictReader(f))
            for row, resumed_row in zip(rows, resumed_rows, strict=True):
                for key in row:
                    if key.startswith(("act_grad_", "emb_", "grad_", "clip_", "update_ratio_")):
                        self.assertEqual(row[key], resumed_row[key], key)
                activations = [float(value) for key, value in row.items() if key.startswith("act_grad_")]
                self.assertEqual(len(activations), 10)
                self.assertTrue(all(np.isfinite(value) and value > 0 for value in activations))
                self.assertAlmostEqual(float(row["emb_active_row_pct_cell_embedding"]), 50.)
                self.assertLessEqual(float(row["grad_total_post_clip"]), cfg.grad_clip + 1e-6)
                self.assertAlmostEqual(sum(float(value) for key, value in row.items()
                                           if key.startswith("grad_energy_pct_")), 100.)
                details=json.loads(row["batch_samples"])
                self.assertEqual({d["control_sample"] for d in details},{"dmso1","dmso2"})
                self.assertEqual({d["chemical_class"] for d in details},{1,8})
                self.assertEqual(row["batch_size"],"2")
        finally:fixture.tearDown()
