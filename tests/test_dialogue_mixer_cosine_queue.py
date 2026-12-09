"""CPU-only protocol checks for the authorized twelve-run cosine screen."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/dialogue_css_run_a_cosine_20261209"
GPU_UUIDS = {0: "GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45",
             1: "GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049",
             2: "GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4",
             3: "GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a"}


def option(command, flag):
    if command.count(flag) != 1:
        raise AssertionError(f"expected one explicit {flag}: {command}")
    return command[command.index(flag) + 1]


class RunACosineQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("_run_a_cosine_queue_tests", EXPERIMENT / "run_grid.py")
        cls.queue = importlib.util.module_from_spec(spec)
        with patch("subprocess.check_output", side_effect=AssertionError("import queried hardware")), \
             patch("subprocess.Popen", side_effect=AssertionError("import submitted training")):
            spec.loader.exec_module(cls.queue)
        cls.plan = json.loads((EXPERIMENT / "plan.json").read_text())

    def test_exact_twelve_unique_grid_points_and_budgets(self):
        original = deepcopy(self.plan)
        jobs = list(self.queue.make_jobs(self.plan))
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({job["id"] for job in jobs}), 12)
        self.assertEqual(self.plan, original)
        self.assertEqual(jobs, list(self.queue.make_jobs(self.plan)))
        expected = {("iemocap", dim, 2, .5, 32, lr, 100)
                    for dim in (256, 512) for lr in (2e-4, 3e-4, 4e-4, 5e-4)}
        expected |= {("meld", 256, 2, .5, 32, lr, 50)
                     for lr in (1e-5, 3e-5, 5e-5, 1e-4)}
        actual = {(j["dataset"], j["dim"], self.plan["fixed"]["layers"], self.plan["fixed"]["dropout"],
                   j["batch_size"], j["lr"], j["epochs"]) for j in jobs}
        self.assertEqual(actual, expected)
        self.assertEqual(sum(job["dataset"] == "iemocap" for job in jobs), 8)
        self.assertEqual(sum(job["dataset"] == "meld" for job in jobs), 4)

    def test_every_command_explicitly_preserves_run_a_and_cosine_protocol(self):
        for job in self.queue.make_jobs(self.plan):
            with self.subTest(run=job["id"]):
                before = deepcopy(job)
                plan_before = deepcopy(self.plan)
                command = self.queue.build_command(self.plan, job, Path("/isolated/test output"))
                self.assertTrue(all(isinstance(token, str) for token in command))
                self.assertEqual(command[1:5], ["-u", "-m", "dialogue_mixer", "train"])
                self.assertEqual(option(command, "--dataset"), job["dataset"])
                self.assertEqual(option(command, "--output"), "/isolated/test output")
                self.assertEqual(option(command, "--server"), "biggpu")
                self.assertEqual(option(command, "--device"), "cuda:0")
                self.assertEqual(option(command, "--seed"), "2025")
                self.assertEqual(option(command, "--selection"), "test")
                self.assertEqual(option(command, "--auxiliary-context"), "projection")
                self.assertEqual(option(command, "--lr-scheduler"), "cosine")
                for positive in ("--causal", "--no-class-weight", "--separate-auxiliary-mask",
                                 "--temporal-axis", "--speaker-decoupling", "--dynamic-modality", "--auxiliary-entropy"):
                    self.assertEqual(command.count(positive), 1)
                for forbidden in ("--no-causal", "--class-weight", "--no-separate-auxiliary-mask",
                                  "--no-temporal-axis", "--no-speaker-decoupling", "--no-dynamic-modality", "--no-auxiliary-entropy"):
                    self.assertNotIn(forbidden, command)
                self.assertEqual(job, before)
                self.assertEqual(self.plan, plan_before)

    def test_effective_numeric_settings_include_fixed_regularization_and_grid_overrides(self):
        fixed = {"--layers": 2, "--dropout": .5, "--heads": 8, "--ffn-ratio": 4, "--attention-dropout": .1,
                 "--weight-decay": 1e-4, "--auxiliary-weight": .3,
                 "--modality-dropout": .1, "--threads": 1}
        for job in self.queue.make_jobs(self.plan):
            with self.subTest(run=job["id"]):
                command = self.queue.build_command(self.plan, job, "/isolated/run")
                for key in ("dim", "batch_size", "lr", "epochs"):
                    self.assertEqual(float(option(command, "--" + key.replace("_", "-"))), job[key])
                for flag, value in fixed.items():
                    self.assertEqual(float(option(command, flag)), value)
                self.assertTrue(option(command, "--pickle").endswith(
                    "iemocap_multimodal_features.pkl" if job["dataset"] == "iemocap" else "meld_multimodal_features.pkl"))

    def test_only_authorized_healthy_gpu_uuids_can_be_scheduled(self):
        whitelist = {device["index"]: device["uuid"] for device in self.plan["gpus"]}
        self.assertEqual(whitelist, GPU_UUIDS)
        self.assertEqual(self.queue.HEALTHY, GPU_UUIDS)
        self.assertNotIn(4, whitelist)
        self.assertNotIn(7, whitelist)


if __name__ == "__main__":
    unittest.main()
