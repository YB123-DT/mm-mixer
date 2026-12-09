"""CPU-only checks for the fixed Run-A tuning grid and its phase barrier."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/dialogue_css_run_a_tune_20261209"


def load_queue():
    spec = importlib.util.spec_from_file_location("_run_a_tuning_queue_tests", EXPERIMENT / "run_grid.py")
    module = importlib.util.module_from_spec(spec)
    # Importing queue helpers must not start a controller, query GPUs or submit jobs.
    with patch("subprocess.check_output", side_effect=AssertionError("import queried hardware")), \
         patch("subprocess.Popen", side_effect=AssertionError("import launched training")):
        spec.loader.exec_module(module)
    return module


QUEUE = load_queue()
PLAN = json.loads((EXPERIMENT / "plan.json").read_text())
DATASETS = ("iemocap", "meld")


def finish(record, score=.6):
    record.update(state="completed", output="/isolated/" + record["id"],
                  result={"state": "verified", "fresh_prediction_replay_exact": True,
                          "epochs": record["epochs"],
                          "selected": {"weighted_f1": score, "accuracy": score + .01, "epoch": 3}})
    return record


def initial_state():
    records = [job for ds in DATASETS for job in QUEUE.make_capacity_jobs(PLAN, ds)]
    return {"plan": deepcopy(PLAN), "phases": {ds: "capacity" for ds in DATASETS},
            "capacity_winners": {}, "jobs": {job["id"]: job for job in records}}


def jobs_for(state, dataset, stage):
    return [job for job in state["jobs"].values()
            if job["dataset"] == dataset and job["stage"] == stage]


def option(command, flag):
    if command.count(flag) != 1:
        raise AssertionError(f"expected one explicit {flag}: {command}")
    return command[command.index(flag) + 1]


class RunATuningQueueTests(unittest.TestCase):
    def test_capacity_grid_has_exact_twelve_configs_and_stable_tie_order(self):
        expected = list(product((256, 384, 512), (2, 3), (.3, .5)))
        self.assertEqual(PLAN["capacity_grid"], {"dim": [256, 384, 512], "layers": [2, 3], "dropout": [.3, .5]})
        for dataset in DATASETS:
            with self.subTest(dataset=dataset):
                records = QUEUE.make_capacity_jobs(PLAN, dataset)
                self.assertEqual(len(records), 12)
                self.assertEqual(len({record["id"] for record in records}), 12)
                self.assertEqual([record["capacity_index"] for record in records], list(range(12)))
                self.assertEqual([(r["dim"], r["layers"], r["dropout"]) for r in records], expected)
                for record in records:
                    self.assertEqual(record["dataset"], dataset)
                    self.assertEqual(record["stage"], "capacity")
                    self.assertEqual(record["state"], "queued")
                    self.assertEqual(record["auxiliary_weight"], .3)
                    self.assertEqual(record["modality_dropout"], .1)
                    self.assertEqual(record["seed"], 2025)

    def test_auxiliary_grid_has_twelve_configs_and_exactly_one_verified_reuse(self):
        self.assertEqual(PLAN["auxiliary_grid"], {"auxiliary_weight": [.1, .2, .3, .5],
                                                "modality_dropout": [0., .1, .15]})
        expected = set(product((.1, .2, .3, .5), (0., .1, .15)))
        for dataset in DATASETS:
            with self.subTest(dataset=dataset):
                winner = finish(QUEUE.make_capacity_jobs(PLAN, dataset)[7], .7)
                before = deepcopy(winner)
                records = QUEUE.make_auxiliary_jobs(PLAN, dataset, winner)
                self.assertEqual(len(records), 12)
                self.assertEqual(len({record["id"] for record in records}), 12)
                self.assertEqual({(r["auxiliary_weight"], r["modality_dropout"]) for r in records}, expected)
                reused = [record for record in records if record["state"] == "reused"]
                self.assertEqual(len(reused), 1)
                self.assertEqual((reused[0]["auxiliary_weight"], reused[0]["modality_dropout"]), (.3, .1))
                self.assertEqual(reused[0]["reused_from"], winner["id"])
                self.assertEqual(reused[0]["output"], winner["output"])
                self.assertEqual(reused[0]["result"], winner["result"])
                self.assertEqual(sum(record["state"] == "queued" for record in records), 11)
                for record in records:
                    self.assertEqual(tuple(record[k] for k in ("dim", "layers", "dropout")),
                                     tuple(winner[k] for k in ("dim", "layers", "dropout")))
                    self.assertEqual(record["stage"], "auxiliary")
                self.assertEqual(winner, before)

    def test_winner_selection_requires_complete_capacity_and_breaks_ties_by_grid_index(self):
        for dataset in DATASETS:
            with self.subTest(dataset=dataset):
                records = [finish(record, .65) for record in QUEUE.make_capacity_jobs(PLAN, dataset)]
                records[2]["result"]["selected"]["weighted_f1"] = .72
                records[9]["result"]["selected"]["weighted_f1"] = .72
                winner = QUEUE.select_capacity_winner(list(reversed(records)))
                self.assertEqual(winner["capacity_index"], 2)
                for invalid_state in ("queued", "running", "verifying", "failed"):
                    incomplete = deepcopy(records)
                    incomplete[7]["state"] = invalid_state
                    with self.subTest(state=invalid_state), self.assertRaises(ValueError):
                        QUEUE.select_capacity_winner(incomplete)
                for incomplete in (records[:-1], records + [deepcopy(records[0])]):
                    with self.assertRaises(ValueError):
                        QUEUE.select_capacity_winner(incomplete)

    def test_commands_lock_run_a_protocol_and_materialize_only_grid_values(self):
        self.assertEqual(PLAN["seed"], 2025)
        self.assertEqual(PLAN["selection"], "test")
        self.assertFalse(PLAN["class_weight"])
        self.assertTrue(PLAN["separate_auxiliary_mask"])
        self.assertEqual(PLAN["auxiliary_context"], "projection")
        self.assertNotIn(4, {gpu["index"] for gpu in PLAN["gpus"]})
        self.assertEqual({g["index"]: g["uuid"] for g in PLAN["gpus"]}, QUEUE.HEALTHY)
        for dataset in DATASETS:
            capacity = QUEUE.make_capacity_jobs(PLAN, dataset)
            auxiliary = QUEUE.make_auxiliary_jobs(PLAN, dataset, finish(deepcopy(capacity[5])))
            for record in capacity + auxiliary:
                with self.subTest(dataset=dataset, run=record["id"]):
                    command = QUEUE.build_command(PLAN, record, Path("/isolated/output"))
                    self.assertEqual(command[:5], [PLAN["python"], "-u", "-m", "dialogue_mixer", "train"])
                    self.assertEqual(option(command, "--dataset"), dataset)
                    self.assertEqual(option(command, "--pickle"), PLAN["datasets"][dataset]["pickle"])
                    self.assertEqual(option(command, "--output"), "/isolated/output")
                    self.assertEqual(option(command, "--server"), "biggpu")
                    self.assertEqual(option(command, "--device"), "cuda:0")
                    self.assertEqual(option(command, "--seed"), "2025")
                    self.assertEqual(option(command, "--selection"), "test")
                    self.assertEqual(option(command, "--auxiliary-context"), "projection")
                    for positive in ("--causal", "--no-class-weight", "--separate-auxiliary-mask",
                                     "--temporal-axis", "--speaker-decoupling", "--dynamic-modality", "--auxiliary-entropy"):
                        self.assertEqual(command.count(positive), 1)
                    for forbidden in ("--class-weight", "--no-causal", "--no-separate-auxiliary-mask",
                                      "--no-temporal-axis", "--no-speaker-decoupling", "--no-dynamic-modality", "--no-auxiliary-entropy"):
                        self.assertNotIn(forbidden, command)
                    expected_budget = (32, .0003, 100) if dataset == "iemocap" else (8, .0001, 50)
                    self.assertEqual((int(option(command, "--batch-size")), float(option(command, "--lr")),
                                      int(option(command, "--epochs"))), expected_budget)
                    for name in ("dim", "layers", "dropout", "auxiliary_weight", "modality_dropout"):
                        self.assertEqual(float(option(command, "--" + name.replace("_", "-"))), record[name])
                    for name, value in PLAN["fixed"].items():
                        self.assertEqual(float(option(command, "--" + name.replace("_", "-"))), value)

    def test_auxiliary_phase_waits_for_all_twelve_verified_capacity_runs(self):
        for last_state in ("queued", "running", "verifying"):
            with self.subTest(last_state=last_state):
                state = initial_state()
                capacity = jobs_for(state, "iemocap", "capacity")
                for record in capacity[:-1]:
                    finish(record)
                capacity[-1]["state"] = last_state
                before = deepcopy(state)
                QUEUE.advance_phases(state)
                self.assertEqual(state, before)
                self.assertFalse(jobs_for(state, "iemocap", "auxiliary"))

    def test_datasets_advance_independently_and_repeated_advancement_is_idempotent(self):
        for ready, waiting in (("iemocap", "meld"), ("meld", "iemocap")):
            with self.subTest(ready=ready):
                state = initial_state()
                for record in jobs_for(state, ready, "capacity"):
                    finish(record, .6 + record["capacity_index"] / 1000)
                QUEUE.advance_phases(state)
                self.assertEqual(state["phases"], {ready: "auxiliary", waiting: "capacity"})
                self.assertEqual(state["capacity_winners"][ready], jobs_for(state, ready, "capacity")[-1]["id"])
                self.assertEqual(len(jobs_for(state, ready, "auxiliary")), 12)
                self.assertEqual(len(jobs_for(state, waiting, "auxiliary")), 0)
                before = deepcopy(state)
                QUEUE.advance_phases(state)
                self.assertEqual(state, before)

    def test_failed_terminal_phase_blocks_dependent_runs_without_blocking_other_dataset(self):
        state = initial_state()
        for dataset in DATASETS:
            for record in jobs_for(state, dataset, "capacity"):
                finish(record)
        failed = jobs_for(state, "iemocap", "capacity")[5]
        failed["state"] = "failed"
        QUEUE.advance_phases(state)
        self.assertEqual(state["phases"], {"iemocap": "blocked", "meld": "auxiliary"})
        self.assertIn("iemocap", state["phase_failures"])
        self.assertFalse(jobs_for(state, "iemocap", "auxiliary"))
        for record in jobs_for(state, "meld", "auxiliary"):
            if record["state"] != "reused":
                finish(record)
        jobs_for(state, "meld", "auxiliary")[0]["state"] = "failed"
        QUEUE.advance_phases(state)
        self.assertEqual(state["phases"], {"iemocap": "blocked", "meld": "blocked"})
        self.assertIn("meld", state["phase_failures"])
        before = deepcopy(state)
        QUEUE.advance_phases(state)
        self.assertEqual(state, before)

    def test_complete_pipeline_is_forty_six_new_runs_plus_two_reused_results(self):
        state = initial_state()
        for record in state["jobs"].values():
            finish(record, .65 + record["capacity_index"] / 1000)
        QUEUE.advance_phases(state)
        self.assertEqual(len(state["jobs"]), 48)
        self.assertEqual(sum(record["state"] == "reused" for record in state["jobs"].values()), 2)
        self.assertEqual(sum(record["state"] == "queued" for record in state["jobs"].values()), 22)
        for record in state["jobs"].values():
            if record["state"] == "queued":
                finish(record)
        QUEUE.advance_phases(state)
        self.assertEqual(state["phases"], {dataset: "completed" for dataset in DATASETS})
        self.assertEqual(sum(record["state"] == "completed" for record in state["jobs"].values()), 46)
        self.assertEqual(sum(record["state"] == "reused" for record in state["jobs"].values()), 2)
        before = deepcopy(state)
        QUEUE.advance_phases(state)
        self.assertEqual(state, before)


if __name__ == "__main__":
    unittest.main()
