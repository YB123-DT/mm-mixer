from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dialogue_mixer.data import (CLASS_NAMES, INPUT_DIMS, NUM_CLASSES, SPEAKERS,
                                CSSDialogueDataset, collate_dialogues)


def fixture(dataset):
    keys = ("train_short", "train_long", "test")
    lengths = (1, 3, 2)
    ids = {key: list(range(n)) for key, n in zip(keys, lengths)}
    speakers = {
        key: (["M", "F", "M"][:n] if dataset == "iemocap"
              else np.eye(SPEAKERS[dataset], dtype=np.float32)[np.arange(n)])
        for key, n in zip(keys, lengths)
    }
    labels = {key: list(range(n)) for key, n in zip(keys, lengths)}
    feats = {m: {key: np.full((n, d), i + 1., dtype=np.float64)
                 for i, (key, n) in enumerate(zip(keys, lengths))}
             for m, d in INPUT_DIMS[dataset].items()}
    values = [ids, speakers, labels, feats["t"], {}, {}, {}, feats["a"],
              feats["v"], {}, list(keys[:2]), [keys[-1]]]
    if dataset == "meld":
        values.append({"not_a_development_split": True})
    return values


class CSSDataTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, dataset, values=None):
        path = self.root / f"{dataset}.pkl"
        path.write_bytes(pickle.dumps(fixture(dataset) if values is None else values))
        return path

    def test_both_datasets_shapes_padding_and_no_mutation(self):
        for name in INPUT_DIMS:
            with self.subTest(dataset=name):
                dataset = CSSDialogueDataset(self.write(name), name)
                self.assertEqual(len(CLASS_NAMES[name]), NUM_CLASSES[name])
                batch = collate_dialogues([dataset[0], dataset[1]])
                self.assertEqual(batch["labels"].tolist(), [[0, -100, -100], [0, 1, 2]])
                self.assertEqual(batch["umask"].tolist(), [[True, False, False], [True] * 3])
                self.assertEqual(batch["qmask"].shape, (2, 3, SPEAKERS[name]))
                self.assertTrue(torch.equal(batch["qmask"].sum(-1), batch["umask"].float()))
                for m, width in INPUT_DIMS[name].items():
                    self.assertEqual(batch[m].shape, (2, 3, width))
                    self.assertEqual(batch[m].dtype, torch.float32)
                item = dataset[0]
                item["t"].zero_()
                self.assertTrue((dataset[0]["t"] == 1).all())
                test = CSSDialogueDataset(dataset.path, name, "test")
                self.assertEqual(test.dialogue_ids, ["test"])

    def test_dev_requires_explicit_ids_and_does_not_use_thirteenth_field(self):
        path = self.write("meld")
        with self.assertRaisesRegex(ValueError, "dev requires explicit"):
            CSSDialogueDataset(path, "meld", "dev")
        ids = self.root / "ids.json"
        ids.write_text(json.dumps({"train": ["train_long"], "dev": ["train_short"]}))
        dev = CSSDialogueDataset(path, "meld", "dev", ids)
        self.assertEqual(dev.dialogue_ids, ["train_short"])
        self.assertEqual(CSSDialogueDataset(path, "meld", "train", ids).dialogue_ids,
                         ["train_long"])

    def test_rejects_overlap_duplicates_and_missing_ids(self):
        values = fixture("iemocap")
        values[11] = ["train_short"]
        with self.assertRaisesRegex(ValueError, "unique and disjoint"):
            CSSDialogueDataset(self.write("iemocap", values), "iemocap")
        path = self.write("iemocap")
        for ids in (["train_short", "train_short"], []):
            with self.assertRaisesRegex(ValueError, "nonempty and unique"):
                CSSDialogueDataset(path, "iemocap", dialogue_ids=ids)
        with self.assertRaisesRegex(ValueError, "missing a required"):
            CSSDialogueDataset(path, "iemocap", dialogue_ids=["absent"])

    def test_rejects_bad_dimensions_nonfinite_labels_and_speakers(self):
        for kind in ("dimensions", "nonfinite", "labels", "speakers"):
            with self.subTest(kind=kind):
                values = fixture("meld")
                if kind == "dimensions": values[7]["train_short"] = np.zeros((1, 1024))
                elif kind == "nonfinite": values[3]["train_short"][0, 0] = np.nan
                elif kind == "labels": values[2]["train_short"] = [7]
                else: values[1]["train_short"][0] = 0
                with self.assertRaises(ValueError):
                    CSSDialogueDataset(self.write("meld", values), "meld")

    def test_iemocap_also_accepts_one_hot_speakers(self):
        values = fixture("iemocap")
        values[1] = {k: np.eye(2)[np.arange(len(v)) % 2]
                     for k, v in values[1].items()}
        dataset = CSSDialogueDataset(self.write("iemocap", values), "iemocap")
        self.assertEqual(dataset[1]["qmask"].shape, (3, 2))

    def test_wrong_schema_and_empty_batch(self):
        with self.assertRaisesRegex(ValueError, "13 fields"):
            CSSDialogueDataset(self.write("meld", fixture("iemocap")), "meld")
        with self.assertRaisesRegex(ValueError, "empty"):
            collate_dialogues([])


if __name__ == "__main__":
    unittest.main()
