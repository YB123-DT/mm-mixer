"""Dialogue-level, read-only adapters for the released CSS feature pickles."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

INPUT_DIMS = {
    "iemocap": {"t": 1024, "a": 1582, "v": 342},
    "meld": {"t": 1024, "a": 300, "v": 342},
}
NUM_CLASSES = {"iemocap": 6, "meld": 7}
SPEAKERS = {"iemocap": 2, "meld": 9}
CLASS_NAMES = {
    "iemocap": ("happiness", "sadness", "neutral", "anger", "excited", "frustration"),
    "meld": ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"),
}


def _ids(value, split: str) -> list:
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    if isinstance(value, dict):
        if split not in value:
            raise ValueError(f"explicit dialogue-ID file does not define split {split!r}")
        value = value[split]
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError("dialogue_ids must be a sequence or a JSON path")
    result = list(value)
    if not result or len(set(result)) != len(result):
        raise ValueError("dialogue IDs must be nonempty and unique")
    return result


def _speakers(value, length: int, dataset: str) -> np.ndarray:
    array = np.asarray(value)
    if dataset == "iemocap" and array.ndim == 1:
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in array]
        if len(names) != length or not set(names) <= {"M", "F"}:
            raise ValueError("IEMOCAP speakers must be M/F or two-column one-hot vectors")
        array = np.asarray([[1., 0.] if x == "M" else [0., 1.] for x in names])
    array = np.asarray(array, dtype=np.float32)
    if array.shape != (length, SPEAKERS[dataset]):
        raise ValueError(f"invalid {dataset} speaker shape: {array.shape}")
    if (not np.isfinite(array).all()
            or not (np.isclose(array, 0., atol=1e-6)
                    | np.isclose(array, 1., atol=1e-6)).all()
            or not np.allclose(array.sum(-1), 1., atol=1e-6)):
        raise ValueError("valid utterances require exactly one active speaker")
    return array


class CSSDialogueDataset(Dataset):
    """Read one whole dialogue without changing any extracted feature values.

    CSS stores train/test dialogue IDs at fields 10/11. Its optional thirteenth
    field is not interpreted as a development split. Supply explicit IDs for
    an official development set or a train-side held-out partition.
    """

    def __init__(self, path, dataset: str, split: str = "train", dialogue_ids=None,
                 normalizer=None, normalization_modalities=""):
        dataset = dataset.lower()
        if dataset not in INPUT_DIMS:
            raise ValueError(f"unknown dataset: {dataset}")
        if split not in {"train", "dev", "test"}:
            raise ValueError("split must be train, dev, or test")
        if not isinstance(normalization_modalities, str):
            raise ValueError("normalization_modalities must be a string subset of tav")
        self.normalizer, self.normalization_modalities = normalizer, ""
        if normalizer is not None or normalization_modalities:
            from .normalization import canonical_modalities
            self.normalization_modalities = canonical_modalities(normalization_modalities)
            if self.normalization_modalities and normalizer is None:
                raise ValueError("normalization_modalities requires fitted normalization statistics")
            if normalizer is not None and (not hasattr(normalizer, "transform")
                    or normalizer.metadata.get("dataset") != dataset
                    or normalizer.metadata.get("input_dims") != INPUT_DIMS[dataset]):
                raise ValueError("normalizer does not match the dataset and input dimensions")
        self.dataset, self.split = dataset, split
        self.path = Path(path)
        with self.path.open("rb") as handle:
            objects = pickle.load(handle, encoding="latin1")
        expected = 12 if dataset == "iemocap" else 13
        if not isinstance(objects, (list, tuple)) or len(objects) != expected:
            raise ValueError(f"{dataset} CSS pickle must contain {expected} fields")
        self.ids, self.speakers, self.labels = objects[:3]
        self.features = {"t": objects[3], "a": objects[7], "v": objects[8]}
        train_ids, test_ids = list(objects[10]), list(objects[11])
        self.original_train_dialogue_ids, self.original_test_dialogue_ids = train_ids, test_ids
        if (len(set(train_ids)) != len(train_ids)
                or len(set(test_ids)) != len(test_ids)
                or set(train_ids) & set(test_ids)):
            raise ValueError("original train/test dialogue IDs must be unique and disjoint")
        if dialogue_ids is None:
            if split == "dev":
                raise ValueError("dev requires explicit dialogue IDs; field 12 is not assumed to be dev")
            dialogue_ids = train_ids if split == "train" else test_ids
        self.dialogue_ids = _ids(dialogue_ids, split)
        self._items = []
        for dialogue in self.dialogue_ids:
            self._items.append(self._validate_and_copy(dialogue))

    def _validate_and_copy(self, dialogue):
        try:
            raw_labels = np.asarray(self.labels[dialogue])
            length = len(raw_labels)
            if raw_labels.ndim != 1 or not length or len(self.ids[dialogue]) != length:
                raise ValueError(f"invalid or empty label/utterance sequence for {dialogue}")
            if not np.issubdtype(raw_labels.dtype, np.integer):
                raise ValueError("CSS emotion labels must be integers")
            if (raw_labels < 0).any() or (raw_labels >= NUM_CLASSES[self.dataset]).any():
                raise ValueError(f"emotion label outside {self.dataset} class range")
            item = {"dialogue_id": dialogue,
                    "labels": torch.tensor(raw_labels.copy(), dtype=torch.long),
                    "qmask": torch.tensor(_speakers(self.speakers[dialogue], length, self.dataset))}
            for modality, width in INPUT_DIMS[self.dataset].items():
                array = np.asarray(self.features[modality][dialogue], dtype=np.float32)
                if array.shape != (length, width) or not np.isfinite(array).all():
                    raise ValueError(f"invalid {modality} feature array for {dialogue}: {array.shape}")
                item[modality] = torch.tensor(array.copy(), dtype=torch.float32)
            if self.normalization_modalities:
                item = self.normalizer.transform(item, self.normalization_modalities)
            return item
        except KeyError as exc:
            raise ValueError(f"dialogue {dialogue!r} is missing a required CSS field") from exc

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        # A caller may augment a sample; cached features and source remain intact.
        return {key: value.clone() if isinstance(value, torch.Tensor) else value
                for key, value in self._items[index].items()}

    @staticmethod
    def collate_fn(items):
        return collate_dialogues(items)


def collate_dialogues(items: Sequence[dict]) -> dict:
    if not items:
        raise ValueError("cannot collate an empty dialogue batch")
    lengths = torch.tensor([item["labels"].numel() for item in items], dtype=torch.long)
    if (lengths <= 0).any():
        raise ValueError("dialogues must contain at least one utterance")
    for item, length in zip(items, lengths.tolist()):
        for key in ("t", "a", "v", "qmask"):
            if item[key].ndim != 2 or item[key].shape[0] != length:
                raise ValueError(f"unaligned {key} sequence in batch")
    mask_fields = ["physical_available" in item for item in items]
    if any(mask_fields) and not all(mask_fields):
        raise ValueError("physical_available must be supplied for every item in a batch")
    if all(mask_fields):
        for item, length in zip(items, lengths.tolist()):
            mask = item["physical_available"]
            if mask.shape != (length, 3) or mask.dtype != torch.bool:
                raise ValueError("physical_available must be bool[L,3]")
    result = {key: pad_sequence([item[key] for item in items], batch_first=True)
              for key in ("t", "a", "v", "qmask")}
    result["labels"] = pad_sequence([item["labels"] for item in items],
                                    batch_first=True, padding_value=-100)
    result["umask"] = torch.arange(int(lengths.max()))[None, :] < lengths[:, None]
    result["dialogue_ids"] = [item["dialogue_id"] for item in items]
    if all(mask_fields):
        result["physical_available"] = pad_sequence([item["physical_available"] for item in items],
                                                   batch_first=True, padding_value=False)
    return result
