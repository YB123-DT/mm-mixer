# Source: vendor/meld/multiattn.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset

# vendor/meld/multiattn.py:105
class MELDDataset(Dataset):
    def __init__(
        self,
        metadata,
        visual_features,
        audio_features,
        text_features,
        label_encoder,
        modalities,
        embed_dims,
        is_training=False,
        augmentation_config=None,
    ):
        self.metadata = metadata.reset_index(drop=True)
        self.visual_features = visual_features
        self.audio_features = audio_features
        self.text_features = text_features
        self.label_encoder = label_encoder
        self.modalities = modalities
        self.embed_dims = embed_dims
        self.is_training = is_training
        self.augmentation_config = augmentation_config or {}

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        sample = self.metadata.iloc[idx]
        key = f"dia{sample['Dialogue_ID']}_utt{sample['Utterance_ID']}"
        features = {}

        if "t" in self.modalities:
            t = np.array(self.text_features.get(key, np.zeros(self.embed_dims["t"])))
            if self.is_training:
                cfg = self.augmentation_config.get("t", {})
                dropout_prob = cfg.get("dropout_prob", 0.2)
                noise_std = cfg.get("noise_std", 0.1)
                shuffle_prob = cfg.get("shuffle_prob", 0.3)
                shuffle_ratio = cfg.get("shuffle_ratio", 0.1)
                scale_prob = cfg.get("scale_prob", 0.4)
                scale_low = cfg.get("scale_low", 0.8)
                scale_high = cfg.get("scale_high", 1.2)
                dropout_mask = np.random.rand(len(t)) > 0.8
                t_aug = t.copy()
                if dropout_prob > 0:
                    dropout_mask = np.random.rand(len(t)) < dropout_prob
                    t_aug[dropout_mask] = 0
                if noise_std > 0:
                    noise = np.random.normal(0, noise_std, size=t.shape)
                    t_aug = t_aug + noise
                if shuffle_ratio > 0 and np.random.rand() < shuffle_prob:
                    shuffle_size = max(1, int(shuffle_ratio * len(t_aug)))
                    shuffle_indices = np.random.choice(len(t_aug), size=shuffle_size, replace=False)
                    shuffled_values = t_aug[shuffle_indices].copy()
                    np.random.shuffle(shuffled_values)
                    t_aug[shuffle_indices] = shuffled_values
                if np.random.rand() < scale_prob:
                    scale = np.random.uniform(scale_low, scale_high)
                    t_aug = t_aug * scale
                features["t"] = torch.tensor(t_aug, dtype=torch.float32)
            else:
                features["t"] = torch.tensor(t, dtype=torch.float32)

        if "a" in self.modalities:
            a = np.array(self.audio_features.get(key, np.zeros(self.embed_dims["a"])))
            if self.is_training:
                cfg = self.augmentation_config.get("a", {})
                noise = np.random.normal(0, cfg.get("noise_std", 0.05), size=a.shape)
                a_aug = a + noise
                features["a"] = torch.tensor(a_aug, dtype=torch.float32)
            else:
                features["a"] = torch.tensor(a, dtype=torch.float32)

        if "v" in self.modalities:
            v = np.array(self.visual_features.get(key, np.zeros(self.embed_dims["v"])))
            if self.is_training:
                cfg = self.augmentation_config.get("v", {})
                scale_low = cfg.get("scale_low", 0.95)
                scale_high = cfg.get("scale_high", 1.05)
                scale = np.random.uniform(scale_low, scale_high)
                v_aug = v * scale
                features["v"] = torch.tensor(v_aug, dtype=torch.float32)
            else:
                features["v"] = torch.tensor(v, dtype=torch.float32)

        features["_dialogue_id"] = int(sample["Dialogue_ID"])
        features["_utterance_id"] = int(sample["Utterance_ID"])
        label = self.label_encoder.transform([sample["Emotion"]])[0]
        return features, torch.tensor(label, dtype=torch.long)


# vendor/meld/multiattn.py:198
def custom_collate(batch):
    feats, labels = zip(*batch)
    batch_feats = {}
    for mod in feats[0].keys():
        if mod in META_KEYS:
            batch_feats[mod] = torch.tensor([f[mod] for f in feats])
        else:
            batch_feats[mod] = torch.stack([f[mod] for f in feats])
    return batch_feats, torch.stack(labels)

