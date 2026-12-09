# Source: /data2/yb/multimodalERC/IEMOCAP/Text_only_officialsplit/extract_text_features_from_checkpoint.py
# Snapshot: local source; see README.md for feature linkage
import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import RobertaTokenizer

from train_roberta_text_only_iemocap import TextClassifier, build_context_input, encode_right_truncated, pad_sequences, LABELS


class IEMOCAPFeatureDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path, encoding="utf8")
        df = df[df["Emotion"].isin(LABELS)].reset_index(drop=True)
        self.samples = []
        for dialogue_id in df["Dialogue_ID"].unique():
            dialogue_df = df[df["Dialogue_ID"] == dialogue_id].copy()
            for _, row in dialogue_df.iterrows():
                text = build_context_input(dialogue_df, row["Utterance_ID"])
                if text is None:
                    continue
                self.samples.append(
                    {
                        "dialogue_id": int(row["Dialogue_ID"]),
                        "utterance_id": int(row["Utterance_ID"]),
                        "text": text,
                    }
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate(tokenizer, max_length):
    def collate(batch):
        ids_list = []
        keys = []
        for sample in batch:
            ids_list.append(
                encode_right_truncated(sample["text"], tokenizer, max_length=max_length)
            )
            keys.append(f"dia{sample['dialogue_id']}_utt{sample['utterance_id']}")

        input_ids, attention_mask = pad_sequences(ids_list, tokenizer)
        return input_ids, attention_mask, keys

    return collate


def extract_one_split(model, tokenizer, csv_path, output_json, device, batch_size, max_length, num_workers):
    dataset = IEMOCAPFeatureDataset(csv_path)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available() and device.type == "cuda",
        collate_fn=make_collate(tokenizer, max_length=max_length),
    )

    features = {}
    model.eval()
    with torch.no_grad():
        for input_ids, attention_mask, keys in tqdm(loader, desc=f"extract {Path(csv_path).name}", ncols=100):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            _, hidden = model(input_ids, attention_mask)
            hidden = hidden.detach().cpu().numpy()
            for key, feat in zip(keys, hidden):
                features[key] = feat.tolist()

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(features, f)
    print(f"[extract] saved={output_json} count={len(features)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--model_name",
        default="/home/yangbin/.cache/huggingface/hub/models--roberta-large/snapshots/722cf37b1afa9454edce342e7895e588b6ff1d59",
    )
    parser.add_argument(
        "--data_dir",
        default="/data2/yb/multimodalERC/IEMOCAP/Dataset/Data",
    )
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=511)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"[extract] device={device}", flush=True)
    print(f"[extract] checkpoint={args.checkpoint}", flush=True)

    tokenizer = RobertaTokenizer.from_pretrained(args.model_name)
    tokenizer.add_special_tokens({"additional_special_tokens": [f"<s{i}>" for i in range(1, 10)]})

    model = TextClassifier(args.model_name, len(LABELS))
    model.backbone.resize_token_embeddings(len(tokenizer))

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    split_to_csv = {
        "train": os.path.join(args.data_dir, "train_iemo.csv"),
        "dev": os.path.join(args.data_dir, "dev_iemo.csv"),
        "test": os.path.join(args.data_dir, "test_iemo.csv"),
    }
    split_to_dir = {
        "train": "train_features",
        "dev": "dev_features",
        "test": "test_features",
    }

    for split, csv_path in split_to_csv.items():
        out_json = os.path.join(args.output_root, split_to_dir[split], "text_features.json")
        extract_one_split(
            model=model,
            tokenizer=tokenizer,
            csv_path=csv_path,
            output_json=out_json,
            device=device,
            batch_size=args.batch_size,
            max_length=args.max_length,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
