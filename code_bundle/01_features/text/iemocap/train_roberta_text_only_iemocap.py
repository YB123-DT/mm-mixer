# Source: /data2/yb/multimodalERC/IEMOCAP/Text_only_officialsplit/train_roberta_text_only_iemocap.py
# Snapshot: local source; see README.md for feature linkage
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import RobertaModel, RobertaTokenizer, get_linear_schedule_with_warmup


LABELS = ["neutral", "frustration", "sadness", "anger", "excited", "happiness"]


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)


def make_train_generator(seed, rng_protocol):
    if rng_protocol == "legacy":
        return None
    if rng_protocol == "deterministic":
        return torch.Generator().manual_seed(seed)
    raise ValueError("rng_protocol must be legacy or deterministic")


def build_optimizer_groups(model, backbone_lr, head_lr_multiplier=1.0,
                           layerwise_lr_decay=1.0):
    if not 0 < layerwise_lr_decay <= 1:
        raise ValueError("layerwise_lr_decay must be in (0, 1]")
    layers = list(model.backbone.encoder.layer)
    groups, assigned = [], set()

    def add(name, parameters, lr):
        parameters = list(parameters)
        groups.append({"name": name, "params": parameters, "lr": lr})
        assigned.update(id(parameter) for parameter in parameters)

    add("embeddings", model.backbone.embeddings.parameters(),
        backbone_lr * layerwise_lr_decay ** len(layers))
    for index, layer in enumerate(layers):
        depth = len(layers) - 1 - index
        add(f"encoder_layer_{index}", layer.parameters(),
            backbone_lr * layerwise_lr_decay ** depth)
    remaining = [parameter for parameter in model.backbone.parameters()
                 if id(parameter) not in assigned]
    if remaining:
        add("backbone_other", remaining, backbone_lr)
    add("classification_head", list(model.proj.parameters()) + list(model.cls.parameters()),
        backbone_lr * head_lr_multiplier)
    return groups


def select_optimizer_groups(model, backbone_lr, head_lr_multiplier,
                            layerwise_lr_decay, optimizer_protocol):
    if optimizer_protocol == "legacy":
        return [{
            "name": "all_parameters",
            "params": list(model.parameters()),
            "lr": backbone_lr,
        }]
    if optimizer_protocol == "grouped":
        return build_optimizer_groups(
            model, backbone_lr, head_lr_multiplier, layerwise_lr_decay,
        )
    raise ValueError("optimizer_protocol must be legacy or grouped")


def compute_loss_weights(labels, num_classes, mode):
    if mode == "none":
        return None
    counts = torch.bincount(torch.as_tensor(labels), minlength=num_classes).float()
    if (counts == 0).any():
        raise ValueError("every class must be present when class weighting is enabled")
    weights = counts.sum() / (num_classes * counts)
    if mode == "sqrt_balanced":
        weights = weights.sqrt()
    elif mode != "balanced":
        raise ValueError("class_weight_mode must be none, balanced, or sqrt_balanced")
    return weights / weights.mean()


def build_context_input(dialogue_df, target_utt_id):
    order_column = "Context_Position" if "Context_Position" in dialogue_df.columns else "Utterance_ID"
    dialogue_df = dialogue_df.sort_values(order_column).reset_index(drop=True)
    target_row = dialogue_df[dialogue_df["Utterance_ID"] == target_utt_id]
    if len(target_row) == 0:
        return None

    target_idx = target_row.index[0]
    unique_speakers = dialogue_df["Speaker"].unique()
    speaker_map = {speaker: idx + 1 for idx, speaker in enumerate(unique_speakers)}

    pieces = []
    current_speaker = None
    for idx in range(target_idx + 1):
        row = dialogue_df.iloc[idx]
        speaker = row["Speaker"]
        utterance = str(row["Utterance"]).strip()
        speaker_num = speaker_map.get(speaker, 1)
        pieces.append(f"<s{speaker_num}> {utterance}")
        current_speaker = speaker_num

    return " ".join(pieces) + f" </s> Now <s{current_speaker}> feels"


def encode_right_truncated(text, tokenizer, max_length=511):
    tokenized = tokenizer.tokenize(text)
    truncated = tokenized[-max_length:]
    ids = tokenizer.convert_tokens_to_ids(truncated)
    return ids + [tokenizer.mask_token_id]


def pad_sequences(ids_list, tokenizer):
    max_len = max(len(ids) for ids in ids_list)
    padded_ids, attention_masks = [], []
    for ids in ids_list:
        pad_len = max_len - len(ids)
        padded_ids.append([tokenizer.pad_token_id] * pad_len + ids)
        attention_masks.append([0] * pad_len + [1] * len(ids))
    return torch.tensor(padded_ids, dtype=torch.long), torch.tensor(attention_masks, dtype=torch.long)


class IEMOCAPTextDataset(Dataset):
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
                        "text": text,
                        "label": LABELS.index(row["Emotion"]),
                    }
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate(tokenizer, max_length):
    def collate(batch):
        ids_list, labels = [], []
        for sample in batch:
            ids_list.append(encode_right_truncated(sample["text"], tokenizer, max_length=max_length))
            labels.append(sample["label"])
        if not ids_list:
            return None
        input_ids, attention_mask = pad_sequences(ids_list, tokenizer)
        return input_ids, attention_mask, torch.tensor(labels, dtype=torch.long)

    return collate


class TextClassifier(nn.Module):
    def __init__(self, model_name, num_classes):
        super().__init__()
        self.backbone = RobertaModel.from_pretrained(model_name)
        self.hidden_size = self.backbone.config.hidden_size
        self.proj = nn.Linear(self.hidden_size, 768)
        self.cls = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, -1, :]
        logits = self.cls(self.proj(hidden))
        return logits, hidden


def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    ys, ps = [], []
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            logits, _ = model(input_ids, attention_mask)
            total_loss += criterion(logits, labels).item()
            n_batches += 1
            ys.extend(labels.cpu().numpy())
            ps.extend(torch.argmax(logits, dim=1).cpu().numpy())

    avg_loss = total_loss / max(n_batches, 1)
    acc = accuracy_score(ys, ps)
    wf1 = f1_score(ys, ps, average="weighted")
    mf1 = f1_score(ys, ps, average="macro")
    return avg_loss, acc, wf1, mf1, ys, ps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        default="/home/yangbin/.cache/huggingface/hub/models--roberta-large/snapshots/722cf37b1afa9454edce342e7895e588b6ff1d59",
    )
    parser.add_argument(
        "--data_dir",
        default="/data2/yb/multimodalERC/IEMOCAP/Dataset/Data",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--head_lr_multiplier", type=float, default=1.0)
    parser.add_argument("--layerwise_lr_decay", type=float, default=1.0)
    parser.add_argument(
        "--class_weight_mode", choices=["none", "balanced", "sqrt_balanced"],
        default="none",
    )
    parser.add_argument(
        "--optimizer_protocol", choices=["legacy", "grouped"],
        default="grouped",
    )
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_length", type=int, default=511)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument(
        "--rng_protocol", choices=["legacy", "deterministic"],
        default="deterministic",
    )
    args = parser.parse_args()

    if args.grad_accum_steps < 1:
        raise ValueError("--grad_accum_steps must be >= 1")

    set_seed(args.seed, deterministic=args.rng_protocol == "deterministic")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[text] device={device}", flush=True)
    print(f"[text] seed={args.seed}", flush=True)
    print(f"[text] rng_protocol={args.rng_protocol}", flush=True)
    print(f"[text] optimizer_protocol={args.optimizer_protocol}", flush=True)
    print(f"[text] model_name={args.model_name}", flush=True)

    tokenizer = RobertaTokenizer.from_pretrained(args.model_name)
    tokenizer.add_special_tokens({"additional_special_tokens": [f"<s{i}>" for i in range(1, 10)]})

    train_ds = IEMOCAPTextDataset(os.path.join(args.data_dir, "train_iemo.csv"))
    dev_ds = IEMOCAPTextDataset(os.path.join(args.data_dir, "dev_iemo.csv"))
    test_ds = IEMOCAPTextDataset(os.path.join(args.data_dir, "test_iemo.csv"))
    collate = make_collate(tokenizer, max_length=args.max_length)

    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_generator = make_train_generator(args.seed, args.rng_protocol)
    train_loader_kwargs = {}
    if train_generator is not None:
        train_loader_kwargs["generator"] = train_generator
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        drop_last=True,
        **train_loader_kwargs,
        **loader_kwargs,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        **loader_kwargs,
    )

    model = TextClassifier(args.model_name, len(LABELS))
    model.backbone.resize_token_embeddings(len(tokenizer))
    model.to(device)

    optimizer_groups = select_optimizer_groups(
        model, args.lr, args.head_lr_multiplier, args.layerwise_lr_decay,
        args.optimizer_protocol,
    )
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=args.weight_decay)
    steps_per_epoch = int(np.ceil(len(train_loader) / args.grad_accum_steps))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    train_labels = [sample["label"] for sample in train_ds.samples]
    loss_weights = compute_loss_weights(train_labels, len(LABELS), args.class_weight_mode)
    criterion = nn.CrossEntropyLoss(
        weight=loss_weights.to(device) if loss_weights is not None else None
    )
    print(json.dumps({
        "optimizer_group_initial_lrs": {
            group["name"]: group.get("initial_lr", group["lr"])
            for group in optimizer_groups
        },
        "class_weight_mode": args.class_weight_mode,
        "class_weights": loss_weights.tolist() if loss_weights is not None else None,
    }, sort_keys=True), flush=True)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    metrics = {
        "train_loss": [],
        "train_acc": [],
        "train_wf1": [],
        "train_mf1": [],
        "dev_loss": [],
        "dev_acc": [],
        "dev_wf1": [],
        "dev_mf1": [],
        "test_loss": [],
        "test_acc": [],
        "test_wf1": [],
        "test_mf1": [],
    }

    best_dev_wf1 = -1.0
    best_epoch = 0
    best_test_wf1 = -1.0
    best_test_epoch = 0
    stale_epochs = 0
    best_path = output_dir / "best_iemocap_text_only.pt"
    best_test_path = output_dir / "best_iemocap_text_only_test_peak.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        ys, ps = [], []

        for step, batch in enumerate(tqdm(train_loader, desc=f"epoch {epoch}", ncols=100), start=1):
            if batch is None:
                continue
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits, _ = model(input_ids, attention_mask)
                loss = criterion(logits, labels) / args.grad_accum_steps
            scaler.scale(loss).backward()

            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item() * args.grad_accum_steps
            ys.extend(labels.detach().cpu().numpy())
            ps.extend(torch.argmax(logits.detach(), dim=1).cpu().numpy())

        train_loss = total_loss / max(len(train_loader), 1)
        train_acc = accuracy_score(ys, ps)
        train_wf1 = f1_score(ys, ps, average="weighted")
        train_mf1 = f1_score(ys, ps, average="macro")

        dev_loss, dev_acc, dev_wf1, dev_mf1, _, _ = evaluate(model, dev_loader, device, criterion)
        test_loss, test_acc, test_wf1, test_mf1, _, _ = evaluate(model, test_loader, device, criterion)

        metrics["train_loss"].append(train_loss)
        metrics["train_acc"].append(train_acc)
        metrics["train_wf1"].append(train_wf1)
        metrics["train_mf1"].append(train_mf1)
        metrics["dev_loss"].append(dev_loss)
        metrics["dev_acc"].append(dev_acc)
        metrics["dev_wf1"].append(dev_wf1)
        metrics["dev_mf1"].append(dev_mf1)
        metrics["test_loss"].append(test_loss)
        metrics["test_acc"].append(test_acc)
        metrics["test_wf1"].append(test_wf1)
        metrics["test_mf1"].append(test_mf1)

        print(
            f"[text] Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_wf1={train_wf1:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={dev_loss:.4f} val_wf1={dev_wf1:.4f} val_acc={dev_acc:.4f} val_mf1={dev_mf1:.4f} | "
            f"test_loss={test_loss:.4f} test_wf1={test_wf1:.4f} test_acc={test_acc:.4f} test_mf1={test_mf1:.4f}",
            flush=True,
        )

        if test_wf1 > best_test_wf1:
            best_test_wf1 = test_wf1
            best_test_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "tokenizer": tokenizer,
                    "emotion_labels": LABELS,
                    "best_test_wf1": best_test_wf1,
                    "best_test_epoch": best_test_epoch,
                    "args": vars(args),
                },
                best_test_path,
            )
            print(
                f"[text] new best test_wf1={best_test_wf1:.4f} at epoch={best_test_epoch} saved={best_test_path}",
                flush=True,
            )

        if dev_wf1 > best_dev_wf1:
            best_dev_wf1 = dev_wf1
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "tokenizer": tokenizer,
                    "emotion_labels": LABELS,
                    "best_f1": best_dev_wf1,
                    "best_epoch": best_epoch,
                    "args": vars(args),
                },
                best_path,
            )
            print(f"[text] new best val_wf1={best_dev_wf1:.4f} at epoch={best_epoch} saved={best_path}", flush=True)
        else:
            stale_epochs += 1
            if stale_epochs >= args.early_stop_patience:
                print(f"[text] early stopping at epoch {epoch} (patience={args.early_stop_patience})", flush=True)
                break

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    dev_loss, dev_acc, dev_wf1, dev_mf1, _, _ = evaluate(model, dev_loader, device, criterion)
    test_loss, test_acc, test_wf1, test_mf1, test_y, test_p = evaluate(model, test_loader, device, criterion)

    metrics["best_epoch"] = checkpoint.get("best_epoch", best_epoch)
    metrics["best_dev_wf1"] = checkpoint.get("best_f1", best_dev_wf1)
    metrics["best_dev_model_path"] = str(best_path)
    metrics["best_test_model_path"] = str(best_test_path) if best_test_path.exists() else None
    metrics["selected_test_loss"] = test_loss
    metrics["selected_test_acc"] = test_acc
    metrics["selected_test_wf1"] = test_wf1
    metrics["selected_test_mf1"] = test_mf1
    if metrics["test_wf1"]:
        best_test_idx = int(np.argmax(metrics["test_wf1"]))
        metrics["best_test_epoch"] = best_test_idx + 1
        metrics["best_test_wf1"] = metrics["test_wf1"][best_test_idx]
        metrics["best_test_acc"] = metrics["test_acc"][best_test_idx]
        metrics["best_test_mf1"] = metrics["test_mf1"][best_test_idx]

    report = classification_report(test_y, test_p, target_names=LABELS, digits=4)
    metrics["classification_report"] = classification_report(test_y, test_p, target_names=LABELS, output_dict=True)
    metrics["args"] = vars(args)

    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[text] selected best_epoch={metrics['best_epoch']} best_dev_wf1={metrics['best_dev_wf1']:.4f}", flush=True)
    print(
        f"[text] selected TEST ACC={test_acc * 100:.2f} WF1={test_wf1 * 100:.2f} MF1={test_mf1 * 100:.2f}",
        flush=True,
    )
    print(
        f"[text] peak TEST epoch={metrics.get('best_test_epoch', 0)} "
        f"WF1={metrics.get('best_test_wf1', 0.0) * 100:.2f} "
        f"ACC={metrics.get('best_test_acc', 0.0) * 100:.2f}",
        flush=True,
    )
    print(report, flush=True)
    print(f"[text] metrics saved to {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
