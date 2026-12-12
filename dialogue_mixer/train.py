"""Explicit training entry; defaults to the requested test-WF1 selection rule."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
from dataclasses import asdict
from numbers import Real
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from .data import CSSDialogueDataset, CLASS_NAMES, collate_dialogues
from .loss import balanced_class_weights, dialogue_loss, power_class_weights
from .model import DialogueMMMixer, MixerConfig, build_model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    labels, predictions = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch)
        valid = batch["umask"].bool()
        labels.extend(batch["labels"][valid].cpu().tolist())
        predictions.extend(output["logits"].argmax(-1)[valid].cpu().tolist())
    if not labels:
        raise ValueError("empty evaluation split")
    return {"weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(labels, predictions)),
            "class_f1": f1_score(labels, predictions, labels=list(range(model.config.classes)), average=None, zero_division=0).tolist(),
            "labels": labels, "predictions": predictions}


def move_batch(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def is_improvement(score, previous):
    return score > previous


def make_lr_scheduler(optimizer, policy, epochs):
    """Schedule once after each epoch; the first epoch uses the base LR."""
    if policy == "none":
        return None
    if policy != "cosine" or epochs < 1:
        raise ValueError("expected LR policy none/cosine and a positive epoch budget")
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.)


def validate_biggpu_devices(visible, inventory):
    devices = {int(index.strip()): uuid.strip() for index, uuid in
               (line.split(",", 1) for line in inventory.splitlines() if line.strip())}
    if 4 not in devices:
        raise ValueError("cannot identify biggpu host GPU 4 in device inventory")
    allowed = {uuid for index, uuid in devices.items() if index != 4}
    selected = [token.strip() for token in visible.split(",")]
    if not selected or len(set(selected)) != len(selected) or not all(token in allowed for token in selected):
        raise ValueError("biggpu requires complete healthy GPU UUIDs; host GPU 4 and numeric ordinals are prohibited")


def run_training(args, config):
    av_decay = getattr(args, "av_classifier_weight_decay", None)
    rdrop_alpha = getattr(args, "rdrop_alpha", 0.)
    if not math.isfinite(rdrop_alpha) or rdrop_alpha < 0:
        raise ValueError("rdrop_alpha must be finite and nonnegative")
    if av_decay is not None and (not math.isfinite(av_decay) or av_decay < args.weight_decay
                                or av_decay * args.lr >= 1
                                or config.fusion_mode != "concat" or config.classifier_head != "linear"):
        raise ValueError("A/V classifier decay requires concat-linear and a valid stronger decay")
    power = getattr(args, "class_weight_power", None)
    if power is not None:
        if not args.class_weight:
            raise ValueError("class_weight_power requires class_weight=True")
        if isinstance(power, bool) or not isinstance(power, Real) or not math.isfinite(power) or power < 0:
            raise ValueError("class weight power must be finite and nonnegative")
        power = float(power)
    destination = Path(args.output)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("use an empty output directory for a new run")
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0 or args.weight_decay < 0 or args.auxiliary_weight < 0:
        raise ValueError("invalid training hyperparameters")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda"):
        # CUDA_VISIBLE_DEVICES must be set by the caller on the assigned server.
        import os
        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise ValueError("set CUDA_VISIBLE_DEVICES to an approved healthy GPU before training")
        if args.server == "biggpu":
            inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
            validate_biggpu_devices(os.environ["CUDA_VISIBLE_DEVICES"], inventory)
        torch.cuda.manual_seed_all(args.seed)
    modalities = getattr(args, "normalization_modalities", "")
    stats_path = getattr(args, "normalization_stats", None)
    if modalities not in ("", "a", "v", "av", "tav"):
        raise ValueError("normalization_modalities must be empty, a, v, av, or tav")
    normalizer = None
    normalization = None
    if modalities:
        if not stats_path:
            raise ValueError("normalization modalities require a precomputed statistics file")
        from .normalization import FeatureZScore
        normalizer = FeatureZScore.load(stats_path, dataset=args.dataset)
    preprocessing = dict(normalizer=normalizer, normalization_modalities=modalities) if normalizer is not None else {}
    train = CSSDialogueDataset(args.pickle, args.dataset, "train", dialogue_ids=args.train_ids, **preprocessing)
    test = CSSDialogueDataset(args.pickle, args.dataset, "test", dialogue_ids=args.test_ids, **preprocessing)
    if set(train.dialogue_ids) & set(test.dialogue_ids):
        raise ValueError("training/test dialogue overlap")
    if normalizer is not None:
        metadata = normalizer.metadata
        fit_ids = metadata["fit_dialogue_ids"]
        if not set(fit_ids) <= set(train.dialogue_ids) or set(fit_ids) & set(test.dialogue_ids):
            raise ValueError("normalization statistics must use only the actual training split")
        if metadata["missing_threshold"] != config.missing_threshold:
            raise ValueError("normalization and model physical-availability thresholds differ")
        normalization = {
            "path": normalizer.path, "sha256": normalizer.sha256, "modalities": modalities,
            "dataset": metadata["dataset"], "feature_sha256": metadata["feature_sha256"],
            "fit_dialogue_ids": fit_ids, "fit_ids_sha256": metadata["fit_ids_sha256"],
            "input_dims": metadata["input_dims"], "epsilon": metadata["epsilon"],
            "missing_threshold": metadata["missing_threshold"],
            "counts": {m: metadata["modalities"][m]["count"] for m in ("t", "a", "v")},
            "fit_scope": "explicit_training_subset", "test_statistics_used": False}
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_dialogues)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, collate_fn=collate_dialogues)
    device = torch.device(args.device)
    model = build_model(config).to(device)
    from .nonlinear_training import make_optimizer
    optimizer, nonlinear_lr_policy = make_optimizer(
        model, lr=args.lr, weight_decay=args.weight_decay,
        up_lr_multiplier=getattr(args, "nonlinear_up_lr_multiplier", 1.))
    scheduler = make_lr_scheduler(optimizer, getattr(args, "lr_scheduler", "none"), args.epochs)
    train_labels = torch.cat([train[i]["labels"] for i in range(len(train))])
    class_counts = torch.bincount(train_labels, minlength=config.classes)
    class_weights = None
    weight_policy = "none"
    if args.class_weight:
        if power is None:
            class_weights = balanced_class_weights(train_labels, config.classes).to(device)
            weight_policy = "train_balanced_N_over_Cn"
        else:
            class_weights = power_class_weights(train_labels, config.classes, power).to(device)
            weight_policy = "train_power_mean_one"
    destination.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with Path(args.pickle).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if normalizer is not None and normalizer.metadata["feature_sha256"] != digest.hexdigest():
        raise ValueError("normalization statistics do not match the input feature pickle")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.SubprocessError:
        version_file = Path(__file__).resolve().parents[2] / "source_commit.txt"
        commit = version_file.read_text().strip() if version_file.exists() else None
    payload = {"model": asdict(config), "training": vars(args), "selection": "strict_peak_test_wf1",
               "effective_auxiliary_policy": {
                   "auxiliary_supervision": config.use_auxiliary_supervision,
                   "router_entropy": config.router_entropy_mode,
                   "fusion_entropy": config.fusion_entropy_mode},
               "effective_structure_policy": {
                   "temporal_upgrade": config.temporal_upgrade,
                   "route_groups": config.route_groups,
                   "modality_embedding": config.modality_embedding},
               "effective_modality_mixing": config.modality_mixing_mode,
               "effective_fusion_policy": {"fusion_mode": config.fusion_mode,
                                           "classifier_head": config.classifier_head},
               "effective_static_groups": config.static_groups,
               "effective_temporal_sharing": config.temporal_sharing,
               "effective_ffn_sharing": config.ffn_sharing,
               "effective_gated_static_m": config.gated_static_m,
               "effective_input_dropout": config.input_dropout,
               "effective_synergy_mode": config.synergy_mode,
               "effective_m_axis_variant": config.m_axis_variant,
               "effective_mechanism_policy": {
                   "temporal_mechanism": config.temporal_mechanism,
                   "speaker_transition": config.speaker_transition,
                   "av_classifier_weight_decay": av_decay,
                   "rdrop_alpha": rdrop_alpha,
                   "rdrop_shared_modality_mask": rdrop_alpha > 0},
               "normalization": normalization,
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "classes": CLASS_NAMES[args.dataset], "pickle_sha256": digest.hexdigest(),
               "train_dialogue_ids": train.dialogue_ids, "test_dialogue_ids": test.dialogue_ids,
               "class_weight_policy": weight_policy,
               "class_weight_power": power,
               "class_weight_ratio": (float((class_weights.double().max() / class_weights.double().min()).item())
                                      if class_weights is not None else None),
               "train_class_counts": class_counts.tolist(),
               "class_weights": class_weights.cpu().tolist() if class_weights is not None else None,
               "source_commit": commit, "source_sha256": {
                   p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).resolve().parent.glob("*.py")},
               "environment": {"torch": torch.__version__, "numpy": np.__version__, "device": str(device)}}
    if nonlinear_lr_policy is not None:
        payload["nonlinear_up_lr_policy"] = nonlinear_lr_policy
    if scheduler is not None:
        payload["lr_scheduler"] = {"name": "cosine", "T_max": args.epochs, "eta_min": 0.,
                                   "step_unit": "epoch", "step_timing": "after_training_and_evaluation"}
    (destination / "config.json").write_text(json.dumps(payload, indent=2) + "\n")
    best, best_metrics, history = float("-inf"), None, []
    for epoch in range(1, args.epochs + 1):
        applied_lr = optimizer.param_groups[0]["lr"] if scheduler is not None else None
        applied_group_lrs = [g["lr"] for g in optimizer.param_groups]
        model.train()
        total, count = 0.0, 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            if rdrop_alpha:
                from .mechanism_training import rdrop_forward_pair, rdrop_losses
                first, second = rdrop_forward_pair(model, batch)
                losses = rdrop_losses(first, second, batch["labels"], args.auxiliary_weight,
                                      class_weights, rdrop_alpha)
            else:
                output = model(batch)
                losses = dialogue_loss(output, batch["labels"], args.auxiliary_weight, class_weights=class_weights)
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError("nonfinite training loss")
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if av_decay is not None:
                from .mechanism_training import apply_classifier_excess_decay
                apply_classifier_excess_decay(model, optimizer, av_decay)
            optimizer.step()
            n = int(batch["umask"].sum())
            total += losses["loss"].detach().item() * n
            count += n
        metrics = evaluate(model, test_loader, device)
        compact = {k: v for k, v in metrics.items() if k not in {"labels", "predictions"}}
        row = {"epoch": epoch, "train_loss": total / count, **compact}
        if scheduler is not None:
            scheduler.step()
            row.update(learning_rate=applied_lr, next_learning_rate=optimizer.param_groups[0]["lr"])
        if nonlinear_lr_policy is not None:
            row.update(learning_rates=applied_group_lrs,
                       next_learning_rates=[g["lr"] for g in optimizer.param_groups])
        history.append(row)
        (destination / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if is_improvement(metrics["weighted_f1"], best):
            best = metrics["weighted_f1"]
            best_metrics = {"epoch": epoch, "selection": "strict_peak_test_wf1", **compact}
            checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                        "config": payload, "metrics": best_metrics,
                        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                                "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}}
            if scheduler is not None:
                checkpoint["scheduler"] = scheduler.state_dict()
            torch.save(checkpoint, destination / "best_test.pt")
            (destination / "best_test_metrics.json").write_text(json.dumps(best_metrics, indent=2) + "\n")
            (destination / "best_test_predictions.json").write_text(json.dumps(metrics) + "\n")
        print(json.dumps(row), flush=True)
    (destination / "status.json").write_text(json.dumps({"state": "complete", "epochs": args.epochs, "best": best_metrics}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inspect", "train"))
    parser.add_argument("--dataset", choices=("iemocap", "meld"), required=True)
    parser.add_argument("--pickle", required=True)
    parser.add_argument("--train-ids", help="optional JSON list of dialogue IDs")
    parser.add_argument("--test-ids", help="optional JSON list of dialogue IDs")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--server", choices=("biggpu", "local"), default="biggpu")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--ffn-ratio", type=int, choices=(2, 4), default=4)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--attention-dropout", type=float, default=0.1)
    parser.add_argument("--modality-dropout", type=float, default=0.1)
    parser.add_argument("--causal", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--selection", choices=("test",), default="test")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--auxiliary-weight", type=float, default=0.3)
    parser.add_argument("--class-weight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--class-weight-power", type=float, default=None)
    parser.add_argument("--separate-auxiliary-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--auxiliary-context", choices=("projection", "first_l"), default="first_l")
    parser.add_argument("--temporal-axis", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temporal-modalities", choices=("tav", "av", "tv", "ta"), default="tav")
    parser.add_argument("--speaker-decoupling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dynamic-modality", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--auxiliary-entropy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--auxiliary-supervision", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--router-entropy", choices=("none", "concat", "bias"), default=None)
    parser.add_argument("--fusion-entropy", choices=("none", "concat", "bias"), default=None)
    parser.add_argument("--temporal-upgrade", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--route-groups", type=int, choices=(1, 4), default=1)
    parser.add_argument("--modality-embedding", choices=("none", "router", "input"), default="none")
    parser.add_argument("--modality-mixing", choices=("dynamic", "static", "none", "tiny"), default=None)
    parser.add_argument("--fusion-mode", choices=("weighted_sum", "concat", "weighted_concat"), default="weighted_sum")
    parser.add_argument("--classifier-head", choices=("linear", "mlp"), default="linear")
    parser.add_argument("--static-groups", type=int, choices=(1, 16, 256), default=1)
    parser.add_argument("--temporal-sharing", choices=("shared", "qkv", "gate", "output", "full"), default="shared")
    parser.add_argument("--ffn-sharing", choices=("shared", "modality", "exit", "adapter32", "early"), default="shared")
    parser.add_argument("--temporal-mechanism", choices=("none", "speaker_delta", "joint_inter", "joint_query_inter"), default="none")
    parser.add_argument("--speaker-transition", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gated-static-m", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--input-dropout", type=float, default=0.)
    parser.add_argument("--synergy-mode", choices=("none", "relay_no_l", "relay_l", "private_l"), default="none")
    parser.add_argument("--block-order", choices=("O0", "O1", "O2", "O3"), default="O0")
    parser.add_argument("--m-stage", choices=("S0", "S1", "S2", "S3"), default="S0")
    parser.add_argument("--m-axis-variant", choices=("full", "none", "identity", "diagonal", "off_diagonal", "softmax", "gelu_residual", "swiglu_residual"), default="full")
    parser.add_argument("--nonlinear-up-lr-multiplier", type=float, default=1.)
    parser.add_argument("--av-classifier-weight-decay", type=float, default=None)
    parser.add_argument("--rdrop-alpha", type=float, default=0.)
    parser.add_argument("--normalization-stats", help="precomputed train-only Z-score JSON statistics")
    parser.add_argument("--normalization-modalities", choices=("", "a", "v", "av", "tav"), default="")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.class_weight_power is not None:
        if not args.class_weight:
            raise ValueError("--class-weight-power requires --class-weight")
        if not math.isfinite(args.class_weight_power) or args.class_weight_power < 0:
            raise ValueError("class weight power must be finite and nonnegative")
    if args.normalization_modalities and not args.normalization_stats:
        parser.error("normalization modalities require --normalization-stats")
    config = MixerConfig(args.dataset, args.dim, args.layers, args.heads, args.ffn_ratio,
                         args.dropout, args.attention_dropout, args.modality_dropout, args.causal,
                         separate_auxiliary_mask=args.separate_auxiliary_mask,
                         auxiliary_context=args.auxiliary_context,
                         temporal_axis=args.temporal_axis, speaker_decoupling=args.speaker_decoupling,
                         dynamic_modality=args.dynamic_modality, auxiliary_entropy=args.auxiliary_entropy,
                         temporal_modalities=args.temporal_modalities,
                         auxiliary_supervision=args.auxiliary_supervision,
                         router_entropy=args.router_entropy, fusion_entropy=args.fusion_entropy,
                         temporal_upgrade=args.temporal_upgrade, route_groups=args.route_groups,
                         modality_embedding=args.modality_embedding,
                         modality_mixing=args.modality_mixing,
                         fusion_mode=args.fusion_mode, classifier_head=args.classifier_head,
                         static_groups=args.static_groups, temporal_sharing=args.temporal_sharing,
                         ffn_sharing=args.ffn_sharing, temporal_mechanism=args.temporal_mechanism,
                         speaker_transition=args.speaker_transition,
                         gated_static_m=args.gated_static_m, input_dropout=args.input_dropout,
                         synergy_mode=args.synergy_mode, m_axis_variant=args.m_axis_variant,
                         block_order=args.block_order, m_stage=args.m_stage)
    if args.action == "inspect":
        data = CSSDialogueDataset(args.pickle, args.dataset, "train", dialogue_ids=args.train_ids)
        print(json.dumps({"config": asdict(config), "train_dialogues": len(data), "example_shapes": {
            key: list(value.shape) for key, value in data[0].items() if torch.is_tensor(value)}}))
        return
    if not args.output:
        parser.error("train requires --output")
    if args.epochs is None:
        args.epochs = 100 if args.dataset == "iemocap" else 50
    run_training(args, config)
