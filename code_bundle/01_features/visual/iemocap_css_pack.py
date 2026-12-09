# Source: /data2/yb/multimodalERC/IEMOCAP/Model_rawaux_textpeak_cssv_v1/build_cssv_artifact.py
# Snapshot: local source; see README.md for feature linkage
"""Replace only IEMOCAP visual inputs with native CSS DenseFace features."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np


DEFAULT_SOURCE = Path(
    "/data2/yb/multimodalERC/IEMOCAP/"
    "Model_rawaux_textpeak_v27_fill53/artifacts/fill53_features.npz"
)
DEFAULT_CSS = Path(
    "/data2/yb/multimodalERC/IEMOCAP/"
    "external/CSS/data/iemocap_multimodal_features.pkl"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "artifacts"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(source_path: Path, css_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    source = np.load(source_path)
    css = pickle.load(css_path.open("rb"), encoding="latin1")
    dialogue_ids = list(css[10]) + list(css[11])

    arrays = {}
    visual_by_split = {"train": [], "test": []}
    for split, dialogues in (("train", css[10]), ("test", css[11])):
        for dialogue in dialogues:
            expected_turns = len(css[0][dialogue])
            for modality in ("t", "a"):
                key = f"{dialogue}__{modality}"
                value = source[key]
                if value.shape[0] != expected_turns:
                    raise ValueError(
                        f"{key} has {value.shape[0]} turns, expected {expected_turns}"
                    )
                arrays[key] = value

            visual = np.asarray(css[8][dialogue], dtype=np.float32)
            if visual.shape != (expected_turns, 342):
                raise ValueError(
                    f"{dialogue} CSS visual shape is {visual.shape}, "
                    f"expected {(expected_turns, 342)}"
                )
            arrays[f"{dialogue}__v"] = visual
            visual_by_split[split].append(visual)

    if set(arrays) != set(source.files):
        missing = sorted(set(source.files) - set(arrays))
        extra = sorted(set(arrays) - set(source.files))
        raise ValueError(f"artifact key mismatch: missing={missing}, extra={extra}")

    artifact_path = output_dir / "iemocap_textpeak_audio_cssv.npz"
    temporary_artifact = output_dir / "iemocap_textpeak_audio_cssv.tmp.npz"
    np.savez_compressed(temporary_artifact, **arrays)
    os.replace(temporary_artifact, artifact_path)

    manifest = {
        "protocol": "replace_only_v_with_native_css_denseface",
        "total_utterances": sum(len(css[0][dialogue]) for dialogue in dialogue_ids),
        "train_dialogues": len(css[10]),
        "test_dialogues": len(css[11]),
        "dimensions": {"t": 1024, "a": 1024, "v": 342},
        "unchanged_modalities": ["t", "a"],
        "replaced_modality": "v",
        "css_visual_index": 8,
        "source": str(source_path.resolve()),
        "css_pkl": str(css_path.resolve()),
        "source_sha256": sha256(source_path),
        "css_pkl_sha256": sha256(css_path),
        "visual_statistics": {
            split: {
                "mean": float(np.concatenate(values).mean()),
                "std": float(np.concatenate(values).std()),
            }
            for split, values in visual_by_split.items()
        },
        "artifact": str(artifact_path.resolve()),
        "artifact_sha256": sha256(artifact_path),
    }
    temporary_manifest = output_dir / "manifest.json.tmp"
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary_manifest, output_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--css", type=Path, default=DEFAULT_CSS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.css, args.output), indent=2))


if __name__ == "__main__":
    main()
