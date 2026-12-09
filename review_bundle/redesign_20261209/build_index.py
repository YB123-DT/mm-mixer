"""Index existing experiment records without reinterpreting their protocol."""

import argparse
import csv
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    ("original_with_pairwise_full", "results/revision_20261003/analysis.json"),
    ("ten_scale_residual_no_pairwise_full", "experiments/identity_residual_iemocap_20261010/analysis.json"),
)


def render():
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("family", "dataset", "variant", "seed", "epoch",
                     "wf1_percent", "accuracy_percent", "macro_f1_percent",
                     "selection", "source"))
    identities = set()
    for family, source in SOURCES:
        document = json.loads((ROOT / source).read_text())
        for group in document["groups"]:
            for run in group["seeds"]:
                assert run["included"] and run["state"] == "completed", run["id"]
                identity = (family, run["dataset"], run["variant"], run["seed"])
                assert identity not in identities, identity
                identities.add(identity)
                scores = [100 * run["metrics"][key]
                          for key in ("weighted_f1", "accuracy", "macro_f1")]
                assert all(0 <= score <= 100 for score in scores)
                writer.writerow((*identity, run["epoch"],
                                 *(f"{score:.8f}" for score in scores),
                                 document["selection"], source))
    assert len(identities) == 162, len(identities)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    destination = Path(__file__).with_name("seed_results.csv")
    expected = render()
    if args.check:
        assert destination.read_text() == expected, "CSV differs from source records"
        print("Verified 162 seed rows against both source records")
    else:
        destination.write_text(expected)
