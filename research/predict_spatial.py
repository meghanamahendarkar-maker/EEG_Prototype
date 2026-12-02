"""Classify one PhysioNet EDF with a saved v3 checkpoint from an experiment bundle."""

import argparse
import csv
import json
import sys
from pathlib import Path
import joblib
import torch
from packages.eeg import CLASSES, context, epochs, read
from packages.models import checksum
from research.spatial_trial import CFG, OUT, SEEDS, classify


def predict(path, classes, model, seed):
    _, run = context(path.name)
    if run not in (4, 8, 12, 6, 10, 14) or (classes == 2 and run not in (4, 8, 12)):
        raise ValueError(
            "Use a compatible annotated PhysioNet imagery EDF with the original filename."
        )
    root = OUT / str(classes)
    folder = root / model / str(seed)
    lock = json.loads((OUT / "lock.json").read_text())
    for file in [
        root / "spatial.joblib",
        folder / "meta.json",
        folder / ("weights.joblib" if model == "MiniRocket" else "weights.pt"),
    ]:
        if checksum(file) != lock[str(file.relative_to(OUT)).replace("\\", "/")]:
            raise ValueError("Checkpoint integrity check failed")
    bank = joblib.load(root / "spatial.joblib")
    with read(path) as raw:
        x, y, times = epochs(raw, run, CFG)
    seq, env = bank.transform(x)
    pred = classify(folder, seq, env)
    return [
        (t, CLASSES[int(actual)], CLASSES[int(p)])
        for t, actual, p in zip(times, y, pred)
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("edf", type=Path)
    ap.add_argument("--classes", type=int, choices=[2, 4], default=4)
    ap.add_argument(
        "--model", choices=["CNN", "DNN", "CNN-LSTM", "MiniRocket"], default="CNN"
    )
    ap.add_argument("--seed", type=int, choices=SEEDS, default=101)
    a = ap.parse_args()
    torch.set_num_threads(2)
    writer = csv.writer(sys.stdout)
    writer.writerow(["start_seconds", "annotation", "prediction"])
    writer.writerows(predict(a.edf, a.classes, a.model, a.seed))
