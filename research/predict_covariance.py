"""Run the five-seed ensemble on an annotated PhysioNet imagery recording."""

import argparse, json, csv, sys
from pathlib import Path
import joblib
import numpy as np
import torch
from packages.eeg import context, epochs, read, CLASSES
from packages.models import checksum
from research.covariance_trial import ROOT, CFG, NAMES, SEEDS, score


def predict(edf, classes, model):
    _, run = context(edf.name)
    allowed = (4, 8, 12) if classes == 2 else (4, 6, 8, 10, 12, 14)
    if run not in allowed:
        raise ValueError(
            "Use a compatible imagery recording with its original SxxxRyy.edf filename."
        )
    lock = json.loads((ROOT / "lock.json").read_text())

    def checked(p):
        if checksum(p) != lock[p.relative_to(ROOT).as_posix()]:
            raise ValueError("Checkpoint integrity check failed")
        return p

    bank = joblib.load(checked(ROOT / "reference.joblib"))
    with read(edf) as raw:
        x, y, t = epochs(raw, run, CFG)
    s, e = bank.transform(x)
    scores = []
    for seed in SEEDS:
        folder = ROOT / str(classes) / model / str(seed)
        m = json.loads(checked(folder / "development.json").read_text())
        checked(folder / ("weights.joblib" if model == "MiniRocket" else "weights.pt"))
        scores.append(score(folder, model, classes, s, e) / m["scale"])
    pred = np.mean(scores, axis=0).argmax(1)
    return [(ti, CLASSES[int(yi)], CLASSES[int(pi)]) for ti, yi, pi in zip(t, y, pred)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("edf", type=Path)
    p.add_argument("--classes", type=int, choices=[2, 4], default=4)
    p.add_argument("--model", choices=NAMES, default="CNN")
    a = p.parse_args()
    torch.set_num_threads(2)
    w = csv.writer(sys.stdout)
    w.writerow(["start_s", "annotation", "prediction"])
    w.writerows(predict(a.edf, a.classes, a.model))
